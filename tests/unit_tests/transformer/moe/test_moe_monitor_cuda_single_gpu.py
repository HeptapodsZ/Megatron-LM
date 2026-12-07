# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.

"""Single-GPU CUDA tests for MoE monitor v1: recompute, padding, guardrails, zero side-effects."""

from __future__ import annotations

import copy
import socket
from dataclasses import dataclass

import numpy as np
import pytest
import torch
import torch.distributed as dist

from megatron.core import parallel_state
from megatron.core.inference.utils import InferenceMode
from megatron.core.models.gpt.gpt_layer_specs import get_gpt_decoder_block_spec
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.moe.moe_layer import MoELayer
from megatron.core.transformer.moe.monitor import (
    LayerKey,
    MoEMonitorCollector,
    MoEMonitorConfig,
    MoEMonitorUnsupportedConfigError,
    validate_v1_config_and_model,
)
from megatron.core.transformer.transformer_block import TransformerBlock
from megatron.core.transformer.transformer_config import TransformerConfig

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA device is required for single-GPU MoE tests."
)


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@pytest.fixture(scope="module", autouse=True)
def _single_rank_distributed():
    """Initialize a 1-rank Gloo process group + MPU for single-GPU CUDA tests."""
    created_pg = False
    if not dist.is_initialized():
        port = _find_free_port()
        dist.init_process_group(
            backend="gloo",
            init_method=f"tcp://127.0.0.1:{port}",
            rank=0,
            world_size=1,
        )
        created_pg = True
    parallel_state.initialize_model_parallel(
        tensor_model_parallel_size=1,
        pipeline_model_parallel_size=1,
        expert_model_parallel_size=1,
        expert_tensor_parallel_size=1,
    )
    yield
    parallel_state.destroy_model_parallel()
    if created_pg and dist.is_initialized():
        dist.destroy_process_group()


def _make_single_gpu_pg_collection() -> ProcessGroupCollection:
    """Return a single-rank ProcessGroupCollection from initialized 1-rank MPU."""
    return ProcessGroupCollection.use_mpu_process_groups()


def _build_tiny_moe_block(
    *,
    num_layers: int = 2,
    num_experts: int = 4,
    topk: int = 2,
    recompute_granularity: str | None = None,
    recompute_method: str | None = None,
    recompute_modules: list[str] | None = None,
    recompute_num_layers: int | None = None,
    moe_layer_freq: int | list[int] = 1,
    seed: int = 1234,
) -> tuple[TransformerBlock, TransformerConfig, ProcessGroupCollection]:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model_parallel_cuda_manual_seed(seed, tp_rank=0, ep_rank=0, etp_rank=0)

    cfg = TransformerConfig(
        num_layers=num_layers,
        hidden_size=32,
        ffn_hidden_size=64,
        num_attention_heads=4,
        num_moe_experts=num_experts,
        moe_layer_freq=moe_layer_freq,
        moe_router_topk=topk,
        moe_router_load_balancing_type="aux_loss",
        moe_aux_loss_coeff=0.01,
        moe_token_dispatcher_type="alltoall",
        moe_grouped_gemm=False,
        add_bias_linear=False,
        hidden_dropout=0.0,
        attention_dropout=0.0,
        use_cpu_initialization=False,
        recompute_granularity=recompute_granularity,
        recompute_method=recompute_method,
        recompute_modules=recompute_modules,
        recompute_num_layers=recompute_num_layers,
        bf16=False,
        fp16=False,
        params_dtype=torch.float32,
    )
    pg = _make_single_gpu_pg_collection()
    block_spec = get_gpt_decoder_block_spec(
        config=cfg,
        use_transformer_engine=False,
        normalization="RMSNorm",
    )
    block = TransformerBlock(
        config=cfg,
        spec=block_spec,
        post_layer_norm=True,
        pre_process=True,
        post_process=True,
        pg_collection=pg,
    ).cuda()
    return block, cfg, pg


@dataclass
class _DummyPG:
    _size: int
    _rank: int = 0

    def size(self) -> int:
        return self._size

    def rank(self) -> int:
        return self._rank


class TestMoEMonitorSingleGpuCuda:
    @pytest.mark.parametrize(
        "recompute_granularity,recompute_method,recompute_modules,recompute_num_layers,force_layer_recompute_mlp",
        [
            (None, None, None, None, False),
            ("selective", None, ["moe"], None, False),
            ("selective", None, ["mlp"], None, False),
            ("selective", None, ["mlp"], None, True),
            ("full", "uniform", None, 1, False),
            ("full", "block", None, 1, False),
        ],
    )
    def test_recomputation_modes_count_original_forward_exactly_once(
        self,
        recompute_granularity,
        recompute_method,
        recompute_modules,
        recompute_num_layers,
        force_layer_recompute_mlp,
    ):
        block, cfg, pg = _build_tiny_moe_block(
            num_layers=2,
            num_experts=4,
            topk=2,
            recompute_granularity=recompute_granularity,
            recompute_method=recompute_method,
            recompute_modules=recompute_modules,
            recompute_num_layers=recompute_num_layers,
        )
        if force_layer_recompute_mlp:
            # Exercise TransformerLayer._forward_mlp's tensor_parallel.checkpoint branch directly.
            for layer in block.layers:
                layer.recompute_mlp = True

        collector = MoEMonitorCollector(MoEMonitorConfig(enabled=True, self_check_mode="raise"))
        run_meta = collector.initialize(block, cfg, pg_collection=pg, env={"GROUP_RANK": "0"})
        assert len(run_meta.moe_layers) == 2

        seq_len, bsz, hidden = 8, 2, 32
        num_mbs = 2
        pad_mask = torch.zeros((bsz, seq_len), dtype=torch.bool, device="cuda")
        pad_mask[0, -3:] = True  # 3 padding tokens in sample 0
        pad_mask[1, -1:] = True  # 1 padding token in sample 1 (total 4 pad, 12 valid per mb)

        collector.on_train_step_start(iteration=1)
        block.train()
        for mb in range(num_mbs):
            x = torch.randn(seq_len, bsz, hidden, device="cuda", requires_grad=True)
            out = block(hidden_states=x, attention_mask=None, padding_mask=pad_mask)
            out.sum().backward()
        report = collector.on_train_step_end(iteration=1)

        assert report is not None
        assert report.all_self_checks_passed is True
        assert sorted(report.layer_outputs.keys()) == [
            LayerKey("decoder", 1),
            LayerKey("decoder", 2),
        ]
        for key in (LayerKey("decoder", 1), LayerKey("decoder", 2)):
            s = report.layer_outputs[key].summary
            assert s["num_microbatches"] == num_mbs
            assert s["t_valid"] == 12 * num_mbs
            assert s["t_padding"] == 4 * num_mbs
            assert s["dispatch_total_rows"] == 16 * 2 * num_mbs
            assert s["token_drop_ratio"] == pytest.approx(0.0)
            assert s["padding_overhead_ratio"] == pytest.approx(4.0 / 16.0)
            assert s["dispatch_invalid_row_ratio"] == pytest.approx(4.0 / 16.0)
            assert s["local_rows"] == s["dispatch_total_rows"]
            assert s["local_ratio"] == pytest.approx(1.0)
            assert s["intra_node_rows"] == 0
            assert s["inter_node_rows"] == 0

        collector.finalize()

    def test_eval_and_inference_mode_record_zero_counts(self):
        block, cfg, pg = _build_tiny_moe_block(num_layers=2)
        collector = MoEMonitorCollector(MoEMonitorConfig(enabled=True, self_check_mode="raise"))
        collector.initialize(block, cfg, pg_collection=pg)

        seq_len, bsz, hidden = 6, 2, 32
        x = torch.randn(seq_len, bsz, hidden, device="cuda", requires_grad=True)

        # Interleaved eval while step window is open must still record 0 (Gate 2).
        collector.on_train_step_start(iteration=1)
        block.eval()
        with torch.no_grad():
            _ = block(hidden_states=x, attention_mask=None)

        # InferenceMode while module.training=True must also record 0 (Gate 2).
        block.train()
        with InferenceMode.active():
            with torch.no_grad():
                _ = block(hidden_states=x, attention_mask=None)

        # Explicitly closed via on_eval_start() must record 0 (Gate 1).
        collector.on_eval_start()
        _ = block(hidden_states=x, attention_mask=None)

        # Now run one actual training step with 1 microbatch.
        collector.on_train_step_start(iteration=2)
        block.train()
        out = block(hidden_states=x, attention_mask=None)
        out.sum().backward()
        report = collector.on_train_step_end(iteration=2)

        assert report is not None
        for out_layer in report.layer_outputs.values():
            assert out_layer.summary["num_microbatches"] == 1
            assert out_layer.summary["t_valid"] == seq_len * bsz
            assert out_layer.summary["t_padding"] == 0
            assert out_layer.summary["padding_overhead_ratio"] == pytest.approx(0.0)
            assert out_layer.self_check.passed is True

        collector.finalize()

    def test_padding_mask_none_and_non_uniform_match_ground_truth_routing(self):
        block, cfg, pg = _build_tiny_moe_block(num_layers=1, num_experts=4, topk=2)
        moe_layer = next(m for m in block.modules() if isinstance(m, MoELayer))

        # Capture ground-truth routing_map directly from router for cross-checking.
        captured_maps: list[torch.Tensor] = []

        def _capture_router_out(_module, _args, output):
            _probs, rmap = output
            captured_maps.append(rmap.detach().cpu())

        handle = moe_layer.router.register_forward_hook(_capture_router_out)

        collector = MoEMonitorCollector(MoEMonitorConfig(enabled=True, self_check_mode="raise"))
        collector.initialize(block, cfg, pg_collection=pg)

        seq_len, bsz, hidden = 8, 3, 32
        # Step 1: padding_mask = None (safe fallback to valid=total, padding=0).
        collector.on_train_step_start(iteration=1)
        x1 = torch.randn(seq_len, bsz, hidden, device="cuda", requires_grad=True)
        block(hidden_states=x1, attention_mask=None, padding_mask=None).sum().backward()
        rep1 = collector.on_train_step_end(iteration=1)
        assert rep1 is not None
        l1 = rep1.layer_outputs[LayerKey("decoder", 1)]
        assert l1.self_check.passed is True
        assert l1.summary["t_padding"] == 0
        assert l1.summary["expert_padding_sum"] == 0
        assert np.array_equal(l1.expert_loads.valid_load, l1.expert_loads.total_load)

        # Step 2: skewed non-uniform padding_mask across 2 microbatches.
        captured_maps.clear()
        pm_mb0 = torch.zeros((bsz, seq_len), dtype=torch.bool, device="cuda")
        pm_mb0[0, 3:] = True  # 5 pad
        pm_mb0[1, 6:] = True  # 2 pad
        pm_mb1 = torch.zeros((bsz, seq_len), dtype=torch.bool, device="cuda")
        pm_mb1[2, 2:] = True  # 6 pad

        collector.on_train_step_start(iteration=2)
        for pm in (pm_mb0, pm_mb1):
            x = torch.randn(seq_len, bsz, hidden, device="cuda", requires_grad=True)
            block(hidden_states=x, attention_mask=None, padding_mask=pm).sum().backward()
        rep2 = collector.on_train_step_end(iteration=2)
        handle.remove()

        assert rep2 is not None
        l2 = rep2.layer_outputs[LayerKey("decoder", 1)]
        assert l2.self_check.passed is True

        # Independent ground-truth recomputation from router outputs + True=padding mask.
        expected_total = np.zeros(4, dtype=np.int64)
        expected_pad = np.zeros(4, dtype=np.int64)
        for rmap_cpu, pm in zip(captured_maps, (pm_mb0, pm_mb1)):
            pm_flat = pm.transpose(0, 1).reshape(-1).cpu().bool()
            expected_total += rmap_cpu.sum(dim=0).long().numpy()
            expected_pad += (rmap_cpu & pm_flat.unsqueeze(1)).sum(dim=0).long().numpy()

        assert np.array_equal(l2.expert_loads.total_load, expected_total)
        assert np.array_equal(l2.expert_loads.padding_load, expected_pad)
        assert np.array_equal(l2.expert_loads.valid_load, expected_total - expected_pad)
        assert l2.summary["t_padding"] == 13
        assert l2.summary["t_valid"] == 2 * (seq_len * bsz) - 13

        collector.finalize()

    def test_numerical_zero_side_effect_bit_for_bit(self):
        """Enabling monitoring must produce identical outputs, loss, grads, and RNG state."""
        block_base, cfg, pg = _build_tiny_moe_block(
            num_layers=2,
            num_experts=4,
            topk=2,
            recompute_granularity="selective",
            recompute_modules=["moe"],
            seed=2026,
        )
        block_mon, _, _ = _build_tiny_moe_block(
            num_layers=2,
            num_experts=4,
            topk=2,
            recompute_granularity="selective",
            recompute_modules=["moe"],
            seed=2026,
        )
        block_mon.load_state_dict(block_base.state_dict())

        seq_len, bsz, hidden = 8, 2, 32
        torch.manual_seed(99)
        x_mbs = [torch.randn(seq_len, bsz, hidden, device="cuda") for _ in range(2)]
        pm = torch.zeros((bsz, seq_len), dtype=torch.bool, device="cuda")
        pm[0, -2:] = True

        # Run baseline without monitor.
        torch.manual_seed(777)
        torch.cuda.manual_seed_all(777)
        base_outs = []
        for x_raw in x_mbs:
            x = x_raw.clone().detach().requires_grad_(True)
            out = block_base(hidden_states=x, attention_mask=None, padding_mask=pm)
            base_outs.append(out.detach().clone())
            out.pow(2).mean().backward()
        base_rng_cuda = torch.cuda.get_rng_state()
        base_rng_cpu = torch.get_rng_state()

        # Run identical workload with monitor enabled.
        collector = MoEMonitorCollector(MoEMonitorConfig(enabled=True, self_check_mode="raise"))
        collector.initialize(block_mon, cfg, pg_collection=pg)
        torch.manual_seed(777)
        torch.cuda.manual_seed_all(777)
        collector.on_train_step_start(iteration=1)
        mon_outs = []
        for x_raw in x_mbs:
            x = x_raw.clone().detach().requires_grad_(True)
            out = block_mon(hidden_states=x, attention_mask=None, padding_mask=pm)
            mon_outs.append(out.detach().clone())
            out.pow(2).mean().backward()
        mon_rng_cuda = torch.cuda.get_rng_state()
        mon_rng_cpu = torch.get_rng_state()
        report = collector.on_train_step_end(iteration=1)
        collector.finalize()

        assert report is not None and report.all_self_checks_passed is True
        for b_out, m_out in zip(base_outs, mon_outs):
            assert torch.equal(b_out, m_out)
        for (name_b, p_b), (name_m, p_m) in zip(
            block_base.named_parameters(), block_mon.named_parameters()
        ):
            assert name_b == name_m
            assert p_b.grad is not None and p_m.grad is not None
            assert torch.equal(p_b.grad, p_m.grad), f"Grad diverged on {name_b}"
        assert torch.equal(base_rng_cuda, mon_rng_cuda)
        assert torch.equal(base_rng_cpu, mon_rng_cpu)

    def test_skipped_iter_and_retry_reset_prevent_double_counting(self):
        block, cfg, pg = _build_tiny_moe_block(num_layers=1)
        collector = MoEMonitorCollector(MoEMonitorConfig(enabled=True, self_check_mode="raise"))
        collector.initialize(block, cfg, pg_collection=pg)

        x = torch.randn(4, 2, 32, device="cuda", requires_grad=True)

        # Simulate rerun_state_machine retry inside step 1.
        collector.on_train_step_start(iteration=1)
        block(hidden_states=x, attention_mask=None).sum().backward()
        collector.on_forward_backward_attempt_start()  # clears first attempt
        block(hidden_states=x, attention_mask=None).sum().backward()
        rep1 = collector.on_train_step_end(iteration=1)
        assert rep1 is not None
        assert rep1.layer_outputs[LayerKey("decoder", 1)].summary["num_microbatches"] == 1

        # Simulate skipped step 2 -> returns None and leaves no residue for step 3.
        collector.on_train_step_start(iteration=2)
        block(hidden_states=x, attention_mask=None).sum().backward()
        rep2 = collector.on_train_step_end(iteration=2, skipped_iter=True)
        assert rep2 is None

        collector.on_train_step_start(iteration=3)
        block(hidden_states=x, attention_mask=None).sum().backward()
        rep3 = collector.on_train_step_end(iteration=3)
        assert rep3 is not None
        assert rep3.layer_outputs[LayerKey("decoder", 1)].summary["num_microbatches"] == 1
        collector.finalize()

    @pytest.mark.parametrize(
        "field_name,bad_value,expected_substr",
        [
            ("moe_token_dispatcher_type", "flex", "alltoall"),
            ("moe_token_dispatcher_type", "allgather", "alltoall"),
            ("expert_tensor_parallel_size", 2, "ETP"),
            ("fp8", "e4m3", "fp8"),
            ("fp4", "e2m1", "fp4"),
            ("moe_router_padding_for_quantization", True, "moe_router_padding_for_quantization"),
            ("moe_router_padding_for_fp8", True, "moe_router_padding_for_fp8"),
            ("moe_expert_capacity_factor", 1.25, "moe_expert_capacity_factor"),
            ("moe_pad_expert_input_to_capacity", True, "moe_pad_expert_input_to_capacity"),
            ("overlap_moe_expert_parallel_comm", True, "overlap_moe_expert_parallel_comm"),
            ("moe_shared_expert_overlap", True, "moe_shared_expert_overlap"),
            ("mlp_chunks_for_training", 2, "mlp_chunks_for_training"),
            ("cuda_graph_impl", "local", "cuda_graph_impl"),
            ("cuda_graph_impl", "transformer_engine", "cuda_graph_impl"),
            ("cuda_graph_impl", "full_iteration", "cuda_graph_impl"),
        ],
    )
    def test_v1_fail_fast_config_guardrails(self, field_name, bad_value, expected_substr):
        block, cfg, pg = _build_tiny_moe_block(num_layers=1)
        bad_cfg = copy.copy(cfg)
        setattr(bad_cfg, field_name, bad_value)
        moe_layers = [m for m in block.modules() if isinstance(m, MoELayer)]

        with pytest.raises(MoEMonitorUnsupportedConfigError, match=expected_substr):
            validate_v1_config_and_model(config=bad_cfg, moe_layers=moe_layers, pg_collection=pg)

    def test_v1_fail_fast_runtime_pg_and_placement_and_packed_seq(self, monkeypatch):
        block, cfg, pg = _build_tiny_moe_block(num_layers=1)
        moe_layers = [m for m in block.modules() if isinstance(m, MoELayer)]

        # Simulate runtime ETP=2 / EDP=2 via ProcessGroupCollection when distributed is active.
        monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
        pg_bad_etp = _make_single_gpu_pg_collection()
        pg_bad_etp.expt_tp = _DummyPG(_size=2)
        with pytest.raises(MoEMonitorUnsupportedConfigError, match="expt_tp"):
            validate_v1_config_and_model(config=cfg, moe_layers=moe_layers, pg_collection=pg_bad_etp)

        pg_bad_edp = _make_single_gpu_pg_collection()
        pg_bad_edp.expt_dp = _DummyPG(_size=2)
        with pytest.raises(MoEMonitorUnsupportedConfigError, match="expt_dp"):
            validate_v1_config_and_model(config=cfg, moe_layers=moe_layers, pg_collection=pg_bad_edp)
        monkeypatch.undo()

        # Non-contiguous expert placement check.
        orig_indices = list(moe_layers[0].local_expert_indices)
        moe_layers[0].local_expert_indices = [0, 2, 1, 3]
        with pytest.raises(MoEMonitorUnsupportedConfigError, match="contiguous"):
            validate_v1_config_and_model(config=cfg, moe_layers=moe_layers, pg_collection=pg)
        moe_layers[0].local_expert_indices = orig_indices

        # Runtime packed_seq_params defensive rejection (THD packing path).
        collector = MoEMonitorCollector(MoEMonitorConfig(enabled=True))
        collector.initialize(block, cfg, pg_collection=pg)
        collector.on_train_step_start(iteration=1)
        x = torch.randn(4, 2, 32, device="cuda", requires_grad=True)
        psp = PackedSeqParams(qkv_format="thd")
        with pytest.raises(MoEMonitorUnsupportedConfigError, match="packed_seq_params"):
            block(hidden_states=x, attention_mask=None, packed_seq_params=psp)
        collector.finalize()
