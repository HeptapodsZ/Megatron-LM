# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Unit, RTX 5080 single-GPU, and 4-process torchrun tests for MoE Monitor v1 Task 2.

Covers:
- Subtask 2.1: Forward-only execution gating excluding full recompute (uniform & block),
  selective ``moe`` recompute, ``te_checkpoint`` simulation, PyTorch
  ``torch.utils.checkpoint`` (reentrant & non-reentrant), autograd backward, ``eval()``,
  non-checkpoint ``torch.no_grad()``, ``InferenceMode.active()``, MTP exclusion, and
  ``rerun_state_machine`` reset/skip policies.
- Subtask 2.2: ``padding_mask`` alignment with true Megatron-Core polarity
  (``True = padding``, ``False = valid``), zero-kernel fast path when
  ``padding_mask is None``, all-padding / all-valid boundary cases, ``sequence_parallel``
  scattered shapes, shared-expert exclusion, and mismatch error cleanup.
- Subtask 2.3: Reuse of ``MoEAlltoAllTokenDispatcher.preprocess()`` single ``tp_ep``
  gather (zero extra collectives for ``EP > 1``), ``EP == 1`` local branch, async DtoH
  piggybacked on ``cuda_dtoh_stream``, exclusion of ``probs`` All-to-All and
  ``token_combine``, ``Metrics_v1.md §5.2`` golden 4-rank matrix verification, and
  4-process ``torchrun`` (Gloo) distributed ``EP = 4`` verification.
- Subtask 2.4 & 7.2: Disabled zero-overhead fast path and bit-for-bit forward output,
  loss, parameter/input gradient, and CPU/CUDA/Megatron RNG state invariance on local
  RTX 5080 GPU across recompute modes and padding masks, cross-checked against Task 5
  ``moe_monitor_offline.validator.validate_layer_counts()``.
"""

from __future__ import annotations

import argparse
import os
import socket
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
import torch.distributed as dist
from torch.utils.checkpoint import checkpoint as pt_checkpoint

from megatron.core import parallel_state
from megatron.core import rerun_state_machine as rsm_module
from megatron.core.inference.utils import InferenceMode
from megatron.core.models.gpt.gpt_layer_specs import (
    get_gpt_decoder_block_spec,
    get_gpt_layer_local_submodules,
)
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.random import (
    checkpoint as tp_checkpoint,
)
from megatron.core.tensor_parallel.random import (
    get_cuda_rng_tracker,
    has_checkpoint_phase_observers,
    is_checkpoint_forward,
    is_checkpoint_recomputing,
    model_parallel_cuda_manual_seed,
    wrap_checkpoint_callable,
)
from megatron.core.transformer.moe.moe_layer import MoELayer, MoESubmodules
from megatron.core.transformer.moe.monitor import (
    LocalMoELayerInfo,
    MoELayerCaptureHook,
    MoEMonitorCaptureManager,
    MoEMonitorConfig,
    MoEMonitorGate,
    MoEMonitorValidationError,
    RawMicrobatchSample,
    collect_run_metadata,
    get_active_rerun_state,
    is_in_autograd_backward,
)
from megatron.core.transformer.spec_utils import get_submodules
from megatron.core.transformer.transformer_block import TransformerBlock
from megatron.core.transformer.transformer_config import TransformerConfig

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_valid_transformer_config(**overrides) -> TransformerConfig:
    defaults = dict(
        num_layers=2,
        hidden_size=32,
        num_attention_heads=4,
        ffn_hidden_size=64,
        num_moe_experts=4,
        moe_router_topk=2,
        moe_token_dispatcher_type="alltoall",
        moe_grouped_gemm=False,
        add_bias_linear=False,
        use_cpu_initialization=True,
        tensor_model_parallel_size=1,
        pipeline_model_parallel_size=1,
        context_parallel_size=1,
        expert_model_parallel_size=1,
        expert_tensor_parallel_size=1,
        cuda_graph_impl="none",
        moe_expert_capacity_factor=None,
        moe_pad_expert_input_to_capacity=False,
        moe_router_padding_for_quantization=False,
        overlap_moe_expert_parallel_comm=False,
        moe_shared_expert_overlap=False,
        bf16=False,
        fp16=False,
        params_dtype=torch.float32,
        normalization="RMSNorm",
    )
    defaults.update(overrides)
    return TransformerConfig(**defaults)


def _make_fake_pg(size: int, rank: int = 0) -> SimpleNamespace:
    return SimpleNamespace(size=lambda: size, rank=lambda: rank)


def _make_fake_pg_collection(
    *,
    tp: tuple[int, int] = (1, 0),
    pp: tuple[int, int] = (1, 0),
    cp: tuple[int, int] = (1, 0),
    dp: tuple[int, int] = (1, 0),
    ep: tuple[int, int] = (1, 0),
    expt_tp: tuple[int, int] = (1, 0),
    expt_dp: tuple[int, int] = (1, 0),
    tp_ep: tuple[int, int] | None = None,
) -> ProcessGroupCollection:
    effective_tp_ep = tp_ep if tp_ep is not None else (ep[0] * expt_tp[0], ep[1])
    return ProcessGroupCollection(
        tp=_make_fake_pg(*tp),
        pp=_make_fake_pg(*pp),
        cp=_make_fake_pg(*cp),
        dp=_make_fake_pg(*dp),
        dp_cp=_make_fake_pg(dp[0] * cp[0], dp[1]),
        tp_cp=_make_fake_pg(tp[0] * cp[0], tp[1]),
        tp_dp_cp=_make_fake_pg(tp[0] * dp[0] * cp[0], dp[1]),
        ep=_make_fake_pg(*ep),
        expt_tp=_make_fake_pg(*expt_tp),
        expt_dp=_make_fake_pg(*expt_dp),
        tp_ep=_make_fake_pg(*effective_tp_ep),
        mp=_make_fake_pg(tp[0] * pp[0], tp[1]),
        embd=_make_fake_pg(1, 0),
        pos_embd=_make_fake_pg(1, 0),
    )


def _load_offline_validator():
    """Import Task 5 offline conservation validator & metrics engine."""
    repo_root = Path(__file__).resolve().parents[6]
    offline_root = repo_root / "features" / "MoE_monitor" / "offline"
    if offline_root.is_dir() and str(offline_root) not in sys.path:
        sys.path.insert(0, str(offline_root))
    from moe_monitor_offline.metrics import compute_layer_summary_from_counts
    from moe_monitor_offline.validator import validate_layer_counts

    return validate_layer_counts, compute_layer_summary_from_counts


def _assert_sample_passes_offline_oracle(
    sample: RawMicrobatchSample,
    *,
    ep_rank_to_node_id: list[int] | None = None,
    iter_idx: int = 1,
) -> None:
    validate_layer_counts, _ = _load_offline_validator()
    num_local = sample.num_experts // sample.ep_size
    expert_to_ep_rank = [e // num_local for e in range(sample.num_experts)]
    node_ids = ep_rank_to_node_id if ep_rank_to_node_id is not None else [0] * sample.ep_size
    violations = validate_layer_counts(
        iter_idx=iter_idx,
        block=sample.block,
        layer_id=sample.layer_id,
        ep_group_id=sample.ep_group_id,
        expert_total_load=sample.expert_total_load,
        expert_valid_load=sample.expert_valid_load,
        expert_padding_load=sample.expert_padding_load,
        dispatch_matrix=sample.dispatch_matrix,
        expert_to_ep_rank=expert_to_ep_rank,
        ep_rank_to_node_id=node_ids,
        t_valid=sample.t_valid,
        t_padding=sample.t_padding,
        router_topk=sample.router_topk,
    )
    assert violations == [], f"Task 5 oracle conservation violations: {violations}"


def _build_local_moe_layer(
    config: TransformerConfig,
    *,
    layer_number: int,
    pg_collection: ProcessGroupCollection,
    is_mtp_layer: bool = False,
) -> MoELayer:
    submodules = get_submodules(
        get_gpt_layer_local_submodules(
            num_experts=config.num_moe_experts,
            moe_grouped_gemm=False,
        ).mlp
    )
    assert isinstance(submodules, MoESubmodules)
    return MoELayer(
        config=config,
        submodules=submodules,
        layer_number=layer_number,
        pg_collection=pg_collection,
        is_mtp_layer=is_mtp_layer,
    )


def _ensure_global_memory_buffer() -> None:
    if parallel_state._GLOBAL_MEMORY_BUFFER is None:
        parallel_state._set_global_memory_buffer()


def _seed_all(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        get_cuda_rng_tracker().reset()
        model_parallel_cuda_manual_seed(seed, tp_rank=0, ep_rank=0, etp_rank=0)


def _build_gpu_transformer_block(
    *,
    pg_collection: ProcessGroupCollection,
    num_layers: int = 4,
    num_moe_experts: int = 4,
    moe_router_topk: int = 2,
    moe_layer_freq: list[int] | int = [0, 1, 0, 1],
    recompute_mode: str = "none",
    aux_loss_coeff: float = 0.0,
    shared_expert_intermediate_size: int | None = None,
    seed: int = 1234,
    dtype: torch.dtype = torch.bfloat16,
) -> tuple[TransformerConfig, TransformerBlock, ProcessGroupCollection]:
    _ensure_global_memory_buffer()
    recompute_kwargs: dict = {}
    if recompute_mode == "full_uniform":
        recompute_kwargs = dict(
            recompute_granularity="full",
            recompute_method="uniform",
            recompute_num_layers=1,
        )
    elif recompute_mode == "full_block":
        # Checkpoint first 2 layers (including MoE layer 2) and leave layers 3-4 uncheckpointed
        # (including MoE layer 4), exercising mixed checkpointed + non-checkpointed paths.
        recompute_kwargs = dict(
            recompute_granularity="full",
            recompute_method="block",
            recompute_num_layers=2,
        )
    elif recompute_mode == "selective_moe":
        recompute_kwargs = dict(
            recompute_granularity="selective",
            recompute_modules=["moe"],
        )
    elif recompute_mode != "none":
        raise ValueError(f"Unknown recompute_mode={recompute_mode!r}")

    cfg = _make_valid_transformer_config(
        num_layers=num_layers,
        hidden_size=32,
        num_attention_heads=4,
        ffn_hidden_size=64,
        num_moe_experts=num_moe_experts,
        moe_router_topk=moe_router_topk,
        moe_layer_freq=moe_layer_freq,
        moe_aux_loss_coeff=aux_loss_coeff,
        moe_shared_expert_intermediate_size=shared_expert_intermediate_size,
        bf16=(dtype == torch.bfloat16),
        params_dtype=dtype,
        use_cpu_initialization=False,
        hidden_dropout=0.0,
        attention_dropout=0.0,
        **recompute_kwargs,
    )
    _seed_all(seed)
    spec = get_gpt_decoder_block_spec(
        config=cfg,
        use_transformer_engine=False,
        vp_stage=None,
        pp_rank=0,
    )
    block = TransformerBlock(
        config=cfg,
        spec=spec,
        pg_collection=pg_collection,
        vp_stage=0,
    ).to(device="cuda", dtype=dtype)
    block.train()
    return cfg, block, pg_collection


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


# ---------------------------------------------------------------------------
# Group 1: Subtask 2.1 — Forward Phase Gating & Recompute/Eval/Inference/Rerun
# ---------------------------------------------------------------------------


class TestForwardPhaseGating:
    def test_gate_windows_suspend_eval_inference_mtp_and_no_grad(self) -> None:
        class _DummyMoE(torch.nn.Module):
            def __init__(self, *, is_mtp_layer: bool = False) -> None:
                super().__init__()
                self.is_mtp_layer = is_mtp_layer

        decoder_mod = _DummyMoE(is_mtp_layer=False)
        mtp_mod = _DummyMoE(is_mtp_layer=True)

        gate = MoEMonitorGate(
            enabled=True,
            include_mtp=False,
            require_train_step_window=True,
        )
        try:
            assert has_checkpoint_phase_observers() is True

            # Outside train_step window -> blocked
            assert gate.explain_decision(decoder_mod) == (False, "outside_train_step_window")  # type: ignore[arg-type]
            assert gate.should_capture(decoder_mod) is False  # type: ignore[arg-type]

            with gate.train_step():
                assert gate.in_train_step is True
                assert gate.explain_decision(decoder_mod) == (True, "allowed")  # type: ignore[arg-type]
                assert gate.explain_decision(mtp_mod) == (False, "mtp_excluded")  # type: ignore[arg-type]

                # eval() mode -> blocked
                decoder_mod.eval()
                assert gate.explain_decision(decoder_mod) == (False, "module_eval_mode")  # type: ignore[arg-type]
                decoder_mod.train()

                # Re-entrant suspend (eval/test hooks) -> blocked even in train()
                with gate.suspended():
                    with gate.suspended():
                        assert gate.is_suspended is True
                        assert gate.explain_decision(decoder_mod) == (False, "gate_suspended")  # type: ignore[arg-type]
                    assert gate.is_suspended is True
                assert gate.is_suspended is False
                assert gate.explain_decision(decoder_mod) == (True, "allowed")  # type: ignore[arg-type]

                # InferenceMode -> blocked even in train()
                with InferenceMode.active():
                    assert gate.explain_decision(decoder_mod) == (False, "inference_mode_active")  # type: ignore[arg-type]

                # Plain torch.no_grad() outside checkpoint forward -> blocked
                with torch.no_grad():
                    assert gate.explain_decision(decoder_mod) == (
                        False,
                        "no_grad_outside_checkpoint_forward",
                    )  # type: ignore[arg-type]

            assert gate.in_train_step is False
        finally:
            gate.disable()

        assert has_checkpoint_phase_observers() is False

    def test_gate_observer_refcount_idempotency(self) -> None:
        assert has_checkpoint_phase_observers() is False
        g1 = MoEMonitorGate(enabled=True)
        g2 = MoEMonitorGate(enabled=False)
        try:
            assert has_checkpoint_phase_observers() is True
            g1.enable()  # idempotent
            g2.enable()
            g1.disable()
            assert has_checkpoint_phase_observers() is True  # g2 still active
            g1.disable()  # idempotent
            assert has_checkpoint_phase_observers() is True
            g2.disable()
            assert has_checkpoint_phase_observers() is False
        finally:
            g1.disable()
            g2.disable()

    def test_checkpoint_phase_tracking_and_exception_cleanup(self) -> None:
        gate = MoEMonitorGate(enabled=True)
        dummy = torch.nn.Linear(4, 4)
        dummy.train()
        records: list[tuple[bool, bool, bool, bool]] = []
        try:
            def _fn(x: torch.Tensor) -> torch.Tensor:
                records.append(
                    (
                        is_checkpoint_forward(),
                        is_checkpoint_recomputing(),
                        is_in_autograd_backward(),
                        gate.should_capture(dummy),  # type: ignore[arg-type]
                    )
                )
                return torch.relu(dummy(x))

            x = torch.randn(2, 4, requires_grad=True)
            y = tp_checkpoint(_fn, False, x)
            y.sum().backward()

            assert len(records) == 2
            # Call 1 (original forward under no_grad): checkpoint_forward=True, recomputing=False -> allowed
            assert records[0] == (True, False, False, True)
            # Call 2 (backward recompute under enable_grad): recomputing=True, autograd_backward=True -> blocked
            assert records[1] == (False, True, True, False)

            # Calling tp_checkpoint from an outer torch.no_grad() context must NOT allow capture
            records.clear()
            with torch.no_grad():
                _ = tp_checkpoint(_fn, False, x)
            assert records == [(False, False, False, False)]

            # Exception inside tp_checkpoint forward must restore phase depths cleanly
            def _boom(a: torch.Tensor) -> torch.Tensor:
                assert is_checkpoint_forward() is True
                raise RuntimeError("boom")

            with pytest.raises(RuntimeError, match="boom"):
                tp_checkpoint(_boom, False, x)
            assert is_checkpoint_forward() is False
            assert is_checkpoint_recomputing() is False
        finally:
            gate.disable()

    def test_wrap_checkpoint_callable_simulates_te_checkpoint_and_pytorch_ckpt(self) -> None:
        gate = MoEMonitorGate(enabled=True)
        lin = torch.nn.Linear(4, 4)
        lin.train()
        try:
            # 1. Simulated te_checkpoint (1st call under no_grad, 2nd call under enable_grad)
            te_decisions: list[tuple[bool, bool, bool]] = []

            def _te_inner(a: torch.Tensor) -> torch.Tensor:
                te_decisions.append(
                    (
                        is_checkpoint_forward(),
                        is_checkpoint_recomputing(),
                        gate.should_capture(lin),  # type: ignore[arg-type]
                    )
                )
                return torch.relu(lin(a))

            wrapped = wrap_checkpoint_callable(_te_inner, allow_forward_phase=True)
            inp = torch.randn(2, 4, requires_grad=True)
            with torch.no_grad():
                _ = wrapped(inp)
            with torch.enable_grad():
                _ = wrapped(inp)
            assert te_decisions == [
                (True, False, True),
                (False, True, False),
            ]

            # Outer no_grad te_checkpoint must NOT mark checkpoint_forward or capture
            te_decisions.clear()
            wrapped_no_grad = wrap_checkpoint_callable(_te_inner, allow_forward_phase=False)
            with torch.no_grad():
                _ = wrapped_no_grad(inp)
            assert te_decisions == [(False, False, False)]

            # 2. PyTorch non-reentrant checkpoint relies on is_in_autograd_backward()
            pt_decisions: list[bool] = []

            def _pt_inner(a: torch.Tensor) -> torch.Tensor:
                pt_decisions.append(gate.should_capture(lin))  # type: ignore[arg-type]
                return torch.relu(lin(a))

            out = pt_checkpoint(_pt_inner, inp, use_reentrant=False)
            out.sum().backward()
            assert pt_decisions == [True, False]
        finally:
            gate.disable()

    def test_rerun_state_machine_reset_and_skip_policies(self) -> None:
        dummy = torch.nn.Linear(2, 2)
        dummy.train()
        saved_global = rsm_module._GLOBAL_RERUN_STATE_MACHINE
        try:
            # Passive read must NOT lazily create _GLOBAL_RERUN_STATE_MACHINE
            rsm_module._GLOBAL_RERUN_STATE_MACHINE = None
            assert get_active_rerun_state() is None
            assert rsm_module._GLOBAL_RERUN_STATE_MACHINE is None

            fake_rsm = SimpleNamespace(
                mode=rsm_module.RerunMode.VALIDATE_RESULTS,
                state=rsm_module.RerunState.INITIAL_RUN,
            )
            rsm_module._GLOBAL_RERUN_STATE_MACHINE = fake_rsm  # type: ignore[assignment]

            # Policy 1: reset — clears Pass 1 once upon entering RERUNNING_IN_PLACE, then captures Pass 2
            resets: list[str] = []
            gate_reset = MoEMonitorGate(
                enabled=True,
                rerun_policy="reset",
                on_rerun_reset=lambda: resets.append("reset"),
            )
            try:
                assert gate_reset.should_capture(dummy) is True  # type: ignore[arg-type]
                assert resets == []
                fake_rsm.state = rsm_module.RerunState.RERUNNING_IN_PLACE
                # Multiple microbatches/layers in Pass 2 trigger reset ONLY ONCE on transition
                assert gate_reset.should_capture(dummy) is True  # type: ignore[arg-type]
                assert gate_reset.should_capture(dummy) is True  # type: ignore[arg-type]
                assert resets == ["reset"]
                assert gate_reset.rerun_reset_count == 1
            finally:
                gate_reset.disable()

            # Policy 2: skip (or reset without callback) — skips Pass 2 cleanly
            fake_rsm.state = rsm_module.RerunState.INITIAL_RUN
            gate_skip = MoEMonitorGate(enabled=True, rerun_policy="skip")
            try:
                assert gate_skip.should_capture(dummy) is True  # type: ignore[arg-type]
                fake_rsm.state = rsm_module.RerunState.RERUNNING_IN_PLACE
                assert gate_skip.should_capture(dummy) is False  # type: ignore[arg-type]
                fake_rsm.mode = rsm_module.RerunMode.DISABLED
                assert gate_skip.should_capture(dummy) is True  # type: ignore[arg-type]
            finally:
                gate_skip.disable()
        finally:
            rsm_module._GLOBAL_RERUN_STATE_MACHINE = saved_global

    @pytest.mark.parametrize(
        "first_import",
        [
            "import megatron.core.extensions.transformer_engine",
            "import megatron.core.transformer.transformer_config",
            "import megatron.core.transformer.moe.monitor",
        ],
    )
    def test_no_circular_import_across_entry_orders(self, first_import: str) -> None:
        mcore_root = str(Path(__file__).resolve().parents[4])
        env = dict(os.environ)
        env["PYTHONPATH"] = mcore_root
        code = (
            f"{first_import}; "
            "import megatron.core.transformer.moe.moe_layer; "
            "import megatron.core.transformer.moe.token_dispatcher; "
            "import megatron.core.transformer.moe.monitor"
        )
        res = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            env=env,
            timeout=60,
            check=False,
        )
        assert res.returncode == 0, f"Import order failed ({first_import}):\n{res.stderr}"


# ---------------------------------------------------------------------------
# Group 2 & 3 & 4: Subtasks 2.2, 2.3, 2.4 & 7.2 — Real RTX 5080 Single-GPU Tests
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU not available")
class TestGPUSingleRankCaptureAndInvariance:
    @pytest.fixture(scope="class", autouse=True)
    @classmethod
    def _single_rank_mpu(cls):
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
        if not parallel_state.model_parallel_is_initialized():
            parallel_state.initialize_model_parallel(
                tensor_model_parallel_size=1,
                pipeline_model_parallel_size=1,
                context_parallel_size=1,
                expert_model_parallel_size=1,
                expert_tensor_parallel_size=1,
            )
        _ensure_global_memory_buffer()
        yield
        if created_pg:
            parallel_state.destroy_model_parallel()
            dist.destroy_process_group()

    def _mpu_pg(self) -> ProcessGroupCollection:
        return ProcessGroupCollection.use_mpu_process_groups()

    def test_gpu_moe_layer_no_padding_fast_path_and_with_padding_polarity(self) -> None:
        cfg = _make_valid_transformer_config(
            num_layers=1,
            hidden_size=32,
            num_attention_heads=4,
            ffn_hidden_size=64,
            num_moe_experts=4,
            moe_router_topk=2,
            bf16=True,
            params_dtype=torch.bfloat16,
            use_cpu_initialization=False,
        )
        pg = self._mpu_pg()
        _seed_all(77)
        layer = _build_local_moe_layer(cfg, layer_number=1, pg_collection=pg).to(
            device="cuda", dtype=torch.bfloat16
        )
        layer.train()

        # Spy on exact routing_map returned by layer.route() for independent ground truth.
        observed_routing_maps: list[torch.Tensor] = []
        orig_route = layer.route

        def _spy_route(hidden_states, padding_mask=None):
            probs, routing_map = orig_route(hidden_states, padding_mask)
            observed_routing_maps.append(routing_map.detach().cpu().clone())
            return probs, routing_map

        layer.route = _spy_route  # type: ignore[method-assign]

        mon_cfg = MoEMonitorConfig(enabled=True, output_dir="/tmp/moe_task2_unused")
        mgr = MoEMonitorCaptureManager(mon_cfg)
        mgr.attach(layer, pg_collection=pg)
        try:
            # Case A: padding_mask is None (fast path)
            seq_len, bsz = 10, 3
            x1 = torch.randn(seq_len, bsz, 32, device="cuda", dtype=torch.bfloat16, requires_grad=True)
            out1, _ = layer(x1, padding_mask=None)
            out1.sum().backward()

            assert len(mgr.samples) == 1
            s1 = mgr.samples[0]
            rm1 = observed_routing_maps[0]
            expected_tot1 = rm1.sum(dim=0).numpy().astype(np.int64)
            assert s1.has_padding_mask is False
            assert s1.t_valid == seq_len * bsz
            assert s1.t_padding == 0
            assert np.array_equal(s1.expert_total_load, expected_tot1)
            assert np.array_equal(s1.expert_valid_load, expected_tot1)
            assert np.array_equal(s1.expert_padding_load, np.zeros(4, dtype=np.int64))
            assert np.array_equal(s1.dispatch_matrix, np.array([[seq_len * bsz * 2]], dtype=np.int64))
            _assert_sample_passes_offline_oracle(s1)

            # Case B: non-uniform padding_mask [B, S] with True=padding, False=valid
            # 7 padding tokens out of 30 (non-50% ratio so inverted polarity would immediately fail!)
            pm = torch.zeros(bsz, seq_len, device="cuda", dtype=torch.bool)
            pm[0, -4:] = True
            pm[1, -2:] = True
            pm[2, -1:] = True
            x2 = torch.randn(seq_len, bsz, 32, device="cuda", dtype=torch.bfloat16, requires_grad=True)
            out2, _ = layer(x2, padding_mask=pm)
            out2.sum().backward()

            assert len(mgr.samples) == 2
            s2 = mgr.samples[1]
            rm2 = observed_routing_maps[1]
            flat_pad = pm.transpose(0, 1).bool().reshape(-1).cpu()
            expected_tot2 = rm2.sum(dim=0).numpy().astype(np.int64)
            expected_pad2 = (rm2 & flat_pad.unsqueeze(1)).sum(dim=0).numpy().astype(np.int64)
            expected_val2 = expected_tot2 - expected_pad2

            assert s2.has_padding_mask is True
            assert s2.t_padding == 7
            assert s2.t_valid == 23
            assert np.array_equal(s2.expert_total_load, expected_tot2)
            assert np.array_equal(s2.expert_padding_load, expected_pad2)
            assert np.array_equal(s2.expert_valid_load, expected_val2)
            assert int(s2.expert_padding_load.sum()) == 7 * 2
            assert int(s2.expert_valid_load.sum()) == 23 * 2
            assert np.array_equal(s2.dispatch_matrix, np.array([[30 * 2]], dtype=np.int64))
            _assert_sample_passes_offline_oracle(s2)

            # Case C: all-padding (100% True) and all-valid (100% False)
            pm_all_pad = torch.ones(bsz, seq_len, device="cuda", dtype=torch.bool)
            out3, _ = layer(x2.detach().requires_grad_(True), padding_mask=pm_all_pad)
            out3.sum().backward()
            s3 = mgr.samples[2]
            assert s3.t_valid == 0 and s3.t_padding == 30
            assert np.array_equal(s3.expert_valid_load, np.zeros(4, dtype=np.int64))
            assert np.array_equal(s3.expert_padding_load, s3.expert_total_load)
            _assert_sample_passes_offline_oracle(s3)

            pm_all_valid = torch.zeros(bsz, seq_len, device="cuda", dtype=torch.bool)
            out4, _ = layer(x2.detach().requires_grad_(True), padding_mask=pm_all_valid)
            out4.sum().backward()
            s4 = mgr.samples[3]
            assert s4.t_valid == 30 and s4.t_padding == 0
            assert np.array_equal(s4.expert_padding_load, np.zeros(4, dtype=np.int64))
            assert np.array_equal(s4.expert_valid_load, s4.expert_total_load)
            _assert_sample_passes_offline_oracle(s4)
        finally:
            mgr.detach()

    def test_gpu_padding_mask_mismatch_cleanup_and_shared_experts_exclusion(self) -> None:
        cfg = _make_valid_transformer_config(
            num_layers=1,
            hidden_size=32,
            num_attention_heads=4,
            ffn_hidden_size=64,
            num_moe_experts=4,
            moe_router_topk=2,
            moe_shared_expert_intermediate_size=64,
            moe_shared_expert_overlap=False,
            bf16=True,
            params_dtype=torch.bfloat16,
            use_cpu_initialization=False,
        )
        pg = self._mpu_pg()
        _seed_all(88)
        layer = _build_local_moe_layer(cfg, layer_number=1, pg_collection=pg).to(
            device="cuda", dtype=torch.bfloat16
        )
        layer.train()
        assert layer.shared_experts is not None

        mon_cfg = MoEMonitorConfig(enabled=True, output_dir="/tmp/moe_task2_unused")
        mgr = MoEMonitorCaptureManager(mon_cfg)
        hooks = mgr.attach(layer, pg_collection=pg)
        hook = hooks[("decoder", 1)]
        try:
            # 1. Mismatched padding_mask shape raises clearly AND leaves no stale context/pending state
            x = torch.randn(8, 2, 32, device="cuda", dtype=torch.bfloat16, requires_grad=True)
            bad_pm = torch.zeros(2, 6, device="cuda", dtype=torch.bool)
            with pytest.raises(ValueError, match="padding_mask numel"):
                layer(x, padding_mask=bad_pm)
            assert hook.active_context is None
            assert layer.token_dispatcher._moe_monitor_pending is None
            assert mgr.samples == []

            # 2. Valid forward with shared experts enabled captures ONLY routed experts (no double count)
            good_pm = torch.zeros(2, 8, device="cuda", dtype=torch.bool)
            good_pm[0, -3:] = True
            out, _ = layer(x, padding_mask=good_pm)
            out.sum().backward()
            assert len(mgr.samples) == 1
            sample = mgr.samples[0]
            assert sample.t_valid == 13
            assert sample.t_padding == 3
            assert int(sample.dispatch_matrix.sum()) == 16 * 2
            _assert_sample_passes_offline_oracle(sample)
        finally:
            mgr.detach()

    @pytest.mark.parametrize(
        "recompute_mode", ["none", "full_uniform", "full_block", "selective_moe"]
    )
    def test_gpu_transformer_block_recompute_captures_strictly_once_per_microbatch(
        self, recompute_mode: str, tmp_path: Path
    ) -> None:
        cfg, block, pg = _build_gpu_transformer_block(
            pg_collection=self._mpu_pg(),
            num_layers=4,
            num_moe_experts=4,
            moe_router_topk=2,
            moe_layer_freq=[0, 1, 0, 1],
            recompute_mode=recompute_mode,
            seed=2026,
        )
        mon_cfg = MoEMonitorConfig(enabled=True, output_dir=str(tmp_path))
        _, local_scan = collect_run_metadata(
            cfg, block, monitor_config=mon_cfg, pg_collection=pg, write_file=False
        )
        mgr = MoEMonitorCaptureManager(mon_cfg, require_train_step_window=True)
        mgr.attach(local_scan=local_scan)
        try:
            num_mbs = 3
            seq_len, bsz = 8, 2
            with mgr.gate.train_step():
                for mb in range(num_mbs):
                    _seed_all(500 + mb)
                    x = torch.randn(
                        seq_len, bsz, 32, device="cuda", dtype=torch.bfloat16, requires_grad=True
                    )
                    pm = torch.zeros(bsz, seq_len, device="cuda", dtype=torch.bool)
                    pm[0, -(mb + 1) :] = True
                    out = block(hidden_states=x, attention_mask=None, padding_mask=pm)
                    out.sum().backward()

            # 3 microbatches * 2 MoE layers (decoder 2 & 4) = 6 samples — NEVER 12 from recompute!
            assert len(mgr.samples) == num_mbs * 2
            assert [s.layer_key for s in mgr.samples] == [
                ("decoder", 2),
                ("decoder", 4),
            ] * num_mbs

            for mb in range(num_mbs):
                expected_pad = mb + 1
                expected_val = seq_len * bsz - expected_pad
                for layer_offset in (0, 1):
                    sample = mgr.samples[mb * 2 + layer_offset]
                    assert sample.t_padding == expected_pad
                    assert sample.t_valid == expected_val
                    _assert_sample_passes_offline_oracle(sample, iter_idx=mb + 1)
        finally:
            mgr.detach()

    def test_gpu_recompute_modes_produce_identical_captured_counts(self) -> None:
        captured_by_mode: dict[str, list[RawMicrobatchSample]] = {}
        for mode in ("none", "full_uniform", "full_block", "selective_moe"):
            cfg, block, pg = _build_gpu_transformer_block(
                pg_collection=self._mpu_pg(),
                num_layers=4,
                num_moe_experts=4,
                moe_router_topk=2,
                moe_layer_freq=[0, 1, 0, 1],
                recompute_mode=mode,
                seed=999,
            )
            mon_cfg = MoEMonitorConfig(enabled=True, output_dir="/tmp/moe_unused")
            mgr = MoEMonitorCaptureManager(mon_cfg)
            mgr.attach(block, pg_collection=pg)
            try:
                _seed_all(321)
                x = torch.randn(8, 2, 32, device="cuda", dtype=torch.bfloat16, requires_grad=True)
                pm = torch.zeros(2, 8, device="cuda", dtype=torch.bool)
                pm[0, -3:] = True
                pm[1, -1:] = True
                out = block(hidden_states=x, attention_mask=None, padding_mask=pm)
                out.sum().backward()
                captured_by_mode[mode] = mgr.samples
            finally:
                mgr.detach()

        ref = captured_by_mode["none"]
        assert len(ref) == 2
        for mode in ("full_uniform", "full_block", "selective_moe"):
            cur = captured_by_mode[mode]
            assert len(cur) == len(ref)
            for s_ref, s_cur in zip(ref, cur):
                assert s_cur.layer_key == s_ref.layer_key
                assert s_cur.t_valid == s_ref.t_valid
                assert s_cur.t_padding == s_ref.t_padding
                assert np.array_equal(s_cur.expert_total_load, s_ref.expert_total_load)
                assert np.array_equal(s_cur.expert_valid_load, s_ref.expert_valid_load)
                assert np.array_equal(s_cur.expert_padding_load, s_ref.expert_padding_load)
                assert np.array_equal(s_cur.dispatch_matrix, s_ref.dispatch_matrix)

    def test_gpu_eval_no_grad_inference_and_suspend_isolation(self) -> None:
        cfg, block, pg = _build_gpu_transformer_block(
            pg_collection=self._mpu_pg(),
            num_layers=4,
            moe_layer_freq=[0, 1, 0, 1],
            recompute_mode="selective_moe",
            seed=444,
        )
        mon_cfg = MoEMonitorConfig(enabled=True, output_dir="/tmp/moe_unused")
        mgr = MoEMonitorCaptureManager(mon_cfg, require_train_step_window=True)
        mgr.attach(block, pg_collection=pg)
        try:
            x = torch.randn(8, 2, 32, device="cuda", dtype=torch.bfloat16)

            # 1. Train step 1 (2 microbatches) -> 4 samples
            with mgr.gate.train_step():
                for _ in range(2):
                    out = block(hidden_states=x.clone().requires_grad_(True), attention_mask=None)
                    out.sum().backward()
            assert len(mgr.samples) == 4

            # 2. Eval with model.eval() + torch.no_grad() -> 0 samples
            block.eval()
            with torch.no_grad():
                _ = block(hidden_states=x, attention_mask=None)
            assert len(mgr.samples) == 4
            block.train()

            # 3. Outside train_step window even in train() -> 0 samples
            out_outside = block(hidden_states=x.clone().requires_grad_(True), attention_mask=None)
            out_outside.sum().backward()
            assert len(mgr.samples) == 4

            # 4. Inside train_step window but under no_grad / InferenceMode / suspended -> 0 samples
            with mgr.gate.train_step():
                with torch.no_grad():
                    _ = block(hidden_states=x, attention_mask=None)
                with InferenceMode.active():
                    _ = block(hidden_states=x.clone().requires_grad_(True), attention_mask=None)
                with mgr.gate.suspended():
                    out_susp = block(
                        hidden_states=x.clone().requires_grad_(True), attention_mask=None
                    )
                    out_susp.sum().backward()
            assert len(mgr.samples) == 4

            # 5. Train step 2 (1 microbatch) -> 2 more samples (total 6)
            with mgr.gate.train_step():
                out2 = block(hidden_states=x.clone().requires_grad_(True), attention_mask=None)
                out2.sum().backward()
            assert len(mgr.samples) == 6
        finally:
            mgr.detach()

    @pytest.mark.parametrize("recompute_mode", ["none", "full_uniform", "selective_moe"])
    @pytest.mark.parametrize("with_padding_mask", [False, True])
    def test_gpu_exact_numerical_gradient_and_rng_invariance(
        self, recompute_mode: str, with_padding_mask: bool
    ) -> None:
        """Verify monitor ON vs OFF is bit-for-bit identical in output, loss, grads, and RNG."""

        def _run_once(enable_monitor: bool):
            cfg, block, pg = _build_gpu_transformer_block(
                pg_collection=self._mpu_pg(),
                num_layers=4,
                num_moe_experts=4,
                moe_router_topk=2,
                moe_layer_freq=[0, 1, 0, 1],
                recompute_mode=recompute_mode,
                aux_loss_coeff=0.01,
                seed=777,
            )
            mon_cfg = MoEMonitorConfig(enabled=enable_monitor, output_dir="/tmp/moe_unused")
            mgr = MoEMonitorCaptureManager(mon_cfg)
            mgr.attach(block, pg_collection=pg)
            try:
                if not enable_monitor:
                    for mod in block.modules():
                        if isinstance(mod, MoELayer):
                            assert mod._moe_monitor_hook is None
                            assert mod.token_dispatcher._moe_monitor_hook is None
                    assert has_checkpoint_phase_observers() is False

                _seed_all(1337)
                x = torch.randn(
                    10, 2, 32, device="cuda", dtype=torch.bfloat16, requires_grad=True
                )
                pm = None
                if with_padding_mask:
                    pm = torch.zeros(2, 10, device="cuda", dtype=torch.bool)
                    pm[0, -3:] = True
                    pm[1, -2:] = True

                out = block(hidden_states=x, attention_mask=None, padding_mask=pm)
                loss = (out.float() ** 2).mean()
                loss.backward()
                torch.cuda.synchronize()

                cpu_rng = torch.get_rng_state().clone()
                cuda_rng = torch.cuda.get_rng_state().clone()
                tracker_rng = {
                    name: state.clone()
                    for name, state in get_cuda_rng_tracker().get_states().items()
                }
                param_grads = {
                    name: p.grad.detach().clone()
                    for name, p in block.named_parameters()
                    if p.grad is not None
                }
                return (
                    out.detach().clone(),
                    loss.detach().clone(),
                    x.grad.detach().clone(),
                    param_grads,
                    cpu_rng,
                    cuda_rng,
                    tracker_rng,
                    mgr.samples,
                )
            finally:
                mgr.detach()

        (
            out_off,
            loss_off,
            xgrad_off,
            pgrads_off,
            cpu_rng_off,
            cuda_rng_off,
            tracker_off,
            samples_off,
        ) = _run_once(False)
        (
            out_on,
            loss_on,
            xgrad_on,
            pgrads_on,
            cpu_rng_on,
            cuda_rng_on,
            tracker_on,
            samples_on,
        ) = _run_once(True)

        assert samples_off == []
        assert len(samples_on) == 2
        for sample in samples_on:
            assert isinstance(sample.expert_total_load, np.ndarray)
            assert isinstance(sample.dispatch_matrix, np.ndarray)
            _assert_sample_passes_offline_oracle(sample)

        # Bit-for-bit exact numerical, gradient, and RNG equality
        assert torch.equal(out_off, out_on)
        assert torch.equal(loss_off, loss_on)
        assert torch.equal(xgrad_off, xgrad_on)
        assert pgrads_off.keys() == pgrads_on.keys()
        for name in pgrads_off:
            assert torch.equal(pgrads_off[name], pgrads_on[name]), f"Grad mismatch in {name}"
        assert torch.equal(cpu_rng_off, cpu_rng_on)
        assert torch.equal(cuda_rng_off, cuda_rng_on)
        assert tracker_off.keys() == tracker_on.keys()
        for name in tracker_off:
            assert torch.equal(tracker_off[name], tracker_on[name])

    @pytest.mark.parametrize("num_moe_experts,topk", [(1, 1), (4, 2)])
    def test_gpu_both_cuda_sync_points_and_sp_scattered_padding_shape(
        self, num_moe_experts: int, topk: int
    ) -> None:
        """Exercise both before_finish (num_local_experts=1) and before_permutation_2 (>1)."""
        cfg = _make_valid_transformer_config(
            num_layers=1,
            hidden_size=32,
            num_attention_heads=4,
            ffn_hidden_size=64,
            num_moe_experts=num_moe_experts,
            moe_router_topk=topk,
            moe_router_pre_softmax=(topk == 1),
            bf16=True,
            params_dtype=torch.bfloat16,
            use_cpu_initialization=False,
        )
        pg = self._mpu_pg()
        _seed_all(555 + num_moe_experts)
        layer = _build_local_moe_layer(cfg, layer_number=1, pg_collection=pg).to(
            device="cuda", dtype=torch.bfloat16
        )
        layer.train()
        expected_sync_point = "before_finish" if num_moe_experts == 1 else "before_permutation_2"

        mon_cfg = MoEMonitorConfig(enabled=True, output_dir="/tmp/moe_unused")
        mgr = MoEMonitorCaptureManager(mon_cfg)
        mgr.attach(layer, pg_collection=pg)
        try:
            # Simulate GPTModel._preprocess output after sequence_parallel scatter:
            # hidden_states: [S_local, B, H], padding_mask: [B, S_local]
            s_local, bsz = 6, 3
            x = torch.randn(s_local, bsz, 32, device="cuda", dtype=torch.bfloat16, requires_grad=True)
            pm = torch.zeros(bsz, s_local, device="cuda", dtype=torch.bool)
            pm[0, -2:] = True
            pm[2, -1:] = True
            out, _ = layer(x, padding_mask=pm)
            out.sum().backward()

            assert layer.token_dispatcher.cuda_sync_point == expected_sync_point
            assert layer.token_dispatcher._moe_monitor_pending is None
            assert len(mgr.samples) == 1
            sample = mgr.samples[0]
            assert sample.t_padding == 3
            assert sample.t_valid == s_local * bsz - 3
            assert int(sample.dispatch_matrix.sum()) == s_local * bsz * topk
            _assert_sample_passes_offline_oracle(sample)
        finally:
            mgr.detach()

    def test_strict_validation_rejects_corrupted_raw_sample_invariants(self) -> None:
        layer_info = LocalMoELayerInfo(
            block="decoder",
            layer_id=1,
            pp_rank=0,
            vp_stage=0,
            num_experts=4,
            router_topk=2,
            local_expert_indices=(0, 1, 2, 3),
            expert_to_ep_rank=(0, 0, 0, 0),
            module_name="layers.0.mlp",
        )
        gate = MoEMonitorGate(enabled=True)
        hook = MoELayerCaptureHook(
            layer_info=layer_info,
            ep_size=1,
            ep_rank=0,
            gate=gate,
            on_sample=lambda _s: None,
            strict_validation=True,
        )
        try:
            # Deliberately inconsistent sample: t_valid=5 (expects 10 rows) but total=8
            bad = RawMicrobatchSample(
                block="decoder",
                layer_id=1,
                ep_group_id=0,
                ep_size=1,
                num_experts=4,
                router_topk=2,
                expert_total_load=np.array([2, 2, 2, 2], dtype=np.int64),
                expert_valid_load=np.array([2, 2, 2, 2], dtype=np.int64),
                expert_padding_load=np.array([0, 0, 0, 0], dtype=np.int64),
                dispatch_matrix=np.array([[8]], dtype=np.int64),
                t_valid=5,
                t_padding=0,
                has_padding_mask=False,
            )
            with pytest.raises(MoEMonitorValidationError, match="Valid token conservation violated"):
                hook._validate_sample_invariants(bad)
        finally:
            gate.disable()


# ---------------------------------------------------------------------------
# Group 5: Subtask 2.3 & 7.3 — Multi-Rank EP > 1 Golden Matrix & 4-Rank torchrun
# ---------------------------------------------------------------------------


def _build_routing_and_padding_for_rank(
    *,
    num_experts: int,
    router_topk: int,
    pair_counts: list[tuple[tuple[int, int], int, bool]],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build exact 2D routing_map [N, E] and 1D padding_mask [N] from (experts, count, is_pad)."""
    rows: list[list[bool]] = []
    pads: list[bool] = []
    for experts_tuple, count, is_pad in pair_counts:
        assert len(experts_tuple) == router_topk
        for _ in range(count):
            row = [False] * num_experts
            for eid in experts_tuple:
                row[eid] = True
            rows.append(row)
            pads.append(is_pad)
    routing_map = torch.tensor(rows, dtype=torch.bool, device=device)
    padding_mask = torch.tensor(pads, dtype=torch.bool, device=device)
    return routing_map, padding_mask


class TestMultiRankEP4Capture:
    def test_ep4_golden_section52_matrix_and_offline_summary_match(self) -> None:
        """Reproduce Metrics_v1.md §5.2 (4 EP ranks, 2 nodes, 8 experts, 40 rows, 4 padding)."""
        # Target M[src, dst]:
        #   rank 0 -> [4, 3, 2, 1] (10 rows = 5 tokens @ topk=2)
        #   rank 1 -> [5, 1, 3, 1] (10 rows = 5 tokens @ topk=2)
        #   rank 2 -> [2, 1, 5, 2] (10 rows = 5 tokens @ topk=2)
        #   rank 3 -> [3, 2, 1, 4] (10 rows = 5 tokens @ topk=2)
        # Padding: 2 padding tokens (4 rows): 3 rows -> rank 0 (experts 0,1), 1 row -> rank 2 (expert 4)
        # Rank 0 owns experts {0,1}, Rank 1 -> {2,3}, Rank 2 -> {4,5}, Rank 3 -> {6,7}.
        rank_specs = {
            0: [
                ((0, 1), 1, True),  # 2 padding rows -> rank 0
                ((0, 4), 1, True),  # 1 padding row -> rank 0, 1 padding row -> rank 2
                ((0, 2), 1, False),
                ((2, 3), 1, False),
                ((4, 6), 1, False),
            ],  # dst counts: r0=4 (3 pad), r1=3, r2=2 (1 pad), r3=1
            1: [
                ((0, 1), 2, False),
                ((0, 2), 1, False),
                ((4, 5), 1, False),
                ((4, 6), 1, False),
            ],  # dst counts: r0=5, r1=1, r2=3, r3=1
            2: [
                ((0, 1), 1, False),
                ((2, 4), 1, False),
                ((4, 5), 2, False),
                ((6, 7), 1, False),
            ],  # dst counts: r0=2, r1=1, r2=5, r3=2
            3: [
                ((0, 1), 1, False),
                ((0, 2), 1, False),
                ((2, 4), 1, False),
                ((6, 7), 2, False),
            ],  # dst counts: r0=3, r1=2, r2=1, r3=4
        }

        ep_size = 4
        num_experts = 8
        router_topk = 2
        gate = MoEMonitorGate(enabled=True)
        emitted: dict[int, list[RawMicrobatchSample]] = {r: [] for r in range(ep_size)}
        hooks: list[MoELayerCaptureHook] = []
        payloads: list[torch.Tensor] = []

        try:
            for ep_rank in range(ep_size):
                layer_info = LocalMoELayerInfo(
                    block="decoder",
                    layer_id=1,
                    pp_rank=0,
                    vp_stage=0,
                    num_experts=num_experts,
                    router_topk=router_topk,
                    local_expert_indices=(2 * ep_rank, 2 * ep_rank + 1),
                    expert_to_ep_rank=(0, 0, 1, 1, 2, 2, 3, 3),
                    module_name="layers.0.mlp",
                )
                hook = MoELayerCaptureHook(
                    layer_info=layer_info,
                    ep_size=ep_size,
                    ep_rank=ep_rank,
                    gate=gate,
                    on_sample=emitted[ep_rank].append,
                    strict_validation=True,
                    capture_only_ep_rank_0=True,
                )
                hooks.append(hook)
                rm, pm = _build_routing_and_padding_for_rank(
                    num_experts=num_experts,
                    router_topk=router_topk,
                    pair_counts=rank_specs[ep_rank],
                    device=torch.device("cpu"),
                )
                ctx = hook.begin_forward(routing_map=rm, padding_mask=pm)
                num_local = rm.sum(dim=0).long()
                payloads.append(hook.build_gather_payload(num_local, ctx))

            # Exact equivalent of gather_from_sequence_parallel_region(packed_local).reshape(EP, 1, -1).transpose(0, 1)
            packed_global = torch.stack(payloads, dim=0).unsqueeze(0)  # [1, EP, 2E+2]

            for ep_rank, hook in enumerate(hooks):
                assert hook.active_context is not None
                pending = hook.stage_from_global_gather(packed_global, hook.active_context)
                if ep_rank == 0:
                    assert pending is not None
                    hook.complete_forward(pending)
                else:
                    # Scheme B: non-zero EP ranks skip DtoH and emit nothing
                    assert pending is None
                hook.end_forward(None)
        finally:
            gate.disable()

        assert len(emitted[0]) == 1
        assert all(len(emitted[r]) == 0 for r in range(1, ep_size))
        sample = emitted[0][0]

        expected_m = np.array(
            [
                [4, 3, 2, 1],
                [5, 1, 3, 1],
                [2, 1, 5, 2],
                [3, 2, 1, 4],
            ],
            dtype=np.int64,
        )
        assert np.array_equal(sample.dispatch_matrix, expected_m)
        assert np.array_equal(sample.rank_total_load, np.array([14, 7, 11, 8], dtype=np.int64))
        assert np.array_equal(sample.rank_valid_load, np.array([11, 7, 10, 8], dtype=np.int64))
        assert np.array_equal(sample.rank_padding_load, np.array([3, 0, 1, 0], dtype=np.int64))
        assert sample.t_valid == 18
        assert sample.t_padding == 2

        # Cross-check with Task 5 oracle validator AND summary metrics engine (node_ids=[0,0,1,1])
        _assert_sample_passes_offline_oracle(sample, ep_rank_to_node_id=[0, 0, 1, 1])
        _, compute_summary = _load_offline_validator()
        summary = compute_summary(
            iter_idx=1,
            block=sample.block,
            layer_id=sample.layer_id,
            ep_group_id=sample.ep_group_id,
            num_microbatches=1,
            expert_valid_load=sample.expert_valid_load,
            expert_padding_load=sample.expert_padding_load,
            dispatch_matrix=sample.dispatch_matrix,
            expert_to_ep_rank=[0, 0, 1, 1, 2, 2, 3, 3],
            ep_rank_to_node_id=[0, 0, 1, 1],
            t_valid=sample.t_valid,
            t_padding=sample.t_padding,
            router_topk=sample.router_topk,
        )
        assert summary["local_rows"] == 14
        assert summary["intra_node_rows"] == 11
        assert summary["inter_node_rows"] == 15
        assert summary["inter_send_max"] == 5
        assert summary["inter_send_max_rank_id"] == 3
        assert summary["inter_recv_max"] == 5
        assert summary["inter_recv_max_rank_id"] == 0
        assert summary["padding_overhead_ratio"] == pytest.approx(0.10)
        assert summary["dispatch_invalid_row_ratio"] == pytest.approx(0.10)
        assert summary["token_drop_ratio"] == pytest.approx(0.0)
        assert summary["rank_total_max_over_mean"] == pytest.approx(1.40)
        assert summary["rank_valid_max_over_mean"] == pytest.approx(11.0 / 9.0)

    def test_torchrun_gloo_ep4_real_dispatcher_preprocess_and_splits_invariance(self) -> None:
        """Spawn 4 real OS processes (Gloo, EP=4, E=8) exercising dispatcher.preprocess()."""
        cmd = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc_per_node=4",
            str(Path(__file__).resolve()),
            "--torchrun-worker",
        ]
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        assert result.returncode == 0, (
            f"torchrun EP=4 capture worker failed (rc={result.returncode}):\n"
            f"STDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
        )


def _cpu_gloo_gather_along_first_dim(input_: torch.Tensor, group) -> torch.Tensor:
    """Device-preserving all_gather_into_tensor for Gloo CPU multi-process testing.

    Megatron-Core's ``_gather_along_first_dim`` allocates the output buffer on CUDA
    (for NCCL clusters); on single-GPU hosts using Gloo CPU ranks, this thin wrapper
    invokes the exact same ``torch.distributed.all_gather_into_tensor`` on CPU.
    """
    world_size = group.size()
    if world_size == 1:
        return input_
    out_shape = list(input_.shape)
    out_shape[0] *= world_size
    output = torch.empty(out_shape, dtype=input_.dtype, device=input_.device)
    dist.all_gather_into_tensor(output, input_.contiguous(), group=group)
    return output


def _run_torchrun_ep4_worker() -> None:
    """4-rank Gloo distributed verification of MoEAlltoAllTokenDispatcher.preprocess()."""
    from megatron.core.transformer.moe import token_dispatcher as td_module

    dist.init_process_group(backend="gloo")
    try:
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        assert world_size == 4

        parallel_state.initialize_model_parallel(
            tensor_model_parallel_size=1,
            pipeline_model_parallel_size=1,
            context_parallel_size=1,
            expert_model_parallel_size=4,
            expert_tensor_parallel_size=1,
        )
        pg = ProcessGroupCollection.use_mpu_process_groups()
        cfg = _make_valid_transformer_config(
            num_layers=1,
            num_moe_experts=8,
            moe_router_topk=2,
            expert_model_parallel_size=4,
            expert_tensor_parallel_size=1,
            use_cpu_initialization=True,
        )
        layer = _build_local_moe_layer(cfg, layer_number=1, pg_collection=pg)
        layer.train()
        dispatcher = layer.token_dispatcher
        assert dispatcher is not None

        # Distinct per-rank uneven local token counts (6, 8, 4, 10) to test independent T_valid/T_padding
        local_token_counts = [6, 8, 4, 10]
        n_local = local_token_counts[rank]
        gen = torch.Generator(device="cpu").manual_seed(1000 + rank)
        logits = torch.randn(n_local, 8, generator=gen)
        topk_idx = torch.topk(logits, k=2, dim=-1).indices
        routing_map = torch.zeros(n_local, 8, dtype=torch.bool)
        routing_map.scatter_(1, topk_idx, True)

        # Heterogeneous padding mask across ranks (True=padding, False=valid)
        pad_counts = [2, 0, 3, 1]
        padding_mask = torch.zeros(n_local, dtype=torch.bool)
        if pad_counts[rank] > 0:
            padding_mask[-pad_counts[rank] :] = True

        # Ground-truth reference gathered out-of-band across all 4 ranks
        local_truth = {
            "ep_rank": rank,
            "tot_per_expert": routing_map.sum(dim=0).long().tolist(),
            "pad_per_expert": (routing_map & padding_mask.unsqueeze(1)).sum(dim=0).long().tolist(),
            "t_valid": int((~padding_mask).sum().item()),
            "t_padding": int(padding_mask.sum().item()),
            "t_total": n_local,
        }
        all_truth: list[dict | None] = [None] * world_size
        dist.all_gather_object(all_truth, local_truth)
        truth_by_rank = sorted([t for t in all_truth if t is not None], key=lambda d: d["ep_rank"])

        g_tot = np.array([d["tot_per_expert"] for d in truth_by_rank], dtype=np.int64)  # [4, 8]
        expected_expert_total = g_tot.sum(axis=0)
        expected_expert_pad = np.array(
            [d["pad_per_expert"] for d in truth_by_rank], dtype=np.int64
        ).sum(axis=0)
        expected_expert_valid = expected_expert_total - expected_expert_pad
        expected_m = g_tot.reshape(4, 4, 2).sum(axis=2)
        expected_t_valid = sum(d["t_valid"] for d in truth_by_rank)
        expected_t_padding = sum(d["t_padding"] for d in truth_by_rank)
        expected_t_total = sum(d["t_total"] for d in truth_by_rank)

        with patch.object(
            td_module,
            "gather_from_sequence_parallel_region",
            side_effect=lambda tensor, group=None, **kw: _cpu_gloo_gather_along_first_dim(
                tensor, group
            ),
        ):
            # Baseline preprocess with monitor OFF
            base_tokens = dispatcher.preprocess(routing_map)
            base_in_splits = dispatcher.input_splits.clone()
            base_out_splits = dispatcher.output_splits.clone()
            base_out_splits_tp = dispatcher.output_splits_tp.clone()
            base_global_local = dispatcher.num_global_tokens_per_local_expert.clone()

            # Attach monitor (Scheme B: capture_only_ep_rank_0=True)
            mon_cfg = MoEMonitorConfig(enabled=True, output_dir="/tmp/moe_task2_gloo")
            mgr = MoEMonitorCaptureManager(mon_cfg, capture_only_ep_rank_0=True)
            hooks = mgr.attach(layer, pg_collection=pg)
            hook = hooks[("decoder", 1)]
            try:
                # Scenario 1: padding_mask is None (fast path)
                hook.begin_forward(routing_map=routing_map, padding_mask=None)
                mon_tokens_none = dispatcher.preprocess(routing_map)
                # Verify dispatcher outputs are bit-for-bit identical to monitor OFF
                assert torch.equal(mon_tokens_none, base_tokens)
                assert torch.equal(dispatcher.input_splits, base_in_splits)
                assert torch.equal(dispatcher.output_splits, base_out_splits)
                assert torch.equal(dispatcher.output_splits_tp, base_out_splits_tp)
                assert torch.equal(
                    dispatcher.num_global_tokens_per_local_expert, base_global_local
                )
                if rank == 0:
                    assert dispatcher._moe_monitor_pending is not None
                    dispatcher._moe_monitor_pending.transfer_to_cpu(record_stream=False)
                    hook.complete_forward(dispatcher._moe_monitor_pending)
                    dispatcher._moe_monitor_pending = None
                else:
                    assert dispatcher._moe_monitor_pending is None
                hook.end_forward(dispatcher)

                # Scenario 2: heterogeneous padding_mask across ranks
                hook.begin_forward(routing_map=routing_map, padding_mask=padding_mask)
                mon_tokens_pad = dispatcher.preprocess(routing_map)
                assert torch.equal(mon_tokens_pad, base_tokens)
                assert torch.equal(dispatcher.input_splits, base_in_splits)
                assert torch.equal(dispatcher.output_splits, base_out_splits)
                assert torch.equal(dispatcher.output_splits_tp, base_out_splits_tp)
                if rank == 0:
                    assert dispatcher._moe_monitor_pending is not None
                    dispatcher._moe_monitor_pending.transfer_to_cpu(record_stream=False)
                    hook.complete_forward(dispatcher._moe_monitor_pending)
                    dispatcher._moe_monitor_pending = None
                else:
                    assert dispatcher._moe_monitor_pending is None
                hook.end_forward(dispatcher)

                if rank == 0:
                    assert len(mgr.samples) == 2
                    s_none, s_pad = mgr.samples

                    assert s_none.has_padding_mask is False
                    assert s_none.t_valid == expected_t_total
                    assert s_none.t_padding == 0
                    assert np.array_equal(s_none.expert_total_load, expected_expert_total)
                    assert np.array_equal(s_none.expert_valid_load, expected_expert_total)
                    assert np.array_equal(s_none.expert_padding_load, np.zeros(8, dtype=np.int64))
                    assert np.array_equal(s_none.dispatch_matrix, expected_m)
                    _assert_sample_passes_offline_oracle(
                        s_none, ep_rank_to_node_id=[0, 0, 1, 1], iter_idx=1
                    )

                    assert s_pad.has_padding_mask is True
                    assert s_pad.t_valid == expected_t_valid
                    assert s_pad.t_padding == expected_t_padding
                    assert np.array_equal(s_pad.expert_total_load, expected_expert_total)
                    assert np.array_equal(s_pad.expert_padding_load, expected_expert_pad)
                    assert np.array_equal(s_pad.expert_valid_load, expected_expert_valid)
                    assert np.array_equal(s_pad.dispatch_matrix, expected_m)
                    _assert_sample_passes_offline_oracle(
                        s_pad, ep_rank_to_node_id=[0, 0, 1, 1], iter_idx=2
                    )
                else:
                    assert mgr.samples == []
            finally:
                mgr.detach()

        dist.barrier()
    finally:
        parallel_state.destroy_model_parallel()
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--torchrun-worker", action="store_true")
    parsed = parser.parse_args()
    if parsed.torchrun_worker:
        _run_torchrun_ep4_worker()
