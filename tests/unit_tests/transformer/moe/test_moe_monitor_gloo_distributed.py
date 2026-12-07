# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.

"""Multi-process Gloo distributed simulation tests for MoE monitor v1 (Subtask 7.3 P0).

Can be executed either directly via ``pytest`` (which spawns 4-process ``torchrun``
workers with Gloo backend) or directly as a ``torchrun`` script:

    python -m torch.distributed.run --standalone --nproc_per_node=4 \
        tests/unit_tests/transformer/moe/test_moe_monitor_gloo_distributed.py
"""

from __future__ import annotations

import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.distributed as dist

from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_local_submodules
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from megatron.core.transformer.moe.moe_layer import MoELayer, MoESubmodules
from megatron.core.transformer.moe.monitor import (
    LayerKey,
    MoEMonitorCollector,
    MoEMonitorConfig,
)
from megatron.core.transformer.spec_utils import get_submodules
from megatron.core.transformer.transformer_config import TransformerConfig


def _make_pg_collection(
    *,
    ep_group: dist.ProcessGroup,
    pp_group: dist.ProcessGroup,
    singleton_group: dist.ProcessGroup,
) -> ProcessGroupCollection:
    return ProcessGroupCollection(
        tp=singleton_group,
        pp=pp_group,
        cp=singleton_group,
        dp=singleton_group,
        dp_cp=singleton_group,
        ep=ep_group,
        expt_tp=singleton_group,
        expt_dp=singleton_group,
        tp_ep=ep_group,
        tp_cp=singleton_group,
        tp_dp_cp=ep_group,
    )


def _build_moe_layer(
    *,
    config: TransformerConfig,
    layer_number: int,
    pg_collection: ProcessGroupCollection,
    seed: int,
) -> MoELayer:
    torch.manual_seed(seed + layer_number)
    torch.cuda.manual_seed_all(seed + layer_number)
    submodules = get_submodules(
        get_gpt_layer_local_submodules(
            num_experts=config.num_moe_experts, moe_grouped_gemm=False
        ).mlp
    )
    assert isinstance(submodules, MoESubmodules)
    layer = MoELayer(
        config=config,
        submodules=submodules,
        layer_number=layer_number,
        pg_collection=pg_collection,
    ).cuda()
    layer.set_layer_number(layer_number)
    return layer


class _SimpleStageModel(torch.nn.Module):
    """Minimal multi-layer stage wrapper holding MoE layers and/or dense placeholders."""

    def __init__(self, layers: list[torch.nn.Module], pg_collection: ProcessGroupCollection):
        super().__init__()
        self.layers = torch.nn.ModuleList(layers)
        self.pg_collection = pg_collection

    def forward(
        self, hidden_states: torch.Tensor, padding_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        out = hidden_states
        for layer in self.layers:
            if isinstance(layer, MoELayer):
                out, _ = layer(out, padding_mask=padding_mask)
            else:
                out = layer(out)
        return out


def _scenario_ep4_pp1_two_nodes() -> None:
    """Scenario A: EP=4, PP=1 across 2 simulated nodes (GROUP_RANK 0/1), 2 MoE layers."""
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    assert world_size == 4

    ep_group = dist.new_group(ranks=[0, 1, 2, 3])
    pp_group = dist.new_group(ranks=[rank])
    singleton = dist.new_group(ranks=[rank])
    pg = _make_pg_collection(ep_group=ep_group, pp_group=pp_group, singleton_group=singleton)

    cfg = TransformerConfig(
        num_layers=2,
        hidden_size=16,
        ffn_hidden_size=32,
        num_attention_heads=4,
        num_moe_experts=8,
        moe_router_topk=2,
        moe_router_load_balancing_type="none",
        moe_aux_loss_coeff=0.0,
        moe_token_dispatcher_type="alltoall",
        moe_grouped_gemm=False,
        expert_model_parallel_size=4,
        expert_tensor_parallel_size=1,
        add_bias_linear=False,
        bf16=False,
        fp16=False,
        params_dtype=torch.float32,
    )

    model_parallel_cuda_manual_seed(100 + rank, tp_rank=0, ep_rank=rank, etp_rank=0)
    moe_l1 = _build_moe_layer(config=cfg, layer_number=1, pg_collection=pg, seed=200)
    moe_l2 = _build_moe_layer(config=cfg, layer_number=2, pg_collection=pg, seed=300)
    stage_model = _SimpleStageModel([moe_l1, moe_l2], pg)

    # Simulate 2 nodes via torchrun GROUP_RANK: ranks 0,1 -> node 0; ranks 2,3 -> node 1.
    sim_env = {"GROUP_RANK": str(rank // 2)}
    sim_host = f"sim-node-{rank // 2}"

    collector = MoEMonitorCollector(MoEMonitorConfig(enabled=True, self_check_mode="raise"))
    run_meta = collector.initialize(
        stage_model, cfg, pg_collection=pg, env=sim_env, hostname=sim_host
    )
    assert run_meta.node_id_source == "GROUP_RANK"
    assert run_meta.num_nodes == 2
    assert len(run_meta.moe_layers) == 2
    assert [e.node_id for e in run_meta.get_stage_topology(0).ranks] == [0, 0, 1, 1]

    # Record per-rank ground-truth router outputs for independent verification.
    gt_maps: dict[int, list[torch.Tensor]] = {1: [], 2: []}

    def _make_hook(lid: int):
        def _hook(_mod, _inp, output):
            _probs, rmap = output
            gt_maps[lid].append(rmap.detach().cpu())

        return _hook

    h1 = moe_l1.router.register_forward_hook(_make_hook(1))
    h2 = moe_l2.router.register_forward_hook(_make_hook(2))

    # Count dist.reduce calls to verify 0 during forward/backward and 1 at step end.
    orig_reduce = dist.reduce
    reduce_calls = {"forward": 0, "step_end": 0}
    phase = {"current": "forward"}

    def _counting_reduce(*args, **kwargs):
        reduce_calls[phase["current"]] += 1
        return orig_reduce(*args, **kwargs)

    dist.reduce = _counting_reduce
    try:
        seq_len, bsz, hidden = 6, 2, 16
        num_mbs = 2
        pad_masks_cpu: list[torch.Tensor] = []

        collector.on_train_step_start(iteration=1)
        stage_model.train()
        for mb in range(num_mbs):
            torch.manual_seed(1000 + mb * 10 + rank)
            x = torch.randn(seq_len, bsz, hidden, device="cuda", requires_grad=True)
            pm = torch.zeros((bsz, seq_len), dtype=torch.bool, device="cuda")
            # Different padding counts per rank and microbatch.
            pad_len = (rank + mb + 1) % seq_len
            if pad_len > 0:
                pm[0, -pad_len:] = True
            pad_masks_cpu.append(pm.detach().cpu())
            out = stage_model(x, padding_mask=pm)
            out.sum().backward()

        assert reduce_calls["forward"] == 0, "Monitor must not call dist.reduce during forward!"
        phase["current"] = "step_end"
        report = collector.on_train_step_end(iteration=1)
        assert reduce_calls["step_end"] == 1, "Expected exactly 1 merged EP reduce at step end!"
    finally:
        dist.reduce = orig_reduce
        h1.remove()
        h2.remove()

    # Gather ground-truth routing maps and padding masks onto rank 0 to cross-verify.
    local_gt = {
        "rank": rank,
        "gt_maps": {lid: [t.numpy() for t in lst] for lid, lst in gt_maps.items()},
        "pad_masks": [pm.numpy() for pm in pad_masks_cpu],
    }
    gathered_gt = [None] * world_size if rank == 0 else None
    dist.gather_object(local_gt, gathered_gt, dst=0, group=ep_group)

    if rank == 0:
        assert report is not None
        assert report.all_self_checks_passed is True
        assert sorted(report.layer_outputs.keys()) == [
            LayerKey("decoder", 1),
            LayerKey("decoder", 2),
        ]
        assert gathered_gt is not None
        gathered_gt.sort(key=lambda item: item["rank"])

        for lid in (1, 2):
            out_l = report.layer_outputs[LayerKey("decoder", lid)]
            s = out_l.summary
            # Recompute exact M, expert_total, expert_padding, T_valid, T_padding from scratch.
            ref_m = np.zeros((4, 4), dtype=np.int64)
            ref_exp_total = np.zeros(8, dtype=np.int64)
            ref_exp_pad = np.zeros(8, dtype=np.int64)
            ref_t_valid = 0
            ref_t_pad = 0
            for src_r, item in enumerate(gathered_gt):
                for mb in range(num_mbs):
                    rmap = item["gt_maps"][lid][mb].astype(bool)  # [S*B, 8]
                    pm_bs = item["pad_masks"][mb].astype(bool)  # [B, S]
                    pm_flat = pm_bs.T.reshape(-1)  # [S*B]
                    t_pad_local = int(pm_flat.sum())
                    ref_t_pad += t_pad_local
                    ref_t_valid += int(pm_flat.size - t_pad_local)
                    tpe = rmap.sum(axis=0).astype(np.int64)
                    ref_exp_total += tpe
                    ref_m[src_r] += tpe.reshape(4, 2).sum(axis=1)
                    ref_exp_pad += (rmap & pm_flat[:, None]).sum(axis=0).astype(np.int64)

            assert np.array_equal(out_l.dispatch_matrix.matrix, ref_m)
            assert np.array_equal(out_l.expert_loads.total_load, ref_exp_total)
            assert np.array_equal(out_l.expert_loads.padding_load, ref_exp_pad)
            assert np.array_equal(out_l.expert_loads.valid_load, ref_exp_total - ref_exp_pad)
            assert s["t_valid"] == ref_t_valid
            assert s["t_padding"] == ref_t_pad
            assert s["local_rows"] + s["intra_node_rows"] + s["inter_node_rows"] == int(
                ref_m.sum()
            )
            assert s["inter_node_rows"] > 0
            assert not math.isnan(s["inter_send_max_over_mean"])
            assert not math.isnan(s["inter_recv_max_over_mean"])
            assert not math.isnan(s["mb_inter_send_max_over_mean_mean"])
            assert not math.isnan(s["mb_inter_recv_max_over_mean_mean"])
            assert out_l.self_check.passed is True
    else:
        assert report is None

    collector.finalize()
    dist.barrier()


def _scenario_ep2_pp2_zero_moe_stage_and_asymmetric_nodes() -> None:
    """Scenario B: EP=2, PP=2 with PP stage 0 having ZERO MoE layers (no hang!) + VPP/multi-stage."""
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    assert world_size == 4

    # PP=2, EP=2 layout:
    # pp_rank 0: global ranks [0, 1] (ep_rank 0, 1)
    # pp_rank 1: global ranks [2, 3] (ep_rank 0, 1)
    pp_rank = rank // 2
    ep_rank = rank % 2

    ep_g0 = dist.new_group(ranks=[0, 1])
    ep_g1 = dist.new_group(ranks=[2, 3])
    pp_g0 = dist.new_group(ranks=[0, 2])
    pp_g1 = dist.new_group(ranks=[1, 3])
    singleton = dist.new_group(ranks=[rank])

    ep_group = ep_g0 if pp_rank == 0 else ep_g1
    pp_group = pp_g0 if ep_rank == 0 else pp_g1
    pg = _make_pg_collection(ep_group=ep_group, pp_group=pp_group, singleton_group=singleton)

    cfg = TransformerConfig(
        num_layers=4,
        hidden_size=16,
        ffn_hidden_size=32,
        num_attention_heads=4,
        num_moe_experts=4,
        moe_router_topk=2,
        moe_router_load_balancing_type="none",
        moe_aux_loss_coeff=0.0,
        moe_token_dispatcher_type="alltoall",
        moe_grouped_gemm=False,
        expert_model_parallel_size=2,
        pipeline_model_parallel_size=2,
        pipeline_dtype=torch.float32,
        expert_tensor_parallel_size=1,
        add_bias_linear=False,
        bf16=False,
        fp16=False,
        params_dtype=torch.float32,
    )

    model_parallel_cuda_manual_seed(500 + rank, tp_rank=0, ep_rank=ep_rank, etp_rank=0)

    # Sub-case B1: PP stage 0 has ZERO MoE layers (only dense linear); PP stage 1 has 2 MoE layers!
    # Also simulate stage 1 spanning 2 nodes (rank 2 -> node 0, rank 3 -> node 1) while stage 0 is
    # on node 0 (rank 0, 1 -> node 0).
    node_map = {0: 0, 1: 0, 2: 0, 3: 1}
    sim_env = {"GROUP_RANK": str(node_map[rank])}
    sim_host = f"pp-node-{node_map[rank]}"

    if pp_rank == 0:
        stage_model = _SimpleStageModel([torch.nn.Linear(16, 16).cuda()], pg)
    else:
        moe_l3 = _build_moe_layer(config=cfg, layer_number=3, pg_collection=pg, seed=600)
        moe_l4 = _build_moe_layer(config=cfg, layer_number=4, pg_collection=pg, seed=700)
        stage_model = _SimpleStageModel([moe_l3, moe_l4], pg)

    collector = MoEMonitorCollector(MoEMonitorConfig(enabled=True, self_check_mode="raise"))
    run_meta = collector.initialize(
        stage_model, cfg, pg_collection=pg, env=sim_env, hostname=sim_host
    )
    assert [m.layer_id for m in run_meta.moe_layers] == [3, 4]
    assert run_meta.get_stage_topology(0).num_nodes == 1
    assert run_meta.get_stage_topology(1).num_nodes == 2

    collector.on_train_step_start(iteration=1)
    stage_model.train()
    for mb in range(2):
        torch.manual_seed(2000 + mb * 10 + rank)
        x = torch.randn(6, 2, 16, device="cuda", requires_grad=True)
        out = stage_model(x, padding_mask=None)
        out.sum().backward()
    report = collector.on_train_step_end(iteration=1)

    if rank == 0:  # global writer rank (pp=0, ep=0) despite holding ZERO MoE layers!
        assert report is not None
        assert report.all_self_checks_passed is True
        assert sorted(report.layer_outputs.keys()) == [
            LayerKey("decoder", 3),
            LayerKey("decoder", 4),
        ]
        for key in (LayerKey("decoder", 3), LayerKey("decoder", 4)):
            s = report.layer_outputs[key].summary
            assert s["num_microbatches"] == 2
            assert s["t_valid"] == 2 * 2 * 12  # 2 EP ranks * 2 mbs * (6*2) tokens
            assert s["t_padding"] == 0
            # Stage 1 spans nodes 0 & 1 -> inter_node_rows > 0, intra_node_rows == 0!
            assert s["intra_node_rows"] == 0
            assert s["inter_node_rows"] > 0
            assert not math.isnan(s["inter_send_max_over_mean"])
    else:
        assert report is None

    collector.finalize()
    dist.barrier()

    # Sub-case B2: VPP-style multiple chunks on both PP stages with asymmetric node placement:
    # stage 0 (nodes 0 & 0 -> single node) owns chunks [layer 1, layer 3];
    # stage 1 (nodes 0 & 1 -> two nodes) owns chunks [layer 2, layer 4].
    if pp_rank == 0:
        chunk0 = _SimpleStageModel(
            [_build_moe_layer(config=cfg, layer_number=1, pg_collection=pg, seed=801)], pg
        )
        chunk1 = _SimpleStageModel(
            [_build_moe_layer(config=cfg, layer_number=3, pg_collection=pg, seed=803)], pg
        )
    else:
        chunk0 = _SimpleStageModel(
            [_build_moe_layer(config=cfg, layer_number=2, pg_collection=pg, seed=802)], pg
        )
        chunk1 = _SimpleStageModel(
            [_build_moe_layer(config=cfg, layer_number=4, pg_collection=pg, seed=804)], pg
        )

    collector_vpp = MoEMonitorCollector(MoEMonitorConfig(enabled=True, self_check_mode="raise"))
    run_meta_vpp = collector_vpp.initialize(
        [chunk0, chunk1], cfg, pg_collection=pg, env=sim_env, hostname=sim_host
    )
    assert [m.layer_id for m in run_meta_vpp.moe_layers] == [1, 2, 3, 4]

    collector_vpp.on_train_step_start(iteration=2)
    chunk0.train()
    chunk1.train()
    x = torch.randn(4, 2, 16, device="cuda", requires_grad=True)
    y = chunk1(chunk0(x))
    y.sum().backward()
    report_vpp = collector_vpp.on_train_step_end(iteration=2)

    if rank == 0:
        assert report_vpp is not None
        assert report_vpp.all_self_checks_passed is True
        assert sorted(report_vpp.layer_outputs.keys()) == [
            LayerKey("decoder", 1),
            LayerKey("decoder", 2),
            LayerKey("decoder", 3),
            LayerKey("decoder", 4),
        ]
        # Stage 0 layers (1, 3): single node -> inter_node_rows == 0, intra_node_rows > 0
        for lid in (1, 3):
            s = report_vpp.layer_outputs[LayerKey("decoder", lid)].summary
            assert s["inter_node_rows"] == 0
            assert math.isnan(s["inter_send_max_over_mean"])
        # Stage 1 layers (2, 4): 2 nodes -> intra_node_rows == 0, inter_node_rows > 0
        for lid in (2, 4):
            s = report_vpp.layer_outputs[LayerKey("decoder", lid)].summary
            assert s["intra_node_rows"] == 0
            assert s["inter_node_rows"] > 0
    else:
        assert report_vpp is None

    collector_vpp.finalize()
    dist.barrier()


def _run_all_gloo_scenarios() -> None:
    dist.init_process_group(backend="gloo")
    try:
        _scenario_ep4_pp1_two_nodes()
        _scenario_ep2_pp2_zero_moe_stage_and_asymmetric_nodes()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA device is required because Megatron all_to_all allocates on current CUDA device.",
)
def test_gloo_multiprocess_ep_pp_multinode_simulation():
    """Launch 4-process Gloo simulation via torch.distributed.run and verify exit code 0."""
    script_path = Path(__file__).resolve()
    repo_root = script_path.parents[4]
    env = dict(os.environ)
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{repo_root}:{existing_pp}" if existing_pp else str(repo_root)

    cmd = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nproc_per_node=4",
        str(script_path),
    ]
    result = subprocess.run(
        cmd,
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    assert result.returncode == 0, (
        f"4-process Gloo simulation failed (exit={result.returncode}):\n"
        f"STDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
    )


if __name__ == "__main__":
    _run_all_gloo_scenarios()
