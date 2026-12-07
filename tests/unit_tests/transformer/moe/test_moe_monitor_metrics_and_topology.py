# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.

"""Pure-CPU golden and unit tests for MoE monitor v1 (Subtask 7.1)."""

from __future__ import annotations

import json
import logging
import math

import numpy as np
import pytest
import torch

from megatron.core.tensor_parallel.random import (
    CheckpointWithoutOutput,
    checkpoint,
    is_recomputing,
    recomputation_context,
)
from megatron.core.transformer.moe.monitor import (
    LayerRawCounts,
    MoEMonitorConfig,
    RawRankNodeInfo,
    assign_node_ids,
    compute_layer_metrics,
    linear_quantile,
    parse_local_node_id,
)


def _make_section_5_2_golden_raw() -> tuple[LayerRawCounts, np.ndarray]:
    """Construct the exact 4-rank, 2-node, 8-expert example from Metrics_v1.md §5.2."""
    # Rank 0,1 on node A (0); Rank 2,3 on node B (1). 2 experts per rank.
    node_ids = np.array([0, 0, 1, 1], dtype=np.int64)
    dispatch_matrix = np.array(
        [
            [4, 3, 2, 1],
            [5, 1, 3, 1],
            [2, 1, 5, 2],
            [3, 2, 1, 4],
        ],
        dtype=np.int64,
    )
    # Column sums = [14, 7, 11, 8] -> split across 2 experts per rank:
    # rank 0 (e0,e1): total [9, 5] = 14; padding [3, 0] = 3 -> valid [6, 5] = 11
    # rank 1 (e2,e3): total [7, 0] = 7;  padding [0, 0] = 0 -> valid [7, 0] = 7 (e3 dead)
    # rank 2 (e4,e5): total [10, 1] = 11; padding [0, 1] = 1 -> valid [10, 0] = 10 (e5 pseudo-active)
    # rank 3 (e6,e7): total [4, 4] = 8;  padding [0, 0] = 0 -> valid [4, 4] = 8
    expert_total = np.array([9, 5, 7, 0, 10, 1, 4, 4], dtype=np.int64)
    expert_padding = np.array([3, 0, 0, 0, 0, 1, 0, 0], dtype=np.int64)

    # Single microbatch carrying the full iter counts (keeps golden check exact).
    rank_total_mb = np.array([[14, 7, 11, 8]], dtype=np.int64)
    rank_padding_mb = np.array([[3, 0, 1, 0]], dtype=np.int64)
    inter_send_mb = np.array([[3, 4, 3, 5]], dtype=np.int64)
    inter_recv_mb = np.array([[5, 3, 5, 2]], dtype=np.int64)

    raw = LayerRawCounts(
        block="decoder",
        layer_id=1,
        pp_rank=0,
        ep_group_id=0,
        num_experts=8,
        num_local_experts=2,
        ep_size=4,
        topk=2,
        num_microbatches=1,
        t_valid=18,
        t_padding=2,
        expert_total_load=expert_total,
        expert_padding_load=expert_padding,
        dispatch_matrix=dispatch_matrix,
        rank_total_mb=rank_total_mb,
        rank_padding_mb=rank_padding_mb,
        inter_send_mb=inter_send_mb,
        inter_recv_mb=inter_recv_mb,
    )
    return raw, node_ids


class TestMoEMonitorConfig:
    def test_valid_defaults_and_intervals(self):
        cfg = MoEMonitorConfig(enabled=True, summary_interval=2, snapshot_interval=5)
        assert cfg.should_record_summary(1) is False
        assert cfg.should_record_summary(2) is True
        assert cfg.should_record_snapshot(4) is False
        assert cfg.should_record_snapshot(5) is True

        disabled = MoEMonitorConfig(enabled=False)
        assert disabled.should_record_summary(1) is False
        assert disabled.should_record_snapshot(10) is False

        no_snap = MoEMonitorConfig(enabled=True, snapshot_interval=None)
        assert no_snap.should_record_snapshot(1) is False

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"summary_interval": 0},
            {"snapshot_interval": -1},
            {"flush_interval": 0},
            {"output_format": "json"},
            {"self_check_mode": "ignore"},
            {"self_check_atol": -1e-6},
        ],
    )
    def test_invalid_config_raises(self, kwargs):
        with pytest.raises(ValueError):
            MoEMonitorConfig(**kwargs)


class TestMetricsGoldenAndEdgeCases:
    def test_metrics_v1_section_5_2_golden_example(self):
        """Exact field-by-field verification against Metrics_v1.md §5.2."""
        raw, node_ids = _make_section_5_2_golden_raw()
        out = compute_layer_metrics(
            iteration=7,
            raw=raw,
            ep_rank_to_node_id=node_ids,
            self_check_mode="raise",
        )
        s = out.summary
        assert out.self_check.passed is True
        assert s["iter"] == 7
        assert s["block"] == "decoder"
        assert s["layer_id"] == 1
        assert s["ep_group_id"] == 0
        assert s["dispatch_total_rows"] == 40
        assert s["expert_total_sum"] == 40
        assert s["expert_valid_sum"] == 36
        assert s["expert_padding_sum"] == 4

        # Rank total loads = [14, 7, 11, 8], sorted = [7, 8, 11, 14]
        assert s["rank_total_min"] == pytest.approx(7.0)
        assert s["rank_total_mean"] == pytest.approx(10.0)
        assert s["rank_total_p10"] == pytest.approx(7.3)
        assert s["rank_total_p50"] == pytest.approx(9.5)
        assert s["rank_total_p90"] == pytest.approx(13.1)
        assert s["rank_total_p95"] == pytest.approx(13.55)
        assert s["rank_total_max"] == pytest.approx(14.0)
        assert s["rank_total_max_over_mean"] == pytest.approx(1.40)
        assert s["rank_total_cv"] == pytest.approx(np.std([14, 7, 11, 8], ddof=0) / 10.0)
        assert s["rank_total_max_id"] == 0
        assert s["rank_total_zero_count"] == 0

        # Rank valid loads = [11, 7, 10, 8], mean = 9.0, max = 11.0
        assert s["rank_valid_mean"] == pytest.approx(9.0)
        assert s["rank_valid_max"] == pytest.approx(11.0)
        assert s["rank_valid_max_over_mean"] == pytest.approx(11.0 / 9.0)
        assert s["rank_valid_cv"] == pytest.approx(np.std([11, 7, 10, 8], ddof=0) / 9.0)

        # Rank padding loads = [3, 0, 1, 0]
        assert s["rank_padding_max"] == pytest.approx(3.0)
        assert s["rank_padding_max_id"] == 0

        # Expert loads = [9, 5, 7, 0, 10, 1, 4, 4] (mean=5.0, e3 dead, e5 pseudo-active)
        assert s["expert_total_min"] == pytest.approx(0.0)
        assert s["expert_total_mean"] == pytest.approx(5.0)
        assert s["expert_total_max"] == pytest.approx(10.0)
        assert s["expert_total_max_over_mean"] == pytest.approx(2.0)
        assert s["expert_total_max_id"] == 4
        assert s["expert_padding_max"] == pytest.approx(3.0)
        assert s["expert_padding_max_id"] == 0
        assert s["expert_total_zero_count"] == 1  # e3
        assert s["expert_valid_zero_count"] == 2  # e3 (dead) + e5 (padding-only pseudo-active)
        assert s["expert_total_low_count"] == 1  # < 0.1 * 5.0 = 0.5 -> only e3 (0)

        # §3 Invalid overhead ratios
        assert s["token_drop_ratio"] == pytest.approx(0.0)
        assert s["padding_overhead_ratio"] == pytest.approx(0.10)
        assert s["dispatch_invalid_row_ratio"] == pytest.approx(0.10)

        # §4.1 Three-way mutually exclusive traffic
        assert s["local_rows"] == 14
        assert s["local_ratio"] == pytest.approx(14.0 / 40.0)
        assert s["intra_node_rows"] == 11
        assert s["intra_node_ratio"] == pytest.approx(11.0 / 40.0)
        assert s["inter_node_rows"] == 15
        assert s["inter_node_ratio"] == pytest.approx(15.0 / 40.0)

        # §4.2 Inter-node send [3, 4, 3, 5] & recv [5, 3, 5, 2]
        assert s["inter_send_mean"] == pytest.approx(3.75)
        assert s["inter_send_max"] == pytest.approx(5.0)
        assert s["inter_send_max_over_mean"] == pytest.approx(5.0 / 3.75)
        assert s["inter_send_max_rank_id"] == 3
        assert s["inter_recv_mean"] == pytest.approx(3.75)
        assert s["inter_recv_max"] == pytest.approx(5.0)
        assert s["inter_recv_max_over_mean"] == pytest.approx(5.0 / 3.75)
        assert s["inter_recv_max_rank_id"] == 0  # deterministic tie-break: smallest rank id
        assert s["mb_inter_send_max_over_mean_mean"] == pytest.approx(5.0 / 3.75)
        assert s["mb_inter_send_max_over_mean_max"] == pytest.approx(5.0 / 3.75)
        assert s["mb_inter_recv_max_over_mean_mean"] == pytest.approx(5.0 / 3.75)
        assert s["mb_inter_recv_max_over_mean_max"] == pytest.approx(5.0 / 3.75)

        # §4.2 Intra-node send [3, 5, 2, 1] & recv [5, 3, 1, 2]
        assert s["intra_send_max"] == pytest.approx(5.0)
        assert s["intra_send_max_over_mean"] == pytest.approx(5.0 / 2.75)
        assert s["intra_send_max_rank_id"] == 1
        assert s["intra_recv_max"] == pytest.approx(5.0)
        assert s["intra_recv_max_over_mean"] == pytest.approx(5.0 / 2.75)
        assert s["intra_recv_max_rank_id"] == 0

        # Detail tables
        assert out.expert_loads.padding_ratio[0] == pytest.approx(3.0 / 9.0)
        assert math.isnan(out.expert_loads.padding_ratio[3])  # total_load == 0 -> NaN
        assert out.expert_loads.padding_ratio[5] == pytest.approx(1.0)
        assert np.array_equal(out.dispatch_matrix.matrix, raw.dispatch_matrix)

    def test_linear_quantile_exact_positions(self):
        assert math.isnan(linear_quantile(np.array([], dtype=np.float64), 0.5))
        assert linear_quantile(np.array([42.0]), 0.95) == pytest.approx(42.0)
        arr = np.array([0.0, 10.0, 20.0, 30.0, 40.0])
        assert linear_quantile(arr, 0.10) == pytest.approx(4.0)
        assert linear_quantile(arr, 0.50) == pytest.approx(20.0)
        assert linear_quantile(arr, 0.90) == pytest.approx(36.0)
        assert linear_quantile(arr, 0.95) == pytest.approx(38.0)

    def test_microbatch_straggler_hidden_by_iter_sum(self):
        """Balanced iter aggregate [10, 10] hiding alternating microbatch stragglers."""
        raw = LayerRawCounts(
            block="decoder",
            layer_id=2,
            pp_rank=0,
            ep_group_id=0,
            num_experts=2,
            num_local_experts=1,
            ep_size=2,
            topk=1,
            num_microbatches=3,
            t_valid=20,
            t_padding=0,
            expert_total_load=np.array([10, 10], dtype=np.int64),
            expert_padding_load=np.array([0, 0], dtype=np.int64),
            dispatch_matrix=np.array([[5, 5], [5, 5]], dtype=np.int64),
            # mb0: [10, 0] -> max/mean=2.0; mb1: [0, 10] -> max/mean=2.0; mb2: [0, 0] -> skipped
            rank_total_mb=np.array([[10, 0], [0, 10], [0, 0]], dtype=np.int64),
            rank_padding_mb=np.zeros((3, 2), dtype=np.int64),
            inter_send_mb=np.zeros((3, 2), dtype=np.int64),
            inter_recv_mb=np.zeros((3, 2), dtype=np.int64),
        )
        out = compute_layer_metrics(
            iteration=1,
            raw=raw,
            ep_rank_to_node_id=np.array([0, 0], dtype=np.int64),
        )
        s = out.summary
        assert s["rank_total_max_over_mean"] == pytest.approx(1.0)
        assert s["mb_rank_total_max_over_mean_mean"] == pytest.approx(2.0)
        assert s["mb_rank_total_max_over_mean_max"] == pytest.approx(2.0)
        assert s["mb_straggler_amplification"] == pytest.approx(2.0)
        assert s["mb_rank_valid_max_over_mean_mean"] == pytest.approx(2.0)
        # Single node => inter-node ratios 0 and max_over_mean NaN
        assert s["inter_node_rows"] == 0
        assert s["inter_node_ratio"] == pytest.approx(0.0)
        assert math.isnan(s["inter_send_max_over_mean"])
        assert math.isnan(s["inter_recv_max_over_mean"])
        assert s["inter_send_max_rank_id"] is None
        assert math.isnan(s["mb_inter_send_max_over_mean_mean"])

    def test_all_zero_and_ep1_nan_boundaries(self):
        raw_zero = LayerRawCounts(
            block="decoder",
            layer_id=1,
            pp_rank=0,
            ep_group_id=0,
            num_experts=4,
            num_local_experts=4,
            ep_size=1,
            topk=2,
            num_microbatches=1,
            t_valid=0,
            t_padding=0,
            expert_total_load=np.zeros(4, dtype=np.int64),
            expert_padding_load=np.zeros(4, dtype=np.int64),
            dispatch_matrix=np.zeros((1, 1), dtype=np.int64),
            rank_total_mb=np.zeros((1, 1), dtype=np.int64),
            rank_padding_mb=np.zeros((1, 1), dtype=np.int64),
            inter_send_mb=np.zeros((1, 1), dtype=np.int64),
            inter_recv_mb=np.zeros((1, 1), dtype=np.int64),
        )
        out = compute_layer_metrics(
            iteration=1,
            raw=raw_zero,
            ep_rank_to_node_id=np.array([0], dtype=np.int64),
        )
        s = out.summary
        assert out.self_check.passed is True
        assert math.isnan(s["expert_total_max_over_mean"])
        assert math.isnan(s["expert_total_cv"])
        assert s["expert_total_max_id"] is None
        assert math.isnan(s["rank_total_max_over_mean"])
        assert math.isnan(s["mb_straggler_amplification"])
        assert math.isnan(s["token_drop_ratio"])
        assert math.isnan(s["padding_overhead_ratio"])
        assert math.isnan(s["dispatch_invalid_row_ratio"])
        assert math.isnan(s["local_ratio"])
        assert math.isnan(s["intra_send_max_over_mean"])
        assert math.isnan(s["inter_send_max_over_mean"])
        assert s["expert_total_zero_count"] == 4
        assert s["expert_total_low_count"] == 0

    def test_conservation_self_check_failures_raise_and_warn(self, caplog):
        raw, node_ids = _make_section_5_2_golden_raw()

        # Break Check 1 (dispatch col_sums != rank_total_load)
        bad_m = raw.dispatch_matrix.copy()
        bad_m[0, 0] += 1
        bad_m[0, 1] -= 1
        bad_raw_c1 = LayerRawCounts(**{**raw.__dict__, "dispatch_matrix": bad_m})
        with pytest.raises(ValueError, match="Check 1"):
            compute_layer_metrics(
                iteration=1, raw=bad_raw_c1, ep_rank_to_node_id=node_ids, self_check_mode="raise"
            )

        # Break Check 2 & Check 3 (t_valid mismatch -> token_drop_ratio != 0)
        bad_raw_c2 = LayerRawCounts(**{**raw.__dict__, "t_valid": 19})
        with pytest.raises(ValueError, match="Check 2"):
            compute_layer_metrics(
                iteration=1, raw=bad_raw_c2, ep_rank_to_node_id=node_ids, self_check_mode="raise"
            )

        # Warn mode logs warning and marks check failed without raising
        with caplog.at_level(logging.WARNING):
            warn_out = compute_layer_metrics(
                iteration=1, raw=bad_raw_c2, ep_rank_to_node_id=node_ids, self_check_mode="warn"
            )
        assert warn_out.self_check.passed is False
        assert warn_out.self_check.global_token_conservation_ok is False
        assert warn_out.self_check.invalid_overhead_identity_ok is False
        assert "conservation self-check failed" in caplog.text.lower()


class TestNodeIdResolutionPriority:
    def test_priority_group_rank_over_node_rank_over_hostname(self):
        nid, src, host = parse_local_node_id(
            env={"GROUP_RANK": "2", "NODE_RANK": "5"}, hostname="host-b"
        )
        assert (nid, src, host) == (2, "GROUP_RANK", "host-b")

        nid, src, host = parse_local_node_id(env={"NODE_RANK": "3"}, hostname="host-b")
        assert (nid, src, host) == (3, "NODE_RANK", "host-b")

        nid, src, host = parse_local_node_id(env={}, hostname="host-b")
        assert (nid, src, host) == (None, "hostname", "host-b")

    def test_invalid_env_raises(self):
        with pytest.raises(ValueError):
            parse_local_node_id(env={"GROUP_RANK": "-1"}, hostname="h0")
        with pytest.raises(ValueError):
            parse_local_node_id(env={"NODE_RANK": "not-an-int"}, hostname="h0")

    def test_assign_node_ids_hostname_lexical_stability(self):
        entries = [
            RawRankNodeInfo(0, 0, 0, "node-b", None, "hostname"),
            RawRankNodeInfo(0, 1, 1, "node-b", None, "hostname"),
            RawRankNodeInfo(0, 2, 2, "node-a", None, "hostname"),
            RawRankNodeInfo(0, 3, 3, "node-c", None, "hostname"),
        ]
        mapping, source = assign_node_ids(entries)
        assert source == "hostname"
        assert mapping == {0: 1, 1: 1, 2: 0, 3: 2}

    def test_assign_node_ids_group_rank_and_mixed_fallback(self):
        entries_gr = [
            RawRankNodeInfo(0, 0, 0, "same-host", 0, "GROUP_RANK"),
            RawRankNodeInfo(0, 1, 1, "same-host", 1, "GROUP_RANK"),
        ]
        mapping, source = assign_node_ids(entries_gr)
        assert source == "GROUP_RANK"
        assert mapping == {0: 0, 1: 1}

        entries_mixed = [
            RawRankNodeInfo(0, 0, 0, "host-b", 0, "GROUP_RANK"),
            RawRankNodeInfo(0, 1, 1, "host-a", None, "hostname"),
        ]
        mapping_fb, source_fb = assign_node_ids(entries_mixed)
        assert source_fb == "hostname_fallback"
        assert mapping_fb == {0: 1, 1: 0}


class TestRecomputationIsolationPrimitives:
    def test_recomputation_context_nesting_and_exception_safety(self):
        assert is_recomputing() is False
        with recomputation_context():
            assert is_recomputing() is True
            with recomputation_context():
                assert is_recomputing() is True
            assert is_recomputing() is True
        assert is_recomputing() is False

        with pytest.raises(RuntimeError):
            with recomputation_context():
                assert is_recomputing() is True
                raise RuntimeError("boom")
        assert is_recomputing() is False

    def test_checkpoint_function_marks_only_backward_recompute(self):
        observed_flags: list[tuple[bool, bool]] = []

        def fn(x: torch.Tensor) -> torch.Tensor:
            observed_flags.append((torch.is_grad_enabled(), is_recomputing()))
            return x * 2.0 + 1.0

        x = torch.randn(4, 4, requires_grad=True)
        y = checkpoint(fn, False, x)
        y.sum().backward()

        # Pass 1 (original forward): grad disabled, NOT recomputing!
        # Pass 2 (backward recompute): grad enabled, IS recomputing!
        assert observed_flags == [(False, False), (True, True)]
        assert is_recomputing() is False

    def test_checkpoint_without_output_marks_only_recompute(self):
        observed_flags: list[bool] = []

        def fn(x: torch.Tensor) -> torch.Tensor:
            observed_flags.append(is_recomputing())
            return x * 3.0

        x = torch.randn(4, 4, requires_grad=True)
        ckpt = CheckpointWithoutOutput(fp8=None)
        mid = ckpt.checkpoint(fn, x)
        out = mid * 2.0
        ckpt.discard_output_and_register_recompute(out)
        out.sum().backward()

        assert observed_flags == [False, True]
        assert is_recomputing() is False

    def test_te_checkpoint_wrapper_logic(self, monkeypatch):
        """Verify defensive te_checkpoint wrapper sets recomputation_context on pass 2."""
        from megatron.core.extensions import transformer_engine as te_ext

        observed: list[bool] = []

        class _FakeTECheckpoint(torch.autograd.Function):
            @staticmethod
            def forward(ctx, fn, *args, **kwargs):
                ctx.fn = fn
                ctx.save_for_backward(*args)
                with torch.no_grad():
                    return fn(*args)

            @staticmethod
            def backward(ctx, grad_out):
                (inp,) = ctx.saved_tensors
                inp_det = inp.detach().requires_grad_(True)
                with torch.enable_grad():
                    out = ctx.fn(inp_det)
                out.backward(grad_out)
                return (None, inp_det.grad)

        def fake_te_checkpoint(fn, *args, **kwargs):
            return _FakeTECheckpoint.apply(fn, *args)

        import sys
        import types

        fake_mod = types.ModuleType("transformer_engine.pytorch.distributed")
        fake_mod.checkpoint = fake_te_checkpoint
        monkeypatch.setattr(te_ext, "HAVE_TE", True)
        monkeypatch.setattr(te_ext, "is_te_min_version", lambda _: True)
        monkeypatch.setitem(sys.modules, "transformer_engine", types.ModuleType("te"))
        monkeypatch.setitem(
            sys.modules, "transformer_engine.pytorch", types.ModuleType("te.pytorch")
        )
        monkeypatch.setitem(sys.modules, "transformer_engine.pytorch.distributed", fake_mod)

        def my_fn(x: torch.Tensor) -> torch.Tensor:
            observed.append(is_recomputing())
            return x * 5.0

        x = torch.randn(2, 2, requires_grad=True)
        y = te_ext.te_checkpoint(my_fn, False, lambda: None, None, x)
        y.sum().backward()

        assert observed == [False, True]
        assert is_recomputing() is False

    def test_run_meta_json_roundtrip(self):
        from megatron.core.transformer.moe.monitor import (
            EPRankTopoEntry,
            MoELayerMeta,
            RunMeta,
            StageEPTopology,
        )

        topo = StageEPTopology(
            pp_rank=0,
            ep_group_id=0,
            ep_size=2,
            num_nodes=2,
            node_id_source="GROUP_RANK",
            ranks=(
                EPRankTopoEntry(0, 0, 0, 0, "host0"),
                EPRankTopoEntry(0, 1, 1, 1, "host1"),
            ),
        )
        meta = RunMeta(
            schema_version="v1",
            megatron_core_version="0.18.0",
            megatron_bridge_version=None,
            model_config={"num_layers": 2, "num_moe_experts": 4, "moe_router_topk": 2},
            parallel_config={"ep_size": 2, "pp_size": 1, "etp_size": 1, "edp_size": 1},
            recompute_config={"recompute_granularity": None},
            moe_layers=(
                MoELayerMeta("decoder", 1, 0, 0, 4, 2, 2, (0, 0, 1, 1)),
            ),
            ep_topology_by_pp_rank={0: topo},
            node_id_source="GROUP_RANK",
            num_nodes=2,
        )
        parsed = json.loads(meta.to_json())
        assert parsed["schema_version"] == "v1"
        assert parsed["moe_layer_ids"] == [{"block": "decoder", "layer_id": 1}]
        assert parsed["ep_topology"]["ranks"][1]["node_id"] == 1
        assert parsed["moe_layers"][0]["expert_to_ep_rank"] == [0, 0, 1, 1]
