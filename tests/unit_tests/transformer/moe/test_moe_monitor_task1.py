# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Unit, GPU, and multi-process torchrun tests for MoE Monitor v1 Task 1.

Covers:
- Subtask 1.1: MoEMonitorConfig validation, storage_format resolution, TransformerConfig
  integration, and megatron.training.arguments ArgumentGroupFactory exclusion.
- Subtask 1.2: Fail-fast v1 boundary guardrails (alltoall, ETP=1 including None->TP fallback,
  EDP=1, cuda_graph_impl="none" + deprecated flags, dropless, no quantization alignment
  padding + fp8 alias, no EP/shared-expert overlap, static 1-to-1 contiguous placement,
  multi-violation aggregation).
- Subtask 1.3: Static MoE layer & expert placement scanning on real Megatron-Core MoELayer
  and TransformerBlock (CPU & single-GPU CUDA), VPP multi-chunk propagation, Float16Module
  unwrapping, dense-only PP stage handling, and MTP (is_mtp_layer) block isolation.
- Subtask 1.4: torchrun-based node topology discovery (Slurm-independent), virtual_node_map
  multi-node simulation, cross-rank consistency checks, atomic run_meta.json generation,
  real multi-process torchrun (Gloo) end-to-end runs, and schema round-trip compatibility
  with moe_monitor_offline.schema.RunMeta.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist

from megatron.core import parallel_state
from megatron.core.models.gpt.gpt_layer_specs import (
    get_gpt_decoder_block_spec,
    get_gpt_layer_local_submodules,
)
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.random import (
    get_cuda_rng_tracker,
    model_parallel_cuda_manual_seed,
)
from megatron.core.transformer.module import Float16Module
from megatron.core.transformer.moe.moe_layer import MoELayer, MoESubmodules
from megatron.core.transformer.moe.monitor import (
    RUN_META_FILENAME,
    SCHEMA_VERSION,
    MoEMonitorConfig,
    MoEMonitorValidationError,
    ResolvedParallelInfo,
    assign_node_ids,
    collect_run_metadata,
    merge_gathered_rank_payloads,
    resolve_effective_etp_size,
    resolve_local_rank_identity,
    scan_local_moe_layers,
    validate_v1_config_guardrails,
    validate_v1_runtime_guardrails,
)
from megatron.core.transformer.spec_utils import get_submodules
from megatron.core.transformer.transformer_block import TransformerBlock
from megatron.core.transformer.transformer_config import (
    MLATransformerConfig,
    TransformerConfig,
)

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
    )


def _load_offline_run_meta_class():
    """Import moe_monitor_offline.schema.RunMeta if the offline package is available."""
    repo_root = Path(__file__).resolve().parents[6]
    offline_root = repo_root / "features" / "MoE_monitor" / "offline"
    if offline_root.is_dir() and str(offline_root) not in sys.path:
        sys.path.insert(0, str(offline_root))
    from moe_monitor_offline.schema import RunMeta

    return RunMeta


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
    layer = MoELayer(
        config=config,
        submodules=submodules,
        layer_number=layer_number,
        pg_collection=pg_collection,
        is_mtp_layer=is_mtp_layer,
    )
    layer.set_layer_number(layer_number)
    return layer


# ---------------------------------------------------------------------------
# Subtask 1.1: MoEMonitorConfig & TransformerConfig / arguments.py integration
# ---------------------------------------------------------------------------


class TestMoEMonitorConfig:
    def test_defaults_and_disabled_finalize(self) -> None:
        cfg = MoEMonitorConfig()
        assert cfg.enabled is False
        assert cfg.output_dir is None
        assert cfg.summary_interval == 1
        assert cfg.snapshot_interval == 1
        assert cfg.storage_format == "auto"
        assert cfg.flush_interval == 1
        assert cfg.strict_validation is True
        assert cfg.include_mtp is False
        assert cfg.run_id is None
        assert cfg.virtual_node_map is None
        assert cfg.finalize() is cfg

    def test_enabled_requires_output_dir_on_finalize(self) -> None:
        cfg = MoEMonitorConfig(enabled=True)
        with pytest.raises(ValueError, match="output_dir must be set"):
            cfg.finalize()

        cfg.output_dir = "/tmp/moe_monitor_test"
        assert cfg.finalize() is cfg

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"enabled": "yes"},
            {"strict_validation": 1},
            {"include_mtp": 0},
            {"summary_interval": 0},
            {"summary_interval": True},
            {"snapshot_interval": -2},
            {"flush_interval": 0},
            {"storage_format": "json"},
            {"output_dir": "   "},
            {"run_id": ""},
            {"virtual_node_map": {}},
            {"virtual_node_map": {-1: 0}},
            {"virtual_node_map": {0: -1}},
            {"virtual_node_map": {True: 0}},
            {"virtual_node_map": {0: False}},
            {"virtual_node_map": {"not_an_int": 0}},
        ],
    )
    def test_invalid_fields_rejected(self, kwargs: dict) -> None:
        with pytest.raises(ValueError):
            MoEMonitorConfig(**kwargs)

    def test_virtual_node_map_normalizes_string_keys(self) -> None:
        cfg = MoEMonitorConfig(
            enabled=True,
            output_dir="/tmp/out",
            virtual_node_map={"0": 0, "1": 0, "2": 1, "3": 1},  # type: ignore[arg-type]
        )
        assert cfg.virtual_node_map == {0: 0, 1: 0, 2: 1, 3: 1}

    def test_storage_format_resolution_and_pyarrow_fallback(self) -> None:
        cfg_auto = MoEMonitorConfig(enabled=True, output_dir="/tmp/out", storage_format="auto")
        with patch(
            "megatron.core.transformer.moe.monitor.config.is_pyarrow_available",
            return_value=True,
        ):
            assert cfg_auto.resolve_storage_format() == "parquet"
            assert cfg_auto.to_meta_dict()["storage_format"] == "parquet"

        with patch(
            "megatron.core.transformer.moe.monitor.config.is_pyarrow_available",
            return_value=False,
        ):
            assert cfg_auto.resolve_storage_format() == "csv"
            assert cfg_auto.to_meta_dict()["storage_format"] == "csv"

            cfg_parquet = MoEMonitorConfig(
                enabled=True, output_dir="/tmp/out", storage_format="parquet"
            )
            with pytest.raises(ImportError, match="pyarrow"):
                cfg_parquet.finalize()

            cfg_csv = MoEMonitorConfig(enabled=True, output_dir="/tmp/out", storage_format="csv")
            assert cfg_csv.resolve_storage_format() == "csv"

    def test_transformer_config_default_and_mla_inheritance(self) -> None:
        base_cfg = _make_valid_transformer_config()
        assert base_cfg.moe_monitor is None

        mon_cfg = MoEMonitorConfig(enabled=True, output_dir="/tmp/moe_mon")
        tc_cfg = _make_valid_transformer_config(moe_monitor=mon_cfg)
        assert tc_cfg.moe_monitor is mon_cfg

        mla_cfg = MLATransformerConfig(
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
            expert_tensor_parallel_size=1,
            moe_monitor=mon_cfg,
        )
        assert mla_cfg.moe_monitor is mon_cfg

    def test_transformer_config_post_init_triggers_v1_guardrails_when_enabled(self) -> None:
        mon_cfg = MoEMonitorConfig(enabled=True, output_dir="/tmp/moe_mon")
        with pytest.raises(MoEMonitorValidationError, match="alltoall"):
            _make_valid_transformer_config(
                moe_token_dispatcher_type="allgather",
                moe_monitor=mon_cfg,
            )

        # Disabled monitor must NOT block non-v1 configurations.
        disabled = MoEMonitorConfig(enabled=False)
        cfg = _make_valid_transformer_config(
            moe_token_dispatcher_type="allgather",
            moe_monitor=disabled,
        )
        assert cfg.moe_token_dispatcher_type == "allgather"

    def test_megatron_training_arguments_excludes_moe_monitor(self) -> None:
        from megatron.training.arguments import _add_network_size_args

        parser = argparse.ArgumentParser()
        _add_network_size_args(parser)
        option_strings = {opt for action in parser._actions for opt in action.option_strings}
        assert "--moe-monitor" not in option_strings


# ---------------------------------------------------------------------------
# Subtask 1.2: Fail-Fast v1 Guardrails
# ---------------------------------------------------------------------------


class TestV1Guardrails:
    def test_valid_v1_config_passes(self) -> None:
        cfg = _make_valid_transformer_config(
            tensor_model_parallel_size=2,
            pipeline_model_parallel_size=2,
            pipeline_dtype=torch.float32,
            context_parallel_size=1,
            expert_model_parallel_size=4,
            expert_tensor_parallel_size=1,
            num_moe_experts=8,
            sequence_parallel=True,
        )
        mon = MoEMonitorConfig(enabled=True, output_dir="/tmp/out")
        violations = validate_v1_config_guardrails(
            cfg, mon, check_output_dir=True, world_size=8, raise_on_error=True
        )
        assert violations == []

    def test_rejects_non_moe_model(self) -> None:
        cfg = _make_valid_transformer_config(num_moe_experts=None)
        with pytest.raises(MoEMonitorValidationError, match="num_moe_experts"):
            validate_v1_config_guardrails(cfg)

    @pytest.mark.parametrize("dispatcher", ["allgather", "flex"])
    def test_rejects_unsupported_dispatcher(self, dispatcher: str) -> None:
        cfg = _make_valid_transformer_config(moe_token_dispatcher_type=dispatcher)
        with pytest.raises(MoEMonitorValidationError, match="alltoall"):
            validate_v1_config_guardrails(cfg)

    def test_rejects_explicit_and_implicit_etp_gt_1(self) -> None:
        # Explicit ETP=2
        cfg_explicit = _make_valid_transformer_config(
            tensor_model_parallel_size=2,
            expert_tensor_parallel_size=2,
            sequence_parallel=True,
        )
        assert resolve_effective_etp_size(cfg_explicit) == 2
        with pytest.raises(MoEMonitorValidationError, match="ETP=1"):
            validate_v1_config_guardrails(cfg_explicit)

        # Implicit fallback: expert_tensor_parallel_size=None with TP=2 -> ETP=2
        # Construct an un-finalized stub to verify pre-post-init detection as well.
        pre_init_stub = SimpleNamespace(
            **{
                **vars(_make_valid_transformer_config()),
                "tensor_model_parallel_size": 2,
                "expert_tensor_parallel_size": None,
            }
        )
        assert resolve_effective_etp_size(pre_init_stub) == 2  # type: ignore[arg-type]
        with pytest.raises(MoEMonitorValidationError, match="falls back to tensor_model_parallel_size=2"):
            validate_v1_config_guardrails(pre_init_stub)  # type: ignore[arg-type]

        # Post-init TransformerConfig also resolves None -> 2 and fails guardrail
        cfg_implicit = _make_valid_transformer_config(
            tensor_model_parallel_size=2,
            expert_tensor_parallel_size=None,
            sequence_parallel=True,
        )
        assert cfg_implicit.expert_tensor_parallel_size == 2
        with pytest.raises(MoEMonitorValidationError, match="ETP=1"):
            validate_v1_config_guardrails(cfg_implicit)

    def test_rejects_edp_gt_1_config_and_runtime(self) -> None:
        # world_size=8, PP=1, EP=4, TP=1, CP=1 => DP=8, EDP=2
        cfg = _make_valid_transformer_config(
            expert_model_parallel_size=4,
            expert_tensor_parallel_size=1,
            num_moe_experts=8,
        )
        with pytest.raises(MoEMonitorValidationError, match="EDP=1"):
            validate_v1_config_guardrails(cfg, world_size=8)

        # Runtime ProcessGroupCollection with expt_dp.size() == 2
        pg = _make_fake_pg_collection(
            tp=(1, 0),
            pp=(1, 0),
            cp=(1, 0),
            dp=(8, 0),
            ep=(4, 0),
            expt_tp=(1, 0),
            expt_dp=(2, 0),
        )
        mon = MoEMonitorConfig(enabled=True, output_dir="/tmp/out")
        with pytest.raises(MoEMonitorValidationError, match="EDP=1"):
            validate_v1_runtime_guardrails(cfg, monitor_config=mon, pg_collection=pg, world_size=8)

    @pytest.mark.parametrize(
        "field_overrides",
        [
            {"cuda_graph_impl": "local"},
            {"cuda_graph_impl": "transformer_engine"},
            {"cuda_graph_impl": "full_iteration"},
            {"enable_cuda_graph": True},
            {"external_cuda_graph": True},
        ],
    )
    def test_rejects_cuda_graphs(self, field_overrides: dict) -> None:
        stub = SimpleNamespace(**{**vars(_make_valid_transformer_config()), **field_overrides})
        with pytest.raises(MoEMonitorValidationError, match="cuda_graph_impl='none'"):
            validate_v1_config_guardrails(stub)  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        "field_overrides,pattern",
        [
            ({"moe_expert_capacity_factor": 1.25}, "moe_expert_capacity_factor"),
            ({"moe_pad_expert_input_to_capacity": True}, "moe_pad_expert_input_to_capacity"),
            ({"moe_token_dropping": True}, "moe_token_dropping"),
            ({"moe_expert_rank_capacity_factor": 1.5}, "moe_expert_rank_capacity_factor"),
            ({"moe_router_padding_for_quantization": True}, "quantization router padding"),
            ({"moe_router_padding_for_fp8": True}, "moe_router_padding_for_fp8"),
            ({"overlap_moe_expert_parallel_comm": True}, "overlap_moe_expert_parallel_comm"),
            ({"moe_shared_expert_overlap": True}, "moe_shared_expert_overlap"),
            ({"moe_enable_deepep": True}, "moe_enable_deepep"),
            ({"num_moe_experts": 6, "expert_model_parallel_size": 4}, "divisible"),
        ],
    )
    def test_rejects_dropless_quant_overlap_and_divisibility_violations(
        self, field_overrides: dict, pattern: str
    ) -> None:
        stub = SimpleNamespace(**{**vars(_make_valid_transformer_config()), **field_overrides})
        with pytest.raises(MoEMonitorValidationError, match=pattern):
            validate_v1_config_guardrails(stub)  # type: ignore[arg-type]

    def test_collects_multiple_violations_together(self) -> None:
        stub = SimpleNamespace(
            **{
                **vars(_make_valid_transformer_config()),
                "moe_token_dispatcher_type": "flex",
                "cuda_graph_impl": "local",
                "moe_expert_capacity_factor": 1.0,
                "moe_router_padding_for_fp8": True,
                "overlap_moe_expert_parallel_comm": True,
                "tensor_model_parallel_size": 2,
                "expert_tensor_parallel_size": None,
            }
        )
        with pytest.raises(MoEMonitorValidationError) as exc_info:
            validate_v1_config_guardrails(stub)  # type: ignore[arg-type]
        assert len(exc_info.value.violations) >= 6

    def test_runtime_rejects_bad_virtual_node_map_and_bad_placement(self) -> None:
        cfg = _make_valid_transformer_config(num_moe_experts=4, expert_model_parallel_size=1)
        pg = _make_fake_pg_collection()
        layer = _build_local_moe_layer(cfg, layer_number=1, pg_collection=pg)
        # Corrupt local_expert_indices to violate contiguous 1-to-1 placement
        layer.local_expert_indices = [0, 2, 1, 3]
        mon = MoEMonitorConfig(
            enabled=True,
            output_dir="/tmp/out",
            virtual_node_map={0: 0, 1: 1},  # world_size=1, extra rank 1
        )
        with pytest.raises(MoEMonitorValidationError) as exc_info:
            validate_v1_runtime_guardrails(
                cfg, monitor_config=mon, pg_collection=pg, model=layer, world_size=1
            )
        joined = "\n".join(exc_info.value.violations)
        assert "virtual_node_map" in joined
        assert "contiguous expert placement" in joined


# ---------------------------------------------------------------------------
# Subtask 1.3 & 1.4: Scanning, MTP/VPP, GPU Real MoELayer, Topology & Offline Round-Trip
# ---------------------------------------------------------------------------


class TestScanningAndTopology:
    def test_scan_vpp_chunks_and_mtp_isolation(self, tmp_path: Path) -> None:
        cfg = _make_valid_transformer_config(
            num_layers=4,
            num_moe_experts=4,
            moe_router_topk=2,
            virtual_pipeline_model_parallel_size=2,
            pipeline_model_parallel_size=1,
        )
        pg = _make_fake_pg_collection()

        class FakeChunk(torch.nn.Module):
            def __init__(self, vp_stage: int, layers: list[MoELayer]):
                super().__init__()
                self.vp_stage = vp_stage
                self.layers = torch.nn.ModuleList(layers)

        chunk0 = FakeChunk(
            vp_stage=0,
            layers=[
                _build_local_moe_layer(cfg, layer_number=1, pg_collection=pg, is_mtp_layer=False),
                _build_local_moe_layer(cfg, layer_number=2, pg_collection=pg, is_mtp_layer=False),
            ],
        )
        chunk1 = FakeChunk(
            vp_stage=1,
            layers=[
                _build_local_moe_layer(cfg, layer_number=3, pg_collection=pg, is_mtp_layer=False),
                _build_local_moe_layer(cfg, layer_number=1, pg_collection=pg, is_mtp_layer=True),
            ],
        )

        # Default include_mtp=False excludes MTP layer
        scan_decoder_only = scan_local_moe_layers(
            [chunk0, chunk1], pg_collection=pg, include_mtp=False
        )
        assert [(layer.block, layer.layer_id, layer.vp_stage) for layer in scan_decoder_only.layers] == [
            ("decoder", 1, 0),
            ("decoder", 2, 0),
            ("decoder", 3, 1),
        ]

        # include_mtp=True keeps ("decoder", 1) and ("mtp", 1) strictly distinct
        mon_cfg = MoEMonitorConfig(
            enabled=True,
            output_dir=str(tmp_path),
            include_mtp=True,
            run_id="vpp-mtp-test",
        )
        run_meta, scan_with_mtp = collect_run_metadata(
            cfg,
            [chunk0, chunk1],
            monitor_config=mon_cfg,
            pg_collection=pg,
            write_file=True,
            created_at="2026-12-25T00:00:00Z",
            hostname_override="test-host-0",
        )
        assert [(layer.block, layer.layer_id, layer.vp_stage) for layer in scan_with_mtp.layers] == [
            ("decoder", 1, 0),
            ("decoder", 2, 0),
            ("decoder", 3, 1),
            ("mtp", 1, 1),
        ]
        meta_path = tmp_path / RUN_META_FILENAME
        assert meta_path.is_file()
        assert b"\r\n" not in meta_path.read_bytes()

        # End-to-end compatibility check against Task 5 offline RunMeta schema!
        OfflineRunMeta = _load_offline_run_meta_class()
        loaded = OfflineRunMeta.from_json_file(meta_path)
        assert loaded.schema_version == SCHEMA_VERSION
        assert loaded.expected_layer_keys() == [
            ("decoder", 1),
            ("decoder", 2),
            ("decoder", 3),
            ("mtp", 1),
        ]
        assert loaded.get_layer("decoder", 1).vp_stage == 0
        assert loaded.get_layer("mtp", 1).vp_stage == 1
        assert loaded.extra["moe_layer_ids"] == [1, 2, 3]
        assert loaded.extra["mtp_moe_layer_ids"] == [1]

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU not available")
    def test_real_gpu_transformer_block_with_float16_wrapper(self, tmp_path: Path) -> None:
        """Build a real mixed dense+MoE TransformerBlock on local GPU and verify round-trip."""
        cfg = _make_valid_transformer_config(
            num_layers=4,
            hidden_size=32,
            num_attention_heads=4,
            ffn_hidden_size=64,
            num_moe_experts=4,
            moe_router_topk=2,
            moe_layer_freq=[0, 1, 0, 1],
            bf16=True,
            params_dtype=torch.bfloat16,
            use_cpu_initialization=False,
        )
        pg = _make_fake_pg_collection()
        get_cuda_rng_tracker().reset()
        model_parallel_cuda_manual_seed(123, tp_rank=0, ep_rank=0, etp_rank=0)
        block_spec = get_gpt_decoder_block_spec(
            config=cfg,
            use_transformer_engine=False,
            vp_stage=None,
            pp_rank=0,
        )
        block = TransformerBlock(
            config=cfg,
            spec=block_spec,
            pg_collection=pg,
            vp_stage=0,
        ).to(device="cuda", dtype=torch.bfloat16)
        wrapped = Float16Module(cfg, block)

        mon_cfg = MoEMonitorConfig(
            enabled=True,
            output_dir=str(tmp_path),
            storage_format="auto",
            run_id="rtx5080-real-block",
        )
        run_meta, local_scan = collect_run_metadata(
            cfg,
            wrapped,
            monitor_config=mon_cfg,
            pg_collection=pg,
            write_file=True,
            created_at="2026-12-25T00:00:00Z",
        )
        assert [(layer.block, layer.layer_id) for layer in local_scan.layers] == [
            ("decoder", 2),
            ("decoder", 4),
        ]
        assert run_meta.extra["moe_layer_ids"] == [2, 4]
        assert next(iter(local_scan.layer_modules.values())).router.weight.is_cuda

        OfflineRunMeta = _load_offline_run_meta_class()
        loaded = OfflineRunMeta.from_json_file(tmp_path / RUN_META_FILENAME)
        assert loaded.expected_layer_keys() == [("decoder", 2), ("decoder", 4)]
        assert loaded.model.moe_layer_freq == [0, 1, 0, 1]
        assert loaded.get_layer("decoder", 2).expert_to_ep_rank == (0, 0, 0, 0)

    def test_resolve_local_rank_identity_ignores_slurm_and_uses_torchrun(self) -> None:
        env = {
            "RANK": "5",
            "WORLD_SIZE": "8",
            "LOCAL_RANK": "1",
            "LOCAL_WORLD_SIZE": "4",
            "GROUP_RANK": "1",
            "SLURM_NODEID": "99",
            "SLURM_PROCID": "77",
        }
        rec = resolve_local_rank_identity(
            pg_collection=_make_fake_pg_collection(pp=(2, 1), ep=(4, 1)),
            hostname_override="gpu-node-b",
            environ=env,
        )
        assert rec["global_rank"] == 5
        assert rec["world_size"] == 8
        assert rec["local_rank"] == 1
        assert rec["torchrun_node_rank"] == 1
        assert rec["hostname"] == "gpu-node-b"
        assert rec["pp_rank"] == 1
        assert rec["ep_rank"] == 1

    def test_assign_node_ids_physical_container_and_virtual(self) -> None:
        # 1. Distinct hostnames ordered by min(global_rank)
        records = [
            {"global_rank": 0, "hostname": "host-z", "torchrun_node_rank": 0},
            {"global_rank": 1, "hostname": "host-z", "torchrun_node_rank": 0},
            {"global_rank": 2, "hostname": "host-a", "torchrun_node_rank": 1},
            {"global_rank": 3, "hostname": "host-a", "torchrun_node_rank": 1},
        ]
        assigned = assign_node_ids(records)
        assert assigned == {
            0: (0, "host-z"),
            1: (0, "host-z"),
            2: (1, "host-a"),
            3: (1, "host-a"),
        }

        # 2. Same container hostname but distinct torchrun GROUP_RANK
        container_records = [
            {"global_rank": 0, "hostname": "trainer-pod", "torchrun_node_rank": 0},
            {"global_rank": 1, "hostname": "trainer-pod", "torchrun_node_rank": 1},
        ]
        assert assign_node_ids(container_records) == {
            0: (0, "trainer-pod"),
            1: (1, "trainer-pod"),
        }

        # 3. virtual_node_map override
        v_assigned = assign_node_ids(records, virtual_node_map={0: 0, 1: 1, 2: 0, 3: 1})
        assert v_assigned == {
            0: (0, "virtual-node-0"),
            1: (1, "virtual-node-1"),
            2: (0, "virtual-node-0"),
            3: (1, "virtual-node-1"),
        }

    def test_merge_gathered_payloads_multi_pp_empty_stage_and_offline_roundtrip(
        self, tmp_path: Path
    ) -> None:
        cfg = _make_valid_transformer_config(
            num_layers=4,
            num_moe_experts=4,
            moe_router_topk=2,
            moe_layer_freq=[0, 0, 1, 1],
            pipeline_model_parallel_size=2,
            expert_model_parallel_size=2,
            pipeline_dtype=torch.float32,
        )
        mon_cfg = MoEMonitorConfig(
            enabled=True,
            output_dir=str(tmp_path),
            virtual_node_map={0: 0, 1: 0, 2: 1, 3: 1},
        )
        parallel_info = ResolvedParallelInfo(
            world_size=4,
            tp_size=1,
            pp_size=2,
            vpp_size=1,
            cp_size=1,
            dp_size=2,
            ep_size=2,
            etp_size=1,
            edp_size=1,
        )
        # PP stage 0 has 0 MoE layers (dense-only); PP stage 1 has decoder layers 3 and 4.
        payloads = [
            {
                "global_rank": 0,
                "local_rank": 0,
                "hostname": "local",
                "torchrun_node_rank": 0,
                "pp_rank": 0,
                "ep_rank": 0,
                "ep_group_id": 0,
                "local_moe_layers": [],
            },
            {
                "global_rank": 1,
                "local_rank": 1,
                "hostname": "local",
                "torchrun_node_rank": 0,
                "pp_rank": 0,
                "ep_rank": 1,
                "ep_group_id": 0,
                "local_moe_layers": [],
            },
            {
                "global_rank": 2,
                "local_rank": 2,
                "hostname": "local",
                "torchrun_node_rank": 0,
                "pp_rank": 1,
                "ep_rank": 0,
                "ep_group_id": 0,
                "local_moe_layers": [
                    {
                        "block": "decoder",
                        "layer_id": 3,
                        "pp_rank": 1,
                        "vp_stage": 0,
                        "num_experts": 4,
                        "router_topk": 2,
                        "local_expert_indices": [0, 1],
                        "module_name": "layers.0.mlp",
                    },
                    {
                        "block": "decoder",
                        "layer_id": 4,
                        "pp_rank": 1,
                        "vp_stage": 0,
                        "num_experts": 4,
                        "router_topk": 2,
                        "local_expert_indices": [0, 1],
                        "module_name": "layers.1.mlp",
                    },
                ],
            },
            {
                "global_rank": 3,
                "local_rank": 3,
                "hostname": "local",
                "torchrun_node_rank": 0,
                "pp_rank": 1,
                "ep_rank": 1,
                "ep_group_id": 0,
                "local_moe_layers": [
                    {
                        "block": "decoder",
                        "layer_id": 3,
                        "pp_rank": 1,
                        "vp_stage": 0,
                        "num_experts": 4,
                        "router_topk": 2,
                        "local_expert_indices": [2, 3],
                        "module_name": "layers.0.mlp",
                    },
                    {
                        "block": "decoder",
                        "layer_id": 4,
                        "pp_rank": 1,
                        "vp_stage": 0,
                        "num_experts": 4,
                        "router_topk": 2,
                        "local_expert_indices": [2, 3],
                        "module_name": "layers.1.mlp",
                    },
                ],
            },
        ]
        run_meta = merge_gathered_rank_payloads(
            payloads,
            config=cfg,
            monitor_config=mon_cfg,
            parallel_info=parallel_info,
            created_at="2026-12-25T00:00:00Z",
        )
        assert run_meta.get_stage(0).moe_layer_keys == ()
        assert run_meta.get_stage(1).writer_global_rank == 2
        assert run_meta.is_writer_rank(0) is False
        assert run_meta.is_writer_rank(2) is True
        assert run_meta.is_writer_rank(3) is False

        written = run_meta.write_json(tmp_path)
        OfflineRunMeta = _load_offline_run_meta_class()
        loaded = OfflineRunMeta.from_json_file(written)
        assert loaded.empty_pp_ranks() == [0]
        assert loaded.expected_non_empty_pp_ranks() == [1]
        assert loaded.get_layer("decoder", 3).expert_to_ep_rank == (0, 0, 1, 1)
        assert loaded.get_ep_rank_to_node_id(pp_rank=0) == (0, 0)
        assert loaded.get_ep_rank_to_node_id(pp_rank=1) == (1, 1)

    def test_merge_rejects_cross_rank_conflicts_and_zero_global_moe_layers(self) -> None:
        cfg = _make_valid_transformer_config(
            num_layers=2,
            num_moe_experts=4,
            moe_router_topk=2,
            expert_model_parallel_size=2,
        )
        mon_cfg = MoEMonitorConfig(enabled=True, output_dir="/tmp/out")
        pinfo = ResolvedParallelInfo(
            world_size=2,
            tp_size=1,
            pp_size=1,
            vpp_size=1,
            cp_size=1,
            dp_size=2,
            ep_size=2,
            etp_size=1,
            edp_size=1,
        )

        # Case 1: Overlapping local_expert_indices across EP ranks
        overlapping = [
            {
                "global_rank": 0,
                "local_rank": 0,
                "hostname": "h0",
                "torchrun_node_rank": 0,
                "pp_rank": 0,
                "ep_rank": 0,
                "ep_group_id": 0,
                "local_moe_layers": [
                    {
                        "block": "decoder",
                        "layer_id": 1,
                        "pp_rank": 0,
                        "vp_stage": 0,
                        "num_experts": 4,
                        "router_topk": 2,
                        "local_expert_indices": [0, 1],
                    }
                ],
            },
            {
                "global_rank": 1,
                "local_rank": 1,
                "hostname": "h0",
                "torchrun_node_rank": 0,
                "pp_rank": 0,
                "ep_rank": 1,
                "ep_group_id": 0,
                "local_moe_layers": [
                    {
                        "block": "decoder",
                        "layer_id": 1,
                        "pp_rank": 0,
                        "vp_stage": 0,
                        "num_experts": 4,
                        "router_topk": 2,
                        "local_expert_indices": [1, 2],
                    }
                ],
            },
        ]
        with pytest.raises(MoEMonitorValidationError, match="1-to-1 placement"):
            merge_gathered_rank_payloads(
                overlapping, config=cfg, monitor_config=mon_cfg, parallel_info=pinfo
            )

        # Case 2: Zero MoE layers across all stages
        empty = [
            {
                "global_rank": 0,
                "local_rank": 0,
                "hostname": "h0",
                "torchrun_node_rank": 0,
                "pp_rank": 0,
                "ep_rank": 0,
                "ep_group_id": 0,
                "local_moe_layers": [],
            },
            {
                "global_rank": 1,
                "local_rank": 1,
                "hostname": "h0",
                "torchrun_node_rank": 0,
                "pp_rank": 0,
                "ep_rank": 1,
                "ep_group_id": 0,
                "local_moe_layers": [],
            },
        ]
        with pytest.raises(MoEMonitorValidationError, match="No MoE layers"):
            merge_gathered_rank_payloads(
                empty, config=cfg, monitor_config=mon_cfg, parallel_info=pinfo
            )


# ---------------------------------------------------------------------------
# Subtask 1.4 / 7.3: Real Multi-Process torchrun (Gloo) Distributed Tests
# ---------------------------------------------------------------------------


class TestTorchrunDistributedTopology:
    @pytest.mark.parametrize("scenario", ["ep4_pp1_vnodes", "ep2_pp2_vpp2_empty_pp0"])
    def test_torchrun_gloo_collect_run_metadata(self, tmp_path: Path, scenario: str) -> None:
        cmd = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc_per_node=4",
            str(Path(__file__).resolve()),
            "--scenario",
            scenario,
            "--output-dir",
            str(tmp_path),
        ]
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        assert result.returncode == 0, (
            f"torchrun scenario={scenario} failed (rc={result.returncode}):\n"
            f"STDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
        )

        meta_path = tmp_path / RUN_META_FILENAME
        assert meta_path.is_file()
        raw_bytes = meta_path.read_bytes()
        assert b"\r\n" not in raw_bytes

        OfflineRunMeta = _load_offline_run_meta_class()
        loaded = OfflineRunMeta.from_json_file(meta_path)

        if scenario == "ep4_pp1_vnodes":
            assert loaded.parallel.world_size == 4
            assert loaded.parallel.ep_size == 4
            assert loaded.parallel.pp_size == 1
            assert loaded.parallel.etp_size == 1
            assert loaded.parallel.edp_size == 1
            assert loaded.expected_layer_keys() == [("decoder", 1), ("decoder", 2)]
            assert loaded.get_layer("decoder", 1).expert_to_ep_rank == (0, 0, 1, 1, 2, 2, 3, 3)
            assert loaded.get_ep_rank_to_node_id(pp_rank=0) == (0, 0, 1, 1)
            assert loaded.get_num_nodes_for_group(pp_rank=0) == 2
        else:
            assert loaded.parallel.world_size == 4
            assert loaded.parallel.ep_size == 2
            assert loaded.parallel.pp_size == 2
            assert loaded.parallel.vpp_size == 2
            assert loaded.empty_pp_ranks() == [0]
            assert loaded.expected_non_empty_pp_ranks() == [1]
            assert loaded.expected_layer_keys() == [("decoder", 3), ("decoder", 4)]
            assert loaded.get_layer("decoder", 3).vp_stage == 0
            assert loaded.get_layer("decoder", 4).vp_stage == 1
            assert loaded.get_layer("decoder", 3).expert_to_ep_rank == (0, 0, 1, 1)


def _run_torchrun_worker(scenario: str, output_dir: str) -> None:
    """Entry point executed inside 4-rank Gloo torchrun subprocesses."""
    dist.init_process_group(backend="gloo")
    try:
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        assert world_size == 4

        if scenario == "ep4_pp1_vnodes":
            parallel_state.initialize_model_parallel(
                tensor_model_parallel_size=1,
                pipeline_model_parallel_size=1,
                context_parallel_size=1,
                expert_model_parallel_size=4,
                expert_tensor_parallel_size=1,
            )
            pg = ProcessGroupCollection.use_mpu_process_groups()
            cfg = _make_valid_transformer_config(
                num_layers=2,
                num_moe_experts=8,
                moe_router_topk=2,
                expert_model_parallel_size=4,
                expert_tensor_parallel_size=1,
                pipeline_model_parallel_size=1,
            )
            mon_cfg = MoEMonitorConfig(
                enabled=True,
                output_dir=output_dir,
                run_id="torchrun-ep4-pp1",
                virtual_node_map={0: 0, 1: 0, 2: 1, 3: 1},
            )
            model = torch.nn.ModuleList(
                [
                    _build_local_moe_layer(cfg, layer_number=1, pg_collection=pg),
                    _build_local_moe_layer(cfg, layer_number=2, pg_collection=pg),
                ]
            )
        elif scenario == "ep2_pp2_vpp2_empty_pp0":
            parallel_state.initialize_model_parallel(
                tensor_model_parallel_size=1,
                pipeline_model_parallel_size=2,
                virtual_pipeline_model_parallel_size=2,
                context_parallel_size=1,
                expert_model_parallel_size=2,
                expert_tensor_parallel_size=1,
            )
            pg = ProcessGroupCollection.use_mpu_process_groups()
            cfg = _make_valid_transformer_config(
                num_layers=4,
                num_moe_experts=4,
                moe_router_topk=2,
                moe_layer_freq=[0, 0, 1, 1],
                pipeline_model_parallel_size=2,
                virtual_pipeline_model_parallel_size=2,
                expert_model_parallel_size=2,
                expert_tensor_parallel_size=1,
                pipeline_dtype=torch.float32,
            )
            mon_cfg = MoEMonitorConfig(
                enabled=True,
                output_dir=output_dir,
                run_id="torchrun-ep2-pp2-vpp2",
            )

            class _StageChunk(torch.nn.Module):
                def __init__(self, vp_stage: int, child: torch.nn.Module):
                    super().__init__()
                    self.vp_stage = vp_stage
                    self.child = child

            pp_rank = parallel_state.get_pipeline_model_parallel_rank()
            if pp_rank == 0:
                # Dense-only PP stage 0 (0 MoE layers)
                model = [
                    _StageChunk(0, torch.nn.Linear(4, 4)),
                    _StageChunk(1, torch.nn.Linear(4, 4)),
                ]
            else:
                model = [
                    _StageChunk(0, _build_local_moe_layer(cfg, layer_number=3, pg_collection=pg)),
                    _StageChunk(1, _build_local_moe_layer(cfg, layer_number=4, pg_collection=pg)),
                ]
        else:
            raise ValueError(f"Unknown scenario: {scenario}")

        run_meta, _ = collect_run_metadata(
            cfg,
            model,
            monitor_config=mon_cfg,
            pg_collection=pg,
            write_file=True,
        )

        # Verify every rank holds the exact identical RunMetadata payload (including timestamp).
        serialized_local = json.dumps(run_meta.to_dict(), sort_keys=True)
        gathered_json: list[str | None] = [None] * world_size
        dist.all_gather_object(gathered_json, serialized_local)
        assert all(item == serialized_local for item in gathered_json)

        dist.barrier()
        if rank == 0:
            assert (Path(output_dir) / RUN_META_FILENAME).is_file()
    finally:
        parallel_state.destroy_model_parallel()
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", required=True)
    parser.add_argument("--output-dir", required=True)
    parsed = parser.parse_args()
    _run_torchrun_worker(parsed.scenario, parsed.output_dir)
