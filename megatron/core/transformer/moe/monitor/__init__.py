# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""MoE layer performance monitoring package (v1).

Task 1 modules provide:
- :mod:`config`: :class:`MoEMonitorConfig` and v1 schema constants;
- :mod:`validation`: fail-fast static and runtime v1 boundary guardrails;
- :mod:`topology`: static MoE layer/placement scanning, ``torchrun`` node
  topology discovery, and ``run_meta.json`` generation.
"""

from megatron.core.transformer.moe.monitor.config import (
    CONFIG_STORAGE_FORMATS,
    RUN_META_FILENAME,
    SCHEMA_VERSION,
    SHARDS_DIRNAME,
    SUPPORTED_STORAGE_FORMATS,
    VALID_BLOCKS,
    MoEMonitorConfig,
    is_pyarrow_available,
    resolve_moe_monitor_config,
)
from megatron.core.transformer.moe.monitor.topology import (
    EPTopologyEntry,
    LocalModelScanResult,
    LocalMoELayerInfo,
    MoELayerMetadata,
    PPStageMetadata,
    RunMetadata,
    assign_node_ids,
    collect_run_metadata,
    merge_gathered_rank_payloads,
    resolve_local_rank_identity,
    scan_local_moe_layers,
)
from megatron.core.transformer.moe.monitor.validation import (
    MoEMonitorValidationError,
    ResolvedParallelInfo,
    get_effective_pg_collection,
    get_pg_from_collection,
    resolve_effective_etp_size,
    validate_v1_config_guardrails,
    validate_v1_runtime_guardrails,
)

__all__ = [
    "CONFIG_STORAGE_FORMATS",
    "EPTopologyEntry",
    "LocalMoELayerInfo",
    "LocalModelScanResult",
    "MoELayerMetadata",
    "MoEMonitorConfig",
    "MoEMonitorValidationError",
    "PPStageMetadata",
    "RUN_META_FILENAME",
    "ResolvedParallelInfo",
    "RunMetadata",
    "SCHEMA_VERSION",
    "SHARDS_DIRNAME",
    "SUPPORTED_STORAGE_FORMATS",
    "VALID_BLOCKS",
    "assign_node_ids",
    "collect_run_metadata",
    "get_effective_pg_collection",
    "get_pg_from_collection",
    "is_pyarrow_available",
    "merge_gathered_rank_payloads",
    "resolve_effective_etp_size",
    "resolve_local_rank_identity",
    "resolve_moe_monitor_config",
    "scan_local_moe_layers",
    "validate_v1_config_guardrails",
    "validate_v1_runtime_guardrails",
]
