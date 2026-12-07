# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Pure-counting v1 MoE layer performance monitoring package."""

from megatron.core.transformer.moe.monitor.accumulator import (
    LayerMicrobatchAccumulator,
    gather_counts_across_pp,
    reduce_and_extract_stage_counts,
)
from megatron.core.transformer.moe.monitor.collector import MoEMonitorCollector
from megatron.core.transformer.moe.monitor.config import MoEMonitorConfig
from megatron.core.transformer.moe.monitor.metrics import (
    ConservationCheckResult,
    DispatchMatrixDetail,
    ExpertLoadDetail,
    LayerMetricsOutput,
    LayerRawCounts,
    StepMetricsReport,
    compute_layer_metrics,
    linear_quantile,
    run_conservation_self_checks,
)
from megatron.core.transformer.moe.monitor.topology import (
    BlockType,
    EPRankTopoEntry,
    LayerKey,
    MoELayerMeta,
    RawRankNodeInfo,
    RunMeta,
    StageEPTopology,
    assign_node_ids,
    collect_run_meta,
    discover_local_moe_layers,
    normalize_model_chunks,
    parse_local_node_id,
    resolve_pg_collection,
)
from megatron.core.transformer.moe.monitor.validation import (
    MoEMonitorUnsupportedConfigError,
    validate_runtime_packed_seq_params,
    validate_v1_config_and_model,
)

__all__ = [
    "BlockType",
    "ConservationCheckResult",
    "DispatchMatrixDetail",
    "EPRankTopoEntry",
    "ExpertLoadDetail",
    "LayerKey",
    "LayerMetricsOutput",
    "LayerMicrobatchAccumulator",
    "LayerRawCounts",
    "MoELayerMeta",
    "MoEMonitorCollector",
    "MoEMonitorConfig",
    "MoEMonitorUnsupportedConfigError",
    "RawRankNodeInfo",
    "RunMeta",
    "StageEPTopology",
    "StepMetricsReport",
    "assign_node_ids",
    "collect_run_meta",
    "compute_layer_metrics",
    "discover_local_moe_layers",
    "gather_counts_across_pp",
    "linear_quantile",
    "normalize_model_chunks",
    "parse_local_node_id",
    "reduce_and_extract_stage_counts",
    "resolve_pg_collection",
    "run_conservation_self_checks",
    "validate_runtime_packed_seq_params",
    "validate_v1_config_and_model",
]
