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

"""Fail-fast v1 boundary validation guardrails for the MoE performance monitor."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from megatron.core import utils
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer.moe.token_dispatcher import MoEAlltoAllTokenDispatcher
from megatron.core.transformer.transformer_config import TransformerConfig

if TYPE_CHECKING:
    from megatron.core.packed_seq_params import PackedSeqParams
    from megatron.core.transformer.moe.moe_layer import MoELayer


class MoEMonitorUnsupportedConfigError(ValueError):
    """Raised when the training configuration or runtime inputs violate v1 boundaries."""


def validate_v1_config_and_model(
    *,
    config: TransformerConfig,
    moe_layers: Sequence[MoELayer],
    pg_collection: ProcessGroupCollection | None = None,
) -> None:
    """Validate all v1 applicability guardrails fail-fast before monitoring starts.

    Enforces the exact v1 boundary contract defined in ``Metrics_v1.md §0.1`` and
    ``Task decomposition.md §1.2`` / ``§4.2``:
    - ``moe_token_dispatcher_type == "alltoall"`` and every MoE layer uses
      ``MoEAlltoAllTokenDispatcher``;
    - runtime ``ETP == 1`` and ``EDP == 1`` (and ``sequence_parallel == True`` if
      ``TP > 1``);
    - ``fp8 is None``, ``fp4 is None``,
      ``moe_router_padding_for_quantization == False``,
      ``moe_router_padding_for_fp8 == False``;
    - ``moe_expert_capacity_factor is None``,
      ``moe_pad_expert_input_to_capacity == False``,
      ``moe_token_dropping == False``;
    - ``overlap_moe_expert_parallel_comm == False``,
      ``moe_shared_expert_overlap == False``;
    - ``mlp_chunks_for_training == 1``;
    - ``cuda_graph_impl == "none"`` (and legacy ``enable_cuda_graph`` /
      ``external_cuda_graph`` disabled);
    - static 1-to-1 contiguous expert placement on every discovered MoE layer.

    Args:
        config: Model ``TransformerConfig``.
        moe_layers: Local ``MoELayer`` instances discovered on the current rank.
            May be empty on PP stages that contain only dense layers.
        pg_collection: Resolved ``ProcessGroupCollection`` for runtime ETP/EDP/EP checks.

    Raises:
        MoEMonitorUnsupportedConfigError: If one or more v1 constraints are violated.
    """
    violations: list[str] = []

    # 1. Token dispatcher type (must be standard alltoall).
    if config.moe_token_dispatcher_type != "alltoall":
        violations.append(
            f"moe_token_dispatcher_type must be 'alltoall', "
            f"got {config.moe_token_dispatcher_type!r}"
        )

    # 2. Expert count and top-k sanity.
    num_experts = config.num_moe_experts
    if num_experts is None or num_experts <= 0:
        violations.append(f"num_moe_experts must be a positive integer, got {num_experts!r}")
    elif (
        config.moe_router_topk is None
        or config.moe_router_topk < 1
        or config.moe_router_topk > num_experts
    ):
        violations.append(
            f"moe_router_topk must satisfy 1 <= topk <= num_moe_experts ({num_experts}), "
            f"got {config.moe_router_topk!r}"
        )

    # 3. Parallelism boundaries: ETP == 1 and EDP == 1 (config + runtime PG).
    effective_etp_cfg = (
        config.expert_tensor_parallel_size
        if config.expert_tensor_parallel_size is not None
        else config.tensor_model_parallel_size
    )
    if effective_etp_cfg != 1:
        violations.append(
            f"expert_tensor_parallel_size (ETP) must be 1 in v1, got {effective_etp_cfg}"
        )

    ep_group = getattr(pg_collection, "ep", None) if pg_collection is not None else None
    expt_tp_group = getattr(pg_collection, "expt_tp", None) if pg_collection is not None else None
    expt_dp_group = getattr(pg_collection, "expt_dp", None) if pg_collection is not None else None
    tp_group = getattr(pg_collection, "tp", None) if pg_collection is not None else None

    runtime_ep_size = utils.get_pg_size(ep_group)
    runtime_ep_rank = utils.get_pg_rank(ep_group)
    runtime_etp_size = utils.get_pg_size(expt_tp_group)
    runtime_edp_size = utils.get_pg_size(expt_dp_group)
    runtime_tp_size = utils.get_pg_size(tp_group)

    if runtime_etp_size != 1:
        violations.append(
            f"runtime expert tensor parallel size (expt_tp) must be 1 in v1, "
            f"got {runtime_etp_size}"
        )
    if runtime_edp_size != 1:
        violations.append(
            f"runtime expert data parallel size (expt_dp) must be 1 in v1, "
            f"got {runtime_edp_size}"
        )
    if (runtime_tp_size > 1 or config.tensor_model_parallel_size > 1) and not config.sequence_parallel:
        violations.append(
            "sequence_parallel must be True when tensor_model_parallel_size > 1 with MoE training"
        )

    # 4. Quantization and quantization router padding boundaries.
    if config.fp8 is not None:
        violations.append(f"fp8 must be None in v1, got {config.fp8!r}")
    if config.fp4 is not None:
        violations.append(f"fp4 must be None in v1, got {config.fp4!r}")
    if bool(config.moe_router_padding_for_quantization):
        violations.append("moe_router_padding_for_quantization must be False in v1")
    if bool(getattr(config, "moe_router_padding_for_fp8", False)):
        violations.append("moe_router_padding_for_fp8 must be False in v1")

    # 5. Dropless boundaries (no token dropping or capacity padding).
    if config.moe_expert_capacity_factor is not None:
        violations.append(
            f"moe_expert_capacity_factor must be None (dropless) in v1, "
            f"got {config.moe_expert_capacity_factor!r}"
        )
    if bool(config.moe_pad_expert_input_to_capacity):
        violations.append("moe_pad_expert_input_to_capacity must be False in v1")
    if bool(getattr(config, "moe_token_dropping", False)):
        violations.append("moe_token_dropping must be False in v1")

    # 6. EP communication / shared expert overlap boundaries.
    if bool(config.overlap_moe_expert_parallel_comm):
        violations.append("overlap_moe_expert_parallel_comm must be False in v1")
    if bool(config.moe_shared_expert_overlap):
        violations.append("moe_shared_expert_overlap must be False in v1")

    # 7. Training MLP sequence chunking boundary.
    if config.mlp_chunks_for_training != 1:
        violations.append(
            f"mlp_chunks_for_training must be 1 in v1, got {config.mlp_chunks_for_training}"
        )

    # 8. CUDA graph boundary.
    if config.cuda_graph_impl != "none":
        violations.append(
            f"cuda_graph_impl must be 'none' in v1, got {config.cuda_graph_impl!r}"
        )
    if bool(getattr(config, "enable_cuda_graph", False)):
        violations.append("enable_cuda_graph must be False in v1")
    if bool(getattr(config, "external_cuda_graph", False)):
        violations.append("external_cuda_graph must be False in v1")

    # 9. Per-layer dispatcher type, runtime ETP, and static 1-to-1 contiguous placement.
    for layer in moe_layers:
        block_name = "mtp" if getattr(layer, "is_mtp_layer", False) else "decoder"
        layer_tag = f"block={block_name}, layer_id={layer.layer_number}"
        dispatcher = layer.token_dispatcher
        if not isinstance(dispatcher, MoEAlltoAllTokenDispatcher):
            violations.append(
                f"MoELayer ({layer_tag}) must use MoEAlltoAllTokenDispatcher, "
                f"got {type(dispatcher).__name__}"
            )
            continue

        if dispatcher.tp_size != 1:
            violations.append(
                f"MoELayer ({layer_tag}) dispatcher expt_tp size must be 1 in v1, "
                f"got {dispatcher.tp_size}"
            )

        layer_ep_size = dispatcher.ep_size
        layer_ep_rank = dispatcher.ep_rank
        if ep_group is not None and layer_ep_size != runtime_ep_size:
            violations.append(
                f"MoELayer ({layer_tag}) ep_size ({layer_ep_size}) disagrees with "
                f"pg_collection.ep size ({runtime_ep_size})"
            )
        if ep_group is not None and layer_ep_rank != runtime_ep_rank:
            violations.append(
                f"MoELayer ({layer_tag}) ep_rank ({layer_ep_rank}) disagrees with "
                f"pg_collection.ep rank ({runtime_ep_rank})"
            )

        layer_num_experts = layer.config.num_moe_experts
        if layer_num_experts is None or layer_num_experts % layer_ep_size != 0:
            violations.append(
                f"MoELayer ({layer_tag}) num_moe_experts ({layer_num_experts}) must be "
                f"divisible by ep_size ({layer_ep_size})"
            )
            continue

        expected_num_local = layer_num_experts // layer_ep_size
        expected_indices = list(
            range(layer_ep_rank * expected_num_local, (layer_ep_rank + 1) * expected_num_local)
        )
        if layer.num_local_experts != expected_num_local:
            violations.append(
                f"MoELayer ({layer_tag}) num_local_experts ({layer.num_local_experts}) "
                f"does not match static 1-to-1 placement ({expected_num_local})"
            )
        if list(layer.local_expert_indices) != expected_indices:
            violations.append(
                f"MoELayer ({layer_tag}) local_expert_indices ({list(layer.local_expert_indices)}) "
                f"must equal contiguous static range {expected_indices}"
            )
        if list(dispatcher.local_expert_indices) != expected_indices:
            violations.append(
                f"MoELayer ({layer_tag}) dispatcher local_expert_indices "
                f"({list(dispatcher.local_expert_indices)}) must equal {expected_indices}"
            )

    if violations:
        formatted = "\n".join(f"  - {item}" for item in violations)
        raise MoEMonitorUnsupportedConfigError(
            f"MoE monitor v1 cannot be enabled because {len(violations)} constraint(s) "
            f"were violated:\n{formatted}"
        )


def validate_runtime_packed_seq_params(packed_seq_params: PackedSeqParams | None) -> None:
    """Defensively reject packed sequence inputs (THD layout) at runtime.

    Args:
        packed_seq_params: Runtime ``PackedSeqParams`` passed to ``GPTModel`` or
            ``TransformerLayer``.

    Raises:
        MoEMonitorUnsupportedConfigError: If ``packed_seq_params`` is not ``None``.
    """
    if packed_seq_params is not None:
        qkv_format = getattr(packed_seq_params, "qkv_format", "unknown")
        raise MoEMonitorUnsupportedConfigError(
            f"MoE monitor v1 only supports fixed-length BSHD/SBHD batches without sample "
            f"packing (packed_seq_params must be None, got qkv_format={qkv_format!r})."
        )
