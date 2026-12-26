# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Fail-fast v1 boundary guardrails for MoE performance monitoring."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch

from megatron.core import parallel_state, utils
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer.moe.monitor.config import (
    MoEMonitorConfig,
    resolve_moe_monitor_config,
)

if TYPE_CHECKING:
    from megatron.core.transformer.transformer_config import TransformerConfig


class MoEMonitorValidationError(ValueError):
    """Raised when a model, parallel topology, or config violates MoE Monitor v1 boundaries."""

    def __init__(self, violations: list[str] | tuple[str, ...]) -> None:
        self.violations: tuple[str, ...] = tuple(violations)
        bullets = "\n".join(f"  {idx}. {msg}" for idx, msg in enumerate(self.violations, start=1))
        super().__init__(
            f"MoE Monitor v1 guardrail validation failed with {len(self.violations)} "
            f"violation(s):\n{bullets}"
        )


@dataclass(frozen=True)
class ResolvedParallelInfo:
    """Validated parallelism degrees persisted into ``run_meta.json`` ``parallel`` section."""

    world_size: int
    tp_size: int
    pp_size: int
    vpp_size: int
    cp_size: int
    dp_size: int
    ep_size: int
    etp_size: int
    edp_size: int

    def to_dict(self) -> dict[str, int]:
        """Serialize to the exact ``run_meta.json`` ``parallel`` dictionary schema."""
        return {
            "world_size": self.world_size,
            "tp_size": self.tp_size,
            "pp_size": self.pp_size,
            "vpp_size": self.vpp_size,
            "cp_size": self.cp_size,
            "dp_size": self.dp_size,
            "ep_size": self.ep_size,
            "etp_size": self.etp_size,
            "edp_size": self.edp_size,
        }


def get_pg_size_safe(group: Any) -> int:
    """Return process group size, supporting both real ProcessGroups and test doubles."""
    if group is None:
        return 1
    if isinstance(group, torch.distributed.ProcessGroup):
        return utils.get_pg_size(group)
    return int(group.size())


def get_pg_rank_safe(group: Any) -> int:
    """Return process group rank, supporting both real ProcessGroups and test doubles."""
    if group is None:
        return 0
    if isinstance(group, torch.distributed.ProcessGroup):
        return utils.get_pg_rank(group)
    return int(group.rank())


def _safe_mpu_group(getter: Any, **kwargs: Any) -> torch.distributed.ProcessGroup | None:
    if not torch.distributed.is_initialized():
        return None
    try:
        return getter(**kwargs)
    except (AssertionError, RuntimeError):
        return None


def get_effective_pg_collection(
    pg_collection: ProcessGroupCollection | None = None,
) -> ProcessGroupCollection | None:
    """Return ``pg_collection`` or build one from ``parallel_state`` when initialized."""
    if pg_collection is not None:
        return pg_collection
    if not torch.distributed.is_initialized():
        return None
    try:
        if parallel_state.model_parallel_is_initialized():
            return ProcessGroupCollection.use_mpu_process_groups(
                required_pgs=["tp", "pp", "cp", "dp", "ep", "expt_tp", "expt_dp", "tp_ep"]
            )
    except (AssertionError, RuntimeError):
        return None
    return None


def get_pg_from_collection(
    pg_collection: ProcessGroupCollection | None,
    attr_name: str,
) -> tuple[bool, torch.distributed.ProcessGroup | None]:
    """Safely look up a process group attribute on ``pg_collection`` or MPU fallback.

    Returns:
        Tuple ``(found, group)`` where ``found`` indicates whether a non-None
        process group was resolved.
    """
    if pg_collection is not None and hasattr(pg_collection, attr_name):
        pg = getattr(pg_collection, attr_name)
        if pg is not None:
            return True, pg

    fallback_map = {
        "tp": (parallel_state.get_tensor_model_parallel_group, {"check_initialized": False}),
        "pp": (parallel_state.get_pipeline_model_parallel_group, {"check_initialized": False}),
        "cp": (parallel_state.get_context_parallel_group, {"check_initialized": False}),
        "dp": (parallel_state.get_data_parallel_group, {"with_context_parallel": False}),
        "ep": (parallel_state.get_expert_model_parallel_group, {"check_initialized": False}),
        "expt_tp": (
            parallel_state.get_expert_tensor_parallel_group,
            {"check_initialized": False},
        ),
        "expt_dp": (
            parallel_state.get_expert_data_parallel_group,
            {"check_initialized": False},
        ),
        "tp_ep": (
            parallel_state.get_expert_tensor_and_model_parallel_group,
            {"check_initialized": False},
        ),
    }
    if attr_name in fallback_map:
        getter, kwargs = fallback_map[attr_name]
        pg = _safe_mpu_group(getter, **kwargs)
        if pg is not None:
            return True, pg

    return False, None


def resolve_effective_etp_size(config: TransformerConfig) -> int:
    """Resolve effective ETP degree matching ``ModelParallelConfig.__post_init__``.

    In Megatron-Core (``model_parallel_config.py:419-420``),
    ``expert_tensor_parallel_size=None`` falls back to
    ``tensor_model_parallel_size``.
    """
    raw_etp = getattr(config, "expert_tensor_parallel_size", None)
    if raw_etp is None:
        return int(getattr(config, "tensor_model_parallel_size", 1))
    return int(raw_etp)


def validate_v1_config_guardrails(
    config: TransformerConfig,
    monitor_config: MoEMonitorConfig | None = None,
    *,
    check_output_dir: bool = False,
    world_size: int | None = None,
    raise_on_error: bool = True,
) -> list[str]:
    """Validate static ``TransformerConfig`` and ``MoEMonitorConfig`` v1 boundaries.

    Collects all violated v1 assumptions rather than stopping at the first failure.

    Args:
        config: Model ``TransformerConfig`` (or subclass such as Bridge
            ``GPTModelProvider``).
        monitor_config: Optional explicit ``MoEMonitorConfig`` override. When
            ``None``, resolves ``config.moe_monitor``.
        check_output_dir: When ``True`` and monitoring is enabled, enforces
            ``monitor_config.finalize()`` (requiring ``output_dir`` and validating
            ``storage_format`` backend availability).
        world_size: Optional known distributed world size. When provided, also
            checks ``EDP == 1`` and ``EP == DP * CP * TP``.
        raise_on_error: If ``True``, raises :class:`MoEMonitorValidationError`
            when one or more violations are detected.

    Returns:
        List of human-readable violation strings (empty when valid).

    Raises:
        MoEMonitorValidationError: When ``raise_on_error=True`` and violations exist.
    """
    violations: list[str] = []
    effective_monitor_cfg = (
        monitor_config if monitor_config is not None else resolve_moe_monitor_config(config)
    )

    if effective_monitor_cfg is not None:
        try:
            if check_output_dir and effective_monitor_cfg.enabled:
                effective_monitor_cfg.finalize()
            else:
                effective_monitor_cfg._validate_fields()
        except (ValueError, ImportError) as exc:
            violations.append(str(exc))

    # 1. Basic MoE model structure
    num_layers = getattr(config, "num_layers", None)
    if isinstance(num_layers, bool) or not isinstance(num_layers, int) or num_layers < 1:
        violations.append(f"v1 requires num_layers >= 1, got num_layers={num_layers!r}.")

    num_experts = getattr(config, "num_moe_experts", None)
    if isinstance(num_experts, bool) or not isinstance(num_experts, int) or num_experts < 1:
        violations.append(
            f"v1 requires an MoE model with num_moe_experts >= 1, got "
            f"num_moe_experts={num_experts!r}."
        )

    router_topk = getattr(config, "moe_router_topk", None)
    if isinstance(router_topk, bool) or not isinstance(router_topk, int) or router_topk < 1:
        violations.append(
            f"v1 requires moe_router_topk >= 1, got moe_router_topk={router_topk!r}."
        )
    elif (
        isinstance(num_experts, int)
        and not isinstance(num_experts, bool)
        and num_experts >= 1
        and router_topk > num_experts
    ):
        violations.append(
            f"moe_router_topk ({router_topk}) exceeds num_moe_experts ({num_experts})."
        )

    # 2. Token dispatcher boundary (standard alltoall only)
    dispatcher_type = getattr(config, "moe_token_dispatcher_type", None)
    if dispatcher_type != "alltoall":
        violations.append(
            f"v1 only supports moe_token_dispatcher_type='alltoall' "
            f"(MoEAlltoAllTokenDispatcher), got {dispatcher_type!r}."
        )
    if bool(getattr(config, "moe_enable_deepep", False)):
        violations.append("v1 does not support moe_enable_deepep=True (flex/DeepEP path).")

    # 3. CUDA Graph boundary (including deprecated migration flags)
    cuda_graph_impl = getattr(config, "cuda_graph_impl", "none")
    enable_cuda_graph = bool(getattr(config, "enable_cuda_graph", False))
    external_cuda_graph = bool(getattr(config, "external_cuda_graph", False))
    if cuda_graph_impl != "none" or enable_cuda_graph or external_cuda_graph:
        violations.append(
            f"v1 requires cuda_graph_impl='none' with deprecated CUDA graph flags disabled, got "
            f"cuda_graph_impl={cuda_graph_impl!r}, enable_cuda_graph={enable_cuda_graph}, "
            f"external_cuda_graph={external_cuda_graph}."
        )

    # 4. Dropless boundary (no token dropping, no capacity padding, no rank budget dropping)
    capacity_factor = getattr(config, "moe_expert_capacity_factor", None)
    if capacity_factor is not None:
        violations.append(
            f"v1 requires dropless training (moe_expert_capacity_factor=None), got "
            f"{capacity_factor!r}."
        )
    if bool(getattr(config, "moe_pad_expert_input_to_capacity", False)):
        violations.append(
            "v1 requires moe_pad_expert_input_to_capacity=False (no capacity padding)."
        )
    if bool(getattr(config, "moe_token_dropping", False)):
        violations.append("v1 requires moe_token_dropping=False.")
    rank_capacity_factor = getattr(config, "moe_expert_rank_capacity_factor", None)
    if rank_capacity_factor is not None:
        violations.append(
            f"v1 requires moe_expert_rank_capacity_factor=None, got {rank_capacity_factor!r}."
        )

    # 5. Quantization alignment padding boundary (including deprecated fp8 alias)
    pad_quant = bool(getattr(config, "moe_router_padding_for_quantization", False))
    pad_fp8 = bool(getattr(config, "moe_router_padding_for_fp8", False))
    if pad_quant or pad_fp8:
        violations.append(
            f"v1 requires quantization router padding disabled "
            f"(moe_router_padding_for_quantization=False and moe_router_padding_for_fp8=False), "
            f"got moe_router_padding_for_quantization={pad_quant}, "
            f"moe_router_padding_for_fp8={pad_fp8}."
        )

    # 6. EP / shared-expert comm-compute overlap boundary
    overlap_ep = bool(getattr(config, "overlap_moe_expert_parallel_comm", False))
    if overlap_ep:
        violations.append("v1 requires overlap_moe_expert_parallel_comm=False.")
    overlap_shared = bool(getattr(config, "moe_shared_expert_overlap", False))
    if overlap_shared:
        violations.append("v1 requires moe_shared_expert_overlap=False.")

    # 7. Parallel topology boundary (ETP = 1; static equal contiguous placement; optional EDP = 1)
    tp_size = int(getattr(config, "tensor_model_parallel_size", 1))
    pp_size = int(getattr(config, "pipeline_model_parallel_size", 1))
    cp_size = int(getattr(config, "context_parallel_size", 1))
    ep_size = int(getattr(config, "expert_model_parallel_size", 1))
    raw_etp = getattr(config, "expert_tensor_parallel_size", None)
    effective_etp = resolve_effective_etp_size(config)

    if effective_etp != 1:
        fallback_note = (
            f" (expert_tensor_parallel_size=None falls back to tensor_model_parallel_size={tp_size})"
            if raw_etp is None
            else ""
        )
        violations.append(
            f"v1 requires ETP=1 (expert_tensor_parallel_size=1), got effective ETP={effective_etp}"
            f"{fallback_note}."
        )

    if (
        isinstance(num_experts, int)
        and not isinstance(num_experts, bool)
        and num_experts >= 1
        and ep_size >= 1
        and num_experts % ep_size != 0
    ):
        violations.append(
            f"v1 static 1-to-1 contiguous placement requires num_moe_experts ({num_experts}) "
            f"to be divisible by expert_model_parallel_size ({ep_size})."
        )

    if world_size is not None:
        if isinstance(world_size, bool) or not isinstance(world_size, int) or world_size < 1:
            violations.append(f"world_size must be an integer >= 1, got {world_size!r}.")
        else:
            model_parallel_span = tp_size * pp_size * cp_size
            if world_size % model_parallel_span != 0:
                violations.append(
                    f"world_size ({world_size}) is not divisible by TP*PP*CP "
                    f"({tp_size}*{pp_size}*{cp_size}={model_parallel_span})."
                )
            else:
                dp_size = world_size // model_parallel_span
                if effective_etp == 1 and world_size != pp_size * ep_size:
                    inferred_edp = (
                        world_size // (pp_size * ep_size)
                        if world_size % (pp_size * ep_size) == 0
                        else None
                    )
                    edp_detail = f" (inferred EDP={inferred_edp})" if inferred_edp else ""
                    violations.append(
                        f"v1 requires EDP=1 (world_size == PP * EP), got world_size={world_size}, "
                        f"PP={pp_size}, EP={ep_size}{edp_detail}."
                    )
                if effective_etp == 1 and ep_size != dp_size * cp_size * tp_size:
                    violations.append(
                        f"v1 requires EP == DP * CP * TP under ETP=1, EDP=1; got EP={ep_size}, "
                        f"DP={dp_size}, CP={cp_size}, TP={tp_size} "
                        f"(DP*CP*TP={dp_size * cp_size * tp_size})."
                    )

    if violations and raise_on_error:
        raise MoEMonitorValidationError(violations)
    return violations


def validate_v1_runtime_guardrails(
    config: TransformerConfig,
    *,
    monitor_config: MoEMonitorConfig | None = None,
    pg_collection: ProcessGroupCollection | None = None,
    model: Any | None = None,
    world_size: int | None = None,
) -> ResolvedParallelInfo:
    """Validate both static config and live distributed/model v1 invariants at startup.

    Checks:
    - All static config guardrails (:func:`validate_v1_config_guardrails`), including
      ``monitor_config.finalize()`` when enabled;
    - Live ``ProcessGroupCollection`` sizes (``expt_tp.size() == 1``,
      ``expt_dp.size() == 1``, ``ep.size() == config.expert_model_parallel_size``,
      ``tp_ep.size() == ep.size()``, ``ep == dp * cp * tp``, ``world_size == pp * ep``);
    - Optional ``virtual_node_map`` rank coverage against live ``world_size``;
    - Optional model-level MoE layer checks (``MoEAlltoAllTokenDispatcher``,
      dispatcher ``tp_size == 1``, valid 1-based ``layer_number``, static 1-to-1
      contiguous ``local_expert_indices``).

    Args:
        config: Model ``TransformerConfig``.
        monitor_config: Optional explicit ``MoEMonitorConfig``. Defaults to
            ``config.moe_monitor``.
        pg_collection: Optional live ``ProcessGroupCollection``. When ``None``,
            falls back to initialized ``parallel_state`` groups if available.
        model: Optional model module or list of VPP model chunks to validate.
        world_size: Optional explicit world size override (used in non-distributed
            unit tests). Defaults to ``torch.distributed.get_world_size()`` when
            initialized, else ``1``.

    Returns:
        :class:`ResolvedParallelInfo` verified against live process groups.

    Raises:
        MoEMonitorValidationError: If any config, process-group, or model guardrail fails.
    """
    effective_monitor_cfg = (
        monitor_config if monitor_config is not None else resolve_moe_monitor_config(config)
    )
    effective_pg = get_effective_pg_collection(pg_collection)

    if world_size is not None:
        actual_world_size = world_size
    elif torch.distributed.is_initialized():
        actual_world_size = torch.distributed.get_world_size()
    else:
        actual_world_size = 1

    violations = validate_v1_config_guardrails(
        config,
        monitor_config=effective_monitor_cfg,
        check_output_dir=True,
        world_size=None,
        raise_on_error=False,
    )

    cfg_tp = int(getattr(config, "tensor_model_parallel_size", 1))
    cfg_pp = int(getattr(config, "pipeline_model_parallel_size", 1))
    cfg_cp = int(getattr(config, "context_parallel_size", 1))
    cfg_ep = int(getattr(config, "expert_model_parallel_size", 1))
    cfg_vpp = int(getattr(config, "virtual_pipeline_model_parallel_size", None) or 1)

    has_tp, pg_tp = get_pg_from_collection(effective_pg, "tp")
    has_pp, pg_pp = get_pg_from_collection(effective_pg, "pp")
    has_cp, pg_cp = get_pg_from_collection(effective_pg, "cp")
    has_dp, pg_dp = get_pg_from_collection(effective_pg, "dp")
    has_ep, pg_ep = get_pg_from_collection(effective_pg, "ep")
    has_etp, pg_etp = get_pg_from_collection(effective_pg, "expt_tp")
    has_edp, pg_edp = get_pg_from_collection(effective_pg, "expt_dp")
    has_tp_ep, pg_tp_ep = get_pg_from_collection(effective_pg, "tp_ep")

    tp_size = get_pg_size_safe(pg_tp) if has_tp else cfg_tp
    pp_size = get_pg_size_safe(pg_pp) if has_pp else cfg_pp
    cp_size = get_pg_size_safe(pg_cp) if has_cp else cfg_cp
    ep_size = get_pg_size_safe(pg_ep) if has_ep else cfg_ep
    etp_size = get_pg_size_safe(pg_etp) if has_etp else resolve_effective_etp_size(config)

    if has_tp and tp_size != cfg_tp:
        violations.append(
            f"Runtime pg_collection.tp size ({tp_size}) does not match "
            f"config.tensor_model_parallel_size ({cfg_tp})."
        )
    if has_pp and pp_size != cfg_pp:
        violations.append(
            f"Runtime pg_collection.pp size ({pp_size}) does not match "
            f"config.pipeline_model_parallel_size ({cfg_pp})."
        )
    if has_cp and cp_size != cfg_cp:
        violations.append(
            f"Runtime pg_collection.cp size ({cp_size}) does not match "
            f"config.context_parallel_size ({cfg_cp})."
        )
    if has_ep and ep_size != cfg_ep:
        violations.append(
            f"Runtime pg_collection.ep size ({ep_size}) does not match "
            f"config.expert_model_parallel_size ({cfg_ep})."
        )

    if etp_size != 1:
        violations.append(
            f"v1 requires runtime ETP=1 (pg_collection.expt_tp.size() == 1), got ETP={etp_size}."
        )

    if has_tp_ep:
        tp_ep_size = get_pg_size_safe(pg_tp_ep)
        if tp_ep_size != ep_size:
            violations.append(
                f"v1 requires pg_collection.tp_ep.size() ({tp_ep_size}) == ep_size ({ep_size}) "
                f"under ETP=1."
            )

    if has_edp:
        edp_size = get_pg_size_safe(pg_edp)
    elif actual_world_size % (pp_size * ep_size * max(etp_size, 1)) == 0:
        edp_size = actual_world_size // (pp_size * ep_size * max(etp_size, 1))
    else:
        edp_size = -1

    if edp_size != 1:
        violations.append(
            f"v1 requires runtime EDP=1 (pg_collection.expt_dp.size() == 1), got EDP={edp_size} "
            f"(world_size={actual_world_size}, PP={pp_size}, EP={ep_size}, ETP={etp_size})."
        )

    model_parallel_span = tp_size * pp_size * cp_size
    if has_dp:
        dp_size = get_pg_size_safe(pg_dp)
    elif actual_world_size % model_parallel_span == 0:
        dp_size = actual_world_size // model_parallel_span
    else:
        dp_size = -1
        violations.append(
            f"Runtime world_size ({actual_world_size}) is not divisible by TP*PP*CP "
            f"({tp_size}*{pp_size}*{cp_size}={model_parallel_span})."
        )

    if dp_size >= 1 and ep_size != dp_size * cp_size * tp_size:
        violations.append(
            f"v1 requires EP == DP * CP * TP under ETP=1, EDP=1; got EP={ep_size}, "
            f"DP={dp_size}, CP={cp_size}, TP={tp_size} (DP*CP*TP={dp_size * cp_size * tp_size})."
        )

    if actual_world_size != pp_size * ep_size:
        violations.append(
            f"v1 requires world_size == PP * EP under ETP=1, EDP=1; got "
            f"world_size={actual_world_size}, PP={pp_size}, EP={ep_size}."
        )

    # Check VPP consistency against parallel_state if initialized
    if torch.distributed.is_initialized():
        try:
            mpu_vpp = parallel_state.get_virtual_pipeline_model_parallel_world_size()
        except (AssertionError, RuntimeError):
            mpu_vpp = None
        if mpu_vpp is not None and int(mpu_vpp) != cfg_vpp:
            violations.append(
                f"Runtime virtual_pipeline_model_parallel_size ({mpu_vpp}) does not match "
                f"config ({cfg_vpp})."
            )

    # Check virtual_node_map completeness against actual_world_size
    if effective_monitor_cfg is not None and effective_monitor_cfg.virtual_node_map is not None:
        expected_ranks = set(range(actual_world_size))
        provided_ranks = set(effective_monitor_cfg.virtual_node_map.keys())
        if provided_ranks != expected_ranks:
            missing = sorted(expected_ranks - provided_ranks)
            extra = sorted(provided_ranks - expected_ranks)
            violations.append(
                f"MoEMonitorConfig.virtual_node_map keys must exactly cover global ranks "
                f"0..{actual_world_size - 1}; missing={missing}, unexpected={extra}."
            )

    # Optional model-level runtime guardrails (dispatcher type + static contiguous placement)
    if model is not None:
        include_mtp = effective_monitor_cfg.include_mtp if effective_monitor_cfg is not None else False
        violations.extend(
            _validate_model_moe_layers(
                model,
                expected_ep_size=ep_size,
                expected_ep_rank=get_pg_rank_safe(pg_ep) if has_ep else 0,
                include_mtp=include_mtp,
            )
        )

    if violations:
        raise MoEMonitorValidationError(violations)

    return ResolvedParallelInfo(
        world_size=actual_world_size,
        tp_size=tp_size,
        pp_size=pp_size,
        vpp_size=cfg_vpp,
        cp_size=cp_size,
        dp_size=dp_size,
        ep_size=ep_size,
        etp_size=etp_size,
        edp_size=edp_size,
    )


def _validate_model_moe_layers(
    model: Any,
    *,
    expected_ep_size: int,
    expected_ep_rank: int,
    include_mtp: bool,
) -> list[str]:
    from megatron.core.transformer.moe.moe_layer import BaseMoELayer
    from megatron.core.transformer.moe.token_dispatcher import MoEAlltoAllTokenDispatcher

    violations: list[str] = []
    unwrapped = utils.unwrap_model(model)
    chunks = unwrapped if isinstance(unwrapped, list) else [unwrapped]

    seen_keys: set[tuple[str, int]] = set()
    for chunk_idx, chunk in enumerate(chunks):
        if not isinstance(chunk, torch.nn.Module):
            violations.append(
                f"Model chunk {chunk_idx} is not a torch.nn.Module (got {type(chunk).__name__})."
            )
            continue
        for mod_name, module in chunk.named_modules():
            if not isinstance(module, BaseMoELayer):
                continue
            is_mtp = bool(getattr(module, "is_mtp_layer", False))
            if is_mtp and not include_mtp:
                continue
            block = "mtp" if is_mtp else "decoder"
            layer_id = getattr(module, "layer_number", None)
            if isinstance(layer_id, bool) or not isinstance(layer_id, int) or layer_id < 1:
                violations.append(
                    f"MoE module '{mod_name}' (block={block!r}) has invalid layer_number="
                    f"{layer_id!r}; expected positive 1-based integer."
                )
            else:
                key = (block, layer_id)
                if key in seen_keys:
                    violations.append(
                        f"Duplicate local MoE layer key {key} encountered at module '{mod_name}'."
                    )
                seen_keys.add(key)

            dispatcher = getattr(module, "token_dispatcher", None)
            if not isinstance(dispatcher, MoEAlltoAllTokenDispatcher):
                violations.append(
                    f"MoE module '{mod_name}' uses token_dispatcher "
                    f"{type(dispatcher).__name__}; v1 requires MoEAlltoAllTokenDispatcher."
                )
            else:
                disp_tp_size = int(getattr(dispatcher, "tp_size", 1))
                if disp_tp_size != 1:
                    violations.append(
                        f"MoE module '{mod_name}' dispatcher has tp_size (ETP)={disp_tp_size}; "
                        f"v1 requires ETP=1."
                    )
                disp_ep_size = int(getattr(dispatcher, "ep_size", 1))
                if disp_ep_size != expected_ep_size:
                    violations.append(
                        f"MoE module '{mod_name}' dispatcher has ep_size={disp_ep_size}, "
                        f"expected {expected_ep_size}."
                    )

            layer_ep_size = get_pg_size_safe(getattr(module, "ep_group", None))
            layer_ep_rank = get_pg_rank_safe(getattr(module, "ep_group", None))
            if layer_ep_size != expected_ep_size:
                violations.append(
                    f"MoE module '{mod_name}' ep_group size ({layer_ep_size}) does not match "
                    f"expected ep_size ({expected_ep_size})."
                )
            if layer_ep_rank != expected_ep_rank:
                violations.append(
                    f"MoE module '{mod_name}' ep_group rank ({layer_ep_rank}) does not match "
                    f"expected ep_rank ({expected_ep_rank})."
                )

            num_experts = getattr(module.config, "num_moe_experts", None)
            local_indices = list(getattr(module, "local_expert_indices", []))
            if (
                isinstance(num_experts, int)
                and not isinstance(num_experts, bool)
                and num_experts >= 1
                and expected_ep_size >= 1
                and num_experts % expected_ep_size == 0
            ):
                num_local = num_experts // expected_ep_size
                expected_local = list(
                    range(expected_ep_rank * num_local, (expected_ep_rank + 1) * num_local)
                )
                if local_indices != expected_local:
                    violations.append(
                        f"MoE module '{mod_name}' violates v1 static 1-to-1 contiguous expert "
                        f"placement: local_expert_indices={local_indices}, expected "
                        f"{expected_local} on ep_rank={expected_ep_rank}."
                    )

    return violations
