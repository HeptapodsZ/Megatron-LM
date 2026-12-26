# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Static MoE layer scanning, torchrun node topology discovery, and run_meta.json generation."""

from __future__ import annotations

import json
import os
import socket
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterator, Mapping

import torch

from megatron.core import utils
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer.moe.monitor.config import (
    RUN_META_FILENAME,
    SCHEMA_VERSION,
    VALID_BLOCKS,
    MoEMonitorConfig,
    resolve_moe_monitor_config,
)
from megatron.core.transformer.moe.monitor.validation import (
    MoEMonitorValidationError,
    ResolvedParallelInfo,
    get_effective_pg_collection,
    get_pg_from_collection,
    get_pg_rank_safe,
    get_pg_size_safe,
    validate_v1_runtime_guardrails,
)

if TYPE_CHECKING:
    from megatron.core.transformer.moe.moe_layer import BaseMoELayer
    from megatron.core.transformer.transformer_config import TransformerConfig


@dataclass(frozen=True)
class LocalMoELayerInfo:
    """Static metadata for a single MoE layer discovered on the local rank."""

    block: str
    layer_id: int
    pp_rank: int
    vp_stage: int
    num_experts: int
    router_topk: int
    local_expert_indices: tuple[int, ...]
    expert_to_ep_rank: tuple[int, ...]
    module_name: str

    @property
    def key(self) -> tuple[str, int]:
        """Globally unique ``(block, layer_id)`` key."""
        return (self.block, self.layer_id)

    def to_transport_dict(self) -> dict[str, Any]:
        """Serialize into a plain dict safe for ``torch.distributed.all_gather_object``."""
        return {
            "block": self.block,
            "layer_id": self.layer_id,
            "pp_rank": self.pp_rank,
            "vp_stage": self.vp_stage,
            "num_experts": self.num_experts,
            "router_topk": self.router_topk,
            "local_expert_indices": list(self.local_expert_indices),
            "module_name": self.module_name,
        }


@dataclass(frozen=True)
class LocalModelScanResult:
    """Result of scanning all model chunks on the local rank."""

    pp_rank: int
    ep_rank: int
    ep_size: int
    layers: tuple[LocalMoELayerInfo, ...]
    layer_modules: dict[tuple[str, int], BaseMoELayer] = field(repr=False, compare=False)


@dataclass(frozen=True)
class MoELayerMetadata:
    """Global static metadata for a single MoE layer persisted in ``run_meta.json``."""

    block: str
    layer_id: int
    pp_rank: int
    vp_stage: int
    num_experts: int
    router_topk: int
    expert_to_ep_rank: tuple[int, ...]

    @property
    def key(self) -> tuple[str, int]:
        """Globally unique ``(block, layer_id)`` key."""
        return (self.block, self.layer_id)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to the exact ``run_meta.json`` ``moe_layers[]`` dictionary schema."""
        return {
            "block": self.block,
            "layer_id": self.layer_id,
            "pp_rank": self.pp_rank,
            "vp_stage": self.vp_stage,
            "num_experts": self.num_experts,
            "router_topk": self.router_topk,
            "expert_to_ep_rank": list(self.expert_to_ep_rank),
        }


@dataclass(frozen=True)
class PPStageMetadata:
    """Static ownership of MoE layers by a pipeline-parallel stage."""

    pp_rank: int
    writer_global_rank: int
    moe_layer_keys: tuple[tuple[str, int], ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize to the exact ``run_meta.json`` ``pp_stages[]`` dictionary schema."""
        return {
            "pp_rank": self.pp_rank,
            "writer_global_rank": self.writer_global_rank,
            "moe_layer_keys": [[block, layer_id] for block, layer_id in self.moe_layer_keys],
        }


@dataclass(frozen=True)
class EPTopologyEntry:
    """Static mapping from ``(pp_rank, ep_group_id, ep_rank)`` to physical rank and node."""

    pp_rank: int
    ep_group_id: int
    ep_rank: int
    global_rank: int
    local_rank: int
    node_id: int
    hostname: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize to the exact ``run_meta.json`` ``ep_topology[]`` dictionary schema."""
        return {
            "pp_rank": self.pp_rank,
            "ep_group_id": self.ep_group_id,
            "ep_rank": self.ep_rank,
            "global_rank": self.global_rank,
            "local_rank": self.local_rank,
            "node_id": self.node_id,
            "hostname": self.hostname,
        }


@dataclass(frozen=True)
class RunMetadata:
    """Complete v1 static run metadata persisted once at startup as ``run_meta.json``.

    The serialized JSON strictly matches ``moe_monitor_offline.schema.RunMeta``.
    """

    schema_version: str
    created_at: str
    run_id: str | None
    monitor_config: dict[str, Any]
    model: dict[str, Any]
    parallel: ResolvedParallelInfo
    moe_layers: tuple[MoELayerMetadata, ...]
    pp_stages: tuple[PPStageMetadata, ...]
    ep_topology: tuple[EPTopologyEntry, ...]
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to the exact v1 ``run_meta.json`` root object."""
        payload: dict[str, Any] = {
            "schema_version": self.schema_version,
            "created_at": self.created_at,
            "run_id": self.run_id,
            "monitor_config": dict(self.monitor_config),
            "model": dict(self.model),
            "parallel": self.parallel.to_dict(),
            "moe_layers": [layer.to_dict() for layer in self.moe_layers],
            "pp_stages": [stage.to_dict() for stage in self.pp_stages],
            "ep_topology": [entry.to_dict() for entry in self.ep_topology],
        }
        if self.extra:
            payload["extra"] = dict(self.extra)
        return payload

    def write_json(self, output_path: Path | str) -> Path:
        """Atomically write ``run_meta.json`` with UTF-8 encoding, Unix LF, and strict JSON.

        Args:
            output_path: Either the target ``run_meta.json`` file path or the run
                output directory (in which case ``run_meta.json`` is appended).

        Returns:
            Resolved path to the written ``run_meta.json`` file.
        """
        target = Path(output_path)
        if target.suffix != ".json":
            target = target / RUN_META_FILENAME
        target.parent.mkdir(parents=True, exist_ok=True)
        serialized = json.dumps(self.to_dict(), indent=2, sort_keys=False, allow_nan=False) + "\n"
        tmp_path = target.parent / f".{target.name}.tmp.{os.getpid()}"
        with open(tmp_path, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(serialized)
        os.replace(tmp_path, target)
        return target

    def get_ep_rank_to_node_id(self, pp_rank: int, ep_group_id: int = 0) -> tuple[int, ...]:
        """Return dense ``ep_rank -> node_id`` tuple for a given ``(pp_rank, ep_group_id)``."""
        entries = sorted(
            (e for e in self.ep_topology if e.pp_rank == pp_rank and e.ep_group_id == ep_group_id),
            key=lambda e: e.ep_rank,
        )
        if not entries:
            raise KeyError(f"Unknown EP group (pp_rank={pp_rank}, ep_group_id={ep_group_id}).")
        return tuple(e.node_id for e in entries)

    def get_stage(self, pp_rank: int) -> PPStageMetadata:
        """Return :class:`PPStageMetadata` for ``pp_rank``."""
        for stage in self.pp_stages:
            if stage.pp_rank == pp_rank:
                return stage
        raise KeyError(f"Unknown pp_rank={pp_rank} in RunMetadata.")

    def is_writer_rank(self, global_rank: int) -> bool:
        """Return True if ``global_rank`` is the ``ep_rank == 0`` writer for a non-empty PP stage."""
        return any(
            stage.writer_global_rank == global_rank and len(stage.moe_layer_keys) > 0
            for stage in self.pp_stages
        )


def _iter_modules_with_vp_stage(
    root: torch.nn.Module,
    *,
    default_vp_stage: int,
) -> Iterator[tuple[str, torch.nn.Module, int]]:
    """Depth-first walk yielding ``(module_name, module, effective_vp_stage)``.

    Megatron-Core stores ``vp_stage`` on enclosing ``GPTModel``, ``TransformerBlock``,
    and ``MultiTokenPredictionLayer`` instances rather than on ``MoELayer`` itself.
    This walk propagates any enclosing integer ``vp_stage`` down to child modules and
    falls back to ``default_vp_stage`` (typically the chunk index) when unset.
    """
    visited: set[int] = set()

    def _walk(
        module: torch.nn.Module,
        prefix: str,
        inherited_vp: int | None,
    ) -> Iterator[tuple[str, torch.nn.Module, int]]:
        mod_id = id(module)
        if mod_id in visited:
            return
        visited.add(mod_id)

        own_vp = getattr(module, "vp_stage", None)
        if isinstance(own_vp, int) and not isinstance(own_vp, bool) and own_vp >= 0:
            current_vp: int | None = own_vp
        else:
            current_vp = inherited_vp

        effective_vp = current_vp if current_vp is not None else default_vp_stage
        yield prefix, module, effective_vp

        for child_name, child in module.named_children():
            if child is None:
                continue
            full_name = f"{prefix}.{child_name}" if prefix else child_name
            yield from _walk(child, full_name, current_vp)

    yield from _walk(root, "", None)


def scan_local_moe_layers(
    model: torch.nn.Module | list[torch.nn.Module],
    *,
    pg_collection: ProcessGroupCollection | None = None,
    include_mtp: bool = False,
) -> LocalModelScanResult:
    """Statically scan all model chunks on the current rank for MoE layers.

    Supports single modules, VPP multi-chunk lists, and wrapped models
    (``DDP``, ``Float16Module``, ``FSDP``). Extracts globally unique
    ``(block, layer_id)`` keys, ``vp_stage``, expert counts, router top-k, and
    static 1-to-1 contiguous ``expert_id -> ep_rank`` mappings.

    Args:
        model: Local model instance or list of VPP model chunks.
        pg_collection: Optional ``ProcessGroupCollection`` for resolving ``pp_rank``
            and ``ep_rank``/``ep_size``. Falls back to initialized ``parallel_state``.
        include_mtp: Whether to include MTP MoE layers (``is_mtp_layer=True``)
            under ``block="mtp"``.

    Returns:
        :class:`LocalModelScanResult` containing sorted layer metadata and direct
        module references keyed by ``(block, layer_id)``.

    Raises:
        MoEMonitorValidationError: If any discovered MoE layer violates v1
            dispatcher, layer numbering, uniqueness, or static placement invariants.
    """
    from megatron.core.transformer.moe.moe_layer import BaseMoELayer
    from megatron.core.transformer.moe.token_dispatcher import MoEAlltoAllTokenDispatcher

    effective_pg = get_effective_pg_collection(pg_collection)
    has_pp, pg_pp = get_pg_from_collection(effective_pg, "pp")
    has_ep, pg_ep = get_pg_from_collection(effective_pg, "ep")

    pp_rank = get_pg_rank_safe(pg_pp) if has_pp else 0
    ep_rank = get_pg_rank_safe(pg_ep) if has_ep else 0
    ep_size = get_pg_size_safe(pg_ep) if has_ep else 1

    unwrapped = utils.unwrap_model(model)
    chunks = unwrapped if isinstance(unwrapped, list) else [unwrapped]

    violations: list[str] = []
    layers: list[LocalMoELayerInfo] = []
    layer_modules: dict[tuple[str, int], BaseMoELayer] = {}

    for chunk_idx, chunk in enumerate(chunks):
        if not isinstance(chunk, torch.nn.Module):
            violations.append(
                f"Model chunk {chunk_idx} is not a torch.nn.Module (got {type(chunk).__name__})."
            )
            continue

        chunk_prefix = f"chunk[{chunk_idx}]" if len(chunks) > 1 else ""
        for rel_name, module, vp_stage in _iter_modules_with_vp_stage(
            chunk, default_vp_stage=chunk_idx
        ):
            if not isinstance(module, BaseMoELayer):
                continue

            is_mtp = bool(getattr(module, "is_mtp_layer", False))
            if is_mtp and not include_mtp:
                continue

            block = "mtp" if is_mtp else "decoder"
            if block not in VALID_BLOCKS:
                violations.append(f"Unexpected block {block!r} at module '{rel_name}'.")
                continue

            mod_name = f"{chunk_prefix}.{rel_name}".strip(".") if chunk_prefix else rel_name
            layer_id = getattr(module, "layer_number", None)
            if isinstance(layer_id, bool) or not isinstance(layer_id, int) or layer_id < 1:
                violations.append(
                    f"MoE module '{mod_name}' (block={block!r}) has invalid layer_number="
                    f"{layer_id!r}; expected 1-based positive integer."
                )
                continue

            key = (block, layer_id)
            if key in layer_modules:
                violations.append(
                    f"Duplicate MoE layer key {key} found on pp_rank={pp_rank} "
                    f"(module '{mod_name}')."
                )
                continue

            dispatcher = getattr(module, "token_dispatcher", None)
            if not isinstance(dispatcher, MoEAlltoAllTokenDispatcher):
                violations.append(
                    f"MoE module '{mod_name}' uses {type(dispatcher).__name__}; "
                    f"v1 requires MoEAlltoAllTokenDispatcher."
                )
                continue

            layer_ep_group = getattr(module, "ep_group", None)
            layer_ep_size = get_pg_size_safe(layer_ep_group) if layer_ep_group is not None else ep_size
            layer_ep_rank = get_pg_rank_safe(layer_ep_group) if layer_ep_group is not None else ep_rank

            if has_ep and layer_ep_size != ep_size:
                violations.append(
                    f"MoE module '{mod_name}' ep_size ({layer_ep_size}) != pg_collection.ep size "
                    f"({ep_size})."
                )
                continue
            if not has_ep:
                ep_size = layer_ep_size
                ep_rank = layer_ep_rank

            num_experts = getattr(module.config, "num_moe_experts", None)
            router_topk = getattr(module.config, "moe_router_topk", None)
            if isinstance(num_experts, bool) or not isinstance(num_experts, int) or num_experts < 1:
                violations.append(
                    f"MoE module '{mod_name}' has invalid num_moe_experts={num_experts!r}."
                )
                continue
            if (
                isinstance(router_topk, bool)
                or not isinstance(router_topk, int)
                or router_topk < 1
                or router_topk > num_experts
            ):
                violations.append(
                    f"MoE module '{mod_name}' has invalid moe_router_topk={router_topk!r} for "
                    f"num_moe_experts={num_experts}."
                )
                continue

            if num_experts % layer_ep_size != 0:
                violations.append(
                    f"MoE module '{mod_name}' num_moe_experts ({num_experts}) is not divisible "
                    f"by ep_size ({layer_ep_size})."
                )
                continue

            num_local_experts = num_experts // layer_ep_size
            expected_local = tuple(
                range(layer_ep_rank * num_local_experts, (layer_ep_rank + 1) * num_local_experts)
            )
            local_indices = tuple(int(idx) for idx in getattr(module, "local_expert_indices", ()))
            if local_indices != expected_local:
                violations.append(
                    f"MoE module '{mod_name}' violates v1 static 1-to-1 contiguous expert "
                    f"placement: local_expert_indices={list(local_indices)}, expected "
                    f"{list(expected_local)} on ep_rank={layer_ep_rank}."
                )
                continue

            expert_to_ep_rank = tuple(e // num_local_experts for e in range(num_experts))
            layers.append(
                LocalMoELayerInfo(
                    block=block,
                    layer_id=layer_id,
                    pp_rank=pp_rank,
                    vp_stage=vp_stage,
                    num_experts=num_experts,
                    router_topk=router_topk,
                    local_expert_indices=local_indices,
                    expert_to_ep_rank=expert_to_ep_rank,
                    module_name=mod_name,
                )
            )
            layer_modules[key] = module

    if violations:
        raise MoEMonitorValidationError(violations)

    layers.sort(key=lambda item: (item.block, item.layer_id))
    return LocalModelScanResult(
        pp_rank=pp_rank,
        ep_rank=ep_rank,
        ep_size=ep_size,
        layers=tuple(layers),
        layer_modules=layer_modules,
    )


def _parse_optional_non_negative_int(raw: str | None) -> int | None:
    if raw is None:
        return None
    stripped = raw.strip()
    if not stripped:
        return None
    try:
        value = int(stripped)
    except ValueError:
        return None
    return value if value >= 0 else None


def resolve_local_rank_identity(
    *,
    pg_collection: ProcessGroupCollection | None = None,
    hostname_override: str | None = None,
    environ: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Collect local rank, process-group ranks, and ``torchrun`` host metadata.

    Does not depend on Slurm environment variables. Uses ``torch.distributed``
    (when initialized), standard ``torchrun`` environment variables
    (``RANK``, ``WORLD_SIZE``, ``LOCAL_RANK``, ``LOCAL_WORLD_SIZE``,
    ``GROUP_RANK`` / ``NODE_RANK``), and ``socket.gethostname()``.

    Args:
        pg_collection: Optional live ``ProcessGroupCollection``.
        hostname_override: Optional hostname string override (primarily for tests).
        environ: Optional environment mapping override (defaults to ``os.environ``).

    Returns:
        Plain dictionary suitable for ``torch.distributed.all_gather_object``.
    """
    env = os.environ if environ is None else environ
    effective_pg = get_effective_pg_collection(pg_collection)

    if torch.distributed.is_initialized():
        global_rank = torch.distributed.get_rank()
        world_size = torch.distributed.get_world_size()
    else:
        global_rank = _parse_optional_non_negative_int(env.get("RANK")) or 0
        world_size = _parse_optional_non_negative_int(env.get("WORLD_SIZE")) or 1

    local_rank = _parse_optional_non_negative_int(env.get("LOCAL_RANK"))
    if local_rank is None:
        local_world_size = _parse_optional_non_negative_int(env.get("LOCAL_WORLD_SIZE"))
        if local_world_size is not None and local_world_size > 0:
            local_rank = global_rank % local_world_size
        else:
            local_rank = global_rank if world_size > 1 else 0

    # torchrun / torchelastic sets GROUP_RANK per node; NODE_RANK is a common fallback.
    # Deliberately ignores SLURM_* variables per v1 torchrun-first constraint.
    torchrun_node_rank = _parse_optional_non_negative_int(env.get("GROUP_RANK"))
    if torchrun_node_rank is None:
        torchrun_node_rank = _parse_optional_non_negative_int(env.get("NODE_RANK"))

    hostname = (
        hostname_override.strip()
        if isinstance(hostname_override, str) and hostname_override.strip()
        else socket.gethostname()
    )
    if not hostname:
        hostname = "localhost"

    has_pp, pg_pp = get_pg_from_collection(effective_pg, "pp")
    has_ep, pg_ep = get_pg_from_collection(effective_pg, "ep")
    has_tp, pg_tp = get_pg_from_collection(effective_pg, "tp")
    has_cp, pg_cp = get_pg_from_collection(effective_pg, "cp")
    has_dp, pg_dp = get_pg_from_collection(effective_pg, "dp")

    return {
        "global_rank": int(global_rank),
        "world_size": int(world_size),
        "local_rank": int(local_rank),
        "hostname": hostname,
        "torchrun_node_rank": torchrun_node_rank,
        "pp_rank": int(get_pg_rank_safe(pg_pp)) if has_pp else 0,
        "ep_rank": int(get_pg_rank_safe(pg_ep)) if has_ep else 0,
        "ep_group_id": 0,
        "tp_rank": int(get_pg_rank_safe(pg_tp)) if has_tp else 0,
        "cp_rank": int(get_pg_rank_safe(pg_cp)) if has_cp else 0,
        "dp_rank": int(get_pg_rank_safe(pg_dp)) if has_dp else 0,
    }


def assign_node_ids(
    rank_records: list[dict[str, Any]],
    *,
    virtual_node_map: dict[int, int] | None = None,
) -> dict[int, tuple[int, str]]:
    """Assign deterministic ``(node_id, hostname)`` for every ``global_rank``.

    Resolution priority:
    1. ``virtual_node_map`` override when provided: assigns ``node_id = virtual_node_map[r]``
       and ``hostname = f"virtual-node-{node_id}"`` so single-node tests can cleanly
       simulate multi-node communication matrices.
    2. Physical host identity from ``torchrun``: groups ranks by ``(hostname, group_key)``
       where ``group_key`` uses ``torchrun_node_rank`` (``GROUP_RANK`` / ``NODE_RANK``)
       when uniformly present across all ranks (handling containerized multi-node runs
       that might share a container hostname), else ``None``. Distinct node groups are
       ordered by minimum ``global_rank`` so rank 0's host is always ``node_id = 0``.

    Args:
        rank_records: Gathered per-rank identity dictionaries covering all global ranks.
        virtual_node_map: Optional explicit ``global_rank -> node_id`` override.

    Returns:
        Mapping ``global_rank -> (node_id, hostname)``.

    Raises:
        MoEMonitorValidationError: If ``virtual_node_map`` does not cover all ranks.
    """
    sorted_records = sorted(rank_records, key=lambda rec: int(rec["global_rank"]))

    if virtual_node_map is not None:
        observed_ranks = {int(rec["global_rank"]) for rec in sorted_records}
        provided_ranks = set(virtual_node_map.keys())
        if provided_ranks != observed_ranks:
            missing = sorted(observed_ranks - provided_ranks)
            extra = sorted(provided_ranks - observed_ranks)
            raise MoEMonitorValidationError(
                [
                    f"virtual_node_map keys must match observed global ranks "
                    f"{sorted(observed_ranks)}; missing={missing}, unexpected={extra}."
                ]
            )
        return {
            int(rec["global_rank"]): (
                int(virtual_node_map[int(rec["global_rank"])]),
                f"virtual-node-{int(virtual_node_map[int(rec['global_rank'])])}",
            )
            for rec in sorted_records
        }

    all_have_torchrun_node_rank = all(
        rec.get("torchrun_node_rank") is not None for rec in sorted_records
    )

    group_to_node_id: dict[tuple[str, int | None], int] = {}
    resolved: dict[int, tuple[int, str]] = {}
    for rec in sorted_records:
        global_rank = int(rec["global_rank"])
        hostname = str(rec["hostname"])
        group_key = (
            hostname,
            int(rec["torchrun_node_rank"]) if all_have_torchrun_node_rank else None,
        )
        if group_key not in group_to_node_id:
            group_to_node_id[group_key] = len(group_to_node_id)
        resolved[global_rank] = (group_to_node_id[group_key], hostname)

    return resolved


def _build_model_meta_dict(config: TransformerConfig) -> dict[str, Any]:
    moe_layer_freq = getattr(config, "moe_layer_freq", 1)
    if isinstance(moe_layer_freq, (list, tuple)):
        moe_layer_freq_serialized: int | list[int] = [int(x) for x in moe_layer_freq]
    else:
        moe_layer_freq_serialized = int(moe_layer_freq)

    shared_intermediate = getattr(config, "moe_shared_expert_intermediate_size", None)
    return {
        "num_layers": int(config.num_layers),
        "num_moe_experts": int(config.num_moe_experts),
        "moe_router_topk": int(config.moe_router_topk),
        "moe_token_dispatcher_type": str(config.moe_token_dispatcher_type),
        "moe_layer_freq": moe_layer_freq_serialized,
        "moe_shared_expert_intermediate_size": (
            int(shared_intermediate) if shared_intermediate is not None else None
        ),
        "moe_expert_capacity_factor": config.moe_expert_capacity_factor,
        "moe_pad_expert_input_to_capacity": bool(config.moe_pad_expert_input_to_capacity),
        "moe_router_padding_for_quantization": bool(
            config.moe_router_padding_for_quantization
            or getattr(config, "moe_router_padding_for_fp8", False)
        ),
        "overlap_moe_expert_parallel_comm": bool(config.overlap_moe_expert_parallel_comm),
        "moe_shared_expert_overlap": bool(config.moe_shared_expert_overlap),
        "cuda_graph_impl": str(config.cuda_graph_impl),
    }


def merge_gathered_rank_payloads(
    gathered_payloads: list[dict[str, Any]],
    *,
    config: TransformerConfig,
    monitor_config: MoEMonitorConfig,
    parallel_info: ResolvedParallelInfo,
    created_at: str | None = None,
) -> RunMetadata:
    """Validate and merge gathered rank payloads into a single global :class:`RunMetadata`.

    Performs cross-rank consistency checks:
    - Exact 1-to-1 coverage of ``global_rank`` in ``0..world_size-1`` and
      ``(pp_rank, ep_group_id=0, ep_rank)`` across all ``PP * EP`` ranks;
    - Identical MoE layer sets across all EP ranks within each PP stage;
    - Cross-EP bijection and static contiguous verification of
      ``local_expert_indices`` covering ``0..num_experts-1``;
    - Disjointness of ``(block, layer_id)`` keys across distinct PP stages;
    - At least one MoE layer present globally across all PP stages (individual PP
      stages may legitimately hold zero MoE layers).

    Args:
        gathered_payloads: List of per-rank payloads gathered across all ranks.
        config: Model ``TransformerConfig``.
        monitor_config: Finalized ``MoEMonitorConfig``.
        parallel_info: Validated :class:`ResolvedParallelInfo`.
        created_at: Optional ISO-8601 UTC timestamp string.

    Returns:
        Validated global :class:`RunMetadata`.

    Raises:
        MoEMonitorValidationError: If cross-rank topology or placement is inconsistent.
    """
    violations: list[str] = []
    pp_size = parallel_info.pp_size
    ep_size = parallel_info.ep_size
    world_size = parallel_info.world_size

    if len(gathered_payloads) != world_size:
        violations.append(
            f"Expected {world_size} gathered rank payloads, got {len(gathered_payloads)}."
        )

    seen_global_ranks: set[int] = set()
    by_pp_ep: dict[tuple[int, int, int], dict[str, Any]] = {}

    for payload in gathered_payloads:
        g_rank = int(payload["global_rank"])
        pp_rank = int(payload["pp_rank"])
        ep_rank = int(payload["ep_rank"])
        ep_group_id = int(payload.get("ep_group_id", 0))

        if g_rank < 0 or g_rank >= world_size:
            violations.append(f"Out-of-range global_rank={g_rank} for world_size={world_size}.")
        elif g_rank in seen_global_ranks:
            violations.append(f"Duplicate global_rank={g_rank} in gathered topology.")
        seen_global_ranks.add(g_rank)

        if pp_rank < 0 or pp_rank >= pp_size:
            violations.append(f"global_rank={g_rank} reported invalid pp_rank={pp_rank} (PP={pp_size}).")
            continue
        if ep_group_id != 0:
            violations.append(
                f"global_rank={g_rank} reported ep_group_id={ep_group_id}; v1 requires 0."
            )
            continue
        if ep_rank < 0 or ep_rank >= ep_size:
            violations.append(f"global_rank={g_rank} reported invalid ep_rank={ep_rank} (EP={ep_size}).")
            continue

        topo_key = (pp_rank, ep_group_id, ep_rank)
        if topo_key in by_pp_ep:
            violations.append(
                f"Duplicate topology slot (pp_rank={pp_rank}, ep_group_id={ep_group_id}, "
                f"ep_rank={ep_rank}) claimed by global_rank={by_pp_ep[topo_key]['global_rank']} "
                f"and global_rank={g_rank}."
            )
        else:
            by_pp_ep[topo_key] = payload

    for pp_rank in range(pp_size):
        for ep_rank in range(ep_size):
            if (pp_rank, 0, ep_rank) not in by_pp_ep:
                violations.append(
                    f"Missing topology slot (pp_rank={pp_rank}, ep_group_id=0, ep_rank={ep_rank})."
                )

    if violations:
        raise MoEMonitorValidationError(violations)

    node_assignments = assign_node_ids(
        gathered_payloads, virtual_node_map=monitor_config.virtual_node_map
    )

    ep_topology_entries: list[EPTopologyEntry] = []
    for pp_rank in range(pp_size):
        for ep_rank in range(ep_size):
            rec = by_pp_ep[(pp_rank, 0, ep_rank)]
            g_rank = int(rec["global_rank"])
            node_id, hostname = node_assignments[g_rank]
            ep_topology_entries.append(
                EPTopologyEntry(
                    pp_rank=pp_rank,
                    ep_group_id=0,
                    ep_rank=ep_rank,
                    global_rank=g_rank,
                    local_rank=int(rec["local_rank"]),
                    node_id=node_id,
                    hostname=hostname,
                )
            )

    # Cross-rank MoE layer & expert placement merge and validation.
    global_layers_by_key: dict[tuple[str, int], MoELayerMetadata] = {}
    pp_stages: list[PPStageMetadata] = []

    for pp_rank in range(pp_size):
        writer_global_rank = int(by_pp_ep[(pp_rank, 0, 0)]["global_rank"])
        stage_layer_maps: dict[int, dict[tuple[str, int], dict[str, Any]]] = {}

        for ep_rank in range(ep_size):
            rec = by_pp_ep[(pp_rank, 0, ep_rank)]
            per_rank_map: dict[tuple[str, int], dict[str, Any]] = {}
            for layer_dict in rec.get("local_moe_layers", []):
                key = (str(layer_dict["block"]), int(layer_dict["layer_id"]))
                if key in per_rank_map:
                    violations.append(
                        f"Duplicate layer key {key} reported by pp_rank={pp_rank}, ep_rank={ep_rank}."
                    )
                per_rank_map[key] = layer_dict
            stage_layer_maps[ep_rank] = per_rank_map

        reference_keys = sorted(stage_layer_maps[0].keys())
        stage_mismatch = False
        for ep_rank in range(1, ep_size):
            other_keys = sorted(stage_layer_maps[ep_rank].keys())
            if other_keys != reference_keys:
                violations.append(
                    f"PP stage {pp_rank} MoE layer mismatch between ep_rank=0 ({reference_keys}) "
                    f"and ep_rank={ep_rank} ({other_keys})."
                )
                stage_mismatch = True

        if stage_mismatch:
            continue

        stage_keys: list[tuple[str, int]] = []
        for key in reference_keys:
            ref_layer = stage_layer_maps[0][key]
            num_experts = int(ref_layer["num_experts"])
            router_topk = int(ref_layer["router_topk"])
            vp_stage = int(ref_layer["vp_stage"])

            if key in global_layers_by_key:
                prev_pp = global_layers_by_key[key].pp_rank
                violations.append(
                    f"MoE layer key {key} appears on multiple PP stages: pp_rank={prev_pp} "
                    f"and pp_rank={pp_rank}."
                )
                continue

            expert_owner: dict[int, int] = {}
            layer_invalid = False
            for ep_rank in range(ep_size):
                layer_dict = stage_layer_maps[ep_rank][key]
                if (
                    int(layer_dict["num_experts"]) != num_experts
                    or int(layer_dict["router_topk"]) != router_topk
                    or int(layer_dict["vp_stage"]) != vp_stage
                ):
                    violations.append(
                        f"MoE layer {key} metadata mismatch on pp_rank={pp_rank}, ep_rank={ep_rank}."
                    )
                    layer_invalid = True
                    continue

                for expert_id in layer_dict.get("local_expert_indices", []):
                    eid = int(expert_id)
                    if eid < 0 or eid >= num_experts:
                        violations.append(
                            f"MoE layer {key} on ep_rank={ep_rank} reported out-of-range "
                            f"expert_id={eid} (num_experts={num_experts})."
                        )
                        layer_invalid = True
                    elif eid in expert_owner:
                        violations.append(
                            f"MoE layer {key} violates 1-to-1 placement: expert_id={eid} claimed "
                            f"by both ep_rank={expert_owner[eid]} and ep_rank={ep_rank}."
                        )
                        layer_invalid = True
                    else:
                        expert_owner[eid] = ep_rank

            if layer_invalid:
                continue

            if set(expert_owner.keys()) != set(range(num_experts)):
                missing_experts = sorted(set(range(num_experts)) - set(expert_owner.keys()))
                violations.append(
                    f"MoE layer {key} on pp_rank={pp_rank} does not cover all experts "
                    f"0..{num_experts - 1}; missing={missing_experts}."
                )
                continue

            expert_to_ep_rank = tuple(expert_owner[e] for e in range(num_experts))
            if num_experts % ep_size != 0:
                violations.append(
                    f"MoE layer {key} num_experts ({num_experts}) not divisible by ep_size ({ep_size})."
                )
                continue
            num_local = num_experts // ep_size
            expected_placement = tuple(e // num_local for e in range(num_experts))
            if expert_to_ep_rank != expected_placement:
                violations.append(
                    f"MoE layer {key} violates v1 static 1-to-1 contiguous expert placement: "
                    f"observed {list(expert_to_ep_rank)}, expected {list(expected_placement)}."
                )
                continue

            global_layers_by_key[key] = MoELayerMetadata(
                block=key[0],
                layer_id=key[1],
                pp_rank=pp_rank,
                vp_stage=vp_stage,
                num_experts=num_experts,
                router_topk=router_topk,
                expert_to_ep_rank=expert_to_ep_rank,
            )
            stage_keys.append(key)

        pp_stages.append(
            PPStageMetadata(
                pp_rank=pp_rank,
                writer_global_rank=writer_global_rank,
                moe_layer_keys=tuple(sorted(stage_keys)),
            )
        )

    if not violations and len(global_layers_by_key) == 0:
        violations.append(
            "No MoE layers were discovered across any PP stage. Ensure the model contains "
            "BaseMoELayer modules (or set include_mtp=True if monitoring MTP-only MoE layers)."
        )

    if violations:
        raise MoEMonitorValidationError(violations)

    sorted_layers = tuple(
        global_layers_by_key[key] for key in sorted(global_layers_by_key.keys())
    )
    resolved_storage_format = monitor_config.resolve_storage_format()
    timestamp = (
        created_at
        if created_at is not None
        else datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")
    )
    decoder_layer_ids = [
        layer.layer_id for layer in sorted_layers if layer.block == "decoder"
    ]
    mtp_layer_ids = [layer.layer_id for layer in sorted_layers if layer.block == "mtp"]

    extra: dict[str, Any] = {
        "moe_layer_ids": decoder_layer_ids,
        "flush_interval": monitor_config.flush_interval,
        "include_mtp": monitor_config.include_mtp,
        "virtual_node_topology": monitor_config.virtual_node_map is not None,
    }
    if mtp_layer_ids:
        extra["mtp_moe_layer_ids"] = mtp_layer_ids

    return RunMetadata(
        schema_version=SCHEMA_VERSION,
        created_at=timestamp,
        run_id=monitor_config.run_id,
        monitor_config=monitor_config.to_meta_dict(
            resolved_storage_format=resolved_storage_format
        ),
        model=_build_model_meta_dict(config),
        parallel=parallel_info,
        moe_layers=sorted_layers,
        pp_stages=tuple(pp_stages),
        ep_topology=tuple(ep_topology_entries),
        extra=extra,
    )


def collect_run_metadata(
    config: TransformerConfig,
    model: torch.nn.Module | list[torch.nn.Module],
    *,
    monitor_config: MoEMonitorConfig | None = None,
    pg_collection: ProcessGroupCollection | None = None,
    write_file: bool = True,
    created_at: str | None = None,
    environ: Mapping[str, str] | None = None,
    hostname_override: str | None = None,
) -> tuple[RunMetadata, LocalModelScanResult]:
    """Run startup guardrails, scan MoE layers, gather topology, and write ``run_meta.json``.

    Collective over the default ``torch.distributed`` process group when
    distributed training is initialized with ``world_size > 1``. Only
    ``global_rank == 0`` writes ``<output_dir>/run_meta.json`` when
    ``write_file=True``.

    Args:
        config: Model ``TransformerConfig``.
        model: Local model module or list of VPP model chunks.
        monitor_config: Optional explicit ``MoEMonitorConfig``; defaults to
            ``config.moe_monitor``.
        pg_collection: Optional live ``ProcessGroupCollection``.
        write_file: Whether ``global_rank == 0`` should persist ``run_meta.json``
            into ``monitor_config.output_dir``.
        created_at: Optional ISO-8601 timestamp override (useful for deterministic tests).
        environ: Optional environment mapping override (for testing ``torchrun`` env parsing).
        hostname_override: Optional hostname override (for deterministic tests).

    Returns:
        Tuple ``(run_metadata, local_scan_result)`` where ``run_metadata`` is
        identical on all ranks and ``local_scan_result`` holds this rank's
        scanned ``BaseMoELayer`` modules for downstream capture hooks.

    Raises:
        MoEMonitorValidationError: If any v1 guardrail or cross-rank invariant fails.
    """
    effective_monitor_cfg = (
        monitor_config if monitor_config is not None else resolve_moe_monitor_config(config)
    )
    if effective_monitor_cfg is None:
        raise MoEMonitorValidationError(
            ["MoEMonitorConfig is None; configure moe_monitor before calling collect_run_metadata."]
        )
    if write_file and (
        effective_monitor_cfg.output_dir is None or not effective_monitor_cfg.output_dir.strip()
    ):
        raise MoEMonitorValidationError(
            ["MoEMonitorConfig.output_dir must be set to a non-empty path when write_file=True."]
        )

    effective_pg = get_effective_pg_collection(pg_collection)
    parallel_info = validate_v1_runtime_guardrails(
        config,
        monitor_config=effective_monitor_cfg,
        pg_collection=effective_pg,
        model=model,
    )

    local_scan = scan_local_moe_layers(
        model,
        pg_collection=effective_pg,
        include_mtp=effective_monitor_cfg.include_mtp,
    )
    local_payload = resolve_local_rank_identity(
        pg_collection=effective_pg,
        hostname_override=hostname_override,
        environ=environ,
    )
    local_payload["created_at"] = (
        created_at
        if created_at is not None
        else datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")
    )
    local_payload["local_moe_layers"] = [
        layer.to_transport_dict() for layer in local_scan.layers
    ]

    if torch.distributed.is_initialized() and torch.distributed.get_world_size() > 1:
        world_size = torch.distributed.get_world_size()
        gathered_payloads: list[dict[str, Any] | None] = [None] * world_size
        torch.distributed.all_gather_object(gathered_payloads, local_payload)
        payloads = [item for item in gathered_payloads if item is not None]
    else:
        payloads = [local_payload]

    # Use global_rank == 0's timestamp so every rank holds an identical RunMetadata.
    rank0_created_at = created_at
    if rank0_created_at is None:
        for item in payloads:
            if int(item["global_rank"]) == 0 and item.get("created_at") is not None:
                rank0_created_at = str(item["created_at"])
                break

    run_metadata = merge_gathered_rank_payloads(
        payloads,
        config=config,
        monitor_config=effective_monitor_cfg,
        parallel_info=parallel_info,
        created_at=rank0_created_at,
    )

    if write_file and local_payload["global_rank"] == 0:
        assert effective_monitor_cfg.output_dir is not None
        run_metadata.write_json(Path(effective_monitor_cfg.output_dir) / RUN_META_FILENAME)

    return run_metadata, local_scan
