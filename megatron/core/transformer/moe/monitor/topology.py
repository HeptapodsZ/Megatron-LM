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

"""Static MoE layer discovery, expert placement, and physical node topology metadata."""

from __future__ import annotations

import json
import logging
import os
import socket
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import torch

from megatron.core import package_info as mcore_package_info
from megatron.core import utils
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer.moe.moe_layer import MoELayer
from megatron.core.transformer.transformer_config import TransformerConfig

logger = logging.getLogger(__name__)

BlockType = Literal["decoder", "mtp"]


@dataclass(frozen=True, order=True)
class LayerKey:
    """Globally unique MoE layer identifier across PP/VPP stages.

    Attributes:
        block: ``"decoder"`` for backbone layers or ``"mtp"`` for Multi-Token Prediction.
        layer_id: 1-based layer index within ``block``.
    """

    block: BlockType
    layer_id: int


@dataclass(frozen=True)
class RawRankNodeInfo:
    """Per-rank raw topology probe gathered once during monitor initialization."""

    pp_rank: int
    ep_rank: int
    global_rank: int
    hostname: str
    raw_node_id: int | None
    raw_source: str


@dataclass(frozen=True)
class EPRankTopoEntry:
    """Resolved topology record for a single EP rank within a PP stage."""

    ep_group_id: int
    ep_rank: int
    global_rank: int
    node_id: int
    hostname: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON-compatible dictionary."""
        return {
            "ep_group_id": self.ep_group_id,
            "ep_rank": self.ep_rank,
            "global_rank": self.global_rank,
            "node_id": self.node_id,
            "hostname": self.hostname,
        }


@dataclass(frozen=True)
class StageEPTopology:
    """Resolved EP group topology for a specific PP stage."""

    pp_rank: int
    ep_group_id: int
    ep_size: int
    num_nodes: int
    node_id_source: str
    ranks: tuple[EPRankTopoEntry, ...]

    def ep_rank_to_node_id(self) -> np.ndarray:
        """Return ``int64`` array of shape ``[ep_size]`` mapping ``ep_rank -> node_id``."""
        return np.asarray([entry.node_id for entry in self.ranks], dtype=np.int64)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON-compatible dictionary."""
        return {
            "pp_rank": self.pp_rank,
            "ep_group_id": self.ep_group_id,
            "ep_size": self.ep_size,
            "num_nodes": self.num_nodes,
            "node_id_source": self.node_id_source,
            "ranks": [entry.to_dict() for entry in self.ranks],
        }


@dataclass(frozen=True)
class MoELayerMeta:
    """Static metadata for a single logical MoE layer."""

    block: BlockType
    layer_id: int
    pp_rank: int
    ep_group_id: int
    num_experts: int
    num_local_experts: int
    topk: int
    expert_to_ep_rank: tuple[int, ...]

    @property
    def key(self) -> LayerKey:
        """Return the canonical ``LayerKey`` for this layer."""
        return LayerKey(block=self.block, layer_id=self.layer_id)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON-compatible dictionary."""
        return {
            "block": self.block,
            "layer_id": self.layer_id,
            "pp_rank": self.pp_rank,
            "ep_group_id": self.ep_group_id,
            "num_experts": self.num_experts,
            "num_local_experts": self.num_local_experts,
            "topk": self.topk,
            "expert_to_ep_rank": list(self.expert_to_ep_rank),
        }


@dataclass(frozen=True)
class RunMeta:
    """Static run-level metadata persisted once to ``run_meta.json``.

    Stores software versions, model/parallel/recompute settings, discovered MoE layers
    with ``expert_id -> ep_rank`` placement, and physical node topology per PP stage.
    """

    schema_version: str
    megatron_core_version: str
    megatron_bridge_version: str | None
    model_config: dict[str, Any]
    parallel_config: dict[str, Any]
    recompute_config: dict[str, Any]
    moe_layers: tuple[MoELayerMeta, ...]
    ep_topology_by_pp_rank: dict[int, StageEPTopology]
    node_id_source: str
    num_nodes: int

    @property
    def moe_layer_ids(self) -> list[dict[str, Any]]:
        """Return ordered ``(block, layer_id)`` list across all PP stages."""
        return [{"block": layer.block, "layer_id": layer.layer_id} for layer in self.moe_layers]

    def get_stage_topology(self, pp_rank: int) -> StageEPTopology:
        """Return the ``StageEPTopology`` for ``pp_rank``."""
        if pp_rank not in self.ep_topology_by_pp_rank:
            raise KeyError(f"Unknown pp_rank {pp_rank} in RunMeta.")
        return self.ep_topology_by_pp_rank[pp_rank]

    def get_layer_meta(self, key: LayerKey) -> MoELayerMeta:
        """Return the ``MoELayerMeta`` for ``key``."""
        for layer in self.moe_layers:
            if layer.key == key:
                return layer
        raise KeyError(f"Unknown MoE layer {key} in RunMeta.")

    def to_dict(self) -> dict[str, Any]:
        """Serialize ``RunMeta`` to a JSON-compatible dictionary."""
        stage_topos = {
            str(pp_rank): topo.to_dict()
            for pp_rank, topo in sorted(self.ep_topology_by_pp_rank.items())
        }
        primary_topo = self.ep_topology_by_pp_rank[min(self.ep_topology_by_pp_rank)].to_dict()
        return {
            "schema_version": self.schema_version,
            "megatron_core_version": self.megatron_core_version,
            "megatron_bridge_version": self.megatron_bridge_version,
            "model_config": dict(self.model_config),
            "parallel_config": dict(self.parallel_config),
            "recompute_config": dict(self.recompute_config),
            "node_id_source": self.node_id_source,
            "num_nodes": self.num_nodes,
            "moe_layer_ids": self.moe_layer_ids,
            "moe_layers": [layer.to_dict() for layer in self.moe_layers],
            "ep_topology": primary_topo,
            "ep_topology_by_pp_rank": stage_topos,
        }

    def to_json(self, indent: int = 2) -> str:
        """Serialize ``RunMeta`` to a formatted JSON string."""
        return json.dumps(self.to_dict(), indent=indent, sort_keys=False)


def normalize_model_chunks(
    model: torch.nn.Module | Sequence[torch.nn.Module],
) -> list[torch.nn.Module]:
    """Normalize a single module or VPP sequence of model chunks into a list."""
    if isinstance(model, torch.nn.Module):
        return [model]
    chunks = list(model)
    if not chunks or not all(isinstance(chunk, torch.nn.Module) for chunk in chunks):
        raise TypeError("model must be a torch.nn.Module or a non-empty sequence of modules.")
    return chunks


def discover_local_moe_layers(
    model_chunks: Sequence[torch.nn.Module], *, include_mtp_layers: bool = False
) -> list[tuple[LayerKey, MoELayer]]:
    """Discover all monitored ``MoELayer`` modules on the current rank.

    Compatible with PP, VPP (multiple model chunks), and wrapped models (DDP, Float16Module).

    Args:
        model_chunks: Sequence of model chunk modules on the current rank.
        include_mtp_layers: Whether to include MTP MoE layers (``is_mtp_layer=True``).

    Returns:
        Sorted list of ``(LayerKey, MoELayer)`` tuples.

    Raises:
        ValueError: If a discovered ``MoELayer`` lacks a valid positive ``layer_number``
            or if duplicate ``(block, layer_id)`` keys exist on this rank.
    """
    seen_module_ids: set[int] = set()
    seen_keys: set[LayerKey] = set()
    discovered: list[tuple[LayerKey, MoELayer]] = []

    for chunk in model_chunks:
        for module in chunk.modules():
            if not isinstance(module, MoELayer):
                continue
            mod_id = id(module)
            if mod_id in seen_module_ids:
                continue
            seen_module_ids.add(mod_id)

            is_mtp = bool(getattr(module, "is_mtp_layer", False))
            if is_mtp and not include_mtp_layers:
                continue

            layer_id = module.layer_number
            if not isinstance(layer_id, int) or layer_id <= 0:
                raise ValueError(
                    f"Discovered MoELayer with invalid layer_number={layer_id!r}. "
                    "Ensure TransformerLayer/MoELayer has a 1-based global layer_number."
                )

            block: BlockType = "mtp" if is_mtp else "decoder"
            key = LayerKey(block=block, layer_id=layer_id)
            if key in seen_keys:
                raise ValueError(
                    f"Duplicate MoE layer identifier {key} found on the same rank."
                )
            seen_keys.add(key)
            discovered.append((key, module))

    discovered.sort(key=lambda item: item[0])
    return discovered


def resolve_pg_collection(
    model_chunks: Sequence[torch.nn.Module],
    pg_collection: ProcessGroupCollection | None = None,
) -> ProcessGroupCollection:
    """Resolve ``ProcessGroupCollection`` preferring module-attached groups.

    Avoids direct global ``parallel_state`` lookups whenever modules already hold
    their ``ProcessGroupCollection``.

    Args:
        model_chunks: Model chunks on the current rank.
        pg_collection: Optional caller-supplied ``ProcessGroupCollection``.

    Returns:
        A ``ProcessGroupCollection`` with available process groups.
    """
    if pg_collection is not None:
        return pg_collection

    # Inspect model chunks and submodules for an existing ProcessGroupCollection.
    best_candidate: ProcessGroupCollection | None = None
    required_attrs = ("ep", "pp", "expt_tp", "expt_dp")
    for chunk in model_chunks:
        for module in chunk.modules():
            cand = getattr(module, "pg_collection", None)
            if isinstance(cand, ProcessGroupCollection):
                if all(hasattr(cand, attr) for attr in required_attrs):
                    return cand
                if best_candidate is None:
                    best_candidate = cand

    if best_candidate is not None:
        return best_candidate

    if torch.distributed.is_initialized():
        return ProcessGroupCollection.use_mpu_process_groups()

    return ProcessGroupCollection(
        tp=None,
        pp=None,
        cp=None,
        dp=None,
        ep=None,
        expt_tp=None,
        expt_dp=None,
        tp_ep=None,
    )


def parse_local_node_id(
    *,
    env: Mapping[str, str] | None = None,
    hostname: str | None = None,
) -> tuple[int | None, str, str]:
    """Parse this rank's physical node identifier according to v1 priority rules.

    Resolution priority (``torchrun`` default, no Slurm):
    1. ``GROUP_RANK`` (injected by ``torchrun``)
    2. ``NODE_RANK``
    3. Fallback to ``hostname`` (resolved into deterministic ``0..num_nodes-1``
       IDs after gathering all hostnames across ranks).

    Args:
        env: Environment mapping to read (defaults to ``os.environ``).
        hostname: Override for ``socket.gethostname()`` (useful in tests).

    Returns:
        Tuple ``(raw_node_id, raw_source, resolved_hostname)``.

    Raises:
        ValueError: If ``GROUP_RANK`` or ``NODE_RANK`` is set to a non-integer or
            negative value.
    """
    env_map = os.environ if env is None else env
    resolved_host = socket.gethostname() if hostname is None else hostname

    for var_name in ("GROUP_RANK", "NODE_RANK"):
        raw_val = env_map.get(var_name)
        if raw_val is not None and raw_val.strip() != "":
            try:
                parsed = int(raw_val.strip())
            except ValueError as exc:
                raise ValueError(
                    f"Environment variable {var_name}={raw_val!r} must be a non-negative integer."
                ) from exc
            if parsed < 0:
                raise ValueError(
                    f"Environment variable {var_name}={parsed} must be >= 0."
                )
            return parsed, var_name, resolved_host

    return None, "hostname", resolved_host


def assign_node_ids(
    entries: Sequence[RawRankNodeInfo],
) -> tuple[dict[int, int], str]:
    """Assign deterministic integer ``node_id`` values for a set of rank records.

    Args:
        entries: ``RawRankNodeInfo`` records gathered across ranks.

    Returns:
        Tuple ``(global_rank_to_node_id, node_id_source)``.
    """
    if not entries:
        return {}, "hostname"

    all_have_id = all(entry.raw_node_id is not None for entry in entries)
    if all_have_id:
        sources = {entry.raw_source for entry in entries}
        if sources == {"GROUP_RANK"}:
            source = "GROUP_RANK"
        elif sources == {"NODE_RANK"}:
            source = "NODE_RANK"
        else:
            source = "/".join(sorted(sources))
            logger.warning(
                "Mixed node ID environment sources detected across ranks (%s); "
                "using provided numeric node IDs.",
                source,
            )
        return {entry.global_rank: int(entry.raw_node_id) for entry in entries}, source  # type: ignore[arg-type]

    # Fall back to deterministic lexicographical ordering of unique hostnames.
    all_hostname = all(entry.raw_source == "hostname" for entry in entries)
    if not all_hostname:
        logger.warning(
            "Inconsistent GROUP_RANK/NODE_RANK environment variables across ranks; "
            "falling back to deterministic hostname ordering."
        )
    source = "hostname" if all_hostname else "hostname_fallback"
    sorted_hosts = sorted({entry.hostname for entry in entries})
    host_to_id = {host: idx for idx, host in enumerate(sorted_hosts)}
    return {entry.global_rank: host_to_id[entry.hostname] for entry in entries}, source


def _get_bridge_version() -> str | None:
    """Return installed Megatron-Bridge version if importable, else ``None``."""
    try:
        from megatron.bridge import package_info as bridge_package_info

        return str(bridge_package_info.__version__)
    except ImportError:
        return None


def _all_gather_objects_if_distributed(
    obj: Any, group: torch.distributed.ProcessGroup | None
) -> list[Any]:
    """Run ``all_gather_object`` when ``group`` has size > 1, else wrap ``obj``."""
    group_size = utils.get_pg_size(group)
    if group_size <= 1 or group is None or not torch.distributed.is_initialized():
        return [obj]
    gathered: list[Any] = [None] * group_size
    torch.distributed.all_gather_object(gathered, obj, group=group)
    return gathered


def collect_run_meta(
    *,
    config: TransformerConfig,
    local_moe_layers: Sequence[tuple[LayerKey, MoELayer]],
    pg_collection: ProcessGroupCollection,
    env: Mapping[str, str] | None = None,
    hostname: str | None = None,
) -> RunMeta:
    """Collect static ``RunMeta`` across all EP and PP ranks (once at initialization).

    Every rank in every PP stage—including PP stages with zero MoE layers—participates
    in the one-time init gather so cross-PP metadata discovery never hangs.

    Args:
        config: Model ``TransformerConfig``.
        local_moe_layers: Discovered ``(LayerKey, MoELayer)`` list on this rank.
        pg_collection: Resolved ``ProcessGroupCollection``.
        env: Optional environment mapping for node ID parsing.
        hostname: Optional hostname override for testing.

    Returns:
        Complete ``RunMeta`` with consistent global layer list and per-PP-stage EP topology.

    Raises:
        ValueError: If duplicate logical MoE layers exist across PP stages or EP rank
            topology is inconsistent.
    """
    ep_group = getattr(pg_collection, "ep", None)
    pp_group = getattr(pg_collection, "pp", None)
    tp_group = getattr(pg_collection, "tp", None)
    cp_group = getattr(pg_collection, "cp", None)
    dp_group = getattr(pg_collection, "dp", None)
    expt_tp_group = getattr(pg_collection, "expt_tp", None)
    expt_dp_group = getattr(pg_collection, "expt_dp", None)

    ep_size = utils.get_pg_size(ep_group)
    ep_rank = utils.get_pg_rank(ep_group)
    pp_size = utils.get_pg_size(pp_group)
    pp_rank = utils.get_pg_rank(pp_group)
    tp_size = utils.get_pg_size(tp_group)
    cp_size = utils.get_pg_size(cp_group)
    dp_size = utils.get_pg_size(dp_group)
    etp_size = utils.get_pg_size(expt_tp_group)
    edp_size = utils.get_pg_size(expt_dp_group)

    global_rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
    world_size = torch.distributed.get_world_size() if torch.distributed.is_initialized() else 1

    raw_node_id, raw_source, resolved_host = parse_local_node_id(env=env, hostname=hostname)
    local_rank_info = RawRankNodeInfo(
        pp_rank=pp_rank,
        ep_rank=ep_rank,
        global_rank=global_rank,
        hostname=resolved_host,
        raw_node_id=raw_node_id,
        raw_source=raw_source,
    )

    # Step 1: Gather raw rank info across this PP stage's EP group.
    ep_rank_infos: list[RawRankNodeInfo] = _all_gather_objects_if_distributed(
        local_rank_info, ep_group
    )
    ep_rank_infos.sort(key=lambda info: info.ep_rank)
    if [info.ep_rank for info in ep_rank_infos] != list(range(ep_size)):
        raise ValueError(
            f"EP rank topology mismatch on pp_rank={pp_rank}: expected 0..{ep_size - 1}, "
            f"got {[info.ep_rank for info in ep_rank_infos]}"
        )

    # Build static layer metadata for this PP stage.
    local_layer_metas: list[MoELayerMeta] = []
    for key, moe_layer in local_moe_layers:
        num_experts = int(moe_layer.config.num_moe_experts)
        num_local_experts = int(moe_layer.num_local_experts)
        expert_to_ep_rank = tuple(e // num_local_experts for e in range(num_experts))
        local_layer_metas.append(
            MoELayerMeta(
                block=key.block,
                layer_id=key.layer_id,
                pp_rank=pp_rank,
                ep_group_id=0,
                num_experts=num_experts,
                num_local_experts=num_local_experts,
                topk=int(moe_layer.config.moe_router_topk),
                expert_to_ep_rank=expert_to_ep_rank,
            )
        )

    # Step 2: Gather per-PP-stage rank infos and layer metadata across pp_group.
    stage_packet = {
        "pp_rank": pp_rank,
        "ep_rank_infos": ep_rank_infos,
        "layer_metas": local_layer_metas,
    }
    all_stage_packets: list[dict[str, Any]] = _all_gather_objects_if_distributed(
        stage_packet, pp_group
    )
    all_stage_packets.sort(key=lambda pkt: int(pkt["pp_rank"]))

    # Assign globally consistent physical node IDs across all PP stages.
    all_rank_infos: list[RawRankNodeInfo] = []
    for pkt in all_stage_packets:
        all_rank_infos.extend(pkt["ep_rank_infos"])
    global_rank_to_node_id, node_id_source = assign_node_ids(all_rank_infos)
    global_num_nodes = len(set(global_rank_to_node_id.values()))

    ep_topology_by_pp_rank: dict[int, StageEPTopology] = {}
    all_layer_metas: list[MoELayerMeta] = []
    seen_global_keys: set[LayerKey] = set()

    for pkt in all_stage_packets:
        pkt_pp_rank = int(pkt["pp_rank"])
        stage_infos: list[RawRankNodeInfo] = pkt["ep_rank_infos"]
        stage_entries = tuple(
            EPRankTopoEntry(
                ep_group_id=0,
                ep_rank=info.ep_rank,
                global_rank=info.global_rank,
                node_id=global_rank_to_node_id[info.global_rank],
                hostname=info.hostname,
            )
            for info in sorted(stage_infos, key=lambda item: item.ep_rank)
        )
        stage_num_nodes = len({entry.node_id for entry in stage_entries})
        ep_topology_by_pp_rank[pkt_pp_rank] = StageEPTopology(
            pp_rank=pkt_pp_rank,
            ep_group_id=0,
            ep_size=len(stage_entries),
            num_nodes=stage_num_nodes,
            node_id_source=node_id_source,
            ranks=stage_entries,
        )

        for layer_meta in pkt["layer_metas"]:
            if layer_meta.key in seen_global_keys:
                raise ValueError(
                    f"Duplicate MoE layer {layer_meta.key} discovered across PP stages."
                )
            seen_global_keys.add(layer_meta.key)
            all_layer_metas.append(layer_meta)

    all_layer_metas.sort(key=lambda meta: meta.key)

    model_cfg_dict: dict[str, Any] = {
        "num_layers": int(config.num_layers),
        "hidden_size": int(config.hidden_size),
        "num_moe_experts": int(config.num_moe_experts) if config.num_moe_experts is not None else 0,
        "moe_router_topk": int(config.moe_router_topk),
        "moe_token_dispatcher_type": str(config.moe_token_dispatcher_type),
        "moe_layer_freq": config.moe_layer_freq,
        "mtp_num_layers": config.mtp_num_layers,
        "sequence_parallel": bool(config.sequence_parallel),
    }
    parallel_cfg_dict: dict[str, Any] = {
        "world_size": world_size,
        "tp_size": tp_size,
        "cp_size": cp_size,
        "dp_size": dp_size,
        "pp_size": pp_size,
        "vpp_size": config.virtual_pipeline_model_parallel_size or 1,
        "ep_size": ep_size,
        "etp_size": etp_size,
        "edp_size": edp_size,
    }
    recompute_cfg_dict: dict[str, Any] = {
        "recompute_granularity": config.recompute_granularity,
        "recompute_method": config.recompute_method,
        "recompute_modules": (
            list(config.recompute_modules) if config.recompute_modules is not None else None
        ),
        "recompute_num_layers": config.recompute_num_layers,
    }

    return RunMeta(
        schema_version="v1",
        megatron_core_version=str(mcore_package_info.__version__),
        megatron_bridge_version=_get_bridge_version(),
        model_config=model_cfg_dict,
        parallel_config=parallel_cfg_dict,
        recompute_config=recompute_cfg_dict,
        moe_layers=tuple(all_layer_metas),
        ep_topology_by_pp_rank=ep_topology_by_pp_rank,
        node_id_source=node_id_source,
        num_nodes=global_num_nodes,
    )
