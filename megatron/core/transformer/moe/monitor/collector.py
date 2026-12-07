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

"""Framework-agnostic MoE monitoring collector with four-gate forward isolation."""

from __future__ import annotations

import inspect
import logging
from collections.abc import Mapping, Sequence
from typing import Any

import torch
from torch.utils.hooks import RemovableHandle

from megatron.core import utils
from megatron.core.inference.utils import InferenceMode
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel.random import is_recomputing
from megatron.core.transformer.cuda_graphs import is_graph_capturing, is_graph_warmup
from megatron.core.transformer.moe.moe_layer import MoELayer
from megatron.core.transformer.moe.monitor.accumulator import (
    LayerMicrobatchAccumulator,
    gather_counts_across_pp,
    reduce_and_extract_stage_counts,
)
from megatron.core.transformer.moe.monitor.config import MoEMonitorConfig
from megatron.core.transformer.moe.monitor.metrics import (
    LayerMetricsOutput,
    StepMetricsReport,
    compute_layer_metrics,
)
from megatron.core.transformer.moe.monitor.topology import (
    LayerKey,
    RunMeta,
    collect_run_meta,
    discover_local_moe_layers,
    normalize_model_chunks,
    resolve_pg_collection,
)
from megatron.core.transformer.moe.monitor.validation import (
    validate_runtime_packed_seq_params,
    validate_v1_config_and_model,
)
from megatron.core.transformer.transformer_config import TransformerConfig

logger = logging.getLogger(__name__)


def _find_packed_seq_param(module: torch.nn.Module) -> tuple[bool, int | None]:
    """Inspect ``module.forward`` once to check for ``packed_seq_params`` parameter."""
    try:
        sig = inspect.signature(module.forward)
    except (TypeError, ValueError):
        return False, None
    if "packed_seq_params" not in sig.parameters:
        return False, None
    pos_idx = 0
    for name, param in sig.parameters.items():
        if param.kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        ):
            if name == "packed_seq_params":
                return True, pos_idx
            pos_idx += 1
    return True, None


def _make_packed_seq_guard_hook(
    collector: MoEMonitorCollector, packed_seq_pos_idx: int | None
):
    """Create a ``forward_pre_hook(..., with_kwargs=True)`` rejecting packed sequences."""

    def _hook(
        module: torch.nn.Module,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> None:
        if not collector.is_step_active or not module.training or InferenceMode.is_active():
            return
        packed_seq_params = kwargs.get("packed_seq_params")
        if (
            packed_seq_params is None
            and packed_seq_pos_idx is not None
            and len(args) > packed_seq_pos_idx
        ):
            packed_seq_params = args[packed_seq_pos_idx]
        if packed_seq_params is not None:
            validate_runtime_packed_seq_params(packed_seq_params)

    return _hook


class MoEMonitorCollector:
    """Core v1 MoE performance monitoring collector and lifecycle controller.

    Lifecycle protocol (framework-agnostic, aligned with P1 Bridge integration):
        1. ``initialize(model, config, pg_collection=...)`` -> validates v1 boundaries,
           collects ``RunMeta``, attaches forward capture hooks.
        2. ``on_train_step_start(iteration)`` -> opens capture window & clears buffers.
        3. ``on_forward_backward_attempt_start()`` -> clears buffers before rerun retry.
        4. Forward passes invoke ``should_capture(moe_layer)`` (4-gate isolation) and
           ``record_microbatch(...)`` with zero per-microbatch collective or D2H sync.
        5. ``on_train_step_end(iteration, skipped_iter=...)`` -> 1 merged EP reduce,
           1 batched D2H, 1 PP gather across all stages, §1~§4 metrics + §5.1 checks.
        6. ``on_eval_start()`` -> closes capture window during eval.
        7. ``finalize()`` -> detaches all hooks and releases accumulator state.
    """

    def __init__(self, monitor_config: MoEMonitorConfig) -> None:
        self.monitor_config = monitor_config
        self._initialized: bool = False
        self._step_active: bool = False
        self._current_iteration: int | None = None
        self._pg_collection: ProcessGroupCollection | None = None
        self._run_meta: RunMeta | None = None
        self._accumulators_by_mod_id: dict[int, LayerMicrobatchAccumulator] = {}
        self._ordered_accumulators: list[LayerMicrobatchAccumulator] = []
        self._attached_moe_layers: list[MoELayer] = []
        self._hook_handles: list[RemovableHandle] = []

    @property
    def is_initialized(self) -> bool:
        """Return whether ``initialize()`` has completed."""
        return self._initialized

    @property
    def is_step_active(self) -> bool:
        """Return whether the training-step capture window is currently active."""
        return self._initialized and self._step_active

    @property
    def run_meta(self) -> RunMeta | None:
        """Return static ``RunMeta`` collected during ``initialize()``."""
        return self._run_meta

    @property
    def is_writer_rank(self) -> bool:
        """Return True on the global writer rank (``pp_rank == 0 and ep_rank == 0``)."""
        if self._pg_collection is None:
            return True
        ep_rank = utils.get_pg_rank(getattr(self._pg_collection, "ep", None))
        pp_rank = utils.get_pg_rank(getattr(self._pg_collection, "pp", None))
        return ep_rank == 0 and pp_rank == 0

    def initialize(
        self,
        model: torch.nn.Module | Sequence[torch.nn.Module],
        config: TransformerConfig,
        pg_collection: ProcessGroupCollection | None = None,
        *,
        env: Mapping[str, str] | None = None,
        hostname: str | None = None,
    ) -> RunMeta:
        """Validate v1 boundaries, collect static topology metadata, and attach hooks.

        Args:
            model: Single model module or sequence of VPP model chunks.
            config: Model ``TransformerConfig``.
            pg_collection: Optional ``ProcessGroupCollection``; resolved from modules
                when omitted.
            env: Optional environment mapping for ``node_id`` parsing (testing).
            hostname: Optional hostname override (testing).

        Returns:
            Populated static ``RunMeta`` across all PP stages and EP ranks.

        Raises:
            RuntimeError: If ``initialize()`` is called while already initialized.
            MoEMonitorUnsupportedConfigError: If any v1 guardrail is violated.
        """
        if self._initialized:
            raise RuntimeError(
                "MoEMonitorCollector is already initialized; call finalize() first."
            )

        model_chunks = normalize_model_chunks(model)
        resolved_pg = resolve_pg_collection(model_chunks, pg_collection)
        discovered_layers = discover_local_moe_layers(
            model_chunks,
            include_mtp_layers=self.monitor_config.include_mtp_layers,
        )
        local_moe_modules = [layer for _, layer in discovered_layers]

        # Fail-fast v1 boundary validation (Subtask 1.2).
        validate_v1_config_and_model(
            config=config,
            moe_layers=local_moe_modules,
            pg_collection=resolved_pg,
        )

        # Static layer, expert placement, and physical node topology collection (Subtask 1.3).
        run_meta = collect_run_meta(
            config=config,
            local_moe_layers=discovered_layers,
            pg_collection=resolved_pg,
            env=env,
            hostname=hostname,
        )

        ep_group = getattr(resolved_pg, "ep", None)
        pp_group = getattr(resolved_pg, "pp", None)
        ep_size = utils.get_pg_size(ep_group)
        ep_rank = utils.get_pg_rank(ep_group)
        pp_rank = utils.get_pg_rank(pp_group)
        stage_topo = run_meta.get_stage_topology(pp_rank)
        ep_rank_to_node_id = stage_topo.ep_rank_to_node_id()

        self._pg_collection = resolved_pg
        self._run_meta = run_meta
        self._accumulators_by_mod_id.clear()
        self._ordered_accumulators.clear()
        self._attached_moe_layers.clear()

        for key, moe_layer in discovered_layers:
            layer_meta = run_meta.get_layer_meta(key)
            acc = LayerMicrobatchAccumulator(
                meta=layer_meta,
                ep_size=ep_size,
                ep_rank=ep_rank,
                ep_rank_to_node_id=ep_rank_to_node_id,
            )
            self._accumulators_by_mod_id[id(moe_layer)] = acc
            self._ordered_accumulators.append(acc)
            moe_layer._moe_monitor_collector = self
            self._attached_moe_layers.append(moe_layer)

        # Attach defensive runtime guard rejecting packed_seq_params != None.
        self._attach_packed_seq_guards(model_chunks)
        self._initialized = True
        self._step_active = False
        return run_meta

    def _attach_packed_seq_guards(self, model_chunks: Sequence[torch.nn.Module]) -> None:
        """Register lightweight pre-hooks rejecting ``packed_seq_params is not None``."""
        seen_ids: set[int] = set()
        for chunk in model_chunks:
            for module in chunk.modules():
                mod_id = id(module)
                if mod_id in seen_ids:
                    continue
                has_param, pos_idx = _find_packed_seq_param(module)
                if not has_param:
                    continue
                # Hook modules that accept packed_seq_params (GPTModel, TransformerBlock,
                # TransformerLayer) without hooking attention internals unnecessarily.
                cls_name = type(module).__name__
                if cls_name in ("GPTModel", "TransformerBlock", "TransformerLayer") or hasattr(
                    module, "is_moe_layer"
                ):
                    seen_ids.add(mod_id)
                    handle = module.register_forward_pre_hook(
                        _make_packed_seq_guard_hook(self, pos_idx),
                        with_kwargs=True,
                    )
                    self._hook_handles.append(handle)

    def should_capture(self, moe_layer: MoELayer) -> bool:
        """Evaluate the four-gate original-forward capture predicate (Subtask 2.1).

        All four conditions must hold simultaneously:
        1. Monitor is initialized and training-step capture window is active;
        2. ``moe_layer.training`` is True and ``InferenceMode.is_active()`` is False;
        3. ``is_recomputing()`` is False (excludes backward activation recomputation);
        4. Neither CUDA graph warmup nor CUDA graph capture is active.
        """
        if not self._initialized or not self._step_active:
            return False
        if not moe_layer.training or InferenceMode.is_active():
            return False
        if is_recomputing():
            return False
        if is_graph_warmup() or is_graph_capturing():
            return False
        return True

    def record_microbatch(
        self,
        *,
        moe_layer: MoELayer,
        global_tokens_per_expert: torch.Tensor,
        routing_map: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
    ) -> None:
        """Record one original forward microbatch into ``moe_layer``'s GPU accumulator."""
        acc = self._accumulators_by_mod_id.get(id(moe_layer))
        if acc is None:
            return
        acc.record(
            global_tokens_per_expert=global_tokens_per_expert,
            routing_map=routing_map,
            padding_mask=padding_mask,
        )

    def on_train_step_start(self, iteration: int) -> None:
        """Open the capture window for ``iteration`` and clear any residual buffers."""
        if not self._initialized:
            raise RuntimeError("MoEMonitorCollector.initialize() must be called before stepping.")
        self._reset_all_accumulators()
        self._current_iteration = int(iteration)
        self._step_active = True

    def on_forward_backward_attempt_start(self) -> None:
        """Clear current step buffers before a ``rerun_state_machine`` retry attempt."""
        if not self._initialized:
            return
        self._reset_all_accumulators()

    def on_eval_start(self) -> None:
        """Close the capture window during evaluation / testing."""
        self._step_active = False

    def on_eval_end(self) -> None:
        """Keep capture window closed until the next ``on_train_step_start``."""
        self._step_active = False

    def on_train_step_end(
        self,
        iteration: int | None = None,
        *,
        skipped_iter: bool = False,
    ) -> StepMetricsReport | None:
        """Finalize step counts, perform EP/PP reductions, compute metrics & self-checks.

        Args:
            iteration: Training iteration index. Defaults to the value passed to
                ``on_train_step_start``.
            skipped_iter: If True, discards current step buffers without emitting metrics.

        Returns:
            ``StepMetricsReport`` on the global writer rank (``pp_rank == 0, ep_rank == 0``),
            or ``None`` on non-writer ranks or skipped iterations.
        """
        if not self._initialized or self._pg_collection is None or self._run_meta is None:
            raise RuntimeError("MoEMonitorCollector.initialize() must be called before stepping.")

        self._step_active = False
        effective_iter = (
            int(iteration)
            if iteration is not None
            else (self._current_iteration if self._current_iteration is not None else 0)
        )

        if skipped_iter:
            self._reset_all_accumulators()
            return None

        ep_group = getattr(self._pg_collection, "ep", None)
        pp_group = getattr(self._pg_collection, "pp", None)

        # Subtask 3.1a: 1 merged EP reduction + 1 batched D2H transfer per PP stage.
        stage_counts = reduce_and_extract_stage_counts(
            accumulators=self._ordered_accumulators,
            ep_group=ep_group,
        )

        # Subtask 3.1b: Cross-PP gather across all PP stages (including 0-MoE stages).
        all_layer_counts = gather_counts_across_pp(
            stage_counts=stage_counts,
            ep_group=ep_group,
            pp_group=pp_group,
        )
        if all_layer_counts is None:
            return None

        # Subtasks 3.2~3.5: Compute §1~§4 metrics and §5.1 conservation self-checks.
        layer_outputs: dict[LayerKey, LayerMetricsOutput] = {}
        for raw in all_layer_counts:
            stage_topo = self._run_meta.get_stage_topology(raw.pp_rank)
            layer_out = compute_layer_metrics(
                iteration=effective_iter,
                raw=raw,
                ep_rank_to_node_id=stage_topo.ep_rank_to_node_id(),
                self_check_mode=self.monitor_config.self_check_mode,
                self_check_atol=self.monitor_config.self_check_atol,
            )
            layer_outputs[raw.key] = layer_out

        return StepMetricsReport(iteration=effective_iter, layer_outputs=layer_outputs)

    def _reset_all_accumulators(self) -> None:
        """Zero and clear microbatch lists across all local layer accumulators."""
        for acc in self._ordered_accumulators:
            acc.reset()

    def finalize(self) -> None:
        """Detach all hooks and reset collector state."""
        for moe_layer in self._attached_moe_layers:
            if getattr(moe_layer, "_moe_monitor_collector", None) is self:
                moe_layer._moe_monitor_collector = None
        self._attached_moe_layers.clear()

        for handle in self._hook_handles:
            handle.remove()
        self._hook_handles.clear()

        self._reset_all_accumulators()
        self._accumulators_by_mod_id.clear()
        self._ordered_accumulators.clear()
        self._step_active = False
        self._initialized = False
        self._current_iteration = None
