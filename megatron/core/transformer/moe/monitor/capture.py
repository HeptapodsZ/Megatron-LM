# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Low-overhead forward count capture for MoE performance monitoring (v1, Subtasks 2.2-2.4).

Captures per-microbatch routing load decomposed into ``total`` / ``valid`` / ``padding``
and the forward All-to-All dispatch matrix ``M_mb[src_ep_rank, dst_ep_rank]`` by:
1. Reading ``padding_mask`` (true Megatron-Core polarity: ``True = padding``,
   ``False = valid``) aligned to ``routing_map`` after ``MoELayer.route()`` with a
   zero-kernel fast path when ``padding_mask is None``;
2. Reusing ``MoEAlltoAllTokenDispatcher.preprocess()``'s existing single
   ``tp_ep_group`` all-gather (zero extra collectives for ``EP > 1``) and handling
   ``EP == 1`` locally;
3. Piggybacking a single compact 1D ``int64`` DtoH transfer onto the dispatcher's
   existing ``cuda_dtoh_stream`` and ``d2h_event.synchronize()`` (zero extra GPU syncs);
4. Executing strictly inside ``torch.no_grad()`` on detached integer tensors with
   zero RNG state side effects and zero overhead when disabled.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch

from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer.moe.monitor.config import MoEMonitorConfig
from megatron.core.transformer.moe.monitor.gating import MoEMonitorGate
from megatron.core.transformer.moe.monitor.topology import (
    LocalModelScanResult,
    LocalMoELayerInfo,
    scan_local_moe_layers,
)
from megatron.core.transformer.moe.monitor.validation import MoEMonitorValidationError

if TYPE_CHECKING:
    from megatron.core.transformer.moe.moe_layer import BaseMoELayer
    from megatron.core.transformer.moe.token_dispatcher import MoEAlltoAllTokenDispatcher


@dataclass(frozen=True)
class RawMicrobatchSample:
    """Host-side immutable count snapshot for one MoE layer on one training microbatch.

    Holds only NumPy/Python integers (zero GPU tensor or autograd graph references).

    Attributes:
        block: Layer block identifier (``"decoder"`` or ``"mtp"``).
        layer_id: Globally unique 1-based layer number within ``block``.
        ep_group_id: Expert-parallel group index (always ``0`` in v1).
        ep_size: Number of ranks in the EP group.
        num_experts: Total routed experts ``E`` in this layer.
        router_topk: Number of experts selected per token ``k``.
        expert_total_load: Shape ``(E,)`` ``int64`` array of total routed assignments
            (``valid + padding``) across the EP group.
        expert_valid_load: Shape ``(E,)`` ``int64`` array of valid-token assignments.
        expert_padding_load: Shape ``(E,)`` ``int64`` array of padding-token assignments.
        dispatch_matrix: Shape ``(EP, EP)`` ``int64`` matrix ``M_mb[src, dst]`` of
            forward All-to-All dispatched rows (including valid and padding tokens).
        t_valid: Global valid input token count ``T_valid`` across the EP group.
        t_padding: Global padding input token count ``T_padding`` across the EP group.
        has_padding_mask: Whether a non-None ``padding_mask`` was supplied.
    """

    block: str
    layer_id: int
    ep_group_id: int
    ep_size: int
    num_experts: int
    router_topk: int
    expert_total_load: np.ndarray
    expert_valid_load: np.ndarray
    expert_padding_load: np.ndarray
    dispatch_matrix: np.ndarray
    t_valid: int
    t_padding: int
    has_padding_mask: bool

    @property
    def layer_key(self) -> tuple[str, int]:
        """Globally unique ``(block, layer_id)`` key."""
        return (self.block, self.layer_id)

    @property
    def num_local_experts(self) -> int:
        """Number of contiguous experts hosted by each EP rank."""
        return self.num_experts // self.ep_size

    @property
    def rank_total_load(self) -> np.ndarray:
        """Per-EP-rank total load of shape ``(EP,)``."""
        return self.expert_total_load.reshape(self.ep_size, self.num_local_experts).sum(axis=1)

    @property
    def rank_valid_load(self) -> np.ndarray:
        """Per-EP-rank valid load of shape ``(EP,)``."""
        return self.expert_valid_load.reshape(self.ep_size, self.num_local_experts).sum(axis=1)

    @property
    def rank_padding_load(self) -> np.ndarray:
        """Per-EP-rank padding load of shape ``(EP,)``."""
        return self.expert_padding_load.reshape(self.ep_size, self.num_local_experts).sum(axis=1)


@dataclass
class _ActiveForwardContext:
    """Transient per-forward state bridging ``MoELayer.route()`` to ``dispatcher.preprocess()``."""

    num_local_tokens: int
    has_padding_mask: bool
    local_padding_tokens_per_expert: torch.Tensor | None = None
    t_local_padding_tensor: torch.Tensor | None = None


@dataclass
class _PendingCapturePayload:
    """Compact packed 1D ``int64`` payload staged for async DtoH on ``cuda_dtoh_stream``."""

    has_padding_mask: bool
    buffer: torch.Tensor | np.ndarray
    t_valid_fast: int | None = None
    transferred: bool = False

    def transfer_to_cpu(self, *, record_stream: bool) -> None:
        """Schedule async GPU->CPU transfer on the active CUDA stream (or view on CPU)."""
        if self.transferred:
            return
        buf = self.buffer
        if torch.is_tensor(buf):
            if buf.is_cuda:
                # Match moe_utils.maybe_move_tensor_to_cpu(..., as_numpy=True, record_stream=...)
                # without importing moe_utils at module load time (avoids transformer_engine cycle).
                cpu_arr = buf.to(torch.device("cpu"), non_blocking=True).numpy()
                if record_stream:
                    buf.record_stream(torch.cuda.current_stream())
                self.buffer = cpu_arr
            else:
                self.buffer = buf.detach().cpu().numpy()
        self.transferred = True


class MoELayerCaptureHook:
    """Per-layer capture hook bound to one ``MoELayer`` and its ``MoEAlltoAllTokenDispatcher``.

    Args:
        layer_info: Static metadata from :func:`scan_local_moe_layers`.
        ep_size: Expert-parallel group size for this layer.
        ep_rank: Local rank within the EP group.
        gate: Shared :class:`MoEMonitorGate` governing original-forward filtering.
        on_sample: Callback invoked with each completed :class:`RawMicrobatchSample`.
        strict_validation: When ``True``, verifies v1 integer conservation invariants
            on every captured sample on host CPU.
        capture_only_ep_rank_0: When ``True`` (Scheme B default), all EP ranks still
            participate identically in the piggybacked ``tp_ep_group`` gather, while
            only ``ep_rank == 0`` stages the compact DtoH buffer and emits samples.
    """

    def __init__(
        self,
        *,
        layer_info: LocalMoELayerInfo,
        ep_size: int,
        ep_rank: int,
        gate: MoEMonitorGate,
        on_sample: Callable[[RawMicrobatchSample], None],
        strict_validation: bool = True,
        capture_only_ep_rank_0: bool = True,
    ) -> None:
        if layer_info.num_experts % ep_size != 0:
            raise ValueError(
                f"num_experts ({layer_info.num_experts}) must be divisible by ep_size ({ep_size})."
            )
        self.block: str = layer_info.block
        self.layer_id: int = layer_info.layer_id
        self.ep_group_id: int = 0
        self.ep_size: int = ep_size
        self.ep_rank: int = ep_rank
        self.num_experts: int = layer_info.num_experts
        self.num_local_experts: int = layer_info.num_experts // ep_size
        self.router_topk: int = layer_info.router_topk
        self.gate: MoEMonitorGate = gate
        self._on_sample: Callable[[RawMicrobatchSample], None] = on_sample
        self.strict_validation: bool = bool(strict_validation)
        self.capture_only_ep_rank_0: bool = bool(capture_only_ep_rank_0)
        self.active_context: _ActiveForwardContext | None = None

    @property
    def should_emit_locally(self) -> bool:
        """Return True if this rank should perform DtoH and emit samples."""
        return (not self.capture_only_ep_rank_0) or (self.ep_rank == 0)

    def should_capture(self, module: BaseMoELayer) -> bool:
        """Delegate original-forward admission check to the shared gate."""
        return self.gate.should_capture(module)

    def begin_forward(
        self,
        *,
        routing_map: torch.Tensor,
        padding_mask: torch.Tensor | None,
    ) -> _ActiveForwardContext:
        """Capture local token counts and optional padding-expert counts after ``route()``.

        Uses true Megatron-Core ``padding_mask`` polarity (``True = padding``,
        ``False = valid``) and static-shape boolean ops so no GPU->CPU synchronization
        is introduced. When ``padding_mask is None``, performs zero GPU kernel launches.
        """
        with torch.no_grad():
            if routing_map.dim() != 2 or routing_map.size(1) != self.num_experts:
                raise ValueError(
                    f"Expected 2D routing_map with {self.num_experts} experts on layer "
                    f"({self.block}, {self.layer_id}), got shape {tuple(routing_map.shape)}."
                )
            num_local_tokens = int(routing_map.size(0))

            if padding_mask is None:
                ctx = _ActiveForwardContext(
                    num_local_tokens=num_local_tokens,
                    has_padding_mask=False,
                )
                self.active_context = ctx
                return ctx

            flat_pad = padding_mask.detach().reshape(-1)
            if flat_pad.dtype != torch.bool:
                flat_pad = flat_pad.bool()
            if flat_pad.numel() != num_local_tokens:
                raise ValueError(
                    f"MoE monitor padding_mask numel ({flat_pad.numel()}) does not match "
                    f"routing_map.size(0) ({num_local_tokens}) on layer "
                    f"({self.block}, {self.layer_id})."
                )
            if flat_pad.device != routing_map.device:
                flat_pad = flat_pad.to(device=routing_map.device, non_blocking=True)

            # Static-shape bitwise AND avoids dynamic-shape boolean indexing (no GPU sync).
            # True = padding token, False = valid token (moe_utils.py:165, router.py:583).
            t_local_padding = flat_pad.sum(dtype=torch.long)
            local_padding_per_expert = (routing_map.detach() & flat_pad.unsqueeze(1)).sum(
                dim=0, dtype=torch.long
            )
            ctx = _ActiveForwardContext(
                num_local_tokens=num_local_tokens,
                has_padding_mask=True,
                local_padding_tokens_per_expert=local_padding_per_expert,
                t_local_padding_tensor=t_local_padding,
            )
            self.active_context = ctx
            return ctx

    def build_gather_payload(
        self,
        num_local_tokens_per_expert: torch.Tensor,
        active_ctx: _ActiveForwardContext,
    ) -> torch.Tensor:
        """Pack local counts onto ``num_local_tokens_per_expert`` for one ``tp_ep`` gather.

        Runs identically on every rank in ``ep_group`` when ``ep_size > 1`` so the
        existing ``gather_from_sequence_parallel_region`` collective carries all v1
        counts in a single collective launch:
        - ``padding_mask is None``: ``[num_local_tokens_per_expert (E), t_local_valid (1)]``
        - ``padding_mask is not None``:
          ``[num_local_tokens_per_expert (E), local_padding_per_expert (E), t_local_valid (1), t_local_padding (1)]``
        """
        with torch.no_grad():
            local_tot = num_local_tokens_per_expert.detach().to(torch.long)
            if not active_ctx.has_padding_mask:
                t_valid_1 = torch.full(
                    (1,),
                    active_ctx.num_local_tokens,
                    dtype=torch.long,
                    device=local_tot.device,
                )
                return torch.cat((local_tot, t_valid_1), dim=0)

            if (
                active_ctx.local_padding_tokens_per_expert is None
                or active_ctx.t_local_padding_tensor is None
            ):
                raise RuntimeError("Missing padding count tensors for has_padding_mask=True.")

            local_pad = active_ctx.local_padding_tokens_per_expert.to(
                device=local_tot.device, dtype=torch.long
            )
            t_pad_1 = active_ctx.t_local_padding_tensor.reshape(1).to(
                device=local_tot.device, dtype=torch.long
            )
            t_val_1 = active_ctx.num_local_tokens - t_pad_1
            return torch.cat((local_tot, local_pad, t_val_1, t_pad_1), dim=0)

    def stage_from_global_gather(
        self,
        packed_global: torch.Tensor,
        active_ctx: _ActiveForwardContext,
    ) -> _PendingCapturePayload | None:
        """Derive ``expert_total_load``, ``M_mb``, and token totals from gathered payload.

        Args:
            packed_global: Tensor of shape ``[tp_size=1, ep_size, payload_len]``
                produced by ``MoEAlltoAllTokenDispatcher.preprocess()``.
            active_ctx: Active forward context from :meth:`begin_forward`.

        Returns:
            A :class:`_PendingCapturePayload` ready for async DtoH on ``cuda_dtoh_stream``,
            or ``None`` on non-emitting EP ranks when ``capture_only_ep_rank_0=True``.
        """
        if not self.should_emit_locally:
            return None

        with torch.no_grad():
            if (
                packed_global.dim() != 3
                or packed_global.size(0) != 1
                or packed_global.size(1) != self.ep_size
            ):
                raise ValueError(
                    f"MoE monitor v1 requires packed_global shape (1, {self.ep_size}, *), "
                    f"got {tuple(packed_global.shape)} (ETP must be 1)."
                )

            g_all = packed_global[0].detach()
            num_experts = self.num_experts
            g_total = g_all[:, :num_experts]

            # Per-expert global total load [E]
            expert_total = g_total.sum(dim=0)
            # Forward dispatch matrix M_mb[src_ep_rank, dst_ep_rank] flattened to [EP * EP]
            dispatch_flat = (
                g_total.reshape(self.ep_size, self.ep_size, self.num_local_experts)
                .sum(dim=2)
                .reshape(-1)
            )

            if not active_ctx.has_padding_mask:
                t_valid_1 = g_all[:, num_experts].sum().reshape(1)
                packed_buf = torch.cat((expert_total, dispatch_flat, t_valid_1), dim=0)
            else:
                g_pad = g_all[:, num_experts : 2 * num_experts]
                expert_pad = g_pad.sum(dim=0)
                t_valid_1 = g_all[:, 2 * num_experts].sum().reshape(1)
                t_pad_1 = g_all[:, 2 * num_experts + 1].sum().reshape(1)
                packed_buf = torch.cat(
                    (expert_total, expert_pad, dispatch_flat, t_valid_1, t_pad_1), dim=0
                )

            return _PendingCapturePayload(
                has_padding_mask=active_ctx.has_padding_mask,
                buffer=packed_buf,
            )

    def stage_from_local_only(
        self,
        num_local_tokens_per_expert: torch.Tensor,
        active_ctx: _ActiveForwardContext,
    ) -> _PendingCapturePayload | None:
        """Stage counts for the ``ep_size == 1, tp_size == 1`` dispatcher branch."""
        if not self.should_emit_locally:
            return None

        with torch.no_grad():
            expert_total = num_local_tokens_per_expert.detach().to(torch.long)
            dispatch_flat = expert_total.sum().reshape(1)

            if not active_ctx.has_padding_mask:
                packed_buf = torch.cat((expert_total, dispatch_flat), dim=0)
                return _PendingCapturePayload(
                    has_padding_mask=False,
                    buffer=packed_buf,
                    t_valid_fast=active_ctx.num_local_tokens,
                )

            if (
                active_ctx.local_padding_tokens_per_expert is None
                or active_ctx.t_local_padding_tensor is None
            ):
                raise RuntimeError("Missing padding count tensors for has_padding_mask=True.")

            expert_pad = active_ctx.local_padding_tokens_per_expert.to(
                device=expert_total.device, dtype=torch.long
            )
            t_pad_1 = active_ctx.t_local_padding_tensor.reshape(1).to(
                device=expert_total.device, dtype=torch.long
            )
            t_val_1 = active_ctx.num_local_tokens - t_pad_1
            packed_buf = torch.cat(
                (expert_total, expert_pad, dispatch_flat, t_val_1, t_pad_1), dim=0
            )
            return _PendingCapturePayload(
                has_padding_mask=True,
                buffer=packed_buf,
            )

    def complete_forward(self, pending: _PendingCapturePayload) -> RawMicrobatchSample:
        """Unpack synchronized CPU buffer into a :class:`RawMicrobatchSample` and emit it."""
        if not pending.transferred:
            pending.transfer_to_cpu(record_stream=False)

        arr = np.asarray(pending.buffer, dtype=np.int64).copy()
        num_experts = self.num_experts
        ep_size = self.ep_size
        mat_len = ep_size * ep_size

        if not pending.has_padding_mask:
            expert_total = arr[:num_experts]
            dispatch_mat = arr[num_experts : num_experts + mat_len].reshape(ep_size, ep_size)
            t_valid = (
                int(pending.t_valid_fast)
                if pending.t_valid_fast is not None
                else int(arr[num_experts + mat_len])
            )
            t_padding = 0
            expert_padding = np.zeros(num_experts, dtype=np.int64)
            expert_valid = expert_total.copy()
        else:
            expert_total = arr[:num_experts]
            expert_padding = arr[num_experts : 2 * num_experts]
            expert_valid = expert_total - expert_padding
            mat_start = 2 * num_experts
            dispatch_mat = arr[mat_start : mat_start + mat_len].reshape(ep_size, ep_size)
            t_valid = int(arr[mat_start + mat_len])
            t_padding = int(arr[mat_start + mat_len + 1])

        sample = RawMicrobatchSample(
            block=self.block,
            layer_id=self.layer_id,
            ep_group_id=self.ep_group_id,
            ep_size=ep_size,
            num_experts=num_experts,
            router_topk=self.router_topk,
            expert_total_load=expert_total,
            expert_valid_load=expert_valid,
            expert_padding_load=expert_padding,
            dispatch_matrix=dispatch_mat,
            t_valid=t_valid,
            t_padding=t_padding,
            has_padding_mask=pending.has_padding_mask,
        )

        if self.strict_validation:
            self._validate_sample_invariants(sample)

        self._on_sample(sample)
        return sample

    def _validate_sample_invariants(self, sample: RawMicrobatchSample) -> None:
        violations: list[str] = []
        if np.any(sample.expert_total_load < 0):
            violations.append("Negative expert_total_load captured.")
        if np.any(sample.expert_valid_load < 0):
            violations.append("Negative expert_valid_load captured (padding exceeded total).")
        if np.any(sample.expert_padding_load < 0):
            violations.append("Negative expert_padding_load captured.")
        if np.any(sample.dispatch_matrix < 0):
            violations.append("Negative dispatch_matrix entry captured.")
        if sample.t_valid < 0 or sample.t_padding < 0:
            violations.append(
                f"Negative token counts captured: t_valid={sample.t_valid}, t_padding={sample.t_padding}."
            )
        if not np.array_equal(
            sample.expert_total_load, sample.expert_valid_load + sample.expert_padding_load
        ):
            violations.append("expert_total_load != expert_valid_load + expert_padding_load.")
        if not np.array_equal(sample.dispatch_matrix.sum(axis=0), sample.rank_total_load):
            violations.append(
                f"Rank load conservation violated: col_sum(M)={sample.dispatch_matrix.sum(axis=0).tolist()} "
                f"!= rank_total_load={sample.rank_total_load.tolist()}."
            )
        expected_valid_rows = sample.t_valid * sample.router_topk
        expected_pad_rows = sample.t_padding * sample.router_topk
        actual_valid_rows = int(sample.expert_valid_load.sum())
        actual_pad_rows = int(sample.expert_padding_load.sum())
        actual_dispatch_rows = int(sample.dispatch_matrix.sum())
        if actual_valid_rows != expected_valid_rows:
            violations.append(
                f"Valid token conservation violated: sum(valid_load)={actual_valid_rows} "
                f"!= t_valid*k={expected_valid_rows}."
            )
        if actual_pad_rows != expected_pad_rows:
            violations.append(
                f"Padding token conservation violated: sum(padding_load)={actual_pad_rows} "
                f"!= t_padding*k={expected_pad_rows}."
            )
        if actual_dispatch_rows != expected_valid_rows + expected_pad_rows:
            violations.append(
                f"Dispatch row conservation violated: sum(M)={actual_dispatch_rows} "
                f"!= (t_valid + t_padding)*k={expected_valid_rows + expected_pad_rows}."
            )
        if violations:
            raise MoEMonitorValidationError(
                [f"Layer ({sample.block}, {sample.layer_id}): {msg}" for msg in violations]
            )

    def end_forward(self, dispatcher: MoEAlltoAllTokenDispatcher | None) -> None:
        """Clear transient per-forward context and guard against aborted-forward leaks."""
        self.active_context = None
        if dispatcher is not None and getattr(dispatcher, "_moe_monitor_pending", None) is not None:
            dispatcher._moe_monitor_pending = None


class MoEMonitorCaptureManager:
    """Binds :class:`MoELayerCaptureHook` instances to discovered local MoE layers.

    Serves as the clean boundary between Task 1 (static topology scan), Task 2
    (forward gating and raw microbatch capture), and Tasks 3/4 (training-side
    accumulator and Bridge/LM lifecycle callbacks).

    When ``monitor_config.enabled`` is ``False``, :meth:`attach` is a complete no-op
    leaving ``_moe_monitor_hook = None`` on every layer and dispatcher.
    """

    def __init__(
        self,
        monitor_config: MoEMonitorConfig,
        *,
        gate: MoEMonitorGate | None = None,
        on_sample: Callable[[RawMicrobatchSample], None] | None = None,
        require_train_step_window: bool = False,
        capture_only_ep_rank_0: bool = True,
    ) -> None:
        self.monitor_config: MoEMonitorConfig = monitor_config
        self.capture_only_ep_rank_0: bool = bool(capture_only_ep_rank_0)
        self._recorded_samples: list[RawMicrobatchSample] = []
        self._external_on_sample: Callable[[RawMicrobatchSample], None] | None = on_sample
        self._gate: MoEMonitorGate = (
            gate
            if gate is not None
            else MoEMonitorGate(
                enabled=monitor_config.enabled,
                include_mtp=monitor_config.include_mtp,
                require_train_step_window=require_train_step_window,
            )
        )
        self._hooks: dict[tuple[str, int], MoELayerCaptureHook] = {}
        self._bound_layers: list[tuple[BaseMoELayer, MoEAlltoAllTokenDispatcher]] = []

    @property
    def gate(self) -> MoEMonitorGate:
        """Shared :class:`MoEMonitorGate` governing all attached layers."""
        return self._gate

    @property
    def hooks(self) -> dict[tuple[str, int], MoELayerCaptureHook]:
        """Attached layer hooks keyed by globally unique ``(block, layer_id)``."""
        return dict(self._hooks)

    @property
    def is_attached(self) -> bool:
        """Whether hooks are currently bound to model modules."""
        return len(self._bound_layers) > 0

    @property
    def samples(self) -> list[RawMicrobatchSample]:
        """Captured samples buffered internally when no external ``on_sample`` sink is set."""
        return list(self._recorded_samples)

    def clear_samples(self) -> None:
        """Clear the internal sample buffer (also usable as ``on_rerun_reset``)."""
        self._recorded_samples.clear()

    def _handle_sample(self, sample: RawMicrobatchSample) -> None:
        if self._external_on_sample is not None:
            self._external_on_sample(sample)
        else:
            self._recorded_samples.append(sample)

    def attach(
        self,
        model: torch.nn.Module | list[torch.nn.Module] | None = None,
        *,
        local_scan: LocalModelScanResult | None = None,
        pg_collection: ProcessGroupCollection | None = None,
    ) -> dict[tuple[str, int], MoELayerCaptureHook]:
        """Attach lightweight capture hooks to all local MoE layers.

        Args:
            model: Local model or list of VPP chunks. Required when ``local_scan``
                is ``None`` and monitoring is enabled.
            local_scan: Pre-computed :class:`LocalModelScanResult` from Task 1's
                :func:`collect_run_metadata` or :func:`scan_local_moe_layers`.
            pg_collection: Optional ``ProcessGroupCollection`` used only when
                ``local_scan`` is omitted.

        Returns:
            Dictionary of attached :class:`MoELayerCaptureHook` instances keyed by
            ``(block, layer_id)``. Empty when ``monitor_config.enabled`` is ``False``.
        """
        if not self.monitor_config.enabled:
            self._gate.disable()
            return {}

        if self._bound_layers:
            self.detach()

        if local_scan is None:
            if model is None:
                raise ValueError(
                    "Either 'model' or 'local_scan' must be provided to MoEMonitorCaptureManager.attach()."
                )
            local_scan = scan_local_moe_layers(
                model,
                pg_collection=pg_collection,
                include_mtp=self.monitor_config.include_mtp,
            )

        from megatron.core.transformer.moe.token_dispatcher import MoEAlltoAllTokenDispatcher

        self._gate.enable()
        for layer_info in local_scan.layers:
            module = local_scan.layer_modules[layer_info.key]
            dispatcher = getattr(module, "token_dispatcher", None)
            if not isinstance(dispatcher, MoEAlltoAllTokenDispatcher):
                raise MoEMonitorValidationError(
                    [
                        f"Layer {layer_info.key} uses {type(dispatcher).__name__}; "
                        f"v1 capture requires MoEAlltoAllTokenDispatcher."
                    ]
                )
            hook = MoELayerCaptureHook(
                layer_info=layer_info,
                ep_size=local_scan.ep_size,
                ep_rank=local_scan.ep_rank,
                gate=self._gate,
                on_sample=self._handle_sample,
                strict_validation=self.monitor_config.strict_validation,
                capture_only_ep_rank_0=self.capture_only_ep_rank_0,
            )
            module._moe_monitor_hook = hook
            dispatcher._moe_monitor_hook = hook
            dispatcher._moe_monitor_pending = None
            self._hooks[layer_info.key] = hook
            self._bound_layers.append((module, dispatcher))

        return dict(self._hooks)

    def detach(self) -> None:
        """Remove all capture hooks from model modules and disable checkpoint observation."""
        for module, dispatcher in self._bound_layers:
            module._moe_monitor_hook = None
            dispatcher._moe_monitor_hook = None
            dispatcher._moe_monitor_pending = None
        for hook in self._hooks.values():
            hook.active_context = None
        self._bound_layers.clear()
        self._hooks.clear()
        self._gate.disable()
