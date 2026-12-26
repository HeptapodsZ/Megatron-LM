# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Forward-only execution gating for MoE performance monitoring (v1, Subtask 2.1).

Ensures that MoE monitor count capture executes **strictly once per original training
microbatch forward pass**, while reliably excluding:
- Activation recomputation (full ``recompute_granularity="full"`` uniform/block,
  selective ``recompute_modules=["moe"]``, ``CheckpointWithoutOutput``,
  ``te_checkpoint``, and PyTorch ``torch.utils.checkpoint`` reentrant/non-reentrant);
- Autograd backward passes (``loss.backward()`` / ``torch.autograd.grad()``);
- Evaluation and test modes (``model.eval()``, explicit ``suspend()``/``suspended()``,
  and non-checkpoint ``torch.no_grad()``);
- Megatron inference mode (``InferenceMode.is_active()``);
- ``rerun_state_machine`` in-place reruns (either resetting the invalidated pass via
  callback or skipping duplicate capture);
- MTP layers unless explicitly opted in via ``include_mtp=True``.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING, Literal

import torch

from megatron.core import rerun_state_machine as _rsm_module
from megatron.core.inference.utils import InferenceMode
from megatron.core.tensor_parallel.random import (
    is_checkpoint_forward,
    is_checkpoint_recomputing,
    register_checkpoint_phase_observer,
    unregister_checkpoint_phase_observer,
)

if TYPE_CHECKING:
    from megatron.core.transformer.moe.moe_layer import BaseMoELayer

RerunPolicy = Literal["reset", "skip"]

_RERUN_PASS_STATES = frozenset(
    {
        _rsm_module.RerunState.RERUNNING_IN_PLACE,
        _rsm_module.RerunState.RERUNNING_AGAIN_FROM_CHECKPOINT,
    }
)


def is_in_autograd_backward() -> bool:
    """Return True if the current thread is executing inside PyTorch's autograd backward engine.

    Uses ``torch._C._current_graph_task_id()``, which returns ``-1`` during normal
    forward execution (including ``CheckpointFunction.forward`` and
    ``te_checkpoint`` forward) and a non-negative task ID while executing any
    autograd backward pass (including reentrant and non-reentrant checkpoint
    recomputation and ``torch.autograd.grad``).
    """
    getter = getattr(torch._C, "_current_graph_task_id", None)
    if getter is not None:
        return int(getter()) >= 0
    return False


def get_active_rerun_state() -> tuple[_rsm_module.RerunMode, _rsm_module.RerunState] | None:
    """Passively read the global ``RerunStateMachine`` mode and state without initializing it.

    Unlike ``get_rerun_state_machine()``, this never lazily constructs a global
    instance or emits initialization warnings.

    Returns:
        ``(mode, state)`` if a global ``RerunStateMachine`` exists, else ``None``.
    """
    rsm = getattr(_rsm_module, "_GLOBAL_RERUN_STATE_MACHINE", None)
    if rsm is None:
        return None
    return rsm.mode, rsm.state


class MoEMonitorGate:
    """Explicit forward-phase gate controlling when MoE layers capture raw counts.

    Combines outer training-loop lifecycle windows (for Task 4 Bridge/LM integration)
    with multi-layered execution-phase guards so that only authentic original training
    forwards are counted.

    Args:
        enabled: Master switch. When ``True``, registers a checkpoint phase observer
            so external checkpoint wrappers (e.g. ``te_checkpoint``) distinguish
            original forward from backward recomputation.
        include_mtp: Whether MTP MoE layers (``is_mtp_layer=True``) are allowed to
            capture. Defaults to ``False``.
        require_train_step_window: When ``True``, capture is only permitted while
            inside an explicit :meth:`enter_train_step` / :meth:`train_step` window.
            Production callbacks (Task 4) set this to ``True``; standalone module
            tests may leave it ``False``.
        rerun_policy: Behavior when ``RerunStateMachine`` transitions into an
            in-place rerun pass (``RERUNNING_IN_PLACE`` or
            ``RERUNNING_AGAIN_FROM_CHECKPOINT``):
            - ``"reset"`` (default): if ``on_rerun_reset`` is registered, invokes it
              once on pass entry to discard invalidated Pass-1 microbatch counts and
              captures the clean rerun pass; if no callback is registered, falls back
              to skipping the rerun pass so counts are never duplicated.
            - ``"skip"``: skips capture during rerun passes.
        on_rerun_reset: Optional zero-argument callback invoked once when entering a
            rerun pass under ``rerun_policy="reset"``.
    """

    def __init__(
        self,
        *,
        enabled: bool = True,
        include_mtp: bool = False,
        require_train_step_window: bool = False,
        rerun_policy: RerunPolicy = "reset",
        on_rerun_reset: Callable[[], None] | None = None,
    ) -> None:
        if rerun_policy not in ("reset", "skip"):
            raise ValueError(
                f"MoEMonitorGate.rerun_policy must be 'reset' or 'skip', got {rerun_policy!r}."
            )
        self._enabled: bool = False
        self._include_mtp: bool = bool(include_mtp)
        self._require_train_step_window: bool = bool(require_train_step_window)
        self._in_train_step: bool = False
        self._suspend_depth: int = 0
        self._rerun_policy: RerunPolicy = rerun_policy
        self._on_rerun_reset: Callable[[], None] | None = on_rerun_reset
        self._last_rerun_state: _rsm_module.RerunState | None = None
        self._rerun_reset_count: int = 0
        self._observer_registered: bool = False

        if enabled:
            self.enable()

    @property
    def enabled(self) -> bool:
        """Whether the gate is currently enabled."""
        return self._enabled

    @property
    def include_mtp(self) -> bool:
        """Whether MTP MoE layers are permitted to capture."""
        return self._include_mtp

    @property
    def in_train_step(self) -> bool:
        """Whether an explicit training-step window is currently open."""
        return self._in_train_step

    @property
    def is_suspended(self) -> bool:
        """Whether capture is currently suspended (e.g., during eval or test)."""
        return self._suspend_depth > 0

    @property
    def rerun_reset_count(self) -> int:
        """Number of times ``on_rerun_reset`` has been triggered by rerun transitions."""
        return self._rerun_reset_count

    def enable(self) -> None:
        """Enable capture gating and register checkpoint phase observation (idempotent)."""
        self._enabled = True
        if not self._observer_registered:
            register_checkpoint_phase_observer()
            self._observer_registered = True

    def disable(self) -> None:
        """Disable capture gating and release checkpoint phase observation (idempotent)."""
        self._enabled = False
        if self._observer_registered:
            unregister_checkpoint_phase_observer()
            self._observer_registered = False

    def close(self) -> None:
        """Alias for :meth:`disable` for explicit lifecycle teardown."""
        self.disable()

    def set_on_rerun_reset(self, callback: Callable[[], None] | None) -> None:
        """Register or replace the callback invoked when a rerun pass invalidates Pass 1."""
        self._on_rerun_reset = callback

    def reset_rerun_tracking(self) -> None:
        """Clear cached rerun transition state (called at iteration boundaries)."""
        self._last_rerun_state = None

    def enter_train_step(self) -> None:
        """Open the capture window for a new training iteration."""
        self._in_train_step = True
        self._last_rerun_state = None

    def exit_train_step(self) -> None:
        """Close the capture window at the end of a training iteration."""
        self._in_train_step = False
        self._last_rerun_state = None

    @contextlib.contextmanager
    def train_step(self) -> Iterator[None]:
        """Context manager opening and closing a training-step capture window."""
        self.enter_train_step()
        try:
            yield
        finally:
            self.exit_train_step()

    def suspend(self) -> None:
        """Suspend capture (re-entrant; used during eval/test phases)."""
        self._suspend_depth += 1

    def resume(self) -> None:
        """Resume capture from a prior :meth:`suspend` call."""
        self._suspend_depth = max(0, self._suspend_depth - 1)

    @contextlib.contextmanager
    def suspended(self) -> Iterator[None]:
        """Context manager temporarily suspending capture (e.g., around eval/test)."""
        self.suspend()
        try:
            yield
        finally:
            self.resume()

    def _evaluate_rerun_gate(self, *, mutate: bool) -> tuple[bool, str]:
        active_rerun = get_active_rerun_state()
        if active_rerun is None:
            return True, "allowed"

        mode, state = active_rerun
        if mode == _rsm_module.RerunMode.DISABLED:
            if mutate:
                self._last_rerun_state = state
            return True, "allowed"

        if state in _RERUN_PASS_STATES:
            if self._rerun_policy == "reset" and self._on_rerun_reset is not None:
                if mutate and self._last_rerun_state != state:
                    self._last_rerun_state = state
                    self._rerun_reset_count += 1
                    self._on_rerun_reset()
                return True, "allowed_rerun_reset"
            if mutate:
                self._last_rerun_state = state
            return False, f"rerun_pass_skipped:{state.name}"

        if mutate:
            self._last_rerun_state = state
        return True, "allowed"

    def explain_decision(self, module: BaseMoELayer) -> tuple[bool, str]:
        """Return ``(should_capture, reason)`` without mutating rerun transition state.

        Intended for diagnostics and tests rather than the training hot path.
        """
        if not self._enabled:
            return False, "gate_disabled"
        if self._suspend_depth > 0:
            return False, "gate_suspended"
        if self._require_train_step_window and not self._in_train_step:
            return False, "outside_train_step_window"
        if not module.training:
            return False, "module_eval_mode"
        if InferenceMode.is_active():
            return False, "inference_mode_active"
        if getattr(module, "is_mtp_layer", False) and not self._include_mtp:
            return False, "mtp_excluded"
        if is_checkpoint_recomputing():
            return False, "checkpoint_recomputing"
        if is_in_autograd_backward():
            return False, "autograd_backward_active"
        if not torch.is_grad_enabled() and not is_checkpoint_forward():
            return False, "no_grad_outside_checkpoint_forward"
        return self._evaluate_rerun_gate(mutate=False)

    def should_capture(self, module: BaseMoELayer) -> bool:
        """Hot-path decision: return True iff ``module`` is in an original training forward."""
        if not self._enabled:
            return False
        if self._suspend_depth > 0:
            return False
        if self._require_train_step_window and not self._in_train_step:
            return False
        if not module.training:
            return False
        if InferenceMode.is_active():
            return False
        if getattr(module, "is_mtp_layer", False) and not self._include_mtp:
            return False
        if is_checkpoint_recomputing() or is_in_autograd_backward():
            return False
        if not torch.is_grad_enabled() and not is_checkpoint_forward():
            return False
        allowed, _ = self._evaluate_rerun_gate(mutate=True)
        return allowed
