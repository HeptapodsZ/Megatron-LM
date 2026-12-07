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

"""Configuration dataclass for the v1 MoE layer performance monitoring system."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

VALID_OUTPUT_FORMATS: tuple[str, ...] = ("parquet", "csv")
VALID_SELF_CHECK_MODES: tuple[str, ...] = ("raise", "warn", "off")


@dataclass
class MoEMonitorConfig:
    """Configuration for the v1 pure-counting MoE performance monitor.

    Attributes:
        enabled: Whether MoE performance monitoring is active.
        output_dir: Directory for offline artifacts (consumed by the P1 writer).
            May be ``None`` during in-memory collection and unit testing.
        summary_interval: Iteration interval for emitting ``layer_summary`` scalars.
            Must be ``>= 1``.
        snapshot_interval: Iteration interval for emitting detailed ``expert_loads``
            and ``dispatch_matrix`` snapshots. ``None`` or ``0`` disables snapshots.
        flush_interval: Number of recorded iterations buffered before flushing to disk.
            Must be ``>= 1``.
        output_format: Preferred offline table format (``"parquet"`` or ``"csv"``).
            When ``"parquet"`` is selected and ``pyarrow`` is unavailable, the writer
            falls back to standard-library ``csv``.
        self_check_mode: Action taken when any §5.1 conservation self-check fails:
            ``"raise"`` raises ``ValueError``, ``"warn"`` logs a warning, and
            ``"off"`` disables self-check enforcement.
        self_check_atol: Absolute floating-point tolerance for ratio conservation checks.
        include_mtp_layers: Whether to monitor Multi-Token Prediction (MTP) MoE layers
            (``block="mtp"``). Defaults to ``False`` in v1; the schema preserves
            ``block`` for zero-breaking MTP extension.
    """

    enabled: bool = False
    output_dir: str | None = None
    summary_interval: int = 1
    snapshot_interval: int | None = 10
    flush_interval: int = 10
    output_format: Literal["parquet", "csv"] = "parquet"
    self_check_mode: Literal["raise", "warn", "off"] = "raise"
    self_check_atol: float = 1e-6
    include_mtp_layers: bool = False

    def __post_init__(self) -> None:
        if self.summary_interval < 1:
            raise ValueError(
                f"MoEMonitorConfig.summary_interval must be >= 1, got {self.summary_interval}."
            )
        if self.snapshot_interval is not None and self.snapshot_interval < 0:
            raise ValueError(
                f"MoEMonitorConfig.snapshot_interval must be >= 0 or None, "
                f"got {self.snapshot_interval}."
            )
        if self.flush_interval < 1:
            raise ValueError(
                f"MoEMonitorConfig.flush_interval must be >= 1, got {self.flush_interval}."
            )
        if self.output_format not in VALID_OUTPUT_FORMATS:
            raise ValueError(
                f"MoEMonitorConfig.output_format must be one of {VALID_OUTPUT_FORMATS}, "
                f"got {self.output_format!r}."
            )
        if self.self_check_mode not in VALID_SELF_CHECK_MODES:
            raise ValueError(
                f"MoEMonitorConfig.self_check_mode must be one of {VALID_SELF_CHECK_MODES}, "
                f"got {self.self_check_mode!r}."
            )
        if self.self_check_atol < 0.0:
            raise ValueError(
                f"MoEMonitorConfig.self_check_atol must be >= 0.0, got {self.self_check_atol}."
            )

    def should_record_summary(self, iteration: int) -> bool:
        """Return whether ``iteration`` should record ``layer_summary`` scalars."""
        if not self.enabled or iteration < 1:
            return False
        return iteration % self.summary_interval == 0

    def should_record_snapshot(self, iteration: int) -> bool:
        """Return whether ``iteration`` should record detail snapshots."""
        if not self.enabled or iteration < 1:
            return False
        if self.snapshot_interval is None or self.snapshot_interval <= 0:
            return False
        return iteration % self.snapshot_interval == 0
