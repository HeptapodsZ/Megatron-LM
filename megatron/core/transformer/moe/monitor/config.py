# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Configuration dataclass and schema constants for MoE performance monitoring (v1)."""

from __future__ import annotations

import importlib.util
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from megatron.core.transformer.transformer_config import TransformerConfig

logger = logging.getLogger(__name__)

SCHEMA_VERSION: str = "v1"
RUN_META_FILENAME: str = "run_meta.json"
SHARDS_DIRNAME: str = "shards"

VALID_BLOCKS: tuple[str, ...] = ("decoder", "mtp")
SUPPORTED_STORAGE_FORMATS: tuple[str, ...] = ("parquet", "csv")
CONFIG_STORAGE_FORMATS: tuple[str, ...] = ("auto", "parquet", "csv")


def _validate_positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"MoEMonitorConfig.{name} must be an integer >= 1, got {value!r}.")
    return value


def _validate_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"MoEMonitorConfig.{name} must be a bool, got {type(value).__name__}.")
    return value


def _normalize_virtual_node_map(raw_map: Any) -> dict[int, int] | None:
    if raw_map is None:
        return None
    if not isinstance(raw_map, dict):
        raise ValueError(
            f"MoEMonitorConfig.virtual_node_map must be a dict[int, int] or None, "
            f"got {type(raw_map).__name__}."
        )
    if len(raw_map) == 0:
        raise ValueError("MoEMonitorConfig.virtual_node_map cannot be empty when specified.")

    normalized: dict[int, int] = {}
    for raw_rank, raw_node in raw_map.items():
        if isinstance(raw_rank, bool):
            raise ValueError(
                f"MoEMonitorConfig.virtual_node_map key must be a non-negative int, got {raw_rank!r}."
            )
        if isinstance(raw_rank, str):
            stripped = raw_rank.strip()
            if not stripped.isdigit():
                raise ValueError(
                    f"MoEMonitorConfig.virtual_node_map key must be a non-negative int, "
                    f"got {raw_rank!r}."
                )
            rank_int = int(stripped)
        elif isinstance(raw_rank, int):
            rank_int = raw_rank
        else:
            raise ValueError(
                f"MoEMonitorConfig.virtual_node_map key must be a non-negative int, got {raw_rank!r}."
            )

        if rank_int < 0:
            raise ValueError(
                f"MoEMonitorConfig.virtual_node_map rank key must be >= 0, got {rank_int}."
            )

        if isinstance(raw_node, bool) or not isinstance(raw_node, int) or raw_node < 0:
            raise ValueError(
                f"MoEMonitorConfig.virtual_node_map[{rank_int}] node_id must be an integer >= 0, "
                f"got {raw_node!r}."
            )

        if rank_int in normalized and normalized[rank_int] != raw_node:
            raise ValueError(
                f"MoEMonitorConfig.virtual_node_map contains duplicate conflicting entries for "
                f"rank {rank_int}."
            )
        normalized[rank_int] = raw_node

    return normalized


def is_pyarrow_available() -> bool:
    """Return True when the optional ``pyarrow`` package can be imported."""
    return importlib.util.find_spec("pyarrow") is not None


@dataclass
class MoEMonitorConfig:
    """Configuration for v1 count-based MoE performance monitoring.

    The v1 monitor captures forward-only routing load (valid vs. padding) and
    All-to-All dispatch traffic matrices under ``alltoall`` with ``ETP=1, EDP=1``,
    dropless routing, no quantization alignment padding, no EP overlap, and
    ``cuda_graph_impl="none"``.

    Attributes:
        enabled: Master switch for MoE monitoring. When ``False``, monitoring is
            completely bypassed with zero runtime overhead.
        output_dir: Root directory where ``run_meta.json`` and PP-sharded metric
            tables under ``shards/`` are written. Required when ``enabled=True``.
        summary_interval: Iteration interval for emitting ``layer_summary`` rows
            (default ``1``).
        snapshot_interval: Iteration interval for emitting detailed
            ``expert_loads`` and ``dispatch_matrix`` snapshots (default ``1``).
        storage_format: Shard output format policy: ``"auto"`` prefers Parquet
            when ``pyarrow`` is installed and falls back to stdlib CSV;
            ``"parquet"`` requires ``pyarrow``; ``"csv"`` forces CSV.
        flush_interval: Number of buffered summary intervals between disk flushes
            in training-side writers (default ``1``).
        strict_validation: Whether to enforce strict v1 guardrail and
            conservation assertions (default ``True``).
        include_mtp: Whether to include Multi-Token Prediction (MTP) MoE layers
            under ``block="mtp"``. Defaults to ``False`` (decoder layers only).
        run_id: Optional human-readable identifier persisted into ``run_meta.json``.
        virtual_node_map: Optional testing override mapping ``global_rank -> node_id``
            to simulate multi-node topologies on a single host.
    """

    enabled: bool = False
    output_dir: str | None = None
    summary_interval: int = 1
    snapshot_interval: int = 1
    storage_format: Literal["auto", "parquet", "csv"] = "auto"
    flush_interval: int = 1
    strict_validation: bool = True
    include_mtp: bool = False
    run_id: str | None = None
    virtual_node_map: dict[int, int] | None = None

    def __post_init__(self) -> None:
        self._validate_fields()

    def _validate_fields(self) -> None:
        _validate_bool(self.enabled, "enabled")
        _validate_bool(self.strict_validation, "strict_validation")
        _validate_bool(self.include_mtp, "include_mtp")
        _validate_positive_int(self.summary_interval, "summary_interval")
        _validate_positive_int(self.snapshot_interval, "snapshot_interval")
        _validate_positive_int(self.flush_interval, "flush_interval")

        if self.storage_format not in CONFIG_STORAGE_FORMATS:
            raise ValueError(
                f"MoEMonitorConfig.storage_format must be one of {CONFIG_STORAGE_FORMATS}, "
                f"got {self.storage_format!r}."
            )

        if self.output_dir is not None:
            if isinstance(self.output_dir, Path):
                self.output_dir = str(self.output_dir)
            if not isinstance(self.output_dir, str) or not self.output_dir.strip():
                raise ValueError(
                    f"MoEMonitorConfig.output_dir must be a non-empty string or None, "
                    f"got {self.output_dir!r}."
                )

        if self.run_id is not None:
            if not isinstance(self.run_id, str) or not self.run_id.strip():
                raise ValueError(
                    f"MoEMonitorConfig.run_id must be a non-empty string or None, "
                    f"got {self.run_id!r}."
                )

        self.virtual_node_map = _normalize_virtual_node_map(self.virtual_node_map)

    def resolve_storage_format(self) -> Literal["parquet", "csv"]:
        """Resolve ``storage_format`` to the concrete on-disk format (``parquet`` or ``csv``).

        Returns:
            Either ``"parquet"`` or ``"csv"`` matching the v1 offline schema contract.

        Raises:
            ImportError: If ``storage_format="parquet"`` is explicitly requested
                while ``pyarrow`` is not installed.
            ValueError: If ``storage_format`` is not a recognized option.
        """
        if self.storage_format == "csv":
            return "csv"
        if self.storage_format == "parquet":
            if not is_pyarrow_available():
                raise ImportError(
                    "MoEMonitorConfig.storage_format='parquet' requires 'pyarrow', which is not "
                    "installed. Install pyarrow or set storage_format='csv' or 'auto'."
                )
            return "parquet"
        if self.storage_format == "auto":
            if is_pyarrow_available():
                return "parquet"
            logger.warning(
                "pyarrow is not installed; MoEMonitorConfig.storage_format='auto' is falling "
                "back to stdlib 'csv'."
            )
            return "csv"
        raise ValueError(
            f"Unsupported MoEMonitorConfig.storage_format={self.storage_format!r}; "
            f"expected one of {CONFIG_STORAGE_FORMATS}."
        )

    def finalize(self) -> MoEMonitorConfig:
        """Validate all fields and enabled-state preconditions.

        Called during Bridge ``ConfigContainer.validate()`` and Core monitor startup.

        Returns:
            ``self`` after validation.

        Raises:
            ValueError: If any field is invalid or ``output_dir`` is missing when enabled.
            ImportError: If ``storage_format='parquet'`` is requested without ``pyarrow``.
        """
        self._validate_fields()
        if self.enabled:
            if self.output_dir is None or not self.output_dir.strip():
                raise ValueError(
                    "MoEMonitorConfig.output_dir must be set to a non-empty directory path when "
                    "MoEMonitorConfig.enabled is True."
                )
            self.resolve_storage_format()
        return self

    def to_meta_dict(self, *, resolved_storage_format: str | None = None) -> dict[str, Any]:
        """Serialize static monitor settings matching ``run_meta.json`` ``monitor_config`` schema.

        Args:
            resolved_storage_format: Optional pre-resolved concrete storage format
                (``"parquet"`` or ``"csv"``). When omitted, calls
                :meth:`resolve_storage_format`.

        Returns:
            Dictionary matching ``moe_monitor_offline.schema.MonitorConfigMeta``.
        """
        effective_format = (
            resolved_storage_format
            if resolved_storage_format is not None
            else self.resolve_storage_format()
        )
        if effective_format not in SUPPORTED_STORAGE_FORMATS:
            raise ValueError(
                f"Resolved storage_format must be one of {SUPPORTED_STORAGE_FORMATS}, "
                f"got {effective_format!r}."
            )
        return {
            "summary_interval": self.summary_interval,
            "snapshot_interval": self.snapshot_interval,
            "storage_format": effective_format,
            "strict_validation": self.strict_validation,
        }


def resolve_moe_monitor_config(
    config: TransformerConfig | MoEMonitorConfig | None,
) -> MoEMonitorConfig | None:
    """Extract a ``MoEMonitorConfig`` from a ``TransformerConfig`` or pass it through.

    Args:
        config: Either a ``MoEMonitorConfig``, a ``TransformerConfig`` (or subclass
            holding ``moe_monitor``), or ``None``.

    Returns:
        The resolved ``MoEMonitorConfig`` instance, or ``None`` if unset.
    """
    if config is None or isinstance(config, MoEMonitorConfig):
        return config
    return getattr(config, "moe_monitor", None)
