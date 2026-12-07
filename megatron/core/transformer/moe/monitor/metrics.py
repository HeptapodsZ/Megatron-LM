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

"""Pure-NumPy v1 MoE metrics computation engine and §5.1 conservation self-checks."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from megatron.core.transformer.moe.monitor.topology import BlockType, LayerKey

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class LayerRawCounts:
    """Raw step-level counts gathered for a single MoE layer on the writer rank.

    Attributes:
        block: ``"decoder"`` or ``"mtp"``.
        layer_id: 1-based global layer index within ``block``.
        pp_rank: Pipeline parallel rank hosting this MoE layer.
        ep_group_id: Expert parallel group identifier (always ``0`` in v1).
        num_experts: Number of logical routed experts ``E``.
        num_local_experts: Number of local experts per EP rank ``L = E // EP``.
        ep_size: Expert parallel group size ``EP``.
        topk: Number of experts selected per token ``k``.
        num_microbatches: Number of original forward microbatches counted in this iter.
        t_valid: Total valid input tokens across the EP group in this iter.
        t_padding: Total padding input tokens across the EP group in this iter.
        expert_total_load: ``int64`` array of shape ``[E]`` (valid + padding).
        expert_padding_load: ``int64`` array of shape ``[E]`` (padding only).
        dispatch_matrix: ``int64`` array of shape ``[EP, EP]``, ``M[i, j]``.
        rank_total_mb: ``int64`` array of shape ``[N_mb, EP]``, per-microbatch total
            load on each destination EP rank.
        rank_padding_mb: ``int64`` array of shape ``[N_mb, EP]``, per-microbatch padding
            load on each destination EP rank.
        inter_send_mb: ``int64`` array of shape ``[N_mb, EP]``, per-microbatch inter-node
            sent rows per EP rank.
        inter_recv_mb: ``int64`` array of shape ``[N_mb, EP]``, per-microbatch inter-node
            received rows per EP rank.
    """

    block: BlockType
    layer_id: int
    pp_rank: int
    ep_group_id: int
    num_experts: int
    num_local_experts: int
    ep_size: int
    topk: int
    num_microbatches: int
    t_valid: int
    t_padding: int
    expert_total_load: np.ndarray
    expert_padding_load: np.ndarray
    dispatch_matrix: np.ndarray
    rank_total_mb: np.ndarray
    rank_padding_mb: np.ndarray
    inter_send_mb: np.ndarray
    inter_recv_mb: np.ndarray

    @property
    def key(self) -> LayerKey:
        """Return canonical ``LayerKey``."""
        return LayerKey(block=self.block, layer_id=self.layer_id)


@dataclass(frozen=True)
class ExpertLoadDetail:
    """Per-layer detail counts for ``expert_loads`` (shape ``[E]`` arrays)."""

    iteration: int
    block: BlockType
    layer_id: int
    ep_group_id: int
    expert_id: np.ndarray
    total_load: np.ndarray
    valid_load: np.ndarray
    padding_load: np.ndarray
    padding_ratio: np.ndarray


@dataclass(frozen=True)
class DispatchMatrixDetail:
    """Per-layer forward All-to-All dispatch matrix ``M`` (shape ``[EP, EP]``)."""

    iteration: int
    block: BlockType
    layer_id: int
    ep_group_id: int
    matrix: np.ndarray


@dataclass(frozen=True)
class ConservationCheckResult:
    """Result of the four §5.1 mandatory conservation self-checks for one layer."""

    iteration: int
    block: BlockType
    layer_id: int
    ep_group_id: int
    rank_load_conservation_ok: bool
    global_token_conservation_ok: bool
    invalid_overhead_identity_ok: bool
    traffic_partition_conservation_ok: bool
    failures: tuple[str, ...]

    @property
    def passed(self) -> bool:
        """Return True iff all four conservation identities passed."""
        return (
            self.rank_load_conservation_ok
            and self.global_token_conservation_ok
            and self.invalid_overhead_identity_ok
            and self.traffic_partition_conservation_ok
        )


@dataclass(frozen=True)
class LayerMetricsOutput:
    """Complete computed metrics bundle for a single MoE layer and iteration."""

    summary: dict[str, Any]
    expert_loads: ExpertLoadDetail
    dispatch_matrix: DispatchMatrixDetail
    self_check: ConservationCheckResult


@dataclass(frozen=True)
class StepMetricsReport:
    """Aggregated step-end monitoring output across all MoE layers on writer rank."""

    iteration: int
    layer_outputs: dict[LayerKey, LayerMetricsOutput]

    @property
    def layer_summaries(self) -> list[dict[str, Any]]:
        """Return ordered list of ``layer_summary`` row dictionaries."""
        return [self.layer_outputs[key].summary for key in sorted(self.layer_outputs)]

    @property
    def all_self_checks_passed(self) -> bool:
        """Return True iff every layer passed all four §5.1 conservation checks."""
        return all(out.self_check.passed for out in self.layer_outputs.values())


def linear_quantile(sorted_values: np.ndarray, p: float) -> float:
    """Compute linear-interpolation quantile at position ``(n - 1) * p``.

    Follows ``Metrics_v1.md §1.3`` exactly (including zero values).

    Args:
        sorted_values: 1D ascending-sorted numeric NumPy array.
        p: Quantile probability in ``[0.0, 1.0]``.

    Returns:
        Interpolated quantile as ``float``, or ``NaN`` if ``sorted_values`` is empty.
    """
    n = sorted_values.size
    if n == 0:
        return math.nan
    if n == 1:
        return float(sorted_values[0])
    pos = (n - 1) * p
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    frac = pos - lo
    return float(sorted_values[lo] + frac * (sorted_values[hi] - sorted_values[lo]))


def _compute_full_distribution(values: np.ndarray) -> dict[str, float | int | None]:
    """Compute ``min, mean, p10, p50, p90, p95, max, max_over_mean, cv, max_id``."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return {
            "min": math.nan,
            "mean": math.nan,
            "p10": math.nan,
            "p50": math.nan,
            "p90": math.nan,
            "p95": math.nan,
            "max": math.nan,
            "max_over_mean": math.nan,
            "cv": math.nan,
            "max_id": None,
        }
    sorted_arr = np.sort(arr)
    mean_val = float(np.mean(arr))
    max_val = float(sorted_arr[-1])
    if mean_val > 0.0:
        max_over_mean = float(max_val / mean_val)
        cv = float(np.std(arr, ddof=0) / mean_val)
    else:
        max_over_mean = math.nan
        cv = math.nan
    max_id = int(np.argmax(arr)) if max_val > 0.0 else None
    return {
        "min": float(sorted_arr[0]),
        "mean": mean_val,
        "p10": linear_quantile(sorted_arr, 0.10),
        "p50": linear_quantile(sorted_arr, 0.50),
        "p90": linear_quantile(sorted_arr, 0.90),
        "p95": linear_quantile(sorted_arr, 0.95),
        "max": max_val,
        "max_over_mean": max_over_mean,
        "cv": cv,
        "max_id": max_id,
    }


def _compute_compact_distribution(values: np.ndarray) -> dict[str, float]:
    """Compute ``mean, max, max_over_mean, cv`` (ddof=0)."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return {
            "mean": math.nan,
            "max": math.nan,
            "max_over_mean": math.nan,
            "cv": math.nan,
        }
    mean_val = float(np.mean(arr))
    max_val = float(np.max(arr))
    if mean_val > 0.0:
        max_over_mean = float(max_val / mean_val)
        cv = float(np.std(arr, ddof=0) / mean_val)
    else:
        max_over_mean = math.nan
        cv = math.nan
    return {
        "mean": mean_val,
        "max": max_val,
        "max_over_mean": max_over_mean,
        "cv": cv,
    }


def _compute_mb_max_over_mean(mb_matrix: np.ndarray) -> tuple[float, float, float]:
    """Compute microbatch-level ``(ratio_mean, ratio_max, straggler_amplification)``.

    Args:
        mb_matrix: 2D array of shape ``[N_mb, EP]``.

    Returns:
        Tuple ``(ratio_mean, ratio_max, straggler_amplification)``. Microbatches with
        zero mean are excluded from ``ratio_mean`` / ``ratio_max``; returns ``NaN``
        when all microbatches have zero mean.
    """
    arr = np.asarray(mb_matrix, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        return math.nan, math.nan, math.nan

    mb_means = arr.mean(axis=1)
    mb_maxs = arr.max(axis=1)

    valid_mask = mb_means > 0.0
    if np.any(valid_mask):
        ratios = mb_maxs[valid_mask] / mb_means[valid_mask]
        ratio_mean = float(np.mean(ratios))
        ratio_max = float(np.max(ratios))
    else:
        ratio_mean = math.nan
        ratio_max = math.nan

    total_mean_sum = float(np.sum(mb_means))
    if total_mean_sum > 0.0:
        amplification = float(np.sum(mb_maxs) / total_mean_sum)
    else:
        amplification = math.nan
    return ratio_mean, ratio_max, amplification


def _compute_rank_comm_peak(values: np.ndarray) -> tuple[float, float, float, int | None]:
    """Compute ``(mean, max, max_over_mean, max_rank_id)`` for a per-rank traffic vector."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return 0.0, 0.0, math.nan, None
    mean_val = float(np.mean(arr))
    max_val = float(np.max(arr))
    if mean_val > 0.0 and max_val > 0.0:
        return mean_val, max_val, float(max_val / mean_val), int(np.argmax(arr))
    return mean_val, max_val, math.nan, None


def run_conservation_self_checks(
    *,
    iteration: int,
    raw: LayerRawCounts,
    summary: dict[str, Any],
    expert_valid_load: np.ndarray,
    rank_total_load: np.ndarray,
    rank_valid_load: np.ndarray,
    rank_padding_load: np.ndarray,
    atol: float = 1e-6,
) -> ConservationCheckResult:
    """Verify the four mandatory §5.1 conservation identities for one MoE layer.

    1. Rank load conservation: ``sum_i M[i, j] == rank_total[j] == rank_valid[j] + rank_pad[j]``.
    2. Global token conservation:
       ``sum_e valid[e] == T_valid * k``,
       ``sum_e padding[e] == T_padding * k``,
       ``sum_{i,j} M[i, j] == (T_valid + T_padding) * k``.
    3. Invalid overhead identity:
       ``token_drop_ratio == 0.0`` (when ``T_valid > 0``) and
       ``dispatch_invalid_row_ratio == padding_overhead_ratio`` (when ``D_total > 0``).
    4. Traffic partition conservation:
       ``local_rows + intra_node_rows + inter_node_rows == sum(M)``.
    """
    failures: list[str] = []
    prefix = f"[iter={iteration} block={raw.block} layer_id={raw.layer_id}]"

    # Check 1: Rank load conservation + non-negativity.
    col_sums = raw.dispatch_matrix.sum(axis=0)
    non_negative_ok = (
        bool(np.all(raw.dispatch_matrix >= 0))
        and bool(np.all(raw.expert_total_load >= 0))
        and bool(np.all(raw.expert_padding_load >= 0))
        and bool(np.all(expert_valid_load >= 0))
    )
    col_matches_rank = bool(np.array_equal(col_sums, rank_total_load))
    rank_split_matches = bool(np.array_equal(rank_total_load, rank_valid_load + rank_padding_load))
    check1_ok = non_negative_ok and col_matches_rank and rank_split_matches
    if not check1_ok:
        failures.append(
            f"{prefix} Check 1 (rank_load_conservation) failed: "
            f"col_sums={col_sums.tolist()}, rank_total={rank_total_load.tolist()}, "
            f"rank_valid+pad={(rank_valid_load + rank_padding_load).tolist()}, "
            f"non_negative_ok={non_negative_ok}."
        )

    # Check 2: Global token conservation.
    a_valid = int(np.sum(expert_valid_load))
    a_padding = int(np.sum(raw.expert_padding_load))
    d_total = int(np.sum(raw.dispatch_matrix))
    expected_valid = raw.t_valid * raw.topk
    expected_padding = raw.t_padding * raw.topk
    expected_total = (raw.t_valid + raw.t_padding) * raw.topk
    check2_ok = (
        a_valid == expected_valid
        and a_padding == expected_padding
        and d_total == expected_total
    )
    if not check2_ok:
        failures.append(
            f"{prefix} Check 2 (global_token_conservation) failed: "
            f"A_valid={a_valid} vs T_valid*k={expected_valid}, "
            f"A_padding={a_padding} vs T_padding*k={expected_padding}, "
            f"D_total={d_total} vs (T_valid+T_padding)*k={expected_total}."
        )

    # Check 3: Invalid overhead identity.
    token_drop_ratio = summary["token_drop_ratio"]
    padding_overhead_ratio = summary["padding_overhead_ratio"]
    dispatch_invalid_row_ratio = summary["dispatch_invalid_row_ratio"]
    drop_ok = True
    if raw.t_valid > 0:
        drop_ok = (not math.isnan(token_drop_ratio)) and abs(token_drop_ratio - 0.0) <= atol
    overhead_ok = True
    if d_total > 0:
        overhead_ok = (
            (not math.isnan(dispatch_invalid_row_ratio))
            and (not math.isnan(padding_overhead_ratio))
            and abs(dispatch_invalid_row_ratio - padding_overhead_ratio) <= atol
        )
    check3_ok = drop_ok and overhead_ok
    if not check3_ok:
        failures.append(
            f"{prefix} Check 3 (invalid_overhead_identity) failed: "
            f"token_drop_ratio={token_drop_ratio}, "
            f"dispatch_invalid_row_ratio={dispatch_invalid_row_ratio}, "
            f"padding_overhead_ratio={padding_overhead_ratio}, atol={atol}."
        )

    # Check 4: Traffic partition conservation.
    local_rows = int(summary["local_rows"])
    intra_rows = int(summary["intra_node_rows"])
    inter_rows = int(summary["inter_node_rows"])
    traffic_sum = local_rows + intra_rows + inter_rows
    check4_ok = traffic_sum == d_total
    if not check4_ok:
        failures.append(
            f"{prefix} Check 4 (traffic_partition_conservation) failed: "
            f"local({local_rows}) + intra({intra_rows}) + inter({inter_rows}) = "
            f"{traffic_sum} vs sum(M)={d_total}."
        )

    return ConservationCheckResult(
        iteration=iteration,
        block=raw.block,
        layer_id=raw.layer_id,
        ep_group_id=raw.ep_group_id,
        rank_load_conservation_ok=check1_ok,
        global_token_conservation_ok=check2_ok,
        invalid_overhead_identity_ok=check3_ok,
        traffic_partition_conservation_ok=check4_ok,
        failures=tuple(failures),
    )


def compute_layer_metrics(
    *,
    iteration: int,
    raw: LayerRawCounts,
    ep_rank_to_node_id: np.ndarray,
    self_check_mode: str = "raise",
    self_check_atol: float = 1e-6,
) -> LayerMetricsOutput:
    """Compute all ``Metrics_v1.md §1~§4`` metrics and §5.1 conservation self-checks.

    Args:
        iteration: 1-based global training iteration index.
        raw: Raw step counts for one MoE layer.
        ep_rank_to_node_id: ``int64`` array of shape ``[EP]`` mapping each ``ep_rank``
            in this layer's PP stage to its physical ``node_id``.
        self_check_mode: ``"raise"``, ``"warn"``, or ``"off"``.
        self_check_atol: Absolute tolerance for ratio conservation checks.

    Returns:
        ``LayerMetricsOutput`` containing ``summary``, ``expert_loads``,
        ``dispatch_matrix``, and ``self_check``.

    Raises:
        ValueError: If input array shapes are invalid or if ``self_check_mode == "raise"``
            and any §5.1 conservation check fails.
    """
    ep_size = raw.ep_size
    num_experts = raw.num_experts
    num_local_experts = raw.num_local_experts
    node_ids = np.asarray(ep_rank_to_node_id, dtype=np.int64)

    if node_ids.shape != (ep_size,):
        raise ValueError(
            f"ep_rank_to_node_id shape {node_ids.shape} does not match ep_size={ep_size}."
        )
    if raw.expert_total_load.shape != (num_experts,):
        raise ValueError(
            f"expert_total_load shape {raw.expert_total_load.shape} != ({num_experts},)."
        )
    if raw.expert_padding_load.shape != (num_experts,):
        raise ValueError(
            f"expert_padding_load shape {raw.expert_padding_load.shape} != ({num_experts},)."
        )
    if raw.dispatch_matrix.shape != (ep_size, ep_size):
        raise ValueError(
            f"dispatch_matrix shape {raw.dispatch_matrix.shape} != ({ep_size}, {ep_size})."
        )
    if num_local_experts * ep_size != num_experts:
        raise ValueError(
            f"num_local_experts ({num_local_experts}) * ep_size ({ep_size}) != "
            f"num_experts ({num_experts})."
        )

    expert_total = np.asarray(raw.expert_total_load, dtype=np.int64)
    expert_padding = np.asarray(raw.expert_padding_load, dtype=np.int64)
    expert_valid = expert_total - expert_padding

    rank_total = expert_total.reshape(ep_size, num_local_experts).sum(axis=1)
    rank_padding = expert_padding.reshape(ep_size, num_local_experts).sum(axis=1)
    rank_valid = expert_valid.reshape(ep_size, num_local_experts).sum(axis=1)

    matrix = np.asarray(raw.dispatch_matrix, dtype=np.int64)
    a_valid = int(np.sum(expert_valid))
    a_padding = int(np.sum(expert_padding))
    a_total = int(np.sum(expert_total))
    d_total = int(np.sum(matrix))

    # §1.3 Expert view scalars.
    exp_total_dist = _compute_full_distribution(expert_total)
    exp_valid_dist = _compute_compact_distribution(expert_valid)
    exp_pad_max = float(np.max(expert_padding)) if expert_padding.size > 0 else 0.0
    exp_pad_max_id = int(np.argmax(expert_padding)) if exp_pad_max > 0.0 else None

    exp_total_mean = float(exp_total_dist["mean"])
    expert_total_zero_count = int(np.sum(expert_total == 0))
    expert_valid_zero_count = int(np.sum(expert_valid == 0))
    expert_total_low_count = (
        int(np.sum(expert_total < (0.1 * exp_total_mean))) if exp_total_mean > 0.0 else 0
    )

    # §1.3 EP rank view scalars.
    rank_total_dist = _compute_full_distribution(rank_total)
    rank_valid_dist = _compute_compact_distribution(rank_valid)
    rank_pad_max = float(np.max(rank_padding)) if rank_padding.size > 0 else 0.0
    rank_pad_max_id = int(np.argmax(rank_padding)) if rank_pad_max > 0.0 else None
    rank_total_zero_count = int(np.sum(rank_total == 0))

    # §2 Microbatch dynamic straggler scalars.
    rank_total_mb = np.asarray(raw.rank_total_mb, dtype=np.int64)
    rank_padding_mb = np.asarray(raw.rank_padding_mb, dtype=np.int64)
    rank_valid_mb = rank_total_mb - rank_padding_mb
    mb_total_mom_mean, mb_total_mom_max, mb_straggler_amp = _compute_mb_max_over_mean(
        rank_total_mb
    )
    mb_valid_mom_mean, _, _ = _compute_mb_max_over_mean(rank_valid_mb)

    # §3 Token drop & invalid row expansion ratios.
    expected_valid_assign = raw.t_valid * raw.topk
    token_drop_ratio = (
        float(1.0 - (a_valid / expected_valid_assign)) if expected_valid_assign > 0 else math.nan
    )
    padding_overhead_ratio = float(a_padding / a_total) if a_total > 0 else math.nan
    dispatch_invalid_row_ratio = float(1.0 - (a_valid / d_total)) if d_total > 0 else math.nan

    # §4.1 Mutually exclusive traffic split: local, intra-node, inter-node.
    idx = np.arange(ep_size)
    diag_mask = idx[:, None] == idx[None, :]
    same_node_mask = node_ids[:, None] == node_ids[None, :]
    local_mask = diag_mask
    intra_mask = (~diag_mask) & same_node_mask
    inter_mask = ~same_node_mask

    local_rows = int(np.sum(matrix[local_mask]))
    intra_node_rows = int(np.sum(matrix[intra_mask]))
    inter_node_rows = int(np.sum(matrix[inter_mask]))

    if d_total > 0:
        local_ratio = float(local_rows / d_total)
        intra_node_ratio = float(intra_node_rows / d_total)
        inter_node_ratio = float(inter_node_rows / d_total)
    else:
        local_ratio = math.nan
        intra_node_ratio = math.nan
        inter_node_ratio = math.nan

    # §4.2 Per-rank communication bottlenecks (inter-node & intra-node).
    stage_num_nodes = len(set(node_ids.tolist()))
    m_inter = np.where(inter_mask, matrix, 0)
    m_intra = np.where(intra_mask, matrix, 0)

    if stage_num_nodes <= 1 or inter_node_rows == 0:
        inter_send_mean = 0.0
        inter_send_max = 0.0
        inter_send_mom = math.nan
        inter_send_max_rank_id: int | None = None
        inter_recv_mean = 0.0
        inter_recv_max = 0.0
        inter_recv_mom = math.nan
        inter_recv_max_rank_id: int | None = None
        mb_inter_send_mom_mean = math.nan
        mb_inter_send_mom_max = math.nan
        mb_inter_recv_mom_mean = math.nan
        mb_inter_recv_mom_max = math.nan
    else:
        inter_send_vec = m_inter.sum(axis=1)
        inter_recv_vec = m_inter.sum(axis=0)
        inter_send_mean, inter_send_max, inter_send_mom, inter_send_max_rank_id = (
            _compute_rank_comm_peak(inter_send_vec)
        )
        inter_recv_mean, inter_recv_max, inter_recv_mom, inter_recv_max_rank_id = (
            _compute_rank_comm_peak(inter_recv_vec)
        )
        mb_inter_send_mom_mean, mb_inter_send_mom_max, _ = _compute_mb_max_over_mean(
            raw.inter_send_mb
        )
        mb_inter_recv_mom_mean, mb_inter_recv_mom_max, _ = _compute_mb_max_over_mean(
            raw.inter_recv_mb
        )

    if intra_node_rows == 0:
        intra_send_max = 0.0
        intra_send_mom = math.nan
        intra_send_max_rank_id: int | None = None
        intra_recv_max = 0.0
        intra_recv_mom = math.nan
        intra_recv_max_rank_id: int | None = None
    else:
        intra_send_vec = m_intra.sum(axis=1)
        intra_recv_vec = m_intra.sum(axis=0)
        _, intra_send_max, intra_send_mom, intra_send_max_rank_id = _compute_rank_comm_peak(
            intra_send_vec
        )
        _, intra_recv_max, intra_recv_mom, intra_recv_max_rank_id = _compute_rank_comm_peak(
            intra_recv_vec
        )

    summary: dict[str, Any] = {
        # Keys & context
        "iter": int(iteration),
        "block": raw.block,
        "layer_id": int(raw.layer_id),
        "ep_group_id": int(raw.ep_group_id),
        "num_microbatches": int(raw.num_microbatches),
        "num_experts": int(num_experts),
        "ep_size": int(ep_size),
        "t_valid": int(raw.t_valid),
        "t_padding": int(raw.t_padding),
        "topk": int(raw.topk),
        "expert_total_sum": a_total,
        "expert_valid_sum": a_valid,
        "dispatch_total_rows": d_total,
        # §1.3 Expert view scalars
        "expert_total_min": exp_total_dist["min"],
        "expert_total_mean": exp_total_dist["mean"],
        "expert_total_p10": exp_total_dist["p10"],
        "expert_total_p50": exp_total_dist["p50"],
        "expert_total_p90": exp_total_dist["p90"],
        "expert_total_p95": exp_total_dist["p95"],
        "expert_total_max": exp_total_dist["max"],
        "expert_total_max_over_mean": exp_total_dist["max_over_mean"],
        "expert_total_cv": exp_total_dist["cv"],
        "expert_total_max_id": exp_total_dist["max_id"],
        "expert_valid_mean": exp_valid_dist["mean"],
        "expert_valid_max": exp_valid_dist["max"],
        "expert_valid_max_over_mean": exp_valid_dist["max_over_mean"],
        "expert_valid_cv": exp_valid_dist["cv"],
        "expert_padding_sum": a_padding,
        "expert_padding_max": exp_pad_max,
        "expert_padding_max_id": exp_pad_max_id,
        "padding_overhead_ratio": padding_overhead_ratio,
        "expert_total_zero_count": expert_total_zero_count,
        "expert_valid_zero_count": expert_valid_zero_count,
        "expert_total_low_count": expert_total_low_count,
        # §1.3 EP rank view scalars
        "rank_total_min": rank_total_dist["min"],
        "rank_total_mean": rank_total_dist["mean"],
        "rank_total_p10": rank_total_dist["p10"],
        "rank_total_p50": rank_total_dist["p50"],
        "rank_total_p90": rank_total_dist["p90"],
        "rank_total_p95": rank_total_dist["p95"],
        "rank_total_max": rank_total_dist["max"],
        "rank_total_max_over_mean": rank_total_dist["max_over_mean"],
        "rank_total_cv": rank_total_dist["cv"],
        "rank_total_max_id": rank_total_dist["max_id"],
        "rank_total_zero_count": rank_total_zero_count,
        "rank_valid_mean": rank_valid_dist["mean"],
        "rank_valid_max": rank_valid_dist["max"],
        "rank_valid_max_over_mean": rank_valid_dist["max_over_mean"],
        "rank_valid_cv": rank_valid_dist["cv"],
        "rank_padding_max": rank_pad_max,
        "rank_padding_max_id": rank_pad_max_id,
        # §2 Microbatch dynamic straggler scalars
        "mb_rank_total_max_over_mean_mean": mb_total_mom_mean,
        "mb_rank_total_max_over_mean_max": mb_total_mom_max,
        "mb_straggler_amplification": mb_straggler_amp,
        "mb_rank_valid_max_over_mean_mean": mb_valid_mom_mean,
        # §3 Drop & invalid row ratios
        "token_drop_ratio": token_drop_ratio,
        "dispatch_invalid_row_ratio": dispatch_invalid_row_ratio,
        # §4.1 Mutually exclusive traffic
        "local_rows": local_rows,
        "local_ratio": local_ratio,
        "intra_node_rows": intra_node_rows,
        "intra_node_ratio": intra_node_ratio,
        "inter_node_rows": inter_node_rows,
        "inter_node_ratio": inter_node_ratio,
        # §4.2 Inter-node & intra-node bottlenecks
        "inter_send_mean": inter_send_mean,
        "inter_send_max": inter_send_max,
        "inter_send_max_over_mean": inter_send_mom,
        "inter_send_max_rank_id": inter_send_max_rank_id,
        "inter_recv_mean": inter_recv_mean,
        "inter_recv_max": inter_recv_max,
        "inter_recv_max_over_mean": inter_recv_mom,
        "inter_recv_max_rank_id": inter_recv_max_rank_id,
        "mb_inter_send_max_over_mean_mean": mb_inter_send_mom_mean,
        "mb_inter_send_max_over_mean_max": mb_inter_send_mom_max,
        "mb_inter_recv_max_over_mean_mean": mb_inter_recv_mom_mean,
        "mb_inter_recv_max_over_mean_max": mb_inter_recv_mom_max,
        "intra_send_max": intra_send_max,
        "intra_send_max_over_mean": intra_send_mom,
        "intra_send_max_rank_id": intra_send_max_rank_id,
        "intra_recv_max": intra_recv_max,
        "intra_recv_max_over_mean": intra_recv_mom,
        "intra_recv_max_rank_id": intra_recv_max_rank_id,
    }

    # Detail tables.
    with np.errstate(divide="ignore", invalid="ignore"):
        expert_pad_ratio = np.where(
            expert_total > 0,
            expert_padding.astype(np.float64) / expert_total.astype(np.float64),
            np.nan,
        )
    expert_loads = ExpertLoadDetail(
        iteration=int(iteration),
        block=raw.block,
        layer_id=int(raw.layer_id),
        ep_group_id=int(raw.ep_group_id),
        expert_id=np.arange(num_experts, dtype=np.int64),
        total_load=expert_total.copy(),
        valid_load=expert_valid.copy(),
        padding_load=expert_padding.copy(),
        padding_ratio=expert_pad_ratio,
    )
    dispatch_detail = DispatchMatrixDetail(
        iteration=int(iteration),
        block=raw.block,
        layer_id=int(raw.layer_id),
        ep_group_id=int(raw.ep_group_id),
        matrix=matrix.copy(),
    )

    # §5.1 Mandatory conservation self-checks.
    self_check = run_conservation_self_checks(
        iteration=int(iteration),
        raw=raw,
        summary=summary,
        expert_valid_load=expert_valid,
        rank_total_load=rank_total,
        rank_valid_load=rank_valid,
        rank_padding_load=rank_padding,
        atol=self_check_atol,
    )
    if not self_check.passed:
        msg = "MoE monitor v1 conservation self-check failed:\n" + "\n".join(
            f"  - {item}" for item in self_check.failures
        )
        if self_check_mode == "raise":
            raise ValueError(msg)
        if self_check_mode == "warn":
            logger.warning("%s", msg)

    return LayerMetricsOutput(
        summary=summary,
        expert_loads=expert_loads,
        dispatch_matrix=dispatch_detail,
        self_check=self_check,
    )
