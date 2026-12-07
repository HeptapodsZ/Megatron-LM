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

"""Microbatch-level GPU accumulator and step-end EP/PP reduction for MoE monitoring."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch

from megatron.core import utils
from megatron.core.transformer.moe.monitor.metrics import LayerRawCounts
from megatron.core.transformer.moe.monitor.topology import MoELayerMeta


class LayerMicrobatchAccumulator:
    """Zero-collective, zero-D2H-sync GPU accumulator for a single MoE layer.

    During forward microbatches, all additions stay strictly on the tensor's compute
    device inside ``torch.no_grad()``. Reduction across ``ep_group`` and batched D2H
    copies are deferred to step end via :func:`reduce_and_extract_stage_counts`.
    """

    def __init__(
        self,
        *,
        meta: MoELayerMeta,
        ep_size: int,
        ep_rank: int,
        ep_rank_to_node_id: np.ndarray,
    ) -> None:
        self.meta = meta
        self.ep_size = ep_size
        self.ep_rank = ep_rank
        self.num_experts = meta.num_experts
        self.num_local_experts = meta.num_local_experts

        node_ids = np.asarray(ep_rank_to_node_id, dtype=np.int64)
        inter_mask_np = (node_ids[:, None] != node_ids[None, :]).astype(np.int64)
        self._inter_mask_cpu = torch.from_numpy(inter_mask_np)
        self._has_inter_node = bool(np.any(inter_mask_np))
        self._inter_mask_device: torch.Tensor | None = None

        self._device: torch.device | None = None
        self._num_microbatches: int = 0
        self._saw_padding_mask: bool = False

        # Rank-0-only GPU accumulators derived from already-gathered [EP, E] counts.
        self._m_iter: torch.Tensor | None = None
        self._expert_total_iter: torch.Tensor | None = None
        self._rank_total_mbs: list[torch.Tensor] = []
        self._inter_send_mbs: list[torch.Tensor] = []
        self._inter_recv_mbs: list[torch.Tensor] = []

        # Per-rank GPU accumulators reduced once across ep_group at step end.
        self._local_token_counts_iter: torch.Tensor | None = None
        self._local_pad_per_expert_iter: torch.Tensor | None = None
        self._local_pad_per_rank_mbs: list[torch.Tensor] = []

    @property
    def num_microbatches(self) -> int:
        """Number of microbatches recorded since the last reset."""
        return self._num_microbatches

    @property
    def device(self) -> torch.device | None:
        """Device holding the GPU accumulator buffers, or ``None`` if empty."""
        return self._device

    def _ensure_buffers(self, device: torch.device) -> None:
        """Lazily allocate per-step integer buffers on ``device``."""
        if self._device == device and self._local_token_counts_iter is not None:
            return

        self._device = device
        self._local_token_counts_iter = torch.zeros(2, dtype=torch.int64, device=device)
        self._local_pad_per_expert_iter = None
        self._local_pad_per_rank_mbs = []

        if self.ep_rank == 0:
            self._m_iter = torch.zeros(
                (self.ep_size, self.ep_size), dtype=torch.int64, device=device
            )
            self._expert_total_iter = torch.zeros(
                self.num_experts, dtype=torch.int64, device=device
            )
            if self._has_inter_node:
                self._inter_mask_device = self._inter_mask_cpu.to(device=device)
            else:
                self._inter_mask_device = None

    @torch.no_grad()
    def record(
        self,
        *,
        global_tokens_per_expert: torch.Tensor,
        routing_map: torch.Tensor,
        padding_mask: torch.Tensor | None = None,
    ) -> None:
        """Accumulate counts for one original forward microbatch without sync or comms.

        Args:
            global_tokens_per_expert: Detached ``int64`` tensor of shape ``[EP, E]``
                from ``MoEAlltoAllTokenDispatcher.preprocess``.
            routing_map: Boolean tensor of shape ``[num_local_tokens, E]``.
            padding_mask: Optional boolean mask aligned with ``routing_map`` where
                ``True`` denotes a padding token and ``False`` denotes a valid token
                (matching ``core_v0.18.0`` source semantics).
        """
        if global_tokens_per_expert.shape != (self.ep_size, self.num_experts):
            raise ValueError(
                f"Expected global_tokens_per_expert shape ({self.ep_size}, {self.num_experts}), "
                f"got {tuple(global_tokens_per_expert.shape)}."
            )
        if routing_map.ndim != 2 or routing_map.shape[1] != self.num_experts:
            raise ValueError(
                f"Expected routing_map shape [num_tokens, {self.num_experts}], "
                f"got {tuple(routing_map.shape)}."
            )

        device = global_tokens_per_expert.device
        self._ensure_buffers(device)

        # 1. Rank-0-only global total / dispatch matrix / inter-node microbatch vectors.
        if self.ep_rank == 0:
            gtpe = global_tokens_per_expert.detach()
            if gtpe.dtype != torch.int64:
                gtpe = gtpe.to(dtype=torch.int64)
            expert_total_mb = gtpe.sum(dim=0)
            m_mb = gtpe.reshape(self.ep_size, self.ep_size, self.num_local_experts).sum(dim=2)
            rank_total_mb = m_mb.sum(dim=0)

            assert self._m_iter is not None
            assert self._expert_total_iter is not None
            self._m_iter.add_(m_mb)
            self._expert_total_iter.add_(expert_total_mb)
            self._rank_total_mbs.append(rank_total_mb)

            if self._has_inter_node and self._inter_mask_device is not None:
                m_inter_mb = m_mb * self._inter_mask_device
                self._inter_send_mbs.append(m_inter_mb.sum(dim=1))
                self._inter_recv_mbs.append(m_inter_mb.sum(dim=0))

        # 2. Local valid/padding token counts and optional padding routing counts.
        num_local_tokens = int(routing_map.shape[0])
        assert self._local_token_counts_iter is not None

        if padding_mask is None:
            self._local_token_counts_iter[0] += num_local_tokens
            if self._saw_padding_mask:
                self._local_pad_per_rank_mbs.append(
                    torch.zeros(self.ep_size, dtype=torch.int64, device=device)
                )
        else:
            pad_flat = padding_mask.detach().reshape(-1)
            if pad_flat.shape[0] != num_local_tokens:
                raise ValueError(
                    f"padding_mask flattened length ({pad_flat.shape[0]}) does not match "
                    f"routing_map num_local_tokens ({num_local_tokens})."
                )
            if pad_flat.dtype != torch.bool or pad_flat.device != device:
                pad_flat = pad_flat.to(dtype=torch.bool, device=device)

            routing_bool = routing_map.detach()
            if routing_bool.dtype != torch.bool or routing_bool.device != device:
                routing_bool = routing_bool.to(dtype=torch.bool, device=device)

            t_pad_local = pad_flat.sum(dtype=torch.int64)
            self._local_token_counts_iter[0] += num_local_tokens - t_pad_local
            self._local_token_counts_iter[1] += t_pad_local

            if not self._saw_padding_mask:
                self._saw_padding_mask = True
                self._local_pad_per_expert_iter = torch.zeros(
                    self.num_experts, dtype=torch.int64, device=device
                )
                # Backfill zero vectors for any earlier padding_mask=None microbatches.
                for _ in range(self._num_microbatches):
                    self._local_pad_per_rank_mbs.append(
                        torch.zeros(self.ep_size, dtype=torch.int64, device=device)
                    )

            pad_routing = routing_bool & pad_flat.unsqueeze(1)
            local_pad_per_expert_mb = pad_routing.sum(dim=0, dtype=torch.int64)
            assert self._local_pad_per_expert_iter is not None
            self._local_pad_per_expert_iter.add_(local_pad_per_expert_mb)

            local_pad_per_rank_mb = local_pad_per_expert_mb.reshape(
                self.ep_size, self.num_local_experts
            ).sum(dim=1)
            self._local_pad_per_rank_mbs.append(local_pad_per_rank_mb)

        self._num_microbatches += 1

    def pack_ep_reduce_tensor(self) -> torch.Tensor:
        """Pack per-rank tensors for step-end ``ep_group`` SUM reduction.

        Layout (1D ``int64`` of fixed length ``2 + E + N_mb * EP``):
        ``[t_valid_local, t_padding_local, local_pad_per_expert (E), local_pad_per_rank_mb (N_mb*EP)]``.
        """
        assert self._device is not None
        assert self._local_token_counts_iter is not None
        n_mb = self._num_microbatches

        if self._saw_padding_mask:
            assert self._local_pad_per_expert_iter is not None
            pad_expert = self._local_pad_per_expert_iter
            pad_rank_mb = torch.stack(self._local_pad_per_rank_mbs, dim=0).reshape(-1)
        else:
            pad_expert = torch.zeros(self.num_experts, dtype=torch.int64, device=self._device)
            pad_rank_mb = torch.zeros(n_mb * self.ep_size, dtype=torch.int64, device=self._device)

        return torch.cat([self._local_token_counts_iter, pad_expert, pad_rank_mb], dim=0)

    def pack_rank0_local_tensor(self) -> torch.Tensor:
        """Pack rank-0-only tensors for the single batched step-end D2H transfer.

        Layout (1D ``int64``):
        ``[M_iter (EP*EP), expert_total_iter (E), rank_total_mbs (N_mb*EP),
           inter_send_mbs (N_mb*EP), inter_recv_mbs (N_mb*EP)]``.
        """
        assert self.ep_rank == 0
        assert self._device is not None
        assert self._m_iter is not None
        assert self._expert_total_iter is not None
        n_mb = self._num_microbatches

        rank_total_mbs = torch.stack(self._rank_total_mbs, dim=0).reshape(-1)
        if self._has_inter_node and self._inter_send_mbs:
            inter_send_mbs = torch.stack(self._inter_send_mbs, dim=0).reshape(-1)
            inter_recv_mbs = torch.stack(self._inter_recv_mbs, dim=0).reshape(-1)
        else:
            inter_send_mbs = torch.zeros(
                n_mb * self.ep_size, dtype=torch.int64, device=self._device
            )
            inter_recv_mbs = torch.zeros(
                n_mb * self.ep_size, dtype=torch.int64, device=self._device
            )

        return torch.cat(
            [
                self._m_iter.reshape(-1),
                self._expert_total_iter,
                rank_total_mbs,
                inter_send_mbs,
                inter_recv_mbs,
            ],
            dim=0,
        )

    def reset(self) -> None:
        """Clear all step-level accumulated counts while preserving static masks."""
        self._num_microbatches = 0
        self._saw_padding_mask = False
        self._rank_total_mbs.clear()
        self._inter_send_mbs.clear()
        self._inter_recv_mbs.clear()
        self._local_pad_per_rank_mbs.clear()
        self._local_pad_per_expert_iter = None
        if self._local_token_counts_iter is not None:
            self._local_token_counts_iter.zero_()
        if self._m_iter is not None:
            self._m_iter.zero_()
        if self._expert_total_iter is not None:
            self._expert_total_iter.zero_()


@torch.no_grad()
def reduce_and_extract_stage_counts(
    *,
    accumulators: Sequence[LayerMicrobatchAccumulator],
    ep_group: torch.distributed.ProcessGroup | None,
) -> list[LayerRawCounts] | None:
    """Perform 1 merged EP reduction and 1 batched D2H transfer for all local layers.

    On PP stages with zero MoE layers (or zero recorded microbatches), performs no EP
    reduction and returns an empty list on ``ep_rank == 0`` (``None`` on other EP ranks).

    Args:
        accumulators: Ordered sequence of ``LayerMicrobatchAccumulator`` instances on
            this PP stage.
        ep_group: Expert parallel process group for this PP stage.

    Returns:
        List of ``LayerRawCounts`` on ``ep_rank == 0``, or ``None`` on ``ep_rank > 0``.
    """
    ep_size = utils.get_pg_size(ep_group)
    ep_rank = utils.get_pg_rank(ep_group)

    active_accs = [acc for acc in accumulators if acc.num_microbatches > 0]
    if not active_accs:
        for acc in accumulators:
            acc.reset()
        return [] if ep_rank == 0 else None

    # 1. Pack all active layers' local reduction buffers and run ONE merged EP reduce.
    ep_chunks = [acc.pack_ep_reduce_tensor() for acc in active_accs]
    ep_lengths = [int(chunk.numel()) for chunk in ep_chunks]
    ep_packed = torch.cat(ep_chunks, dim=0)

    if ep_size > 1 and ep_group is not None and torch.distributed.is_initialized():
        ep_root_global_rank = torch.distributed.get_global_rank(ep_group, 0)
        torch.distributed.reduce(
            ep_packed,
            dst=ep_root_global_rank,
            op=torch.distributed.ReduceOp.SUM,
            group=ep_group,
        )

    # 2. On ep_rank == 0, concatenate with rank-0 tensors and perform ONE batched D2H copy.
    stage_counts: list[LayerRawCounts] | None = None
    if ep_rank == 0:
        r0_chunks = [acc.pack_rank0_local_tensor() for acc in active_accs]
        r0_lengths = [int(chunk.numel()) for chunk in r0_chunks]
        combined_gpu = torch.cat([ep_packed, *r0_chunks], dim=0)
        combined_cpu = combined_gpu.detach().cpu().numpy()

        ep_offset = 0
        r0_offset = int(ep_packed.numel())
        stage_counts = []

        for acc, ep_len, r0_len in zip(active_accs, ep_lengths, r0_lengths):
            ep_slice = combined_cpu[ep_offset : ep_offset + ep_len]
            r0_slice = combined_cpu[r0_offset : r0_offset + r0_len]
            ep_offset += ep_len
            r0_offset += r0_len

            n_mb = acc.num_microbatches
            e_cnt = acc.num_experts
            ep_cnt = acc.ep_size
            mb_ep = n_mb * ep_cnt

            t_valid = int(ep_slice[0])
            t_padding = int(ep_slice[1])
            expert_padding_load = ep_slice[2 : 2 + e_cnt].copy()
            rank_padding_mb = ep_slice[2 + e_cnt : 2 + e_cnt + mb_ep].reshape(n_mb, ep_cnt).copy()

            m_end = ep_cnt * ep_cnt
            et_end = m_end + e_cnt
            rt_end = et_end + mb_ep
            is_end = rt_end + mb_ep
            ir_end = is_end + mb_ep

            dispatch_matrix = r0_slice[0:m_end].reshape(ep_cnt, ep_cnt).copy()
            expert_total_load = r0_slice[m_end:et_end].copy()
            rank_total_mb = r0_slice[et_end:rt_end].reshape(n_mb, ep_cnt).copy()
            inter_send_mb = r0_slice[rt_end:is_end].reshape(n_mb, ep_cnt).copy()
            inter_recv_mb = r0_slice[is_end:ir_end].reshape(n_mb, ep_cnt).copy()

            stage_counts.append(
                LayerRawCounts(
                    block=acc.meta.block,
                    layer_id=acc.meta.layer_id,
                    pp_rank=acc.meta.pp_rank,
                    ep_group_id=acc.meta.ep_group_id,
                    num_experts=e_cnt,
                    num_local_experts=acc.num_local_experts,
                    ep_size=ep_cnt,
                    topk=acc.meta.topk,
                    num_microbatches=n_mb,
                    t_valid=t_valid,
                    t_padding=t_padding,
                    expert_total_load=expert_total_load,
                    expert_padding_load=expert_padding_load,
                    dispatch_matrix=dispatch_matrix,
                    rank_total_mb=rank_total_mb,
                    rank_padding_mb=rank_padding_mb,
                    inter_send_mb=inter_send_mb,
                    inter_recv_mb=inter_recv_mb,
                )
            )

    # 3. Reset all accumulators on every rank to release per-microbatch GPU references.
    for acc in accumulators:
        acc.reset()

    return stage_counts


def gather_counts_across_pp(
    *,
    stage_counts: list[LayerRawCounts] | None,
    ep_group: torch.distributed.ProcessGroup | None,
    pp_group: torch.distributed.ProcessGroup | None,
) -> list[LayerRawCounts] | None:
    """Gather per-stage ``LayerRawCounts`` from all PP stages onto ``(pp=0, ep=0)``.

    Every PP stage's ``ep_rank == 0`` rank—including PP stages with zero MoE layers—
    participates in ``gather_object`` on ``pp_group``, avoiding cross-PP hangs.

    Args:
        stage_counts: Local stage counts on ``ep_rank == 0`` (may be empty ``[]``),
            or ``None`` on ``ep_rank > 0``.
        ep_group: Expert parallel process group.
        pp_group: Pipeline parallel process group.

    Returns:
        Flattened list of ``LayerRawCounts`` across all PP stages on the global writer
        rank (``pp_rank == 0 and ep_rank == 0``), or ``None`` on all other ranks.
    """
    ep_rank = utils.get_pg_rank(ep_group)
    if ep_rank != 0:
        return None

    local_payload = [] if stage_counts is None else stage_counts
    pp_size = utils.get_pg_size(pp_group)
    pp_rank = utils.get_pg_rank(pp_group)

    if pp_size <= 1 or pp_group is None or not torch.distributed.is_initialized():
        return sorted(local_payload, key=lambda item: item.key)

    pp_root_global_rank = torch.distributed.get_global_rank(pp_group, 0)
    gathered: list[list[LayerRawCounts]] | None = [None] * pp_size if pp_rank == 0 else None  # type: ignore[list-item]
    torch.distributed.gather_object(
        local_payload,
        gathered,
        dst=pp_root_global_rank,
        group=pp_group,
    )

    if pp_rank != 0 or gathered is None:
        return None

    flattened: list[LayerRawCounts] = []
    for stage_list in gathered:
        if stage_list:
            flattened.extend(stage_list)
    flattened.sort(key=lambda item: item.key)
    return flattened
