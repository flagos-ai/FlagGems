# Copyright 2026 FlagOS Contributors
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

import logging

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

# DeepGEMM always splits a KV context into 256-token chunks for the SM90
# schedule (``sm90_paged_mqa_logits_metadata`` in
# deep_gemm/include/deep_gemm/scheduler/sm90_paged_mqa_logits.cuh).  The
# ``block_size`` argument is the paged-cache page size (e.g. 64); it only
# decides how many pages a 256-token split spans, not how the work is split.
SPLIT_KV = 256


@triton.jit
def _paged_mqa_logits_metadata_kernel(
    context_lens_ptr,
    context_lens_stride,
    schedule_metadata_ptr,
    batch_size,
    num_sms,
    num_next_n_atoms,
    BLOCK_SIZE: tl.constexpr,
    SPLIT_KV: tl.constexpr,
):
    sm_idx = tl.program_id(0)

    # 1. Per-sequence KV split count and its inclusive prefix sum.
    offsets = tl.arange(0, BLOCK_SIZE)
    mask = offsets < batch_size
    ctx_lens = tl.load(
        context_lens_ptr + offsets * context_lens_stride, mask=mask, other=0
    )
    num_segs = tl.where(mask, (ctx_lens + SPLIT_KV - 1) // SPLIT_KV, 0)
    prefix_sum = tl.cumsum(num_segs, axis=0)
    total_segs = tl.max(prefix_sum)

    # 2. Work distribution.  A 2D input is scheduled per group of
    #    ``next_n_atom`` decode tokens, so the reference multiplies the segment
    #    count by ``num_next_n_atoms`` and allocates the remainder to the *last*
    #    SMs (``pivot``), unlike the usual "remainder first" split.
    total = total_segs * num_next_n_atoms
    q = total // num_sms
    r = total % num_sms
    pivot = num_sms - r

    if sm_idx == num_sms:
        # Sentinel row: the end of the work.
        tl.store(schedule_metadata_ptr + sm_idx * 2, batch_size * num_next_n_atoms)
        tl.store(schedule_metadata_ptr + sm_idx * 2 + 1, 0)
    else:
        seg_starts = sm_idx * q + tl.where(sm_idx > pivot, sm_idx - pivot, 0)

        # 3. q_idx is the first sequence whose (scaled) prefix exceeds
        #    ``seg_starts``; equivalently the number of sequences whose scaled
        #    prefix is <= seg_starts.
        scaled_prefix = prefix_sum * num_next_n_atoms
        q_idx = tl.sum(tl.where(mask & (scaled_prefix <= seg_starts), 1, 0))

        # 4. prefix_sum[q_idx - 1] (zero when q_idx == 0) and the segment count
        #    of sequence q_idx.
        prev_prefix = tl.max(tl.where(offsets == q_idx - 1, prefix_sum, 0))
        cur_prefix = tl.max(tl.where(offsets == q_idx, prefix_sum, 0))
        num_segs_q = cur_prefix - prev_prefix

        # 5. Split the offset inside the sequence into (atom, KV split).
        offset_in_q = seg_starts - prev_prefix * num_next_n_atoms
        has_work = num_segs_q > 0
        atom_idx = tl.where(has_work, offset_in_q // num_segs_q, 0)
        kv_split_idx = tl.where(has_work, offset_in_q % num_segs_q, 0)
        q_atom_idx = q_idx * num_next_n_atoms + atom_idx

        tl.store(schedule_metadata_ptr + sm_idx * 2, q_atom_idx)
        tl.store(schedule_metadata_ptr + sm_idx * 2 + 1, kv_split_idx)


def get_paged_mqa_logits_metadata(
    context_lens: torch.Tensor, block_size: int, num_sms: int
) -> torch.Tensor:
    logger.debug("GEMS GET_PAGED_MQA_LOGITS_METADATA")
    # ``block_size`` is the paged-cache page size; DeepGEMM's schedule always
    # cuts KV contexts into SPLIT_KV (256) token chunks, so it does not change
    # the metadata.  It is kept in the signature because vLLM passes it.
    del block_size
    device = context_lens.device

    # 1. Handle 1D / 2D input.  For 2D input the reference only looks at the
    #    last decode slot of every sequence, and schedules one atom per
    #    ``next_n_atom`` (1 for next_n == 1, else 2) slots.
    if context_lens.dim() == 2:
        batch_size, next_n = context_lens.shape
        effective_context_lens = context_lens[:, next_n - 1]
    else:
        batch_size = context_lens.shape[0]
        next_n = 1
        effective_context_lens = context_lens
    next_n_atom = 1 if next_n == 1 else 2
    num_next_n_atoms = triton.cdiv(next_n, next_n_atom)

    # Edge case: if batch is 0, return all zeros
    if batch_size == 0:
        return torch.zeros((num_sms + 1, 2), dtype=torch.int32, device=device)

    # 2. One program per schedule row (num_sms + 1 including the sentinel).
    grid = (num_sms + 1,)
    BLOCK_SIZE = triton.next_power_of_2(max(16, batch_size))
    schedule_metadata = torch.zeros((num_sms + 1, 2), dtype=torch.int32, device=device)

    _paged_mqa_logits_metadata_kernel[grid](
        effective_context_lens,
        effective_context_lens.stride(0),
        schedule_metadata,
        batch_size,
        num_sms,
        num_next_n_atoms,
        BLOCK_SIZE=BLOCK_SIZE,
        SPLIT_KV=SPLIT_KV,
    )

    return schedule_metadata
