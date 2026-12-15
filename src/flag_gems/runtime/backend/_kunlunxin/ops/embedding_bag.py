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

"""Kunlunxin embedding-bag forward.

The generic kernel reduces a ``(block_l, block_d)`` tile along axis 0.  The
TritonXPU legalizer rejects reductions along axis 0 of rank-2 tensors
("axis must not be 0 for 2D+ shapes"), so the generic body cannot lower on
this backend at all.  This kernel keeps the generic host contract
(``_embedding_bag_impl``) and only rewrites the tile as ``(block_d, block_l)``
so every reduction runs along axis 1.  Loads are clamped instead of relying on
masked ``other=`` fills, which XPU may ignore for runtime masks.
"""

import logging

import triton
import triton.language as tl

from flag_gems.ops.embedding_bag import _embedding_bag_impl as _generic_impl
from flag_gems.utils import libentry
from flag_gems.utils import triton_lang_extension as tle

logger = logging.getLogger(__name__)


@triton.jit
def _validation_block_xpu(
    indices,
    offsets,
    block,
    n: tl.constexpr,
    o: tl.constexpr,
    v: tl.constexpr,
    stride_i: tl.constexpr,
    stride_o: tl.constexpr,
    include_last: tl.constexpr,
    block_size: tl.constexpr,
):
    pos = block * block_size + tl.arange(0, block_size)
    i_safe = tl.where(pos < n, pos, 0)
    idx = tl.load(indices + i_safe * stride_i)
    bad_idx = (pos < n) & ((idx < 0) | (idx >= v))
    o_safe = tl.where(pos < o, pos, 0)
    off = tl.load(offsets + o_safe * stride_o)
    nxt_pos = tl.where(pos + 1 < o, pos + 1, 0)
    nxt = tl.load(offsets + nxt_pos * stride_o)
    nxt = tl.where(pos + 1 < o, nxt, n)
    bad_off = (pos < o) & ((off < 0) | (off > nxt) | (off > n))
    bad_off = bad_off | ((pos == 0) & (off != 0))
    if include_last:
        bad_off = bad_off | ((pos == o - 1) & (off != n))
    return tl.max(bad_idx.to(tl.int32) | (2 * bad_off.to(tl.int32)), 0)


@libentry()
@triton.jit
def _embedding_bag_forward_kernel_xpu(
    weight,
    indices,
    offsets,
    per_sample_weights,
    output,
    offset_to_bag,
    bag_size,
    max_indices,  # maximum-value embedding indices
    error,
    num_indices: tl.constexpr,
    num_offsets: tl.constexpr,
    num_bags: tl.constexpr,
    embedding_dim: tl.constexpr,
    num_weights: tl.constexpr,
    stride_w0: tl.constexpr,  # weight row stride
    stride_w1: tl.constexpr,  # weight feature stride
    stride_i: tl.constexpr,  # indices stride
    stride_o: tl.constexpr,  # offsets stride
    stride_p: tl.constexpr,  # per-sample-weight stride
    padding: tl.constexpr,
    mode: tl.constexpr,
    has_per_sample: tl.constexpr,
    block_l: tl.constexpr,  # bag-length block size
    block_d: tl.constexpr,  # embedding-dimension block size
    ascend_abi: tl.constexpr = False,
    bag_size_b: tl.constexpr = False,
    search_steps: tl.constexpr = 0,
    index_block: tl.constexpr = 128,
    async_assert: tl.constexpr = False,
    serial_max: tl.constexpr = False,
    key_max: tl.constexpr = False,
    reciprocal_mean: tl.constexpr = False,
    skip_pad_scale: tl.constexpr = False,
    tiled: tl.constexpr = False,
    host_error: tl.constexpr = False,
    validation_blocks: tl.constexpr = 0,
    validation_block_size: tl.constexpr = 0,
    regular_tile: tl.constexpr = False,
    external_validation: tl.constexpr = False,
):
    pid = tle.program_id(0)
    if validation_blocks:
        if pid < validation_blocks:
            code = _validation_block_xpu(
                indices,
                offsets,
                pid,
                num_indices,
                num_offsets,
                num_weights,
                stride_i,
                stride_o,
                num_offsets > num_bags,
                validation_block_size,
            )
            tl.store(error + pid, code)
        pid -= validation_blocks
    programs = tle.num_programs(0)
    dim_tiles = tl.maximum(tl.cdiv(embedding_dim, block_d), 1)
    acc_dtype: tl.constexpr = (
        tl.float64 if weight.dtype.element_ty == tl.float64 else tl.float32
    )
    cols = tl.arange(0, block_d)
    total_work = num_bags * dim_tiles
    tile_count = tl.cdiv(total_work - pid, programs)
    for tile in range(tile_count):
        work = pid + tile * programs
        bag = work // dim_tiles
        dim_tile = work % dim_tiles
        dim = dim_tile * block_d + cols
        dim_safe = tl.minimum(tl.maximum(dim, 0), tl.maximum(embedding_dim - 1, 0))
        begin = tl.load(offsets + bag * stride_o).to(tl.int64)
        if num_offsets > 0:
            next_slot = tl.minimum(bag + 1, num_offsets - 1)
            end_loaded = tl.load(offsets + next_slot * stride_o).to(tl.int64)
        else:
            end_loaded = num_indices
        end = tl.where(bag + 1 < num_offsets, end_loaded, num_indices)
        valid_offsets = (begin >= 0) & (end >= begin) & (end <= num_indices)
        valid_offsets &= (bag != 0) | (begin == 0)
        if num_offsets > num_bags:
            valid_offsets &= (bag != num_bags - 1) | (end == num_indices)
        end = tl.where(valid_offsets, end, begin)
        begin = tl.minimum(tl.maximum(begin, 0), num_indices)
        end = tl.minimum(tl.maximum(end, begin), num_indices)

        count = tl.zeros((), tl.int32)
        if mode == 2:
            best = tl.full((block_d,), float("-inf"), acc_dtype)
            best_pos = tl.full((block_d,), num_indices, tl.int32)
            first = tl.full((), num_indices, tl.int32)
            first_val = tl.zeros((block_d,), acc_dtype)
        else:
            acc = tl.zeros((block_d,), acc_dtype)
        if num_indices > 0:
            # One position per iteration: every tensor here is rank 1, which is
            # the only shape class TritonXPULegalize lowers reliably.
            for pos in range(begin, end):
                idx = tl.load(indices + pos * stride_i).to(tl.int64)
                valid = (idx >= 0) & (idx < num_weights) & (idx != padding)
                count += tl.where(valid, 1, 0)
                if num_weights > 0 and embedding_dim > 0:
                    idx_safe = tl.where(valid, idx, 0)
                    values = tl.load(
                        weight + idx_safe * stride_w0 + dim_safe * stride_w1
                    ).to(acc_dtype)
                    values = tl.where(valid, values, 0.0)
                else:
                    values = tl.zeros((block_d,), acc_dtype)
                if mode == 2:
                    if skip_pad_scale:
                        values = tl.where(valid, values, 0.0)
                    pos32 = pos.to(tl.int32)
                    is_first = valid & (first == num_indices)
                    first_val = tl.where(is_first, values, first_val)
                    first = tl.where(is_first, pos32, first)
                    numeric = valid & (values == values)
                    better = numeric & (
                        (values > best) | ((values == best) & (pos32 < best_pos))
                    )
                    best = tl.where(better, values, best)
                    best_pos = tl.where(better, pos32, best_pos)
                else:
                    if has_per_sample:
                        scale = tl.load(per_sample_weights + pos * stride_p).to(
                            acc_dtype
                        )
                        if skip_pad_scale:
                            scale = tl.where(valid, scale, 0.0)
                        values = values * scale
                    acc += values

        bad_acc = tl.zeros((index_block,), tl.int32)
        if num_indices > 0:
            # Mapping and index validation run for every feature tile so the
            # reductions stay outside runtime `if` regions (TritonXPULegalize
            # cannot lower a conditional reduce). The writes are idempotent.
            for mbase in range(begin, end, index_block):
                mpos = mbase + tl.arange(0, index_block).to(tl.int64)
                inside = mpos < end
                mpos_safe = tl.where(inside, mpos, begin)
                # Clamp inactive lanes onto the last position of this same bag:
                # the stored value is identical, so a plain (unmasked) store is
                # correct and avoids XPU's unreliable masked stores.
                mpos_store = tl.minimum(mpos, end - 1)
                ix = tl.load(indices + mpos_safe * stride_i)
                bad = inside & ((ix < 0) | (ix >= num_weights))
                bad_acc |= bad.to(tl.int32)
                # Written by every feature tile: the value is identical, and a
                # store nested in a runtime `if` is not reliable on XPU.
                tl.store(offset_to_bag + mpos_store, bag)
        code_bad = tl.max(bad_acc, 0)
        if num_offsets > 0:
            tl.store(error + bag, tl.where(valid_offsets, 0, 2) | code_bad)

        if mode == 2:
            if num_indices == 0 or embedding_dim == 0:
                winner = tl.full((block_d,), -1, tl.int64)
                result = tl.zeros((block_d,), acc_dtype)
            else:
                # A NaN wins exactly when it belongs to the first unpadded
                # sample; every other NaN is ignored by the value comparisons.
                best_pos = tl.where(first_val != first_val, first, best_pos)
                pos_safe = tl.minimum(tl.maximum(best_pos, 0), num_indices - 1)
                winner = tl.load(indices + pos_safe.to(tl.int64) * stride_i).to(
                    tl.int64
                )
                winner = tl.where(best_pos < num_indices, winner, -1)
                win_safe = tl.where((winner >= 0) & (winner < num_weights), winner, 0)
                result = tl.load(
                    weight + win_safe * stride_w0 + dim_safe * stride_w1
                ).to(acc_dtype)
                result = tl.where((winner >= 0) & (winner < num_weights), result, 0.0)
            if ascend_abi:
                winner = tl.where(count == 0, 0, winner)
            if embedding_dim > 0:
                dim_store = tl.minimum(dim, embedding_dim - 1)
                tl.store(max_indices + bag * embedding_dim + dim_store, winner)
        else:
            result = acc
            if mode == 1:
                denominator = tl.maximum(count, 1).to(acc_dtype)
                if reciprocal_mean:
                    result = result * (1.0 / denominator)
                else:
                    result = result / denominator

        if embedding_dim > 0:
            dim_store = tl.minimum(dim, embedding_dim - 1)
            tl.store(output + bag * embedding_dim + dim_store, result)
        if ascend_abi and mode == 0:
            tl.store(bag_size + bag, 0)
        else:
            tl.store(bag_size + bag, count)

    if num_offsets > num_bags and not bag_size_b:
        tl.store(bag_size + num_bags, 0)
    if num_bags == 0:
        if num_offsets > 0:
            only_offset = tl.load(offsets)
            tl.store(error, tl.where(only_offset == 0, 0, 2))


def _embedding_bag(
    weight,
    indices,
    offsets,
    scale_grad_by_freq=False,
    mode=0,
    sparse=False,
    per_sample_weights=None,
    include_last_offset=False,
    padding_idx=-1,
):
    logger.debug("GEMS_KUNLUNXIN _EMBEDDING_BAG")
    return _generic_impl(
        weight,
        indices,
        offsets,
        scale_grad_by_freq,
        mode,
        sparse,
        per_sample_weights,
        include_last_offset,
        padding_idx,
        _kernel=_embedding_bag_forward_kernel_xpu,
    )


def _embedding_bag_forward_only(
    weight,
    indices,
    offsets,
    scale_grad_by_freq=False,
    mode=0,
    sparse=False,
    per_sample_weights=None,
    include_last_offset=False,
    padding_idx=-1,
):
    logger.debug("GEMS_KUNLUNXIN _EMBEDDING_BAG_FORWARD_ONLY")
    return _generic_impl(
        weight,
        indices,
        offsets,
        scale_grad_by_freq,
        mode,
        sparse,
        per_sample_weights,
        include_last_offset,
        padding_idx,
        forward_only=True,
        _kernel=_embedding_bag_forward_kernel_xpu,
    )


def embedding_bag(
    weight,
    indices,
    offsets,
    scale_grad_by_freq=False,
    mode=0,
    sparse=False,
    per_sample_weights=None,
    include_last_offset=False,
):
    logger.debug("GEMS_KUNLUNXIN EMBEDDING_BAG")
    return _generic_impl(
        weight,
        indices,
        offsets,
        scale_grad_by_freq,
        mode,
        sparse,
        per_sample_weights,
        include_last_offset,
        -1,
        _kernel=_embedding_bag_forward_kernel_xpu,
    )
