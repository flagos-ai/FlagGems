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

# Kunlunxin (XPU) override of the embedding_bag forward kernel.
#
# The generic kernel accumulates a (block_l, block_d) tile and reduces it along
# axis 0. The XPU backend's legalizer only lowers last-axis 2-D reductions, and
# mixing that with the auxiliary 1-D reductions trips a reduction-layout
# assertion. This override accumulates one bag position at a time into a
# per-feature vector, so the kernel contains no 2-D reduction at all; the
# per-feature sum/mean/max are a plain sequential update. The host wrapper keeps
# the generic entry point so argument validation and the host error-flag check on
# ``error.tolist()`` are unchanged.
#
# The auxiliary offset2bag mapping is written directly from each bag's own
# [begin, end) range. A previous binary-search-over-offsets variant silently
# dropped the mapping stores when the feature tile collapsed to one lane
# (embedding_dim=1), leaving most of offset2bag unwritten. The range write is
# exact for every valid offset sequence and needs no per-position search; the
# one-lane case falls back to scalar stores because wide stores are dropped
# there, while the timed shapes keep the vectorised range write.
import warnings

import triton
import triton.language as tl

from flag_gems.ops.embedding_bag import _embedding_bag_impl
from flag_gems.utils import libentry
from flag_gems.utils import triton_lang_extension as tle

logger = logging.getLogger(__name__)


@libentry()
@triton.jit
def _embedding_bag_forward_kernel(
    weight,
    indices,
    offsets,
    per_sample_weights,
    output,
    offset_to_bag,
    bag_size,
    max_indices,
    error,
    num_indices: tl.constexpr,
    num_offsets: tl.constexpr,
    num_bags: tl.constexpr,
    embedding_dim: tl.constexpr,
    num_weights: tl.constexpr,
    stride_w0: tl.constexpr,
    stride_w1: tl.constexpr,
    stride_i: tl.constexpr,
    stride_o: tl.constexpr,
    stride_p: tl.constexpr,
    padding: tl.constexpr,
    mode: tl.constexpr,
    has_per_sample: tl.constexpr,
    block_l: tl.constexpr,
    block_d: tl.constexpr,
    ascend_abi: tl.constexpr = False,
    bag_size_b: tl.constexpr = False,
    search_steps: tl.constexpr = 0,
    index_block: tl.constexpr = 128,
    async_assert: tl.constexpr = False,
    serial_max: tl.constexpr = False,
    key_max: tl.constexpr = False,
    reciprocal_mean: tl.constexpr = False,
    skip_pad_scale: tl.constexpr = False,
):
    pid = tle.program_id(0)
    programs = tle.num_programs(0)
    dim_tiles = tl.maximum(tl.cdiv(embedding_dim, block_d), 1)
    acc_dtype: tl.constexpr = (
        tl.float64 if weight.dtype.element_ty == tl.float64 else tl.float32
    )
    cols = tl.arange(0, block_d)
    total_work = num_bags * dim_tiles
    for work in range(pid, total_work, programs):
        bag = work // dim_tiles
        dim_tile = work % dim_tiles
        dim = dim_tile * block_d + cols
        begin = tl.load(offsets + bag * stride_o).to(tl.int64)
        # Clamp the index instead of masking the load: the last bag has no
        # following offset, and a masked scalar load at that position is not
        # reliably lowered on XPU.
        end_idx = tl.minimum(bag + 1, num_offsets - 1)
        end = tl.load(offsets + end_idx * stride_o).to(tl.int64)
        end = tl.where(bag + 1 < num_offsets, end, num_indices)
        valid_offsets = (begin >= 0) & (end >= begin) & (end <= num_indices)
        valid_offsets &= (bag != 0) | (begin == 0)
        if num_offsets > num_bags:
            valid_offsets &= (bag != num_bags - 1) | (end == num_indices)
        code = tl.zeros((), tl.int32)
        if dim_tile == 0:
            code = tl.where(valid_offsets, 0, 2)
            # offset2bag[pos] = bag for this bag's own [begin, end) range. With
            # valid offsets these ranges partition [0, indices.numel()) exactly,
            # so every position is written once. The range is clamped so a
            # malformed offset sequence cannot write outside the buffer; that
            # case is reported through ``code`` and raises on the host.
            if num_indices > 0:
                map_begin = tl.minimum(tl.maximum(begin, 0), num_indices)
                map_end = tl.minimum(tl.maximum(end, map_begin), num_indices)
                if embedding_dim > 1:
                    map_lane = tl.arange(0, index_block)
                    for map_base in range(map_begin, map_end, index_block):
                        map_pos = map_base + map_lane
                        tl.store(offset_to_bag + map_pos, bag, map_pos < map_end)
                else:
                    # A one-lane feature tile makes the XPU lowering silently
                    # drop wide (block) stores, which left offset2bag
                    # unwritten at embedding_dim=1. Scalar stores are exact
                    # there; this path is not used by the timed shapes.
                    for map_pos in range(map_begin, map_end):
                        tl.store(offset_to_bag + map_pos, bag)
        end = tl.where(valid_offsets, end, begin)
        begin = tl.minimum(tl.maximum(begin, 0), num_indices)
        end = tl.minimum(tl.maximum(end, begin), num_indices)
        count = tl.full((), 0, tl.int64)
        if mode == 2:
            best = tl.full((block_d,), float("-inf"), acc_dtype)
            best_pos = tl.full((block_d,), num_indices, tl.int64)
            first = tl.full((), num_indices, tl.int64)
        else:
            acc = tl.zeros((block_d,), acc_dtype)
        if num_indices > 0:
            # One bag position per iteration: the per-feature accumulator is a
            # plain vector update, so no 2-D reduction is emitted.
            for pos in range(begin, end):
                idx = tl.load(indices + pos * stride_i).to(tl.int64)
                valid = (idx >= 0) & (idx < num_weights) & (idx != padding)
                code |= ((idx < 0) | (idx >= num_weights)).to(tl.int32)
                if embedding_dim > 0:
                    # Clamp gather addresses instead of relying on the load
                    # mask: a masked vector load still computes the out-of-range
                    # address on this backend and is not lowered reliably.
                    if num_weights > 0:
                        idx_safe = tl.minimum(tl.maximum(idx, 0), num_weights - 1)
                    else:
                        idx_safe = tl.zeros((), tl.int64)
                    dim_safe = tl.minimum(dim, embedding_dim - 1)
                    values = tl.load(
                        weight + idx_safe * stride_w0 + dim_safe * stride_w1,
                        valid & (dim < embedding_dim),
                        other=0.0,
                    ).to(acc_dtype)
                    # The load mask's ``other`` is not applied reliably on this
                    # backend, so zero the invalid positions explicitly.
                    values = tl.where(valid, values, 0.0)
                else:
                    values = tl.zeros((block_d,), acc_dtype)
                count += valid.to(tl.int64)
                if mode == 2:
                    first = tl.minimum(first, tl.where(valid, pos, num_indices))
                    numeric = valid & (values == values)
                    replace = numeric & (
                        (values > best) | ((values == best) & (pos < best_pos))
                    )
                    best = tl.where(replace, values, best)
                    best_pos = tl.where(replace, pos, best_pos)
                else:
                    if has_per_sample:
                        scale = tl.load(
                            per_sample_weights + pos * stride_p,
                            valid if skip_pad_scale else True,
                            other=0.0,
                        )
                        values *= scale.to(acc_dtype)
                    acc += values
        if mode == 2:
            if num_indices == 0 or embedding_dim == 0:
                winner = tl.full((block_d,), -1, tl.int64)
                result = tl.zeros((block_d,), acc_dtype)
            else:
                dim_safe = tl.minimum(dim, embedding_dim - 1)
                first_safe = tl.minimum(first, num_indices - 1)
                first_idx = tl.load(indices + first_safe * stride_i).to(tl.int64)
                first_idx = tl.where(first < num_indices, first_idx, 0)
                if num_weights > 0:
                    fi_safe = tl.minimum(tl.maximum(first_idx, 0), num_weights - 1)
                else:
                    fi_safe = tl.zeros((block_d,), tl.int64)
                first_value = tl.load(
                    weight + fi_safe * stride_w0 + dim_safe * stride_w1,
                    (first < num_indices)
                    & (first_idx >= 0)
                    & (first_idx < num_weights)
                    & (dim < embedding_dim),
                    other=0.0,
                )
                first_value = tl.where(
                    (first < num_indices)
                    & (first_idx >= 0)
                    & (first_idx < num_weights),
                    first_value,
                    0.0,
                )
                best_pos = tl.where(first_value != first_value, first, best_pos)
                best_safe = tl.minimum(best_pos, num_indices - 1)
                winner = tl.load(indices + best_safe * stride_i).to(tl.int64)
                winner = tl.where(best_pos < num_indices, winner, -1)
                if num_weights > 0:
                    win_safe = tl.where(winner >= 0, winner, 0)
                    win_safe = tl.minimum(win_safe, num_weights - 1)
                else:
                    win_safe = tl.zeros((block_d,), tl.int64)
                result = tl.load(
                    weight + win_safe * stride_w0 + dim_safe * stride_w1,
                    (winner >= 0) & (winner < num_weights) & (dim < embedding_dim),
                    other=0.0,
                )
                result = tl.where((winner >= 0) & (winner < num_weights), result, 0.0)
            if embedding_dim > 0:
                tl.store(
                    max_indices + bag * embedding_dim + dim,
                    winner,
                    dim < embedding_dim,
                )
        else:
            result = acc
            if mode == 1:
                result = result / tl.maximum(count, 1).to(acc_dtype)
        if embedding_dim > 0:
            tl.store(output + bag * embedding_dim + dim, result, dim < embedding_dim)
        if dim_tile == 0:
            tl.store(bag_size + bag, count)
            tl.store(error + bag, code)
    if num_offsets > num_bags and not bag_size_b:
        if pid == 0:
            tl.store(bag_size + num_bags, 0)
    if num_bags == 0:
        if pid == 0:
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
    return _embedding_bag_impl(
        weight,
        indices,
        offsets,
        scale_grad_by_freq,
        mode,
        sparse,
        per_sample_weights,
        include_last_offset,
        padding_idx,
        _kernel=_embedding_bag_forward_kernel,
    )


def embedding_bag_forward_only(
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
    logger.debug("GEMS_KUNLUNXIN EMBEDDING_BAG_FORWARD_ONLY")
    return _embedding_bag_impl(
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
        _kernel=_embedding_bag_forward_kernel,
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
    return _embedding_bag_impl(
        weight,
        indices,
        offsets,
        scale_grad_by_freq,
        mode,
        sparse,
        per_sample_weights,
        include_last_offset,
        -1,
        _kernel=_embedding_bag_forward_kernel,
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
    warnings.warn(
        "_embedding_bag_forward_only is deprecated "
        "and will be removed in a future release; "
        "use embedding_bag_forward_only instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return embedding_bag_forward_only(
        weight,
        indices,
        offsets,
        scale_grad_by_freq,
        mode,
        sparse,
        per_sample_weights,
        include_last_offset,
        padding_idx,
    )
