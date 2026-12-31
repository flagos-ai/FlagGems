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

import ctypes
import inspect
import logging
import threading
import warnings

import torch
import triton
import triton.language as tl

from flag_gems.runtime import device as runtime_device
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils import triton_lang_extension as tle

logger = logging.getLogger(__name__)
_USE_DEVICE_ASSERT = runtime_device.vendor_name in ("nvidia", "hygon")
_error_slots = threading.local()
_HAS_OVERFLOW_OPTION = (
    runtime_device.vendor_name in ("mthreads", "thead")
    and hasattr(tl, "mul")
    and "sanitize_overflow" in inspect.signature(tl.mul).parameters
)


def _acquire_validation_flags(device, blocks):
    slots = getattr(_error_slots, "slots", None)
    if slots is None:
        slots = _error_slots.slots = {}
    key = (device, blocks)
    slot = slots.pop(key, None)
    if slot is None:
        flags = torch.empty((blocks,), dtype=torch.int32, pin_memory=True, device="cpu")
        words = (ctypes.c_int32 * blocks).from_address(flags.data_ptr())
        slot = (flags, words)
    flags, words = slot
    ctypes.memset(ctypes.addressof(words), 255, ctypes.sizeof(words))
    return slots, key, slot


def _read_validation_flags(words, device):
    code = 0
    for block in range(len(words)):
        status = words[block]
        if status < 0:
            for _ in range(8192):
                status = words[block]
                if status >= 0:
                    break
            else:
                torch_device_fn.current_stream(device).synchronize()
                if min(words) < 0:
                    raise RuntimeError(
                        "embedding_bag: device validation did not complete"
                    )
                return max(words)
        code = max(code, status)
    return code


def _raise_validation_error(code):
    if code & 1:
        raise RuntimeError("embedding_bag: indices must be in [0, weight.size(0))")
    if code & 2:
        raise RuntimeError(
            "embedding_bag: offsets must start at 0, be nondecreasing and in [0, indices.numel()]; "
            "the terminal offset must equal indices.numel() when include_last_offset=True"
        )


@triton.jit
def _validation_block(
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
    idx = tl.load(indices + pos * stride_i, pos < n, other=0)
    bad_idx = (pos < n) & ((idx < 0) | (idx >= v))
    off = tl.load(offsets + pos * stride_o, pos < o, other=0)
    nxt = tl.load(offsets + (pos + 1) * stride_o, pos + 1 < o, other=n)
    bad_off = (pos < o) & ((off < 0) | (off > nxt) | (off > n))
    bad_off |= (pos == 0) & (off != 0)
    if include_last:
        bad_off |= (pos == o - 1) & (off != n)
    return tl.max(bad_idx.to(tl.int32) | (2 * bad_off.to(tl.int32)), 0)


@libentry()
@triton.jit(debug=_USE_DEVICE_ASSERT)
def _embedding_bag_forward_kernel(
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
    ascend_abi: tl.constexpr = False,  # Ascend auxiliary-output application binary interface
    bag_size_b: tl.constexpr = False,  # bag-size output uses num_bags entries
    search_steps: tl.constexpr = 0,
    index_block: tl.constexpr = 128,
    async_assert: tl.constexpr = False,  # asynchronous device assertion
    serial_max: tl.constexpr = False,  # serial maximum reduction
    key_max: tl.constexpr = False,  # maximum reduction using ordered keys
    reciprocal_mean: tl.constexpr = False,
    skip_pad_scale: tl.constexpr = False,  # skip padding-scale adjustment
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
            code = _validation_block(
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
    position_dtype: tl.constexpr = tl.int32 if tiled else tl.int64
    rows = tl.arange(0, block_l)
    cols = tl.arange(0, block_d)
    total_work = num_bags * dim_tiles
    if tiled and regular_tile:
        if validation_blocks and pid < 0:
            return
        bag = pid // dim_tiles
        tile = pid % dim_tiles
        start = bag * index_block
        stop = start + index_block
        lo = tl.load(offsets + bag * stride_o)
        hi = tl.load(
            offsets + (bag + 1) * stride_o, bag + 1 < num_offsets, other=num_indices
        )
        # Both endpoints must match before using a fixed-size gather. A bag
        # with different endpoints falls through to the general reduction.
        if lo == start and hi == stop:
            pos = start + tl.arange(0, index_block)
            dim = tile * block_d + cols
            idx = tl.load(indices + pos * stride_i)
            in_table = (idx >= 0) & (idx < num_weights)
            valid = in_table & (idx != padding)
            count = tl.sum(valid.to(tl.int32), 0)
            if tile == 0:
                tl.store(offset_to_bag + pos, bag)
                tl.store(bag_size + bag, count)
                if num_offsets > num_bags and not bag_size_b:
                    if bag == 0:
                        tl.store(bag_size + num_bags, 0)
                if not validation_blocks and not external_validation:
                    invalid = tl.min(in_table.to(tl.int32), 0) == 0
                    if async_assert:
                        if invalid:
                            tl.device_assert(
                                False, "embedding_bag: invalid index or offset"
                            )
                    else:
                        tl.store(
                            error + bag,
                            invalid.to(tl.int32),
                            invalid if host_error else None,
                        )
            safe_row = tl.where(in_table, idx, 0).to(tl.int32)
            values = tl.load(
                weight + safe_row[:, None] * stride_w0 + dim[None, :] * stride_w1,
                valid[:, None] & (dim[None, :] < embedding_dim),
                other=0.0,
            ).to(acc_dtype)
            if mode == 2:
                lane = tl.arange(0, index_block)
                first = tl.min(tl.where(valid, lane, index_block), 0)
                numeric = valid[:, None] & (values == values)
                maximum = tl.max(tl.where(numeric, values, -float("inf")), 0)
                # A NaN wins only when it is the first unpadded sample.
                hit = (numeric & (values == maximum[None, :])) | (
                    (lane[:, None] == first) & (values != values)
                )
                win = tl.min(tl.where(hit, lane[:, None], index_block), 0)
                winner = tl.gather(idx, tl.minimum(win, index_block - 1), 0)
                winner = tl.where(count > 0, winner, -1)
                result = tl.load(
                    weight + winner.to(tl.int32) * stride_w0 + dim * stride_w1,
                    (count > 0) & (dim < embedding_dim),
                    other=0.0,
                )
                tl.store(
                    max_indices + bag * embedding_dim + dim, winner, dim < embedding_dim
                )
            else:
                if has_per_sample:
                    scale = tl.load(per_sample_weights + pos * stride_p)
                    if skip_pad_scale:
                        scale = tl.where(valid, scale, 0.0)
                    values *= scale[:, None].to(acc_dtype)
                result = tl.sum(values, 0)
                if mode == 1:
                    denominator = tl.maximum(count, 1).to(acc_dtype)
                    if reciprocal_mean:
                        result *= 1.0 / denominator
                    else:
                        result = result / denominator
            tl.store(output + bag * embedding_dim + dim, result, dim < embedding_dim)
            return
    if tiled:
        tile_count = (pid >= 0).to(tl.int32) if validation_blocks else 1
    else:
        tile_count = tl.cdiv(total_work - pid, programs)
    for tile in range(tile_count):
        work = pid + tile * programs
        bag = work // dim_tiles
        dim_tile = work % dim_tiles
        dim = dim_tile * block_d + cols
        begin = tl.load(offsets + bag * stride_o).to(tl.int64)
        end = tl.load(
            offsets + (bag + 1) * stride_o, bag + 1 < num_offsets, other=0
        ).to(tl.int64)
        end = tl.where(bag + 1 < num_offsets, end, num_indices)
        valid_offsets = (begin >= 0) & (end >= begin) & (end <= num_indices)
        valid_offsets &= (bag != 0) | (begin == 0)
        if num_offsets > num_bags:
            valid_offsets &= (bag != num_bags - 1) | (end == num_indices)
        if dim_tile == 0:
            code = tl.where(valid_offsets, 0, 2)
            index_lane = tl.arange(0, index_block)
            # Fixed partitions keep mapping writes disjoint even when a
            # malformed offset sequence makes different bags overlap.
            if num_indices > 0:
                for input_base in range(
                    bag * index_block,
                    num_indices,
                    tl.maximum(num_bags, 1) * index_block,
                ):
                    pos = input_base + index_lane
                    in_bounds = pos < num_indices
                    if not validation_blocks and not external_validation:
                        idx = tl.load(indices + pos * stride_i, in_bounds, other=0)
                        invalid = in_bounds & ((idx < 0) | (idx >= num_weights))
                        code |= tl.max(invalid.to(tl.int32), 0)
                    owner = tl.full((index_block,), bag, position_dtype)
                    # A checked regular partition can skip all offset searches.
                    # The fixed write ranges stay disjoint for malformed offsets.
                    if not tiled or (
                        not valid_offsets
                        or begin != input_base
                        or end != tl.minimum(input_base + index_block, num_indices)
                    ):
                        low = tl.full((index_block,), 0, position_dtype)
                        high = tl.full((index_block,), num_bags, position_dtype)
                        for _ in range(search_steps):
                            mid = (low + high) // 2
                            off = tl.load(
                                offsets + mid * stride_o,
                                in_bounds & (mid < num_bags),
                                other=num_indices,
                            )
                            right = (mid < num_bags) & (off <= pos)
                            low = tl.where(right, mid + 1, low)
                            high = tl.where(right, high, mid)
                        owner = tl.maximum(low - 1, 0)
                    tl.store(offset_to_bag + pos, owner, in_bounds)
            if not validation_blocks and not external_validation:
                if async_assert:
                    tl.device_assert(
                        code == 0, "embedding_bag: invalid index or offset"
                    )
                else:
                    tl.store(error + bag, code, (code != 0) if host_error else None)
        end = tl.where(valid_offsets, end, begin)
        begin = tl.minimum(tl.maximum(begin, 0), num_indices).to(position_dtype)
        end = tl.minimum(tl.maximum(end, begin), num_indices).to(position_dtype)
        if mode == 2 and serial_max:
            count = tl.full((), 0, tl.int64)
            best = tl.full((block_d,), 0, acc_dtype)
            winner = tl.full((block_d,), -1, tl.int64)
            for pos in range(begin, end):
                idx = tl.load(indices + pos * stride_i).to(tl.int64)
                valid = (idx >= 0) & (idx < num_weights) & (idx != padding)
                values = tl.load(
                    weight + idx * stride_w0 + dim * stride_w1,
                    valid & (dim < embedding_dim),
                    other=0.0,
                ).to(acc_dtype)
                replace = valid & ((count == 0) | (values > best))
                best = tl.where(replace, values, best)
                winner = tl.where(replace, idx, winner)
                count += valid.to(tl.int64)
            result = best
            tl.store(
                max_indices + bag * embedding_dim + dim, winner, dim < embedding_dim
            )
        else:
            count = tl.full((), 0, tl.int64)
            if mode == 2:
                if key_max:
                    key_dtype: tl.constexpr = (
                        tl.int64 if acc_dtype == tl.float64 else tl.int32
                    )
                    abs_mask: tl.constexpr = (
                        0x7FFFFFFFFFFFFFFF if acc_dtype == tl.float64 else 0x7FFFFFFF
                    )
                    inf_bits: tl.constexpr = (
                        0x7FF0000000000000 if acc_dtype == tl.float64 else 0x7F800000
                    )
                    min_key: tl.constexpr = -abs_mask - 1
                    best = tl.full((block_d,), min_key, key_dtype)
                else:
                    best = tl.full((block_d,), float("-inf"), acc_dtype)
                best_pos = tl.full(
                    (block_d,),
                    num_indices,
                    (
                        tl.int32
                        if key_max and num_indices < 2147483647
                        else position_dtype
                    ),
                )
                first = tl.full((), num_indices, position_dtype)
            else:
                acc = tl.zeros((block_l, block_d), acc_dtype)
            if num_indices > 0:
                for base in range(begin, end, block_l):
                    pos = base + rows
                    active = pos < end
                    idx = tl.load(indices + pos * stride_i, active, other=0)
                    if not tiled:
                        idx = idx.to(tl.int64)
                    valid = active & (idx >= 0) & (idx < num_weights) & (idx != padding)
                    if embedding_dim > 0:
                        values = tl.load(
                            weight
                            + idx[:, None].to(position_dtype) * stride_w0
                            + dim[None, :] * stride_w1,
                            valid[:, None] & (dim[None, :] < embedding_dim),
                            other=0.0,
                        ).to(acc_dtype)
                    else:
                        values = tl.zeros((block_l, block_d), acc_dtype)
                    count += tl.sum(valid.to(tl.int32), 0)
                    if mode == 2:
                        first = tl.minimum(
                            first, tl.min(tl.where(valid, pos, num_indices), 0)
                        )
                        if key_max:
                            bits = values.to(key_dtype, bitcast=True)
                            magnitude = bits & abs_mask
                            numeric = valid[:, None] & (magnitude <= inf_bits)
                            ordered = bits ^ tl.where(bits < 0, abs_mask, 0)
                            ordered = tl.where(magnitude == 0, 0, ordered)
                            candidate = tl.where(numeric, ordered, min_key)
                            # Ordered IEEE-754 bits permit an integer argmax.
                            # Canonical zero keys preserve the first signed-zero tie;
                            # the original winning value is loaded below.
                            tile_best, relative = tl.max(
                                candidate, 0, return_indices=True
                            )
                            tile_pos = tl.where(
                                tile_best > min_key,
                                base + relative,
                                num_indices,
                            ).to(tl.int32 if num_indices < 2147483647 else tl.int64)
                        else:
                            numeric = valid[:, None] & (values == values)
                            candidate = tl.where(numeric, values, float("-inf"))
                            tile_best = tl.max(candidate, 0)
                            tile_pos = tl.min(
                                tl.where(
                                    numeric & (values == tile_best[None, :]),
                                    pos[:, None],
                                    num_indices,
                                ),
                                0,
                            )
                        replace = (tile_best > best) | (
                            (tile_best == best) & (tile_pos < best_pos)
                        )
                        best = tl.where(replace, tile_best, best)
                        best_pos = tl.where(replace, tile_pos, best_pos)
                    else:
                        if has_per_sample:
                            # CUDA ATen multiplies zero padding values by their sample
                            # weights, preserving NaN from a nonfinite padding weight.
                            scale = tl.load(
                                per_sample_weights + pos * stride_p,
                                valid if skip_pad_scale else active,
                                other=0.0,
                            )
                            values *= scale[:, None].to(acc_dtype)
                        acc += values
            if mode == 2:
                if num_indices == 0 or embedding_dim == 0:
                    winner = tl.full((block_d,), -1, tl.int64)
                    result = tl.zeros((block_d,), acc_dtype)
                else:
                    first_idx = tl.load(
                        indices + first * stride_i, first < num_indices, other=0
                    )
                    first_value = tl.load(
                        weight
                        + first_idx.to(position_dtype) * stride_w0
                        + dim * stride_w1,
                        (first < num_indices)
                        & (first_idx >= 0)
                        & (first_idx < num_weights)
                        & (dim < embedding_dim),
                        other=0.0,
                    )
                    if key_max:
                        first_bits = first_value.to(acc_dtype).to(
                            key_dtype, bitcast=True
                        )
                        first_nan = (first_bits & abs_mask) > inf_bits
                        best_pos = tl.where(
                            first_nan, first.to(best_pos.dtype), best_pos
                        )
                    else:
                        best_pos = tl.where(first_value != first_value, first, best_pos)
                    winner = tl.load(
                        indices + best_pos.to(position_dtype) * stride_i,
                        best_pos < num_indices,
                        other=-1,
                    )
                    result = tl.load(
                        weight
                        + winner.to(position_dtype) * stride_w0
                        + dim * stride_w1,
                        (winner >= 0) & (winner < num_weights) & (dim < embedding_dim),
                        other=0.0,
                    )
                if ascend_abi:
                    winner = tl.where(count == 0, 0, winner)
                if embedding_dim > 0:
                    tl.store(
                        max_indices + bag * embedding_dim + dim,
                        winner,
                        dim < embedding_dim,
                    )
            else:
                result = tl.sum(acc, 0)
                if mode == 1:
                    if reciprocal_mean:
                        reciprocal = 1.0 / tl.maximum(count, 1).to(acc_dtype)
                        result = result * reciprocal
                    else:
                        result = result / tl.maximum(count, 1).to(acc_dtype)
        if embedding_dim > 0:
            tl.store(output + bag * embedding_dim + dim, result, dim < embedding_dim)
        if dim_tile == 0:
            if ascend_abi and mode == 0:
                tl.store(bag_size + bag, 0)
            else:
                tl.store(bag_size + bag, count)
    if num_offsets > num_bags and not bag_size_b:
        if pid == 0:
            tl.store(bag_size + num_bags, 0)
    if num_bags == 0:
        if pid == 0:
            only_offset = tl.load(offsets)
            if async_assert:
                tl.device_assert(
                    only_offset == 0, "embedding_bag: invalid terminal offset"
                )
            else:
                tl.store(
                    error,
                    tl.where(only_offset == 0, 0, 2),
                    (only_offset != 0) if host_error else None,
                )


def _embedding_bag_impl(
    weight,
    indices,
    offsets,
    scale_grad_by_freq=False,
    mode=0,
    sparse=False,
    per_sample_weights=None,
    include_last_offset=False,
    padding_idx=-1,
    forward_only=False,
    *,
    _kernel=None,
    _async_assert=None,
    _launch_kwargs=None,
    _check_error=None,
    _block_config=None,
    _tiled=False,
    _tile_config=None,
    _mapped_error=False,
    _validation_block=0,
    _validate_tiled=None,
):
    """Embedding-bag forward with target ATen auxiliary tensor conventions.

    The low-level ``-1`` padding sentinel means no padding; other legal negative
    padding indices are normalized. Unlike legacy CUDA, a supplied terminal
    offset must equal ``indices.numel()``. NVIDIA reports invalid tensor data
    asynchronously through device assertions, matching CUDA ATen. Backend
    implementations may provide their own launch and error checks. Other vendors
    read error flags on the host and raise a recoverable exception; that path
    synchronizes and cannot be captured in a device graph. All indirect memory
    accesses remain masked regardless of the error-reporting mechanism.
    """
    if weight.ndim != 2 or indices.ndim != 1 or offsets.ndim != 1:
        raise RuntimeError("weight must be 2D and indices and offsets must be 1D")
    if weight.dtype not in (
        torch.float16,
        torch.bfloat16,
        torch.float32,
        torch.float64,
    ):
        raise RuntimeError(
            "weight must have float16, bfloat16, float32 or float64 dtype"
        )
    if indices.dtype not in (torch.int32, torch.int64) or offsets.dtype not in (
        torch.int32,
        torch.int64,
    ):
        raise RuntimeError("indices and offsets must have int32 or int64 dtype")
    if indices.device != weight.device or offsets.device != weight.device:
        raise RuntimeError("weight, indices and offsets must be on the same device")
    if mode not in (0, 1, 2):
        raise RuntimeError("mode must be 0 (sum), 1 (mean), or 2 (max)")
    if per_sample_weights is not None:
        if mode != 0:
            raise RuntimeError("per_sample_weights is only supported for mode='sum'")
        if (
            per_sample_weights.ndim != 1
            or per_sample_weights.numel() != indices.numel()
        ):
            raise RuntimeError(
                "per_sample_weights must be 1D with the same size as indices"
            )
        if (
            per_sample_weights.device != weight.device
            or per_sample_weights.dtype != weight.dtype
        ):
            raise RuntimeError(
                "per_sample_weights must have the same device and dtype as weight"
            )
    n, o = indices.numel(), offsets.numel()
    v, d = weight.shape
    if padding_idx != -1:
        if padding_idx < -v or padding_idx >= v:
            raise RuntimeError("padding_idx must be within the number of embeddings")
        if padding_idx < 0:
            padding_idx += v
    if include_last_offset and o == 0:
        raise RuntimeError("include_last_offset requires at least one offset")
    bags = o - int(include_last_offset)
    if bags == 0 and n != 0:
        raise RuntimeError("nonempty indices require at least one bag")
    index_dtype = (
        torch.int64 if torch.int64 in (indices.dtype, offsets.dtype) else torch.int32
    )
    out = torch.empty((bags, d), device=weight.device, dtype=weight.dtype)
    offset2bag = torch.empty((n,), device=weight.device, dtype=index_dtype)
    ascend_abi = runtime_device.vendor_name == "ascend"
    async_assert = _USE_DEVICE_ASSERT if _async_assert is None else _async_assert
    kernel = _embedding_bag_forward_kernel if _kernel is None else _kernel
    bag_size_b = ascend_abi or (
        runtime_device.vendor_name == "mthreads" and not forward_only
    )
    bag_size = torch.empty(
        (bags if bag_size_b else o,), device=weight.device, dtype=index_dtype
    )
    if ascend_abi and mode != 2:
        max_indices = bag_size
    else:
        max_indices = torch.empty(
            (bags, d) if mode == 2 else (0,), device=weight.device, dtype=index_dtype
        )
    with torch_device_fn.device(weight.device):
        error = None
        slot = None
        code = 0
        validation_blocks = 0
        validate_tiled = False
        error_blocks = max(bags, 1)
        host_error = _mapped_error and error_blocks <= 1024
        if o:
            # One masked feature tile also defines helpers for zero-width weights.
            block_d = min(64, triton.next_power_of_2(max(d, 1)))
            block_l = 16 if n <= bags * 16 else 32
            num_warps = 4
            serial_max = key_max = reciprocal_mean = False
            # Wide or long FP64 bags are limited by double-precision reduction
            # work and register pressure. Keep the ordinary path for small bags.
            if (
                runtime_device.vendor_name == "nvidia"
                and weight.dtype == torch.float64
                and bags >= 128
            ):
                if mode == 2:
                    if n > bags * 16 and d <= 256:
                        serial_max = True
                        block_d = 64
                        num_warps = 1 if d <= 64 else 2
                    else:
                        key_max = True
                        block_d = 128
                        block_l = 8 if n <= bags * 8 else 16
                else:
                    reciprocal_mean = mode == 1
                    if d <= 64:
                        block_d = 64
                        block_l = 4 if mode == 1 else 8
                    elif d <= 128:
                        block_d = 128 if mode == 1 else 64
                        block_l = 16 if per_sample_weights is not None else 8
                    else:
                        block_d = 128 if d <= 256 or mode == 1 else 64
                        block_l = 4
            index_block = 128
            if _block_config is not None:
                block_l, block_d, index_block, num_warps = _block_config
            launch_kwargs = {
                "serial_max": serial_max,
                "key_max": key_max,
                "reciprocal_mean": reciprocal_mean,
            }
            if async_assert:
                launch_kwargs["debug"] = True
            if _launch_kwargs is not None:
                launch_kwargs.update(_launch_kwargs)
            average_length = n // max(bags, 1) if _tiled else 0
            if (
                _tiled
                and 0 < bags <= 1024
                and 0 < d <= 1024
                and 0 < v < 2**31
                and 0 < average_length <= 64
                and n == bags * average_length
                and average_length == triton.next_power_of_2(average_length)
                and (v - 1) * weight.stride(0) + (d - 1) * weight.stride(1) < 2**31
                and n * indices.stride(0) < 2**31
                and o * offsets.stride(0) < 2**31
                and (
                    per_sample_weights is None
                    or n * per_sample_weights.stride(0) < 2**31
                )
            ):
                index_block = average_length
                block_l = min(32, average_length)
                block_d = min(
                    512 if average_length <= 8 else 128, triton.next_power_of_2(d)
                )
                if _tile_config is not None:
                    block_l, block_d, num_warps = _tile_config
                launch_kwargs.update(
                    tiled=True,
                    serial_max=False,
                    key_max=mode == 2,
                )
                if (
                    async_assert
                    and launch_kwargs.get("regular_tile")
                    and _HAS_OVERFLOW_OPTION
                ):
                    # These bounds cover all dereferenced 32-bit offsets. Keep
                    # device assertions for bad indices and ragged offsets.
                    launch_kwargs["sanitize_overflow"] = False
                if _validate_tiled is not None:
                    validate_tiled = True
                    launch_kwargs["external_validation"] = True
                if _validation_block:
                    validation_block_size = min(
                        triton.next_power_of_2(max(n, o)), _validation_block
                    )
                    validation_blocks = triton.cdiv(max(n, o), validation_block_size)
                    launch_kwargs.update(
                        validation_blocks=validation_blocks,
                        validation_block_size=validation_block_size,
                    )
            if validation_blocks:
                if torch_device_fn.is_current_stream_capturing():
                    raise RuntimeError(
                        "embedding_bag: host validation does not support graph capture"
                    )
                slots, slot_key, slot = _acquire_validation_flags(
                    weight.device, validation_blocks
                )
                error, words = slot
            if not validation_blocks and not async_assert and not validate_tiled:
                if host_error:
                    error = torch.zeros(
                        (error_blocks,),
                        dtype=torch.int32,
                        pin_memory=True,
                        device="cpu",
                    )
                else:
                    error = torch.empty(
                        (error_blocks,), device=weight.device, dtype=torch.int32
                    )
            if host_error and not validation_blocks:
                launch_kwargs["host_error"] = True
            grid = (
                min(max(bags * max(triton.cdiv(d, block_d), 1), 1), 65535)
                + validation_blocks,
            )
            try:
                if validate_tiled:
                    _validate_tiled(indices, offsets, v, include_last_offset)
                kernel[grid](
                    weight,
                    indices,
                    offsets,
                    per_sample_weights,
                    out,
                    offset2bag,
                    bag_size,
                    max_indices,
                    error,
                    n,
                    o,
                    bags,
                    d,
                    v,
                    weight.stride(0),
                    weight.stride(1),
                    indices.stride(0),
                    offsets.stride(0),
                    (
                        per_sample_weights.stride(0)
                        if per_sample_weights is not None
                        else 0
                    ),
                    padding_idx,
                    mode,
                    per_sample_weights is not None,
                    block_l,
                    block_d,
                    ascend_abi=ascend_abi,
                    bag_size_b=bag_size_b,
                    # A single bag maps every position to zero. Avoid a redundant
                    # vector gather from one scalar offset on Ascend's compiler.
                    search_steps=bags.bit_length() if bags > 1 else 0,
                    index_block=index_block,
                    async_assert=async_assert,
                    num_warps=num_warps,
                    # Keep assertions enabled even with TRITON_DEBUG=0.
                    **launch_kwargs,
                )
                if slot is not None:
                    code = _read_validation_flags(words, weight.device)
                    # Validator blocks publish once and never touch the mailbox
                    # again. The output tiles continue on the current stream.
                    slots[slot_key] = slot
            except BaseException:
                if slot is not None:
                    torch_device_fn.current_stream(weight.device).synchronize()
                raise
        if (n or o) and not async_assert and slot is None and not validate_tiled:
            if _check_error is not None:
                _check_error(error, error_blocks)
            else:
                if host_error:
                    torch_device_fn.current_stream(weight.device).synchronize()
                code = max(error.tolist())
        if code:
            _raise_validation_error(code)
    return out, offset2bag, bag_size, max_indices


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
    logger.debug("GEMS _EMBEDDING_BAG")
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
    logger.debug("GEMS EMBEDDING_BAG_FORWARD_ONLY")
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
    # Resolve after backend registration so this entry shares the specialized
    # implementation and validation with aten._embedding_bag.
    from flag_gems import _embedding_bag

    logger.debug("GEMS EMBEDDING_BAG")
    return _embedding_bag(
        weight,
        indices,
        offsets,
        scale_grad_by_freq,
        mode,
        sparse,
        per_sample_weights,
        include_last_offset,
        -1,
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
