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

"""Ascend specialization for replay-safe scatter reductions."""

import logging

import torch
import triton
import triton.language as tl
from triton.language.extra.cann import extension as _al

from flag_gems.ops.scatter_reduce import (
    _scatter_autograd,
    _scatter_reduce_high_rank,
    _scatter_reduce_prod_scan,
)
from flag_gems.ops.scatter_reduce import scatter_reduce as _generic_scatter_reduce
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)

# Small products are cheaper to scan once per destination.
_SOURCE_PRODUCT_MIN_INDICES = 1 << 18

_TRITON_VERSION = tuple(int(part) for part in triton.__version__.split(".")[:2])
_USE_SEGMENT_SCAN = _TRITON_VERSION >= (3, 5)

_MAX_SEGMENT_PROGRAMS = 1 << 15
_SEGMENT_BLOCK = 256
# The generic sum, mean and extrema kernels process 128 * 4 indices per
# program. Ascend accepts at most 65535 programs in one launch.
_MAX_ATOMIC_ELEMENTS = 65535 * 128 * 4


@triton.jit
def _segment_sum(left_key, left, right_key, right):
    return right_key, tl.where(left_key == right_key, left + right, right)


@triton.jit
def _segment_prod(left_key, left, right_key, right):
    return right_key, tl.where(left_key == right_key, left * right, right)


@triton.jit
def _segment_min(left_key, left, right_key, right):
    value = tl.minimum(left, right, propagate_nan=tl.PropagateNan.ALL)
    return right_key, tl.where(left_key == right_key, value, right)


@triton.jit
def _segment_max(left_key, left, right_key, right):
    value = tl.maximum(left, right, propagate_nan=tl.PropagateNan.ALL)
    return right_key, tl.where(left_key == right_key, value, right)


@triton.jit
def _bucket_ends(keys, target, LOG: tl.constexpr):
    # Find the exclusive end of each destination in the sorted on-chip keys.
    pos = tl.full(target.shape, -1, tl.int32)
    for step in tl.static_range(LOG, -1, -1):
        mid = pos + (1 << step)
        probe = tl.gather(keys.to(tl.float32), tl.minimum(mid, (1 << LOG) - 1), 0)
        pos = tl.where((mid < (1 << LOG)) & (probe <= target), mid, pos)
    return pos + 1


@triton.jit
def _bucket_starts(ends, bucket):
    # Ascend's on-chip gather accepts floating-point payloads.
    previous = tl.gather(ends.to(tl.float32), tl.maximum(bucket - 1, 0), 0)
    return tl.where(bucket == 0, 0, previous.to(tl.int32))


@triton.jit
def _combine_updates(left, right, REDUCE: tl.constexpr):
    if REDUCE == "prod":
        return left * right
    elif REDUCE == "amin":
        return tl.minimum(left, right, propagate_nan=tl.PropagateNan.ALL)
    elif REDUCE == "amax":
        return tl.maximum(left, right, propagate_nan=tl.PropagateNan.ALL)
    else:
        return left + right


@triton.jit
def _reduce_bucket_runs(
    code, values, ends, starts, REDUCE: tl.constexpr, SIZE: tl.constexpr
):
    sorted_values = tl.gather(values, code & (SIZE - 1), 0)
    count = ends - starts
    # Direct gathers are faster for short runs. A segmented scan bounds the
    # work when many updates select the same destination.
    longest = tl.max(count, 0)
    if longest <= 16:
        result = tl.gather(sorted_values, tl.minimum(starts, SIZE - 1), 0)
        for i in range(1, longest):
            next_value = tl.gather(sorted_values, tl.minimum(starts + i, SIZE - 1), 0)
            result = tl.where(
                i < count, _combine_updates(result, next_value, REDUCE), result
            )
    else:
        keys = code // SIZE
        if REDUCE == "prod":
            _, reduced = tl.associative_scan((keys, sorted_values), 0, _segment_prod)
        elif REDUCE == "amin":
            _, reduced = tl.associative_scan((keys, sorted_values), 0, _segment_min)
        elif REDUCE == "amax":
            _, reduced = tl.associative_scan((keys, sorted_values), 0, _segment_max)
        else:
            _, reduced = tl.associative_scan((keys, sorted_values), 0, _segment_sum)
        result = tl.gather(reduced, tl.maximum(ends - 1, 0), 0)
    return result


@triton.jit
def _finish_bucket(
    value, count, initial, REDUCE: tl.constexpr, INCLUDE_SELF: tl.constexpr
):
    if INCLUDE_SELF:
        value = _combine_updates(value, initial, REDUCE)
    if REDUCE == "mean":
        value = value / tl.maximum(count + INCLUDE_SELF, 1).to(tl.float32)
    return tl.where(count > 0, value, initial)


@libentry()
@triton.jit
def _scatter_reduce_row_kernel(
    inp,
    index,
    src,
    out,
    rows,
    WIDTH: tl.constexpr,
    LOG: tl.constexpr,
    REDUCE: tl.constexpr,
):
    # One owner per row. Sort destination/lane pairs in UB so duplicate
    # destinations form runs in source order, without global scratch or atomics.
    lane = tl.arange(0, WIDTH)
    for row in range(tl.program_id(0), rows, tl.num_programs(0)):
        pos = row * WIDTH + lane
        key = tl.load(index + pos).to(tl.int32)
        code = _al.sort((key * WIDTH + lane).to(tl.float32), dim=-1).to(tl.int32)
        ends = _bucket_ends(code // WIDTH, lane, LOG)
        starts = _bucket_starts(ends, lane)
        values = tl.load(src + pos).to(tl.float32)
        updates = _reduce_bucket_runs(code, values, ends, starts, REDUCE, WIDTH)
        initial = tl.load(inp + pos).to(tl.float32)
        tl.store(
            out + pos, _finish_bucket(updates, ends - starts, initial, REDUCE, True)
        )


@libentry()
@triton.jit
def _scatter_bucket_kernel(
    index,
    src,
    local_index,
    local_src,
    bounds,
    blocks,
    CHUNK: tl.constexpr,
    BUCKETS: tl.constexpr,
    BUCKET_SIZE: tl.constexpr,
    LOG: tl.constexpr,
):
    lane = tl.arange(0, CHUNK)
    bucket = tl.arange(0, BUCKETS)
    # Pack the source lane into the low bits to permute keys and values together.
    # Both this sort and the bucket-local sort stay within 24 integer bits.
    for block in range(tl.program_id(0), blocks, tl.num_programs(0)):
        pos = block.to(tl.int64) * CHUNK + lane
        key = tl.load(index + pos).to(tl.int32)
        values = tl.load(src + pos).to(tl.float32)
        code = _al.sort(
            ((key // BUCKET_SIZE) * CHUNK + lane).to(tl.float32), dim=-1
        ).to(tl.int32)
        order = code & (CHUNK - 1)
        tl.store(
            local_index + pos,
            tl.gather(key.to(tl.float32), order, 0).to(tl.int32) & (BUCKET_SIZE - 1),
        )
        tl.store(local_src + pos, tl.gather(values, order, 0))
        ends = _bucket_ends(code // CHUNK, bucket, LOG)
        starts = _bucket_starts(ends, bucket)
        tl.store(bounds + block.to(tl.int64) * BUCKETS + bucket, starts | (ends << 16))


@libentry()
@triton.jit
def _scatter_bucket_reduce_kernel(
    inp,
    local_index,
    local_src,
    bounds,
    out,
    groups,
    WIDTH: tl.constexpr,
    CHUNK: tl.constexpr,
    BUCKET_SIZE: tl.constexpr,
    SLOTS: tl.constexpr,
    LOG: tl.constexpr,
    REDUCE: tl.constexpr,
    INCLUDE_SELF: tl.constexpr,
):
    CHUNKS: tl.constexpr = WIDTH // CHUNK
    BUCKETS: tl.constexpr = WIDTH // BUCKET_SIZE
    SIZE: tl.constexpr = CHUNKS * SLOTS
    destination = tl.arange(0, BUCKET_SIZE)
    chunk = tl.arange(0, CHUNKS)
    slot = tl.arange(0, SLOTS)
    for group in range(tl.program_id(0), groups, tl.num_programs(0)):
        row = group // BUCKETS
        bucket = group % BUCKETS
        packed_bounds = tl.load(
            bounds + (row.to(tl.int64) * CHUNKS + chunk) * BUCKETS + bucket
        )
        start = packed_bounds & 65535
        length = (packed_bounds >> 16) - start
        count = tl.full((BUCKET_SIZE,), 0, tl.int32)
        accumulated = tl.full((BUCKET_SIZE,), 0.0, tl.float32)
        # One program owns the output bucket. Each round takes up to SLOTS
        # updates from every source chunk, including arbitrarily skewed runs.
        nrounds = tl.cdiv(tl.max(length, 0), SLOTS)
        for step in range(nrounds):
            col = step * SLOTS + slot
            valid = col[None, :] < length[:, None]
            pos = (row.to(tl.int64) * WIDTH + chunk * CHUNK + start)[:, None] + col[
                None, :
            ]
            key = tl.load(local_index + pos, mask=valid, other=BUCKET_SIZE).to(tl.int32)
            values = tl.load(local_src + pos, mask=valid, other=0).to(tl.float32)
            lane = tl.arange(0, SIZE)
            code = _al.sort(
                (tl.reshape(key, (SIZE,)) * SIZE + lane).to(tl.float32), dim=-1
            ).to(tl.int32)
            sorted_key = code // SIZE
            ends = _bucket_ends(sorted_key, destination, LOG)
            starts = _bucket_starts(ends, destination)
            value = _reduce_bucket_runs(
                code, tl.reshape(values, (SIZE,)), ends, starts, REDUCE, SIZE
            )
            hits = ends - starts
            merged = tl.where(
                count == 0, value, _combine_updates(accumulated, value, REDUCE)
            )
            accumulated = tl.where(hits > 0, merged, accumulated)
            count += hits
        out_pos = group.to(tl.int64) * BUCKET_SIZE + destination
        initial = tl.load(inp + out_pos).to(tl.float32)
        tl.store(
            out + out_pos,
            _finish_bucket(accumulated, count, initial, REDUCE, INCLUDE_SELF),
        )


def _scatter_reduce_bucketed(inp, index, src, mode, include_self):
    """Partition each source row by destination, then reduce each bucket on chip."""
    rows, width = inp.shape
    out = torch.empty_like(inp)
    with torch_device_fn.device(inp.device):
        # Use two chunks while each sort fits on chip. The wide layout gathers
        # from sixteen chunks with a uniform tile shape in the reduction kernel.
        chunks = 2 if width <= 8192 else 16
        chunk = width // chunks
        # Size the destination tile by row bytes; the FP32 and half-precision
        # loads require different tiling at a width of 2048 on FlagTree 3.5.
        bucket_size = 512 if width * src.element_size() <= 4096 else 1024
        buckets = width // bucket_size
        # Reserve twice the uniform occupancy per chunk. Overflow is handled
        # in subsequent rounds of the same program.
        slots = 2 * bucket_size // chunks
        tile_size = 2 * bucket_size
        blocks = inp.numel() // chunk
        # The stored indices are bucket-relative (at most 1023). Narrow loads
        # also avoid dropped chunks in FlagTree 3.5's masked FP32 reduction.
        local_index = torch.empty_like(index, dtype=torch.int16)
        local_src = torch.empty_like(src)
        bounds = torch.empty((blocks, buckets), device=inp.device, dtype=torch.int32)
        _scatter_bucket_kernel[(min(blocks, _MAX_SEGMENT_PROGRAMS),)](
            index,
            src,
            local_index,
            local_src,
            bounds,
            blocks,
            chunk,
            buckets,
            bucket_size,
            chunk.bit_length() - 1,
        )
        groups = rows * buckets
        _scatter_bucket_reduce_kernel[(min(groups, _MAX_SEGMENT_PROGRAMS),)](
            inp,
            local_index,
            local_src,
            bounds,
            out,
            groups,
            width,
            chunk,
            bucket_size,
            slots,
            tile_size.bit_length() - 1,
            mode,
            include_self,
        )
    return out


@libentry()
@triton.jit
def _scatter_reduce_pack_kernel(
    key_ptr,
    order_ptr,
    src_ptr,
    flat_key_ptr,
    value_ptr,
    num_values,
    index_width,
    line_width,
    src_row_stride,
    src_col_stride,
    BLOCK: tl.constexpr,
):
    for tile in range(tl.program_id(0), tl.cdiv(num_values, BLOCK), tl.num_programs(0)):
        pos = tile.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        mask = pos < num_values
        row = pos // index_width
        col = tl.load(order_ptr + pos, mask=mask, other=0)
        key = tl.load(key_ptr + row * index_width + col, mask=mask, other=0)
        value = tl.load(
            src_ptr + row * src_row_stride + col * src_col_stride, mask=mask, other=0
        )
        tl.store(flat_key_ptr + pos, key + row * line_width, mask=mask)
        tl.store(value_ptr + pos, value, mask=mask)


@libentry()
@triton.jit
def _scatter_reduce_segment_kernel(
    key_ptr,
    value_ptr,
    input_count_ptr,
    inp_ptr,
    out_ptr,
    next_key_ptr,
    next_value_ptr,
    next_count_ptr,
    num_values,
    num_tiles,
    REDUCE: tl.constexpr,
    INCLUDE_SELF: tl.constexpr,
    BLOCK: tl.constexpr,
):
    lane = tl.arange(0, BLOCK)
    for tile in range(tl.program_id(0), num_tiles, tl.num_programs(0)):
        base = tile.to(tl.int64) * BLOCK
        size = tl.minimum(num_values - base, BLOCK).to(tl.int32)
        pos = base + tl.minimum(lane, size - 1)
        keys = tl.load(key_ptr + pos)
        values = tl.load(value_ptr + pos)
        if REDUCE == "prod":
            _, reduced = tl.associative_scan((keys, values), 0, _segment_prod)
        elif REDUCE == "amin":
            _, reduced = tl.associative_scan((keys, values), 0, _segment_min)
        elif REDUCE == "amax":
            _, reduced = tl.associative_scan((keys, values), 0, _segment_max)
        else:
            _, reduced = tl.associative_scan((keys, values), 0, _segment_sum)
        if REDUCE == "mean":
            if input_count_ptr is None:
                counts = tl.full((BLOCK,), 1, tl.int64)
            else:
                counts = tl.load(input_count_ptr + pos)
            _, lengths = tl.associative_scan((keys, counts), 0, _segment_sum)

        next_key = tl.load(key_ptr + base + tl.minimum(lane + 1, size - 1))
        end = (lane < size) & ((keys != next_key) | (lane == size - 1))
        if next_key_ptr is not None:
            # Interior runs are complete. Only the two edge runs can continue
            # in an adjacent tile, so reduce their partials in the next launch.
            first = tl.load(key_ptr + base)
            last = tl.load(key_ptr + base + size - 1)
            first_end = tl.sum(((lane < size) & (keys == first)).to(tl.int32), 0) - 1
            edge = tl.arange(0, 2)
            edge_key = tl.where(edge == 0, first, last)
            # Select the edge lanes by bit pattern to preserve signed zeros and NaNs.
            bits = reduced.to(tl.int32, bitcast=True)
            first_bits = tl.sum(tl.where(lane == first_end, bits, 0), 0)
            last_bits = tl.sum(tl.where(lane == size - 1, bits, 0), 0)
            edge_value = tl.where(edge == 0, first_bits, last_bits).to(
                tl.float32, bitcast=True
            )
            duplicate = (edge == 1) & (first == last)
            partial = tile.to(tl.int64) * 2 + edge
            if REDUCE == "prod":
                edge_value = tl.where(duplicate, 1.0, edge_value)
            elif REDUCE == "sum" or REDUCE == "mean":
                edge_value = tl.where(duplicate, 0.0, edge_value)
            tl.store(next_key_ptr + partial, edge_key)
            tl.store(next_value_ptr + partial, edge_value)
            if REDUCE == "mean":
                first_count = tl.sum(tl.where(lane == first_end, lengths, 0), 0)
                last_count = tl.sum(tl.where(lane == size - 1, lengths, 0), 0)
                edge_count = tl.where(edge == 0, first_count, last_count)
                tl.store(next_count_ptr + partial, tl.where(duplicate, 0, edge_count))
            end = end & (keys != first) & (keys != last)

        # A completed run owns its destination. Read self from the original
        # input so replaying this assignment cannot apply a reduction twice.
        if INCLUDE_SELF:
            initial = tl.load(inp_ptr + keys, mask=end, other=0).to(tl.float32)
            if REDUCE == "prod":
                reduced *= initial
            elif REDUCE == "amin":
                reduced = tl.minimum(
                    reduced, initial, propagate_nan=tl.PropagateNan.ALL
                )
            elif REDUCE == "amax":
                reduced = tl.maximum(
                    reduced, initial, propagate_nan=tl.PropagateNan.ALL
                )
            else:
                reduced += initial
        if REDUCE == "mean":
            reduced /= tl.maximum(lengths.to(tl.float32) + INCLUDE_SELF, 1.0)
        tl.store(out_ptr + keys, reduced, mask=end)


@libentry()
@triton.jit
def _scatter_merge_order_kernel(
    keys, prev, out, n, width, run, steps, BLOCK: tl.constexpr
):
    for tile in range(tl.program_id(0), tl.cdiv(n, BLOCK), tl.num_programs(0)):
        offset = tile.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        valid = offset < n
        col = offset % width
        row = offset - col
        if prev is None:
            order = col
        else:
            order = tl.load(prev + offset, mask=valid, other=0)
        key = tl.load(keys + row + order, mask=valid, other=0)
        start = (col // (2 * run)) * (2 * run)
        right = col >= start + run
        other = tl.where(right, start, start + run)
        low = tl.minimum(other, width)
        high = tl.minimum(other + run, width)
        # Equal keys from the left run precede those from the right run.
        for _ in range(steps):
            mid = (low + high) // 2
            probe = valid & (low < high)
            if prev is None:
                peer = mid
            else:
                peer = tl.load(prev + row + mid, mask=probe, other=0)
            other_key = tl.load(keys + row + peer, mask=probe, other=0)
            before = (other_key < key) | (right & (other_key == key))
            low = tl.where(probe & before, mid + 1, low)
            high = tl.where(probe & ~before, mid, high)
        own = tl.where(right, start + run, start)
        rank = start + col - own + low - tl.minimum(other, width)
        tl.store(out + row + rank, order, mask=valid)


def _scatter_merge_order(keys):
    # Merge sorted runs using exact int64 keys. Triton 3.2 cannot index the
    # constexpr stride tuples used by the vector argsort in later runtimes.
    width = keys.size(1)
    order = None
    scratch = torch.empty_like(keys, dtype=torch.int64)
    alternate = torch.empty_like(scratch)
    grid = (min(triton.cdiv(keys.numel(), _SEGMENT_BLOCK), _MAX_SEGMENT_PROGRAMS),)
    with torch_device_fn.device(keys.device):
        for step in range(max(1, (width - 1).bit_length())):
            _scatter_merge_order_kernel[grid](
                keys,
                order,
                scratch,
                keys.numel(),
                width,
                1 << step,
                step + 1,
                BLOCK=_SEGMENT_BLOCK,
            )
            order = scratch
            scratch, alternate = alternate, scratch
    return order


@triton.jit
def _scatter_lower_bound(keys, dest, row, width, steps, valid):
    low = tl.full(dest.shape, 0, tl.int64)
    high = tl.full(dest.shape, width, tl.int64)
    for _ in range(steps):
        mid = (low + high) // 2
        probe = valid & (low < high)
        key = tl.load(keys + row * width + mid, mask=probe, other=0)
        low = tl.where(probe & (key < dest), mid + 1, low)
        high = tl.where(probe & (key >= dest), mid, high)
    return row * width + low


@triton.jit
def _scatter_product(a, b):
    return a * b


@libentry()
@triton.jit
def _scatter_reduce_sorted_output_kernel(
    keys,
    values,
    inp,
    out,
    n,
    width,
    line_width,
    steps,
    REDUCE: tl.constexpr,
    INCLUDE_SELF: tl.constexpr,
    ROWS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Own consecutive destinations. Triton 3.2 can fault on the indirect
    # vector stores used to finish sparse segments on newer runtimes.
    for tile in range(tl.program_id(0), tl.cdiv(n, ROWS), tl.num_programs(0)):
        dest = tile.to(tl.int64) * ROWS + tl.arange(0, ROWS)
        row = dest // line_width
        valid = dest < n
        start = _scatter_lower_bound(keys, dest, row, width, steps, valid)
        end = _scatter_lower_bound(keys, dest + 1, row, width, steps, valid)
        count = end - start
        rounds = tl.cdiv(tl.max(count, 0), BLOCK)
        identity: tl.constexpr = 1.0 if REDUCE == "prod" else 0.0
        acc = tl.full((ROWS,), identity, tl.float32)
        offs = start[:, None] + tl.arange(0, BLOCK)[None, :]
        for _ in range(rounds):
            block = tl.load(values + offs, mask=offs < end[:, None], other=identity)
            if REDUCE == "prod":
                acc *= tl.reduce(block, 1, _scatter_product)
            else:
                acc += tl.sum(block, 1)
            offs += BLOCK
        initial = tl.load(inp + dest, mask=valid, other=0).to(tl.float32)
        if INCLUDE_SELF:
            if REDUCE == "prod":
                acc *= initial
            else:
                acc += initial
        if REDUCE == "mean":
            acc /= tl.maximum(count.to(tl.float32) + INCLUDE_SELF, 1.0)
        tl.store(out + dest, tl.where(count > 0, acc, initial), mask=valid)


def _reduce_packed_segments(
    flat_keys, sorted_src, line_input, active_result, reduce, include_self
):
    active_result.copy_(line_input)
    input_counts = None
    while True:
        num_values = flat_keys.numel()
        tiles = triton.cdiv(num_values, _SEGMENT_BLOCK)
        next_keys = next_values = next_counts = None
        if tiles > 1:
            next_keys = flat_keys.new_empty((2 * tiles,))
            next_values = sorted_src.new_empty((2 * tiles,))
            if reduce == "mean":
                next_counts = flat_keys.new_empty((2 * tiles,))
        _scatter_reduce_segment_kernel[(min(tiles, _MAX_SEGMENT_PROGRAMS),)](
            flat_keys,
            sorted_src,
            input_counts,
            line_input,
            active_result,
            next_keys,
            next_values,
            next_counts,
            num_values,
            tiles,
            REDUCE=reduce,
            INCLUDE_SELF=include_self,
            BLOCK=_SEGMENT_BLOCK,
        )
        if tiles == 1:
            break
        flat_keys, sorted_src, input_counts = next_keys, next_values, next_counts


def _reduce_packed_rows(keys, values, line_input, result, reduce, include_self):
    width = keys.size(1)
    outputs_per_program = 8
    grid = (
        min(triton.cdiv(result.numel(), outputs_per_program), _MAX_SEGMENT_PROGRAMS),
    )
    _scatter_reduce_sorted_output_kernel[grid](
        keys,
        values,
        line_input,
        result,
        result.numel(),
        width,
        line_input.size(-1),
        width.bit_length(),
        REDUCE=reduce,
        INCLUDE_SELF=include_self,
        ROWS=outputs_per_program,
        BLOCK=32,
    )


if _USE_SEGMENT_SCAN:
    from .argsort import argsort as _scatter_order

    _reduce_packed = _reduce_packed_segments
else:
    _scatter_order = _scatter_merge_order
    _reduce_packed = _reduce_packed_rows


def _scatter_reduce_sorted_segments(inp, dim, index, src, reduce, include_self):
    """Reduce equal destinations on device, including segments spanning tiles."""
    if dim < -inp.ndim or dim >= inp.ndim:
        raise IndexError(
            "Dimension out of range (expected to be in range of "
            f"[{-inp.ndim}, {inp.ndim - 1}], but got {dim})"
        )
    dim %= inp.ndim

    index_shape = tuple(int(size) for size in index.shape)
    active_inp = inp
    active_src = src
    for axis, index_size in enumerate(index_shape):
        active_src = active_src.narrow(axis, 0, index_size)
        if axis != dim:
            active_inp = active_inp.narrow(axis, 0, index_size)

    # Destinations from different lines cannot collide. Sort each line along
    # the scatter dimension, then number its destinations in a disjoint range.
    line_size = inp.size(dim)
    line_layout = active_inp.movedim(dim, -1)
    destination_keys = index.movedim(dim, -1).reshape(-1, index.size(dim)).contiguous()
    src_rows = active_src.movedim(dim, -1).reshape_as(destination_keys)
    # Native int64 sort can use AiCPU. Both Triton routes keep the exact keys.
    order = _scatter_order(destination_keys)
    num_values = order.numel()
    flat_keys = torch.empty_like(order)
    sorted_src = src.new_empty((num_values,), dtype=torch.float32)
    line_input = line_layout.contiguous()
    active_result = torch.empty_like(line_input)

    with torch_device_fn.device(inp.device):
        pack_grid = (
            min(triton.cdiv(num_values, _SEGMENT_BLOCK), _MAX_SEGMENT_PROGRAMS),
        )
        _scatter_reduce_pack_kernel[pack_grid](
            destination_keys,
            order,
            src_rows,
            flat_keys,
            sorted_src,
            num_values,
            index.size(dim),
            line_size,
            *src_rows.stride(),
            BLOCK=_SEGMENT_BLOCK,
        )
        _reduce_packed(
            flat_keys, sorted_src, line_input, active_result, reduce, include_self
        )

    active_result = active_result.movedim(-1, dim).contiguous()

    active_domain_is_full = all(
        axis == dim or index_size == inp.size(axis)
        for axis, index_size in enumerate(index_shape)
    )
    if active_domain_is_full:
        return active_result

    result = torch.empty_like(inp, memory_format=torch.contiguous_format)
    result.copy_(inp)
    result_active = result
    for axis, index_size in enumerate(index_shape):
        if axis != dim:
            result_active = result_active.narrow(axis, 0, index_size)
    result_active.copy_(active_result)
    return result


def _scatter_reduce_prod(inp, dim, index, src, include_self):
    if inp.ndim > 5:
        return _scatter_reduce_high_rank(
            inp,
            dim,
            index,
            src,
            "prod",
            include_self,
            use_prod_scan=True,
            materialize_product=True,
        )
    return _scatter_reduce_prod_scan(
        inp,
        dim,
        index,
        src,
        include_self,
        materialize_product=True,
    )


def _scatter_reduce_with_segments(
    inp, dim, index, src, reduce, include_self, *, legacy=False
):
    """Select an on-device reduction for the current layout and runtime."""
    if (
        _USE_SEGMENT_SCAN
        and inp.ndim == 2
        and dim in (-1, 1)
        and inp.shape == index.shape == src.shape
        and inp.is_contiguous()
        and src.is_contiguous()
        and index.is_contiguous()
        and inp.dtype in (torch.float16, torch.float32, torch.bfloat16)
        and inp.dtype == src.dtype
        and index.dtype in (torch.int32, torch.int64)
        and reduce in ("sum", "mean", "prod", "amin", "amax")
        and 64 <= inp.size(1) <= 65536
        and (inp.size(1) & (inp.size(1) - 1)) == 0
    ):
        rows, width = inp.shape
        # 4096-wide segmented scans exceed 910B UB capacity. A 2048-wide
        # row also keeps the packed integer keys exactly representable in FP32.
        if (
            legacy
            and width <= 2048
            and 0 < inp.numel() < 2**31
            and torch_device_fn.get_device_name(inp.device).startswith("Ascend910B")
        ):
            out = torch.empty_like(inp)
            with torch_device_fn.device(inp.device):
                _scatter_reduce_row_kernel[(min(rows, _MAX_SEGMENT_PROGRAMS),)](
                    inp, index, src, out, rows, width, width.bit_length() - 1, reduce
                )
            return out
        if width >= 1024 and inp.numel() >= 1 << 20:
            return _scatter_reduce_bucketed(inp, index, src, reduce, include_self)
    if index.numel() == 0:
        return _generic_scatter_reduce(
            inp,
            dim,
            index,
            src,
            reduce,
            include_self=include_self,
        )
    source_product = index.numel() >= _SOURCE_PRODUCT_MIN_INDICES or inp.numel() > 65535
    large_extrema = (
        _USE_SEGMENT_SCAN
        and reduce in ("amin", "amax")
        and max(index.numel(), inp.numel()) > _MAX_ATOMIC_ELEMENTS
    )
    if (
        reduce in ("sum", "mean")
        or (reduce == "prod" and source_product)
        or large_extrema
    ):
        return _scatter_reduce_sorted_segments(
            inp,
            dim,
            index,
            src,
            reduce,
            include_self,
        )
    if reduce == "prod":
        return _scatter_reduce_prod(inp, dim, index, src, include_self)
    return _generic_scatter_reduce(
        inp,
        dim,
        index,
        src,
        reduce,
        include_self=include_self,
    )


def scatter_reduce(inp, dim, index, src, reduce, *, include_self=True):
    logger.debug("GEMS_ASCEND SCATTER_REDUCE")
    if torch.is_grad_enabled() and (inp.requires_grad or src.requires_grad):
        if reduce == "prod":
            # The generic product CAS uses pointer bitcasts unsupported by CANN.
            return _scatter_autograd(
                _scatter_reduce_with_segments,
                [inp, src],
                dict(dim=dim, index=index, reduce=reduce, include_self=include_self),
            )
        return _generic_scatter_reduce(
            inp, dim, index, src, reduce, include_self=include_self
        )
    return _scatter_reduce_with_segments(inp, dim, index, src, reduce, include_self)


def scatter_reduce_(inp, dim, index, src, reduce, *, include_self=True):
    logger.debug("GEMS_ASCEND SCATTER_REDUCE_")
    result = _scatter_reduce_with_segments(inp, dim, index, src, reduce, include_self)
    inp.copy_(result)
    return inp


def scatter_reduce_out(
    inp,
    dim,
    index,
    src,
    reduce,
    *,
    include_self=True,
    out=None,
):
    logger.debug("GEMS_ASCEND SCATTER_REDUCE_TWO_OUT")
    if out is not None and out.dtype != inp.dtype:
        raise RuntimeError(
            f"Expected out tensor to have dtype {inp.dtype}, but got {out.dtype} instead"
        )
    result = _scatter_reduce_with_segments(inp, dim, index, src, reduce, include_self)
    if out is not None:
        out.copy_(result)
        return out
    return result
