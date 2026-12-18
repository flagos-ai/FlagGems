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
from triton.runtime import driver

from flag_gems.runtime import torch_device_fn
from flag_gems.utils.codegen_config_utils import get_codegen_config
from flag_gems.utils.shape_utils import (
    MemOverlap,
    has_internal_overlapping,
    stride_order,
)

logger = logging.getLogger(__name__)


@triton.jit
def _rounded_narrow_sign(x):
    bias: tl.constexpr = 127 if x.dtype == tl.bfloat16 else 1023
    exponent_mask: tl.constexpr = 0x7F80 if x.dtype == tl.bfloat16 else 0x7C00
    unit_bits: tl.constexpr = 0x3F80 if x.dtype == tl.bfloat16 else 0x3C00
    bits = x.to(tl.int16, bitcast=True)
    # Round the magnitude up to a mantissa-sized step, modulo its
    # magnitude field. Zero stays zero and NaNs wrap to zero.
    rounded = (
        (bits + tl.full((), bias, tl.int16)) & tl.full((), exponent_mask, tl.int16)
    ).to(tl.int16)
    signed_one = (bits & tl.full((), -32768, tl.int16)) + tl.full(
        (), unit_bits, tl.int16
    )
    # The sign bit and the unit encoding are disjoint. The minimum reduces
    # the rounded nonnegative magnitude to a 0/1 factor without sign extension.
    keep = tl.minimum(rounded, tl.full((), 1, tl.int16))
    encoded = (signed_one * keep).to(tl.int16).to(tl.float16, bitcast=True)
    return encoded.to(x.dtype, bitcast=True)


@triton.jit
def _sign_value(
    x,
    neg_input: tl.constexpr,
    neg_output: tl.constexpr,
    sign_kind: tl.constexpr = 0,
):
    if sign_kind == 2:
        return _rounded_narrow_sign(x)
    if neg_input:
        x = (-x).to(x.dtype)
    if x.dtype == tl.int1:
        value = x
    elif x.dtype == tl.uint8:
        value = tl.minimum(x, 1).to(x.dtype)
    elif x.dtype == tl.int64:
        low = x.to(tl.int32)
        high = (x >> 32).to(tl.int32)
        value = tl.where(high < 0, -1, ((high | low) != 0).to(tl.int32))
    elif x.dtype == tl.bfloat16:
        if sign_kind == 1:
            bits = x.to(tl.int16, bitcast=True)
            magnitude = bits & tl.full((), 0x7FFF, tl.int16)
            one = tl.full((), 1, tl.int16)
            infinity = tl.full((), 0x7F80, tl.int16)
            # Either subtraction is negative exactly for zero or a NaN.
            invalid = (magnitude - one) | (infinity - magnitude)
            valid_mask = (~invalid).to(tl.int16) >> 15
            signed_one = (bits & tl.full((), -32768, tl.int16)) | tl.full(
                (), 0x3F80, tl.int16
            )
            value = (signed_one & valid_mask).to(tl.int16).to(tl.bfloat16, bitcast=True)
        else:
            compare = x.to(tl.float32)
            # Half's encoding of 1.875 is bfloat16's encoding of 1.0. Use half selects
            # to produce the output bits without wide select buffers or a final cast.
            zero = tl.full((), 0.0, tl.float16)
            one_bits = tl.full((), 1.875, tl.float16)
            encoded = tl.where(
                compare > 0, one_bits, tl.where(compare < 0, -one_bits, zero)
            )
            value = encoded.to(tl.bfloat16, bitcast=True)
    elif x.dtype.is_floating():
        zero = tl.full((), 0.0, x.dtype)
        one = tl.full((), 1.0, x.dtype)
        value = tl.where(x > zero, one, tl.where(x < zero, -one, zero))
    else:
        value = tl.minimum(tl.maximum(x.to(tl.int32), -1), 1)
    value = value.to(x.dtype)
    if neg_output:
        # Store the physical sign, including -0 for a logical zero in the view.
        if x.dtype == tl.float16 or x.dtype == tl.bfloat16:
            bits = value.to(tl.int16, bitcast=True) ^ tl.full((), -32768, tl.int16)
            value = bits.to(x.dtype, bitcast=True)
        elif x.dtype == tl.float32:
            bits = value.to(tl.int32, bitcast=True) ^ tl.full((), -2147483648, tl.int32)
            value = bits.to(tl.float32, bitcast=True)
        elif x.dtype == tl.float64:
            bits = value.to(tl.int64, bitcast=True) ^ tl.full((), -(2**63), tl.int64)
            value = bits.to(tl.float64, bitcast=True)
        else:
            value = (-value).to(x.dtype)
    return value


def _pack_layout(values):
    # Triton specializes nested tuple integers even when the tuple itself is
    # in do_not_specialize. Encode each value as an odd signed integer so it
    # is neither the scalar 1 nor a divisor-aligned argument on this device.
    return tuple((value << 1) - (1 << 63) + 1 for value in values)


@triton.jit
def _layout_value(encoded, index_dtype: tl.constexpr):
    bits = encoded.to(tl.int64).to(tl.uint64, bitcast=True)
    return ((bits ^ (1 << 63)) >> 1).to(index_dtype)


@triton.jit(do_not_specialize=["n"])
def _sign_strided(
    x,
    out,
    n,
    sizes,
    src_strides,
    dst_strides,
    BLOCK: tl.constexpr,
    WIDE_INDEX: tl.constexpr,
    NEG_INPUT: tl.constexpr,
    NEG_OUTPUT: tl.constexpr,
    COPY: tl.constexpr,
    PACKED: tl.constexpr,
):
    if PACKED:
        # Each program owns a disjoint span of one physical row. Move it
        # contiguously, gather in UB, and retain the original bits in gaps.
        cols = _layout_value(sizes[1], tl.int32)
        src_row = _layout_value(src_strides[0], tl.int32)
        dst_row = _layout_value(dst_strides[0], tl.int32)
        sx = _layout_value(src_strides[1], tl.int32)
        sy = _layout_value(dst_strides[1], tl.int32)
        chunk = BLOCK // tl.maximum(sx, sy)
        tiles = tl.cdiv(cols, chunk)
        lane = tl.arange(0, BLOCK)
        col = lane // sy
        active = col * sy == lane
        gather = tl.minimum(col * sx, BLOCK - 1)
        for tile in range(tl.program_id(0), (n // cols) * tiles, tl.num_programs(0)):
            row = tile // tiles
            start = (tile % tiles) * chunk
            last = tl.minimum(chunk, cols - start) - 1
            src = x + row * src_row + start * sx
            dst = out + row * dst_row + start * sy
            raw = tl.load(src + lane, lane <= last * sx, other=0)
            value = _sign_value(tl.gather(raw, gather, axis=0), NEG_INPUT, NEG_OUTPUT)
            valid = lane <= last * sy
            previous = tl.load(dst + lane, valid, other=0)
            bits: tl.constexpr = (
                tl.int32 if x.dtype.element_ty == tl.float32 else tl.int16
            )
            merged = tl.where(
                active, value.to(bits, bitcast=True), previous.to(bits, bitcast=True)
            )
            tl.store(dst + lane, merged.to(x.dtype.element_ty, bitcast=True), valid)
        return
    for tile in range(tl.program_id(0), tl.cdiv(n, BLOCK), tl.num_programs(0)):
        base = tile.to(tl.int64) if WIDE_INDEX else tile
        index = base * BLOCK + tl.arange(0, BLOCK)
        remaining = index
        src_off = tl.zeros_like(index)
        dst_off = tl.zeros_like(index)
        for axis in tl.static_range(len(sizes) - 1, 0, -1):
            size = _layout_value(sizes[axis], index.dtype)
            coord = remaining % size
            remaining = remaining // size
            src_off += coord * _layout_value(src_strides[axis], index.dtype)
            dst_off += coord * _layout_value(dst_strides[axis], index.dtype)
        src_off += remaining * _layout_value(src_strides[0], index.dtype)
        dst_off += remaining * _layout_value(dst_strides[0], index.dtype)
        valid = index < n
        value = tl.load(x + src_off, valid, other=0)
        if not COPY:
            value = _sign_value(value, NEG_INPUT, NEG_OUTPUT)
        tl.store(out + dst_off, value, valid)


@triton.jit(do_not_specialize=["rows", "cols"])
def _sign_2d(
    x,
    out,
    rows,
    cols,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    TRANSPOSE: tl.constexpr,
    WIDE_INDEX: tl.constexpr,
    NEG_INPUT: tl.constexpr,
    NEG_OUTPUT: tl.constexpr,
):
    col_tiles = tl.cdiv(cols, BLOCK_N)
    tiles = tl.cdiv(rows, BLOCK_M) * col_tiles
    for tile in range(tl.program_id(0), tiles, tl.num_programs(0)):
        row_tile = tile // col_tiles
        col_tile = tile % col_tiles
        if WIDE_INDEX:
            row_tile = row_tile.to(tl.int64)
            col_tile = col_tile.to(tl.int64)
        r = row_tile * BLOCK_M + tl.arange(0, BLOCK_M)
        c = col_tile * BLOCK_N + tl.arange(0, BLOCK_N)
        valid_r = r < rows
        valid_c = c < cols
        full_tile = (row_tile + 1) * BLOCK_M <= rows and (
            col_tile + 1
        ) * BLOCK_N <= cols
        if TRANSPOSE:
            # Read and write along each tensor's own contiguous dimension.
            offsets = c[:, None] * rows + r[None, :]
            if full_tile:
                src = tl.load(x + offsets)
            else:
                src = tl.load(x + offsets, valid_c[:, None] & valid_r[None, :], other=0)
            value = tl.trans(_sign_value(src, NEG_INPUT, NEG_OUTPUT))
        else:
            # All output rows share the same input row.
            src = tl.load(x + c, valid_c, other=0)
            row = _sign_value(src, NEG_INPUT, NEG_OUTPUT)
            value = tl.broadcast_to(row[None, :], (BLOCK_M, BLOCK_N))
        offsets = r[:, None] * cols + c[None, :]
        if full_tile:
            tl.store(out + offsets, value)
        else:
            tl.store(out + offsets, value, valid_r[:, None] & valid_c[None, :])


def _launch_strided(x, out, cores, neg_input=False, neg_output=False, *, copy=False):
    sizes, src, dst = [], [], []
    # Traverse the fastest output dimension inside a tile and merge compatible
    # dimensions. Explicit offsets avoid the generated narrow strided loads.
    for dim in reversed(stride_order(out.stride())):
        size, sx, sy = x.size(dim), x.stride(dim), out.stride(dim)
        if size == 1:
            continue
        if sizes and src[-1] == size * sx and dst[-1] == size * sy:
            sizes[-1] *= size
            src[-1], dst[-1] = sx, sy
        else:
            sizes.append(size)
            src.append(sx)
            dst.append(sy)
    if not sizes:
        sizes, src, dst = [1], [0], [0]

    n = x.numel()
    if (
        not copy
        and x.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and len(sizes) == 2
        and dst == [sizes[1], 1]
    ):
        rows, cols = sizes
        transpose = src == [1, rows]
        broadcast_rows = src == [0, 1]
        if transpose or broadcast_rows:
            block_m, block_n = (32, 32) if transpose else (16, 256)
            tiles = triton.cdiv(rows, block_m) * triton.cdiv(cols, block_n)
            _sign_2d[(min(cores, tiles),)](
                x,
                out,
                rows,
                cols,
                block_m,
                block_n,
                transpose,
                n + block_m * block_n >= 2**31,
                neg_input,
                neg_output,
            )
            return

    # Keep tiles short when both global-memory accesses are strided.
    both_strided = len(sizes) == 1 and src[0] > 1 and dst[0] > 1
    block_limit = 256 if both_strided else 1024
    block = min(block_limit, max(32, triton.next_power_of_2(n)))
    max_offset = max(
        sum((size - 1) * stride for size, stride in zip(sizes, pair))
        for pair in (src, dst)
    )
    tiles = triton.cdiv(n, block)
    # Limit both physical spans to one vector of bytes per logical
    # element. Shared storage and interleaved rows require exact addressing.
    packed = (
        not copy
        and len(sizes) <= 2
        and x.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and not torch._C._overlaps(x, out)
        and 0 < src[-1] <= 32 // x.element_size()
        and 0 < dst[-1] <= 32 // x.element_size()
        and (len(sizes) == 1 or dst[0] >= (sizes[-1] - 1) * dst[-1] + 1)
        and max(n, max_offset) < 2**31 - 4096
    )
    if packed:
        if len(sizes) == 1:
            sizes, src, dst = [1, n], [0, src[0]], [0, dst[0]]
        block = 2048
        chunk = block // max(src[1], dst[1])
        tiles = sizes[0] * triton.cdiv(sizes[1], chunk)
    _sign_strided[(min(cores, tiles),)](
        x,
        out,
        n,
        _pack_layout(sizes),
        _pack_layout(src),
        _pack_layout(dst),
        block,
        max(n + block, max_offset) >= 2**31,
        neg_input,
        neg_output,
        copy,
        packed,
    )


@triton.jit(do_not_specialize=["n"])
def _sign_flat(
    x,
    out,
    n,
    BLOCK: tl.constexpr,
    SCHEDULE: tl.constexpr,
    WIDE_INDEX: tl.constexpr,
    INPLACE: tl.constexpr,
    NEG_INPUT: tl.constexpr,
    NEG_OUTPUT: tl.constexpr,
    SIGN_KIND: tl.constexpr,
):
    pid = tl.program_id(0)
    lanes = tl.arange(0, BLOCK)
    if INPLACE:
        out = x

    full_tiles = n // BLOCK
    if SCHEDULE == "cyclic":
        # Fuse the short tail into the pipelined loop. This also lets
        # narrow types use one encoding for all full and partial tiles.
        tiles = tl.cdiv(n, BLOCK)
        for step in tl.range(pid, tiles, tl.num_programs(0), num_stages=2):
            # Issue the partial transfer first to overlap it with full tiles.
            tile = tiles - 1 - step if x.dtype.element_ty == tl.float32 else step
            offsets = tile * BLOCK + lanes
            valid = offsets < n
            values = tl.load(x + offsets, valid, other=0)
            tl.store(
                out + offsets,
                _sign_value(values, NEG_INPUT, NEG_OUTPUT, SIGN_KIND),
                valid,
            )
    elif SCHEDULE == "span":
        # Give each vector core a contiguous span and pipeline its full-width transfers.
        workers = tl.num_programs(0)
        per_core = full_tiles // workers
        extra = full_tiles % workers
        start = pid * per_core + tl.minimum(pid, extra)
        end = start + per_core + (pid < extra).to(tl.int32)
        for tile in tl.range(start, end, num_stages=2):
            index = tile.to(tl.int64) if WIDE_INDEX else tile
            offsets = index * BLOCK + lanes
            values = tl.load(x + offsets)
            tl.store(
                out + offsets,
                _sign_value(values, NEG_INPUT, NEG_OUTPUT, SIGN_KIND),
            )
        if pid == workers - 1 and n % BLOCK != 0:
            index = full_tiles.to(tl.int64) if WIDE_INDEX else full_tiles
            offsets = index * BLOCK + lanes
            valid = offsets < n
            values = tl.load(x + offsets, valid, other=0)
            tl.store(
                out + offsets,
                _sign_value(values, NEG_INPUT, NEG_OUTPUT, SIGN_KIND),
                valid,
            )
    else:
        offsets = pid * BLOCK + lanes
        # Full, long transfers need no predication. For small vectors
        # one masked operation is cheaper than branching on the last tile.
        if BLOCK >= 2048 and pid < full_tiles:
            values = tl.load(x + offsets)
            tl.store(
                out + offsets,
                _sign_value(values, NEG_INPUT, NEG_OUTPUT, SIGN_KIND),
            )
        else:
            valid = offsets < n
            values = tl.load(x + offsets, valid, other=0)
            tl.store(
                out + offsets,
                _sign_value(values, NEG_INPUT, NEG_OUTPUT, SIGN_KIND),
                valid,
            )


def _needs_temporary(x, out, flat):
    if x is out:
        return not flat
    if not torch._C._overlaps(x, out):
        return False

    def byte_range(tensor):
        last = sum(
            (size - 1) * stride for size, stride in zip(tensor.shape, tensor.stride())
        )
        start = tensor.data_ptr()
        return start, start + (last + 1) * tensor.element_size()

    x_start, x_end = byte_range(x)
    out_start, out_end = byte_range(out)
    if x_end <= out_start or out_end <= x_start:
        return False
    if x_start == out_start and x_end == out_end and x.stride() == out.stride():
        return not flat
    if (
        x_end - x_start == x.numel() * x.element_size()
        and out_end - out_start == out.numel() * out.element_size()
    ):
        raise RuntimeError(
            "unsupported operation: some elements of the input tensor and the written-to "
            "tensor refer to a single memory location. Please clone() the tensor before "
            "performing the operation."
        )
    return True


def sign_out(x: torch.Tensor, *, out: torch.Tensor):
    """Write the elementwise sign into the caller-provided tensor."""
    logger.debug("GEMS_ASCEND SIGN_OUT")
    if x.is_complex():
        raise NotImplementedError(
            "Complex dtypes are not supported. Use torch.sgn for complex numbers."
        )
    if x.device != out.device:
        raise RuntimeError("input and out must be on the same device")
    if x.dtype != out.dtype:
        raise RuntimeError(f"out must have dtype {x.dtype}, but got {out.dtype}")
    if has_internal_overlapping(out) == MemOverlap.Yes:
        raise RuntimeError(
            "unsupported operation: more than one element of the written-to tensor "
            "refers to a single memory location. Please clone() the tensor before "
            "performing the operation."
        )

    n = x.numel()
    resize = out.shape != x.shape
    if resize:
        # ATen checks the original views. An empty output has no overlap
        # yet, while an invalid nonempty view must not be resized at all.
        if n and out.numel():
            _needs_temporary(x, out, flat=False)
        out.resize_(x.shape)
    if n == 0:
        return out

    flat = x.is_contiguous() and out.is_contiguous()
    if not flat and x.stride() == out.stride():
        flat = torch.ops.aten.is_non_overlapping_and_dense(x)
    # Even an initially disjoint view can grow into the input. Finish
    # reading it before the separate write-back kernel touches that storage.
    temporary = torch._C._overlaps(x, out) if resize else _needs_temporary(x, out, flat)
    destination = torch.empty_like(x) if temporary else out
    neg_input = x.is_neg()
    # A temporary can hold the physical output bits, including for negated views.
    neg_output = out.is_neg()
    with torch_device_fn.device(x.device):
        cores = driver.active.utils.get_device_properties(x.device.index)[
            "num_vectorcore"
        ]
        cores = min(cores, get_codegen_config().max_grid_size[0])
        if flat and destination is out:
            if x.dtype in (torch.float16, torch.bfloat16):
                max_block = 16384
            elif x.element_size() <= 4:
                max_block = 8192
            else:
                max_block = 4096
            # Keep transfers long enough to avoid saturating the cache
            # with short requests. FP16 can process twice as many lanes
            # per vector as FP32 without widening its comparisons.
            if x.dtype in (torch.float16, torch.bfloat16, torch.float32):
                vectors = 2 if x.dtype == torch.float16 else 4
                small_block = min(2048, max(512, triton.cdiv(n, vectors)))
                workers = max(1, (cores * 2) // 3)
                per_core = max(small_block, triton.cdiv(n, workers))
            else:
                per_core = max(min(n, 512), triton.cdiv(n, cores))
            # Preserve contiguous spans for HBM streaming, and pipeline
            # cyclic tiles for short spans or cache-resident narrow data.
            working_set = 2 * n * x.element_size()
            sign_kind = 0
            narrow = x.dtype in (torch.float16, torch.bfloat16)
            if narrow and not neg_input and not neg_output:
                if working_set >= 128 * 1024**2:
                    if x.dtype == torch.bfloat16:
                        sign_kind = 1
                elif n > cores * max_block:
                    sign_kind = 2
                    if n <= 4 * cores * max_block:
                        max_block //= 2
            block = min(max_block, max(32, triton.next_power_of_2(per_core)))
            # Balance short FP32 streams in 1 KiB increments. Leave at
            # most a half streaming tile to the first partial wave, so a
            # core need not transfer an extra full tile on the critical path.
            quantum = 256
            capacity = 11776
            # Cyclic transfers win while the working set stays in cache.
            # Use contiguous per-core spans once cache reuse breaks down.
            short_stream = x.dtype == torch.float32 and working_set <= 64 * 1024**2
            if short_stream and n > cores * max_block:
                if n <= cores * capacity:
                    block = capacity
                else:
                    bulk = n - max_block // 2
                    waves = triton.cdiv(bulk, cores * capacity)
                    waves = max(2, waves)
                    block = quantum * triton.cdiv(bulk, cores * waves * quantum)
            tiles = triton.cdiv(n, block)
            if tiles <= cores:
                schedule = "single"
            elif sign_kind == 2 or short_stream:
                schedule = "cyclic"
            else:
                schedule = "span"
            _sign_flat[(min(cores, tiles),)](
                x,
                destination,
                n,
                block,
                schedule,
                n >= 2**31 - block,
                x.data_ptr() == out.data_ptr(),
                neg_input,
                neg_output,
                sign_kind,
            )
        else:
            _launch_strided(x, destination, cores, neg_input, neg_output)
        if destination is not out:
            _launch_strided(destination, out, cores, copy=True)
    return out
