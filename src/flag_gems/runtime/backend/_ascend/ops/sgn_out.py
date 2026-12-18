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

from flag_gems.ops.sgn import _sgn_resize_alias
from flag_gems.runtime import torch_device_fn
from flag_gems.utils.codegen_config_utils import get_codegen_config
from flag_gems.utils.shape_utils import MemOverlap, has_internal_overlapping

logger = logging.getLogger(__name__)
_FP8_UNIT = {torch.float8_e4m3fn: 0x38, torch.float8_e5m2: 0x3C}


@triton.jit
def _fp8_sign(
    value, unit: tl.constexpr, neg_input: tl.constexpr, neg_output: tl.constexpr
):
    # Both encodings have one sign bit. The FP32 relay maps zero and
    # NaN to +0, and all other values (including E5M2 infinities) to ±1.
    largest: tl.constexpr = 0x7E if unit == 0x38 else 0x7C
    bits = value.to(tl.int32)
    magnitude = bits & 0x7F
    sign = bits & 0x80
    if neg_input:
        sign ^= 0x80
    encoded = tl.where((magnitude > 0) & (magnitude <= largest), sign | unit, 0)
    if neg_output:
        encoded ^= 0x80
    return encoded.to(tl.uint8)


@triton.jit
def _rounded_narrow_sign(x):
    bias: tl.constexpr = 127 if x.dtype == tl.bfloat16 else 1023
    exponent_mask: tl.constexpr = 0x7F80 if x.dtype == tl.bfloat16 else 0x7C00
    unit_bits: tl.constexpr = 0x3F80 if x.dtype == tl.bfloat16 else 0x3C00
    bits = x.to(tl.int16, bitcast=True)
    # Adding the mantissa mask makes zero and NaN share exponent bits zero.
    # Every valid nonzero encoding retains a nonzero exponent bit.
    rounded = (
        (bits + tl.full((), bias, tl.int16)) & tl.full((), exponent_mask, tl.int16)
    ).to(tl.int16)
    signed_one = (bits & tl.full((), -32768, tl.int16)) + tl.full(
        (), unit_bits, tl.int16
    )
    keep = tl.minimum(rounded, tl.full((), 1, tl.int16))
    encoded = (signed_one * keep).to(tl.int16).to(tl.float16, bitcast=True)
    return encoded.to(x.dtype, bitcast=True)


@triton.jit
def _real_sign(
    x,
    neg_input: tl.constexpr,
    neg_output: tl.constexpr,
    narrow_bits: tl.constexpr = False,
    fp64_bits: tl.constexpr = False,
):
    if fp64_bits:
        high = (x >> 32).to(tl.int32)
        low = x.to(tl.int32)
        magnitude = high & 0x7FFFFFFF
        nonzero = (magnitude | low) != 0
        not_nan = (magnitude < 0x7FF00000) | ((magnitude == 0x7FF00000) & (low == 0))
        if neg_input:
            high ^= -(2**31)
        unit = (high & (-(2**31))) | 0x3FF00000
        result = tl.where(nonzero & not_nan, unit, 0)
        if neg_output:
            result ^= -(2**31)
        return result.to(tl.int64) << 32
    elif narrow_bits:
        return _rounded_narrow_sign(x)
    if neg_input:
        x = _negate(x)
    if x.dtype == tl.int1:
        result = x
    elif x.dtype == tl.uint8:
        result = tl.minimum(x, 1)
    elif x.dtype == tl.int64:
        low = x.to(tl.int32)
        high = (x >> 32).to(tl.int32)
        result = tl.where(high < 0, -1, ((high | low) != 0).to(tl.int32))
    elif x.dtype == tl.bfloat16:
        compare = x.to(tl.float32)
        # The FP16 encoding of 1.875 is the BF16 encoding of 1.0.
        one = tl.full((), 1.875, tl.float16)
        zero = tl.full((), 0.0, tl.float16)
        encoded = tl.where(compare > 0, one, tl.where(compare < 0, -one, zero))
        result = encoded.to(tl.bfloat16, bitcast=True)
    elif x.dtype.is_floating():
        zero = tl.full((), 0.0, x.dtype)
        one = tl.full((), 1.0, x.dtype)
        result = tl.where(x > zero, one, tl.where(x < zero, -one, zero))
    else:
        result = tl.minimum(tl.maximum(x.to(tl.int32), -1), 1)
    result = result.to(x.dtype)
    if neg_output:
        result = _negate(result)
    return result


@triton.jit
def _negate(value):
    # A negative view also reverses the sign bit of a stored zero.
    if value.dtype == tl.float16 or value.dtype == tl.bfloat16:
        bits = value.to(tl.int16, bitcast=True) ^ tl.full((), -32768, tl.int16)
        return bits.to(value.dtype, bitcast=True)
    if value.dtype == tl.float32:
        bits = value.to(tl.int32, bitcast=True) ^ tl.full((), -(2**31), tl.int32)
        return bits.to(value.dtype, bitcast=True)
    return (-value).to(value.dtype)


@triton.jit
def _masked_sign(
    x,
    out,
    offsets,
    n,
    neg_input: tl.constexpr,
    neg_output: tl.constexpr,
    narrow_bits: tl.constexpr,
    fp64_bits: tl.constexpr,
):
    valid = offsets < n
    values = tl.load(x + offsets, valid, other=0)
    result = _real_sign(values, neg_input, neg_output, narrow_bits, fp64_bits)
    tl.store(out + offsets, result, valid)


@triton.jit(do_not_specialize=["n"])
def _sgn_flat(
    x,
    out,
    n,
    block: tl.constexpr,
    wide: tl.constexpr,
    single_wave: tl.constexpr,
    cyclic: tl.constexpr,
    full_waves: tl.constexpr,
    reverse: tl.constexpr,
    inplace: tl.constexpr,
    neg_input: tl.constexpr,
    neg_output: tl.constexpr,
    narrow_bits: tl.constexpr,
    fp64_bits: tl.constexpr,
):
    pid = tl.program_id(0)
    lanes = tl.arange(0, block)
    if inplace:
        out = x
    if single_wave:
        offsets = pid * block + lanes
        _masked_sign(x, out, offsets, n, neg_input, neg_output, narrow_bits, fp64_bits)
        return
    workers = tl.num_programs(0)
    if full_waves:
        # Each worker owns at least two adjacent tiles. Back up the last
        # store into the preceding tile on that same worker. Only disjoint
        # buffers use this schedule, so repeated reads see unchanged input.
        rounds = tl.cdiv(n, block) // workers
        start = pid * rounds
        for tile in tl.range(start, start + rounds, num_stages=2):
            offsets = tl.minimum(tile * block, n - block) + lanes
            values = tl.load(x + offsets)
            tl.store(
                out + offsets,
                _real_sign(values, neg_input, neg_output, narrow_bits, fp64_bits),
            )
        return
    if cyclic:
        # Distribute the last partial tile through the same pipeline as
        # complete tiles. This avoids a serial tail for cache-resident data.
        for tile in tl.range(pid, tl.cdiv(n, block), workers, num_stages=2):
            offsets = tile * block + lanes
            _masked_sign(
                x, out, offsets, n, neg_input, neg_output, narrow_bits, fp64_bits
            )
        return
    # Long streams keep full unmasked tiles contiguous for each worker.
    full_tiles = n // block
    quotient = full_tiles // workers
    remainder = full_tiles % workers
    first = pid * quotient + tl.minimum(pid, remainder)
    last = first + quotient + (pid < remainder).to(tl.int32)
    for tile in tl.range(first, last, num_stages=2):
        # Traverse the cacheable region from the high end. Each worker
        # still owns a contiguous interval; the masked tail stays separate.
        index = full_tiles - 1 - tile if reverse else tile
        base = index.to(tl.int64) if wide else index
        offsets = base * block + lanes
        values = tl.load(x + offsets)
        tl.store(
            out + offsets,
            _real_sign(values, neg_input, neg_output, narrow_bits, fp64_bits),
        )
    if pid == workers - 1 and n % block != 0:
        base = full_tiles.to(tl.int64) if wide else full_tiles
        offsets = base * block + lanes
        _masked_sign(x, out, offsets, n, neg_input, neg_output, False, fp64_bits)


@triton.jit
def _sgn_offsets(index, metadata, rank):
    src = tl.zeros_like(index)
    dst = tl.zeros_like(index)
    for axis in range(rank - 1, 0, -1):
        size = tl.load(metadata + 3 * axis).to(index.dtype)
        coord = index % size
        index = index // size
        src += coord * tl.load(metadata + 3 * axis + 1).to(index.dtype)
        dst += coord * tl.load(metadata + 3 * axis + 2).to(index.dtype)
    return src + index * tl.load(metadata + 1).to(index.dtype), dst + index * tl.load(
        metadata + 2
    ).to(index.dtype)


@triton.jit
def _complex_sign(real, imag):
    magnitude = tl.maximum(tl.abs(real), tl.abs(imag))
    zero = (real == 0.0) & (imag == 0.0)
    infinite = (tl.abs(real) == float("inf")) | (tl.abs(imag) == float("inf"))
    nan = (real != real) | (imag != imag)
    compute = ~(zero | infinite | nan)
    scale = tl.where(compute, magnitude, 1.0)
    re = real / scale
    im = imag / scale
    inverse = tl.rsqrt(tl.where(compute, re * re + im * im, 1.0))
    re = re * inverse
    im = im * inverse
    re_zero = (real.to(tl.int32, bitcast=True) & (-2147483648)).to(
        tl.float32, bitcast=True
    )
    im_zero = (imag.to(tl.int32, bitcast=True) & (-2147483648)).to(
        tl.float32, bitcast=True
    )
    re = tl.where(
        infinite, tl.where(tl.abs(real) < float("inf"), re_zero, float("nan")), re
    )
    im = tl.where(
        infinite, tl.where(tl.abs(imag) < float("inf"), im_zero, float("nan")), im
    )
    both_nan = nan & ~infinite
    return (
        tl.where(zero, 0.0, tl.where(both_nan, float("nan"), re)),
        tl.where(zero, 0.0, tl.where(both_nan, float("nan"), im)),
    )


@triton.jit
def _leading_zeros(value):
    count = tl.full(value.shape, 0, tl.int32)
    for step in tl.static_range(4, -1, -1):
        width = 1 << step
        missing = (value >> (32 - width)) == 0
        count += tl.where(missing, width, 0)
        value = tl.where(missing, value << width, value)
    return count


@triton.jit
def _unpack_double(bits):
    # Keep the exponent separate from the two FP32 significand parts. The
    # AIV lacks FP64 arithmetic, and widening the working values would fail.
    exponent = ((bits >> 52) & 2047).to(tl.int32)
    digits = bits & tl.full((), (1 << 52) - 1, tl.int64)
    upper = (digits >> 32).to(tl.uint32)
    lower = digits.to(tl.uint32)
    leading = tl.where(upper != 0, _leading_zeros(upper), _leading_zeros(lower) + 32)
    shift = tl.where(exponent == 0, leading - 11, 0)
    significand = tl.where(exponent == 0, digits << shift, digits | (1 << 52))
    significant_hi = (significand >> 29).to(tl.int32).to(tl.float32) * (2.0**-23)
    significant_lo = (significand & ((1 << 29) - 1)).to(tl.int32).to(tl.float32) * (
        2.0**-52
    )
    power = tl.where(exponent == 0, -1022 - shift, exponent - 1023)
    is_zero = (exponent == 0) & (digits == 0)
    is_inf = (exponent == 2047) & (digits == 0)
    is_nan = (exponent == 2047) & (digits != 0)
    return significant_hi, significant_lo, power, is_zero, is_inf, is_nan


@triton.jit
def _square_sum(re_hi, re_lo, im_hi, im_lo):
    re_square, im_square = re_hi * re_hi, im_hi * im_hi
    total = re_square + im_square
    sum_error = (
        tl.maximum(re_square, im_square) - total + tl.minimum(re_square, im_square)
    )
    square_error = _product_error(re_hi, re_hi, re_square) + _product_error(
        im_hi, im_hi, im_square
    )
    correction = 2.0 * (re_hi * re_lo + im_hi * im_lo)
    return total, sum_error + square_error + correction


@triton.jit
def _product_error(a, b, product):
    # Recover the product roundoff by splitting into disjoint binary32 parts.
    a_hi = (a.to(tl.int32, bitcast=True) & -4096).to(tl.float32, bitcast=True)
    b_hi = (b.to(tl.int32, bitcast=True) & -4096).to(tl.float32, bitcast=True)
    a_lo = a - a_hi
    b_lo = b - b_hi
    return ((a_hi * b_hi - product) + a_hi * b_lo + a_lo * b_hi) + a_lo * b_lo


@triton.jit
def _correct_inverse(square, square_error, inverse):
    inverse_square = inverse * inverse
    inverse_error = _product_error(inverse, inverse, inverse_square)
    product = square * inverse_square
    product_error = _product_error(square, inverse_square, product)
    residual = ((1.0 - product) - product_error) - (
        square * inverse_error + square_error * inverse_square
    )
    return (0.5 * inverse) * residual


@triton.jit
def _pack_normalized(hi, lo, relative_power, inverse, inverse_error):
    product = hi * inverse
    correction = _product_error(hi, inverse, product) + (
        lo * inverse + hi * inverse_error
    )
    rounded = product + correction
    residual = (product - rounded) + correction
    encoding = rounded.to(tl.int32, bitcast=True)
    exponent = (encoding >> 23) - 127
    # The rounded significand lies between 0.35 and 2.0 for nonzero
    # operands. Convert its low part into the unit of a binary64 mantissa.
    unit = ((127 + 52 - exponent) << 23).to(tl.float32, bitcast=True)
    low = tl.floor(residual * unit + 0.5).to(tl.int32).to(tl.int64)
    leading = ((encoding & 0x7FFFFF) | (1 << 23)).to(tl.int64) << 29
    mantissa = leading + low
    lower = mantissa < (1 << 52)
    mantissa = tl.where(lower, mantissa << 1, mantissa)
    exponent += relative_power + 1023 - lower.to(tl.int32)
    normal = (exponent.to(tl.int64) << 52) | (mantissa & ((1 << 52) - 1))
    shift = tl.minimum(54, tl.maximum(1, 1 - exponent))
    half = tl.full((), 1, tl.int64) << (shift - 1)
    # Gradual underflow with round-to-nearest-even at the packed boundary.
    subnormal = (mantissa + half - 1 + ((mantissa >> shift) & 1)) >> shift
    return tl.where(exponent > 0, normal, subnormal)


@triton.jit
def _complex_sign_double_bits(real, imag):
    re, re_error, re_power, re_zero, re_inf, re_nan = _unpack_double(real)
    im, im_error, im_power, im_zero, im_inf, im_nan = _unpack_double(imag)
    regular = ~(re_inf | im_inf | re_nan | im_nan | (re_zero & im_zero))
    re, im = tl.where(re_zero, 1.0, re), tl.where(im_zero, 1.0, im)
    power = tl.maximum(re_power, im_power)
    re_relative, im_relative = re_power - power, im_power - power
    re_scale = ((tl.maximum(re_relative, -50) + 127) << 23).to(tl.float32, bitcast=True)
    im_scale = ((tl.maximum(im_relative, -50) + 127) << 23).to(tl.float32, bitcast=True)
    # Terms below 2^-50 of the maximum have no effect at the precision
    # of the norm. They still retain their own exponent in the output.
    re_scale = tl.where(regular & ~re_zero & (re_relative >= -50), re_scale, 0.0)
    im_scale = tl.where(regular & ~im_zero & (im_relative >= -50), im_scale, 0.0)
    square, error = _square_sum(
        re * re_scale, re_error * re_scale, im * im_scale, im_error * im_scale
    )
    square = tl.where(regular, square, 1.0)
    approx = tl.rsqrt(square)
    approx += _correct_inverse(square, error, approx)
    correction = _correct_inverse(square, error, approx)
    re_result = _pack_normalized(re, re_error, re_relative, approx, correction)
    im_result = _pack_normalized(im, im_error, im_relative, approx, correction)
    sign = tl.full((), -(2**63), tl.int64)
    signed_re = tl.where(re_zero, 0, re_result) | (real & sign)
    signed_im = tl.where(im_zero, 0, im_result) | (imag & sign)
    nan = tl.full((), 0x7FF8000000000000, tl.int64)
    signed_re = tl.where(re_inf | re_nan | (im_nan & ~re_inf), nan, signed_re)
    signed_im = tl.where(im_inf | im_nan | (re_nan & ~im_inf), nan, signed_im)
    signed_re = tl.where(im_inf & ~(re_inf | re_nan), real & sign, signed_re)
    signed_im = tl.where(re_inf & ~(im_inf | im_nan), imag & sign, signed_im)
    zero = re_zero & im_zero
    return tl.where(zero, 0, signed_re), tl.where(zero, 0, signed_im)


@triton.jit(
    do_not_specialize=[
        "n",
        "tiles",
        "rank",
        "cols",
        "rows",
        "input_row",
        "output_row",
        "input_col",
        "output_col",
        "input_batch",
        "output_batch",
    ]
)
def _sgn_strided(
    x,
    out,
    n,
    tiles,
    metadata,
    rank,
    cols,
    input_row,
    output_row,
    rows,
    input_col,
    output_col,
    input_batch,
    output_batch,
    contiguous_row: tl.constexpr,
    by_row: tl.constexpr,
    block: tl.constexpr,
    wide: tl.constexpr,
    complex_input: tl.constexpr,
    neg_input: tl.constexpr,
    neg_output: tl.constexpr,
    conj_input: tl.constexpr,
    conj_output: tl.constexpr,
    copy: tl.constexpr,
    fp64_bits: tl.constexpr,
    fp8_unit: tl.constexpr,
):
    lanes = tl.arange(0, block)
    packed: tl.constexpr = complex_input and metadata is None
    for tile in tl.range(tl.program_id(0), tiles, tl.num_programs(0), num_stages=2):
        if packed:
            # Matching dense layouts need no coordinate decoding. Transfer
            # complete real/imaginary pairs even on the masked final tile.
            base = tile.to(tl.int64) if wide else tile
            src = base * (2 * block) + tl.arange(0, 2 * block)
            count = n.to(tl.int64) if wide else n
            valid = src < 2 * count
            dst = src
        elif by_row:
            tiles_per_row = tl.cdiv(cols, block)
            row = tile // tiles_per_row
            column = tile % tiles_per_row * block + lanes
            valid = column < cols
            if contiguous_row:
                src = row * input_row + column
                dst = row * output_row + column
            else:
                # Decode the batch once per tile, keeping the inner strides dynamic.
                batch, r = row // rows, row % rows
                src = batch * input_batch + r * input_row + column * input_col
                dst = batch * output_batch + r * output_row + column * output_col
        else:
            base = tile.to(tl.int64) if wide else tile
            index = base * block + lanes
            valid = index < n
            src, dst = _sgn_offsets(index, metadata, rank)
        if complex_input:
            if packed:
                data = tl.load(x + src, valid, other=0.0)
                real, imag = tl.split(tl.reshape(data, (block, 2)))
            else:
                real = tl.load(x + 2 * src, valid, other=0)
                imag = tl.load(x + 2 * src + 1, valid, other=0)
            if not copy:
                if real.dtype == tl.int64:
                    sign = tl.full((), -(2**63), tl.int64)
                    if neg_input:
                        real ^= sign
                    if neg_input != conj_input:
                        imag ^= sign
                    real, imag = _complex_sign_double_bits(real, imag)
                    if neg_output:
                        real ^= sign
                    if neg_output != conj_output:
                        imag ^= sign
                else:
                    re = real.to(tl.float32) if real.dtype == tl.float16 else real
                    im = imag.to(tl.float32) if imag.dtype == tl.float16 else imag
                    if neg_input:
                        re = _negate(re)
                    if neg_input != conj_input:
                        im = _negate(im)
                    re, im = _complex_sign(re, im)
                    real = re.to(real.dtype)
                    imag = im.to(imag.dtype)
                    if neg_output:
                        real = _negate(real)
                    if neg_output != conj_output:
                        imag = _negate(imag)
            if packed:
                pair = tl.reshape(tl.join(real, imag), (2 * block,))
                tl.store(out + dst, pair, valid)
            else:
                tl.store(out + 2 * dst, real, valid)
                tl.store(out + 2 * dst + 1, imag, valid)
        else:
            value = tl.load(x + src, valid, other=0)
            if fp8_unit and not copy:
                value = _fp8_sign(value, fp8_unit, neg_input, neg_output)
            elif not copy:
                value = _real_sign(value, neg_input, neg_output, fp64_bits=fp64_bits)
            tl.store(out + dst, value, valid)


@triton.jit(do_not_specialize=["rows", "cols", "in_stride", "out_stride"])
def _sgn_transpose(
    x,
    out,
    rows,
    cols,
    in_stride,
    out_stride,
    row_block: tl.constexpr,
    col_block: tl.constexpr,
):
    row_lane = tl.arange(0, row_block)
    col_lane = tl.arange(0, col_block)
    for col_tile in range(
        tl.program_id(0), tl.cdiv(cols, col_block), tl.num_programs(0)
    ):
        col = col_tile * col_block + col_lane
        # Own each output row in one worker. Shift the last tile back
        # into the row: a masked partial vector could clobber its neighbour.
        # This worker can safely rewrite the overlapping prefix.
        for row_tile in range(tl.cdiv(rows, row_block)):
            row = tl.minimum(row_tile * row_block, rows - row_block) + row_lane
            value = tl.load(
                x + row[:, None] * in_stride + col[None, :],
                col[None, :] < cols,
                other=0,
            )
            signed = _real_sign(value, False, False)
            dst = col[:, None] * out_stride + row[None, :]
            tl.store(out + dst, tl.trans(signed), col[:, None] < cols)


def _iteration_dimensions(x, out):
    sizes = []
    inputs = []
    outputs = []
    order = sorted(range(x.ndim), key=lambda axis: out.stride(axis), reverse=True)
    for axis in order:
        size = x.size(axis)
        if size == 1:
            continue
        src = x.stride(axis)
        dst = out.stride(axis)
        if sizes and inputs[-1] == size * src and outputs[-1] == size * dst:
            sizes[-1] *= size
            inputs[-1] = src
            outputs[-1] = dst
        else:
            sizes.append(size)
            inputs.append(src)
            outputs.append(dst)
    return tuple(sizes or (1,)), tuple(inputs or (1,)), tuple(outputs or (1,))


def _last_offset(tensor):
    return sum(
        (size - 1) * stride for size, stride in zip(tensor.shape, tensor.stride())
    )


def _needs_temporary(x, out, flat):
    if not torch._C._overlaps(x, out):
        return False
    src_start = x.data_ptr()
    dst_start = out.data_ptr()
    if src_start == dst_start and x.stride() == out.stride():
        return not flat or x.dtype == torch.complex128
    src_extent = _last_offset(x) + 1
    dst_extent = _last_offset(out) + 1
    size = x.element_size()
    if (
        src_start + src_extent * size <= dst_start
        or dst_start + dst_extent * size <= src_start
    ):
        return False
    if src_extent == dst_extent == x.numel():
        raise RuntimeError(
            "unsupported operation: some elements of the input tensor and the written-to "
            "tensor refer to a single memory location. Please clone() the tensor before "
            "performing the operation."
        )
    return True


def _physical_components(tensor):
    if tensor.is_conj():
        tensor = tensor.conj()
    if tensor.is_neg():
        tensor = torch._neg_view(tensor)
    return _binary64_storage(torch.view_as_real(tensor))


def _storage_view(tensor, dtype):
    # Keep a real Tensor for profiler shape queries. The kernel handles the sign bit.
    if tensor.is_neg():
        tensor = torch._neg_view(tensor)
    return tensor.view(dtype)


def _binary64_storage(tensor):
    if tensor.dtype == torch.float64:
        return _storage_view(tensor, torch.int64)
    return tensor


def _launch_strided(x, out, logical_out, cores, *, copy=False):
    n = x.numel()
    sizes, src_strides, dst_strides = _iteration_dimensions(x, out)
    is_complex = x.is_complex()
    extent = max(n, _last_offset(x) + 1, _last_offset(out) + 1)
    wide = (extent + 1024) * (2 if is_complex else 1) >= 2**31
    if (
        not wide
        and not copy
        and len(sizes) == 2
        # A full transpose requires at least eight lanes on the write axis.
        and sizes[1] >= 8
        and src_strides[0] == dst_strides[1] == 1
        and src_strides[1] >= sizes[0]
        and dst_strides[0] >= sizes[1]
        and x.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and not x.is_neg()
        and not logical_out.is_neg()
    ):
        cols, rows = sizes
        # Use full vectors of up to 128 bytes, including on short rows.
        row_block = min(128 // x.element_size(), 1 << (rows.bit_length() - 1))
        col_block = 32
        strips = triton.cdiv(cols, col_block)
        _sgn_transpose[(min(cores, strips),)](
            x, out, rows, cols, src_strides[1], dst_strides[0], row_block, col_block
        )
        return

    by_row = not (is_complex or wide or copy) and len(sizes) in (2, 3)
    contiguous_row = (
        by_row and len(sizes) == 2 and src_strides[-1] == dst_strides[-1] == 1
    )
    rows = cols = input_row = output_row = None
    input_batch = output_batch = input_col = output_col = None
    if by_row:
        rows, cols = sizes[-2:]
        input_row, output_row = src_strides[-2], dst_strides[-2]
        if contiguous_row:
            block = min(1024, triton.next_power_of_2(cols))
        else:
            # Smaller tiles balance the cost of scattered writes across workers.
            block = 64
            input_col, output_col = src_strides[-1], dst_strides[-1]
            input_batch = src_strides[0] if len(sizes) == 3 else 0
            output_batch = dst_strides[0] if len(sizes) == 3 else 0
        tiles = (n // cols) * triton.cdiv(cols, block)
        metadata = None
    elif x.dtype in (
        torch.complex32,
        torch.complex64,
    ) and src_strides == dst_strides == (1,):
        block = 256
        tiles = triton.cdiv(n, block)
        metadata = None
    else:
        block = 64 if x.dtype == torch.complex128 else (256 if is_complex else 512)
        tiles = triton.cdiv(n, block)
        # Passing tuples to FlagTree would still specialize their individual values.
        metadata = torch.tensor(
            [value for axis in zip(sizes, src_strides, dst_strides) for value in axis],
            dtype=torch.int64 if wide else torch.int32,
            device=x.device,
        )
    fp8_unit = _FP8_UNIT.get(x.dtype, 0)

    def storage(tensor):
        if fp8_unit:
            return _storage_view(tensor, torch.uint8)
        return _physical_components(tensor) if is_complex else _binary64_storage(tensor)

    _sgn_strided[(min(cores, tiles),)](
        storage(x),
        storage(out),
        None if by_row else n,
        tiles,
        metadata,
        None if by_row else len(sizes),
        cols,
        input_row,
        output_row,
        None if contiguous_row else rows,
        input_col,
        output_col,
        input_batch,
        output_batch,
        contiguous_row,
        by_row,
        block,
        wide,
        is_complex,
        x.is_neg(),
        logical_out.is_neg(),
        x.is_conj(),
        logical_out.is_conj(),
        copy,
        x.dtype == torch.float64,
        fp8_unit,
        enable_fp_fusion=x.dtype != torch.complex128,
    )


def sgn_out(x: torch.Tensor, *, out: torch.Tensor):
    """Write the elementwise sign of x to out and return out."""
    logger.debug("GEMS_ASCEND SGN_OUT")
    if x.device != out.device:
        raise RuntimeError("input and out must be on the same device")
    if x.dtype != out.dtype:
        raise RuntimeError(f"out must have dtype {x.dtype}, but got {out.dtype}")
    if torch.is_grad_enabled() and (x.requires_grad or out.requires_grad):
        raise RuntimeError(
            "sgn(): functions with out=... arguments don't support automatic differentiation"
        )
    # A registered aten::sgn.out already has an ADInplaceOrView wrapper.
    # For direct calls resize_ itself increments the version when needed.
    resized = x.shape != out.shape
    resize_alias = resized and _sgn_resize_alias(x, out)
    if resized:
        out.resize_(x.shape)
    if x.numel():
        _write_sign(x, out, resize_alias)
    if not resized and not torch._C._dispatch_tls_is_dispatch_key_excluded(
        torch._C.DispatchKey.ADInplaceOrView
    ):
        torch.autograd.graph.increment_version(out)
    return out


def _write_sign(x, out, resize_alias):
    n = x.numel()
    flat = x.is_contiguous() and out.is_contiguous()
    if not flat and x.stride() == out.stride():
        flat = torch.ops.aten.is_non_overlapping_and_dense(x)
    if not flat and has_internal_overlapping(out) == MemOverlap.Yes:
        raise RuntimeError(
            "unsupported operation: more than one element of the written-to tensor "
            "refers to a single memory location. Please clone() the tensor before "
            "performing the operation."
        )
    temp = resize_alias or _needs_temporary(x, out, flat)
    with torch_device_fn.device(x.device):
        props = torch_device_fn.get_device_properties(x.device)
        cores = min(get_codegen_config().max_grid_size[0], props.vector_core_num)
        if flat and not temp and not x.is_complex() and x.dtype not in _FP8_UNIT:
            width = x.element_size()
            # Amortize launch overhead with at least one 4 KiB transfer per
            # worker. Larger tiles stay within the live UB budget, including
            # conversions for byte inputs and the FP64 bit representation.
            max_block = 16384 if width == 2 else min(8192, 32768 // width)
            # Wider FP32 transfers amortize launch overhead. Size tiles
            # for half the workers, then grow the grid up to the device
            # limit once a tile reaches the UB cap.
            target = max(1, cores // 2) if x.dtype == torch.float32 else cores
            block = min(
                max_block,
                triton.next_power_of_2(max(4096 // width, triton.cdiv(n, target))),
            )
            # Half-sized tiles fill both pipeline stages sooner when only
            # one or two waves of 16-bit vectors fit in the grid.
            if width == 2 and cores * block < n <= 2 * cores * block:
                block //= 2
            tiles = triton.cdiv(n, block)
            cache_size = getattr(props, "L2_cache_size", 0) or 0
            # For native-width floating-point comparisons, reserve space
            # for a second pair of buffers and other users of the shared L2.
            # Once streaming, contiguous unmasked tiles avoid cache conflicts.
            # BF16 benefits from pipelining the bit conversion for longer.
            direct_compare = x.dtype in (torch.float16, torch.float32)
            budget = cache_size // 4 if direct_compare else cache_size
            single_wave = tiles <= cores and (
                not direct_compare or block * width <= 4096
            )
            inplace = x.data_ptr() == out.data_ptr()
            resident = tiles > cores and 2 * n * width <= budget
            full_waves = (
                resident
                and x.dtype == torch.float32
                and not inplace
                and tiles % cores == 0
            )
            reverse = x.dtype == torch.float32 and budget < 2 * n * width <= cache_size
            neg_input, neg_output = x.is_neg(), out.is_neg()
            _sgn_flat[(min(tiles, cores),)](
                _binary64_storage(x),
                _binary64_storage(out),
                n,
                block,
                n + block >= 2**31,
                single_wave,
                resident and not full_waves,
                full_waves,
                reverse,
                inplace,
                neg_input,
                neg_output,
                not (neg_input or neg_output)
                and x.dtype in (torch.float16, torch.bfloat16),
                x.dtype == torch.float64,
            )
        else:
            destination = torch.empty_like(out) if temp else out
            _launch_strided(x, destination, out, cores)
            if temp:
                _launch_strided(destination, out, out, cores, copy=True)
