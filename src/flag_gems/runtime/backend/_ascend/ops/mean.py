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
import math

import torch
import triton
import triton.language as tl

from flag_gems import runtime
from flag_gems.ops.mean import (
    _mean_dtype,
    _MeanDimFunction,
    _MeanFunction,
    _normalize_mean_dims,
)
from flag_gems.runtime import torch_device_fn
from flag_gems.runtime.backend._ascend.utils import CORE_NUM
from flag_gems.utils import dim_compress, libentry
from flag_gems.utils import triton_lang_extension as ext
from flag_gems.utils.reduction_helpers import normalize_dims

logger = logging.getLogger(__name__)
_MAX_REDUCTION_BLOCK = 2048


@libentry()
@triton.jit
def mean_kernel_1(
    inp,
    mid,
    M,
    BLOCK_SIZE: tl.constexpr,
):
    for pid in range(ext.program_id(0), tl.cdiv(M, BLOCK_SIZE), ext.num_programs(0)):
        offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        values = tl.load(inp + offsets, offsets < M, other=0.0).to(tl.float32)
        tl.store(mid + pid, tl.sum(values, axis=0))


@libentry()
@triton.jit
def mean_kernel_2(mid, out, M, MID_SIZE, BLOCK_SIZE: tl.constexpr):
    offsets = tl.arange(0, BLOCK_SIZE)
    partials = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for start in range(0, MID_SIZE, BLOCK_SIZE):
        indices = start + offsets
        partials += tl.load(mid + indices, indices < MID_SIZE, other=0.0)
    tl.store(out, tl.sum(partials, axis=0) / M)


_INTEGER_MEAN_DTYPES = (torch.bool, torch.uint8, torch.int8, torch.int16, torch.int32)
_INTEGER_MEAN_BLOCK = 256


@triton.jit
def _mean_word_lt(a, b):
    # Bias unsigned words so they can be compared as signed int32.
    return (a ^ 0x80000000).to(tl.int32) < (b ^ 0x80000000).to(tl.int32)


@triton.jit
def _mean_words_lt(a_hi, a_mid, a_lo, b_hi, b_mid, b_lo):
    return _mean_word_lt(a_hi, b_hi) | (
        (a_hi == b_hi)
        & (_mean_word_lt(a_mid, b_mid) | ((a_mid == b_mid) & _mean_word_lt(a_lo, b_lo)))
    )


@triton.jit
def _mean_select_words(mask, a_hi, a_mid, a_lo, b_hi, b_mid, b_lo):
    return (
        tl.where(mask, a_hi, b_hi),
        tl.where(mask, a_mid, b_mid),
        tl.where(mask, a_lo, b_lo),
    )


@triton.jit
def _mean_shift_words(high, middle, low):
    # Ascend can lower uint32 >> as an arithmetic shift. Only bit 31
    # crosses into the next word, even when the source sign bit is set.
    return (
        (high << 1) | ((middle >> 31) & 1),
        (middle << 1) | ((low >> 31) & 1),
        low << 1,
    )


@triton.jit
def _mean_sub_words(a_hi, a_mid, a_lo, b_hi, b_mid, b_lo):
    borrow_lo = _mean_word_lt(a_lo, b_lo)
    borrow_mid = _mean_word_lt(a_mid, b_mid) | ((a_mid == b_mid) & borrow_lo)
    return (
        a_hi - b_hi - borrow_mid.to(tl.uint32),
        a_mid - b_mid - borrow_lo.to(tl.uint32),
        a_lo - b_lo,
    )


@triton.jit
def _mean_add_word(a, b):
    low = a + b
    carry = (((a & b) | ((a | b) & (low ^ 0xFFFFFFFF))) >> 31) & 1
    return low, carry


@triton.jit
def _mean_add_partial(total_hi, total_mid, total_lo, high, low):
    # Extend the signed 64-bit partial to 96 bits before adding.
    part_sign = tl.where(high.to(tl.int32) < 0, 0xFFFFFFFF, 0).to(tl.uint32)
    low, carry = _mean_add_word(total_lo, low)
    middle, carry_out = _mean_add_word(total_mid, high)
    middle, carry_in = _mean_add_word(middle, carry)
    return total_hi + part_sign + carry_out + carry_in, middle, low


@triton.jit
def _mean_chunk_words(values, AXIS: tl.constexpr):
    # At most 256 inputs. Both 16-bit limb sums fit signed int32.
    tile_lo = tl.sum(values & 0xFFFF, axis=AXIS).to(tl.uint32)
    tile_hi = tl.sum(values >> 16, axis=AXIS)
    lo, carry = _mean_add_word(tile_lo, tile_hi.to(tl.uint32) << 16)
    hi = (tile_hi >> 16).to(tl.uint32) + carry
    return hi, lo


@triton.jit
def _mean_integer_ratio_words(
    total_hi,
    total_mid,
    total_lo,
    divisor_hi,
    divisor_mid,
    divisor_lo,
    BLOCK_M: tl.constexpr,
    STEPS: tl.constexpr,
):
    # Ascend's FlagTree frontend treats tuple call arguments as constexpr.
    # Keep word tuples local and pass each word as a tensor argument.
    total = (total_hi, total_mid, total_lo)
    divisor = (divisor_hi, divisor_mid, divisor_lo)
    # The divisor is count * 2**31, supplied as three words. The input
    # count is at most 2**63-1, so both the signed sum and doubled remainder fit.
    zero = tl.full((BLOCK_M,), 0, tl.uint32)
    negative = total[0].to(tl.int32) < 0
    remainder = _mean_select_words(
        negative, *_mean_sub_words(zero, zero, zero, *total), *total
    )
    nonzero = (remainder[0] != 0) | (remainder[1] != 0) | (remainder[2] != 0)
    exponent = tl.full((BLOCK_M,), 31, tl.int32)
    for _ in range(STEPS):
        shift = nonzero & _mean_words_lt(*remainder, *divisor)
        remainder = _mean_select_words(
            shift, *_mean_shift_words(*remainder), *remainder
        )
        exponent -= shift.to(tl.int32)

    remainder = _mean_sub_words(
        *_mean_select_words(nonzero, *remainder, *divisor), *divisor
    )
    fraction_hi, fraction_lo = zero, zero
    for _ in range(52):
        remainder = _mean_shift_words(*remainder)
        bit = ~_mean_words_lt(*remainder, *divisor)
        remainder = _mean_select_words(
            bit, *_mean_sub_words(*remainder, *divisor), *remainder
        )
        fraction_hi = (fraction_hi << 1) | ((fraction_lo >> 31) & 1)
        fraction_lo = (fraction_lo << 1) | bit.to(tl.uint32)

    twice_remainder = _mean_shift_words(*remainder)
    above_half = _mean_words_lt(*divisor, *twice_remainder)
    tie = (
        (twice_remainder[0] == divisor[0])
        & (twice_remainder[1] == divisor[1])
        & (twice_remainder[2] == divisor[2])
    )
    round_up = above_half | (tie & ((fraction_lo & 1) != 0))
    low, carry = _mean_add_word(fraction_lo, round_up.to(tl.uint32))
    high = ((exponent + 1023).to(tl.uint32) << 20) | fraction_hi
    high = (high + carry) | (negative.to(tl.uint32) << 31)
    return tl.where(nonzero, low, 0).to(tl.int32), tl.where(nonzero, high, 0).to(
        tl.int32
    )


@libentry()
@triton.jit
def _mean_integer_partials(
    inp, partials, m, count, num_chunks, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr
):
    # Give each program a complete, 32-byte-aligned group of int32 words.
    # Adjacent chunks and the two planes must never share a scratch row.
    groups = tl.cdiv(m, BLOCK_M)
    tiles = tl.cast(num_chunks, tl.int64) * groups
    plane = tiles * BLOCK_M
    cols = tl.arange(0, BLOCK_N)[None, :]
    lanes = tl.arange(0, BLOCK_M)
    for tile in range(tl.program_id(0), tiles, tl.num_programs(0)):
        index = tl.cast(tile, tl.int64)
        rows = (index % groups) * BLOCK_M + lanes
        start = (index // groups) * BLOCK_N
        valid_cols = cols < count - start
        offsets = tl.where(rows < m, rows, 0)[:, None] * count + start
        offsets = offsets + tl.where(valid_cols, cols, 0)
        mask = (rows < m)[:, None] & valid_cols
        values = tl.load(inp + offsets, mask=mask, other=0).to(tl.int32)
        hi, lo = _mean_chunk_words(values, 1)
        out = index * BLOCK_M + lanes
        tl.store(partials + out, lo.to(tl.int32))
        tl.store(partials + plane + out, hi.to(tl.int32))


@libentry()
@triton.jit
def _mean_integer_fp64_kernel(
    inp,
    partials,
    out_words,
    m,
    count,
    num_chunks,
    divisor_hi,
    divisor_mid,
    divisor_lo,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    EMPTY: tl.constexpr,
    USE_PARTIALS: tl.constexpr,
    STEPS: tl.constexpr,
):
    divisor = (
        tl.cast(divisor_hi, tl.uint32),
        tl.cast(divisor_mid, tl.uint32),
        tl.cast(divisor_lo, tl.uint32),
    )
    for tile in range(tl.program_id(0), tl.cdiv(m, BLOCK_M), tl.num_programs(0)):
        start = tl.cast(tile, tl.int64) * BLOCK_M
        rows = start + tl.arange(0, BLOCK_M)
        valid = rows < m
        if EMPTY:
            lo = tl.full((BLOCK_M,), 0, tl.int32)
            hi = tl.full((BLOCK_M,), 0x7FF80000, tl.int32)
        else:
            word = tl.full((BLOCK_M,), 0, tl.uint32)
            total = (word, word, word)
            if USE_PARTIALS:
                stride = tl.cast(tl.cdiv(m, BLOCK_M), tl.int64) * BLOCK_M
                plane = stride * num_chunks
                for part in range(0, num_chunks):
                    offsets = part * stride + rows
                    part_lo = tl.load(partials + offsets).to(tl.uint32)
                    part_hi = tl.load(partials + plane + offsets).to(tl.uint32)
                    total = _mean_add_partial(*total, part_hi, part_lo)
            else:
                cols = tl.arange(0, BLOCK_N)[None, :]
                offsets = tl.where(valid, rows, 0)[:, None] * count + tl.where(
                    cols < count, cols, 0
                )
                values = tl.load(
                    inp + offsets, mask=valid[:, None] & (cols < count), other=0
                ).to(tl.int32)
                part_hi, part_lo = _mean_chunk_words(values, 1)
                total = _mean_add_partial(*total, part_hi, part_lo)
            lo, hi = _mean_integer_ratio_words(*total, *divisor, BLOCK_M, STEPS)

        offsets = start * 2 + tl.arange(0, BLOCK_M * 2)
        word_count = tl.cast(m, tl.int64) * 2
        tl.store(out_words + offsets, tl.interleave(lo, hi), mask=offsets < word_count)


def _mean_integer_fp64(inp, dim, keepdim):
    dims = normalize_dims(inp, dim)
    shape = [
        1 if axis in dims else size
        for axis, size in enumerate(inp.shape)
        if keepdim or axis not in dims
    ]
    count = math.prod(inp.shape[axis] for axis in dims)
    out = torch.empty(shape, dtype=torch.float64, device=inp.device)
    m = out.numel()
    if not m:
        return out

    inp = dim_compress(inp, dims) if inp.ndim and count else inp
    block_n = _INTEGER_MEAN_BLOCK
    num_chunks = triton.cdiv(count, block_n)
    out_words = out.reshape(-1).view(torch.int32)
    divisor = count << 31
    block_m = 8
    grid = (min(triton.cdiv(m, block_m), CORE_NUM),)
    with torch_device_fn.device(inp.device):
        partials = out_words
        if num_chunks > 1:
            groups = triton.cdiv(m, block_m)
            partials = torch.empty(
                (2, num_chunks, groups, block_m), dtype=torch.int32, device=inp.device
            )
            _mean_integer_partials[(min(groups * num_chunks, CORE_NUM),)](
                inp, partials, m, count, num_chunks, BLOCK_M=block_m, BLOCK_N=block_n
            )
        _mean_integer_fp64_kernel[grid](
            inp if count else out_words,
            partials,
            out_words,
            m,
            count,
            num_chunks,
            divisor >> 64,
            (divisor >> 32) & 0xFFFFFFFF,
            divisor & 0xFFFFFFFF,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            EMPTY=count == 0,
            USE_PARTIALS=num_chunks > 1,
            STEPS=31 + max(0, count - 1).bit_length(),
        )
    return out


class _AscendMeanFunction(_MeanFunction):
    @staticmethod
    def forward(ctx, inp, dtype):
        ctx.input_shape = tuple(inp.shape)
        ctx.input_dtype = inp.dtype
        with torch.no_grad():
            return mean(inp, dtype=dtype)


class _AscendMeanDimFunction(_MeanDimFunction):
    @staticmethod
    def forward(ctx, inp, dim, keepdim, dtype):
        ctx.input_shape = tuple(inp.shape)
        ctx.input_dtype = inp.dtype
        ctx.dims = _normalize_mean_dims(dim, inp.ndim)
        with torch.no_grad():
            return mean_dim(inp, dim, keepdim, dtype=dtype)


def mean(inp, *, dtype=None):
    if torch.is_grad_enabled() and inp.requires_grad:
        if inp.is_complex() or (dtype is not None and dtype.is_complex):
            raise NotImplementedError(
                "FlagGems mean backward does not support complex tensors"
            )
        return _AscendMeanFunction.apply(inp, dtype)
    logger.debug("GEMS_ASCEND MEAN")
    M = inp.numel()
    dtype = _mean_dtype(inp, dtype)
    if dtype == torch.float64 and inp.dtype in _INTEGER_MEAN_DTYPES:
        return _mean_integer_fp64(inp, None, False)
    if M == 0:
        return torch.full([], float("nan"), dtype=dtype, device=inp.device)
    block_size = triton.next_power_of_2(math.ceil(math.sqrt(M)))
    block_size = min(block_size, _MAX_REDUCTION_BLOCK)
    inp = inp.contiguous()
    out = torch.empty([], dtype=dtype, device=inp.device)
    num_ctas = triton.cdiv(M, block_size)
    mid = torch.empty([num_ctas], dtype=torch.float32, device=inp.device)
    mid_block = min(triton.next_power_of_2(num_ctas), _MAX_REDUCTION_BLOCK)

    with torch_device_fn.device(inp.device):
        mean_kernel_1[(min(num_ctas, CORE_NUM),)](inp, mid, M, block_size)
        mean_kernel_2[(1,)](mid, out, M, num_ctas, mid_block)
    return out


@libentry()
@triton.autotune(
    configs=runtime.get_tuned_config("mean"),
    key=["M", "N"],
)
@triton.jit
def mean_dim_kernel(X, Mean, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    for tile in range(ext.program_id(0), tl.cdiv(M, BLOCK_M), ext.num_programs(0)):
        rows = tile * BLOCK_M + tl.arange(0, BLOCK_M)[:, None]
        row_mask = rows < M
        acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
        for off in range(0, N, BLOCK_N):
            cols = off + tl.arange(0, BLOCK_N)[None, :]
            values = tl.load(X + rows * N + cols, row_mask & (cols < N), other=0.0)
            acc += values.to(tl.float32)
        result = tl.sum(acc, axis=1) / N
        tl.store(Mean + rows, result[:, None], row_mask)


def mean_dim(x, dim=None, keepdim=False, *, dtype=None):
    if torch.is_grad_enabled() and x.requires_grad:
        if x.is_complex() or (dtype is not None and dtype.is_complex):
            raise NotImplementedError(
                "FlagGems mean backward does not support complex tensors"
            )
        return _AscendMeanDimFunction.apply(x, dim, keepdim, dtype)
    logger.debug("GEMS_ASCEND MEAN_DIM")

    dtype = _mean_dtype(x, dtype)
    if dtype == torch.float64 and x.dtype in _INTEGER_MEAN_DTYPES:
        return _mean_integer_fp64(x, dim, keepdim)
    if dim is None or dim == [] or dim == ():
        out = mean(x, dtype=dtype)
        return out.reshape([1] * x.ndim) if keepdim else out

    dims = [dim] if isinstance(dim, int) else list(dim)
    ndim = max(x.ndim, 1)
    if any(not -ndim <= axis < ndim for axis in dims):
        raise IndexError(f"mean: dimension out of range for tensor of rank {x.ndim}")
    dims = [axis % ndim for axis in dims]
    if len(set(dims)) != len(dims):
        raise RuntimeError("mean: a dimension appears multiple times")
    if x.ndim == 0:
        return mean(x, dtype=dtype)

    N = math.prod(x.shape[axis] for axis in dims)
    shape = [
        1 if axis in dims else size
        for axis, size in enumerate(x.shape)
        if keepdim or axis not in dims
    ]
    M = math.prod(shape)
    if N == 0:
        return torch.full(shape, float("nan"), dtype=dtype, device=x.device)
    out = torch.empty(shape, dtype=dtype, device=x.device)
    if M == 0:
        return out
    x = dim_compress(x, dims)
    grid = lambda meta: (min(triton.cdiv(M, meta["BLOCK_M"]), CORE_NUM),)

    with torch_device_fn.device(x.device):
        mean_dim_kernel[grid](x, out, M, N)
    return out
