"""Hierarchical EVAS prefix products with exact integer word arithmetic."""

import logging
import math

import torch
import triton
import triton.language as tl

from flag_gems.ops.tril import _has_internal_overlap_from_strides
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils.tensor_wrapper import StridedBuffer

from ..utils.int64 import fp32_from_words

logger = logging.getLogger(__name__)


@triton.jit
def _multiply(a0, a1, b0, b1):
    a0, a1 = a0.to(tl.uint32), a1.to(tl.uint32)
    b0, b1 = b0.to(tl.uint32), b1.to(tl.uint32)
    return a0 * b0, tl.umulhi(a0, b0) + a1 * b0 + a0 * b1


@triton.jit
def _integer_from_float(value, WIDE_RESULT: tl.constexpr):
    # Representable finite inputs truncate toward zero. Overflow/NaN sentinels
    # follow the observed CPU convention, outside ATen's defined cast domain.
    bits = value.to(tl.float32).to(tl.uint32, bitcast=True)
    exponent = ((bits >> 23) & 255).to(tl.int32) - 127
    mantissa = (bits & 8388607) | 8388608
    shift = tl.maximum(exponent - 23, 0)
    right = tl.minimum(tl.maximum(23 - exponent, 0), 31)
    low = tl.where(
        exponent <= 23,
        mantissa >> right,
        tl.where(shift < 32, mantissa << (shift & 31), 0),
    )
    high = tl.where(
        (shift > 0) & (shift < 32),
        mantissa >> ((32 - shift) & 31),
        tl.where(shift >= 32, mantissa << ((shift - 32) & 31), 0),
    )
    negative = (bits >> 31) != 0
    signed_low = tl.where(negative, ~low + 1, low)
    signed_high = tl.where(negative, ~high + (low == 0).to(tl.uint32), high)
    if WIDE_RESULT:
        invalid = exponent >= 63
        signed_low = tl.where(invalid, 0, signed_low)
        signed_high = tl.where(invalid, 2147483648, signed_high)
    else:
        # CPU ATen first converts fp32 to signed int32 before narrower casts.
        signed_low = tl.where(exponent >= 31, 2147483648, signed_low)
        signed_high = signed_low.to(tl.int32) >> 31
    return signed_low.to(tl.uint32), signed_high.to(tl.uint32)


def _words(tensor):
    if tensor.dtype != torch.int64:
        view = (
            StridedBuffer(tensor, dtype=torch.uint8)
            if tensor.dtype == torch.bool
            else StridedBuffer(tensor)
        )
        return view, view
    return tuple(
        StridedBuffer(
            tensor,
            shape=tensor.shape,
            strides=tuple(2 * s for s in tensor.stride()),
            dtype=torch.int32,
            offset=word,
        )
        for word in (0, 1)
    )


@libentry()
@triton.jit
def _convert(
    Low,
    High,
    OutLow,
    OutHigh,
    N: tl.constexpr,
    SHAPE: tl.constexpr,
    STRIDES: tl.constexpr,
    INPUT_WIDE: tl.constexpr,
    INPUT_BOOL: tl.constexpr,
    INPUT_FLOAT: tl.constexpr,
    FLOAT: tl.constexpr,
    DTYPE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = index < N
    position = tl.where(valid, index, 0)
    offset = tl.full((BLOCK,), 0, tl.int32)
    for axis in tl.static_range(len(SHAPE) - 1, -1, -1):
        offset += (position % SHAPE[axis]) * STRIDES[axis]
        position = position // SHAPE[axis]
    low = tl.load(Low + offset)
    if INPUT_BOOL:
        low = (low != 0).to(tl.int32)
    if INPUT_WIDE:
        high = tl.load(High + offset)
    if FLOAT:
        value = fp32_from_words(low, high) if INPUT_WIDE else low.to(tl.float32)
        value = value.to(DTYPE).to(tl.float32)
        tl.store(OutLow + index, value, valid)
    else:
        if INPUT_FLOAT:
            low, high = _integer_from_float(low, DTYPE == tl.int64)
            if DTYPE != tl.int64:
                low = low.to(tl.int32).to(DTYPE).to(tl.int32)
                high = low >> 31
        elif INPUT_WIDE and DTYPE == tl.int64:
            pass
        else:
            low = low.to(tl.int32) if DTYPE == tl.int64 else low.to(DTYPE).to(tl.int32)
            high = low >> 31
        tl.store(OutLow + 2 * index, low, valid)
        tl.store(OutHigh + 2 * index, high, valid)


@libentry()
@triton.jit
def _scan(
    Low,
    High,
    OutLow,
    OutHigh,
    PartLow,
    PartHigh,
    B: tl.constexpr,
    C: tl.constexpr,
    PARTS: tl.constexpr,
    FLOAT: tl.constexpr,
    EXPORT: tl.constexpr,
    BLOCK: tl.constexpr,
    STEPS: tl.constexpr,
):
    part, row = tl.program_id(0), tl.program_id(1)
    lane = tl.arange(0, BLOCK)
    position = part * BLOCK + lane
    valid = position < B
    offset = (row // C * B + tl.where(valid, position, 0)) * C + row % C
    if FLOAT:
        low = tl.where(valid, tl.load(Low + offset), 1.0)
        high = tl.full((BLOCK,), 0, tl.int32)
    else:
        low = tl.where(valid, tl.load(Low + 2 * offset), 1)
        high = tl.where(valid, tl.load(High + 2 * offset), 0)
    for exponent in tl.static_range(0, STEPS):
        distance = 1 << exponent
        previous = tl.maximum(lane - distance, 0)
        left = tl.gather(low, previous, 0)
        if FLOAT:
            product = left * low
        else:
            left_high = tl.gather(high, previous, 0)
            product, product_high = _multiply(left, left_high, low, high)
            high = tl.where(lane >= distance, product_high, high)
        low = tl.where(lane >= distance, product, low)
    if FLOAT:
        tl.store(OutLow + offset, low, valid)
    else:
        tl.store(OutLow + 2 * offset, low, valid)
        tl.store(OutHigh + 2 * offset, high, valid)
    if EXPORT:
        last = tl.full((1,), BLOCK - 1, tl.int32)
        destination = (row // C * PARTS + part) * C + row % C + tl.arange(0, 1)
        final = tl.gather(low, last, 0)
        if FLOAT:
            tl.store(PartLow + destination, final)
        else:
            final_high = tl.gather(high, last, 0)
            tl.store(PartLow + 2 * destination, final)
            tl.store(PartHigh + 2 * destination, final_high)


@libentry()
@triton.jit
def _fan(
    Low,
    High,
    PrefixLow,
    PrefixHigh,
    N: tl.constexpr,
    B: tl.constexpr,
    C: tl.constexpr,
    PARTS: tl.constexpr,
    SCAN_BLOCK: tl.constexpr,
    FLOAT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = index < N
    offset = tl.where(valid, index, 0)
    part = (offset // C % B) // SCAN_BLOCK
    previous = (offset // (B * C) * PARTS + tl.maximum(part - 1, 0)) * C + offset % C
    if FLOAT:
        right = tl.load(Low + offset)
        left = tl.load(PrefixLow + previous)
        product = left * right
        tl.store(Low + offset, tl.where(part > 0, product, right), valid)
    else:
        right = tl.load(Low + 2 * offset)
        rh = tl.load(High + 2 * offset)
        left = tl.load(PrefixLow + 2 * previous)
        lh = tl.load(PrefixHigh + 2 * previous)
        low, high = _multiply(left, lh, right, rh)
        tl.store(Low + 2 * offset, tl.where(part > 0, low, right), valid)
        tl.store(High + 2 * offset, tl.where(part > 0, high, rh), valid)


def _scan_owned(source, A, B, C, floating):
    result = torch.empty(source.shape, dtype=source.dtype, device=source.device)
    block = min(512, triton.next_power_of_2(B))
    parts = triton.cdiv(B, block)
    partial = (
        torch.empty((A, parts, C), dtype=source.dtype, device=source.device)
        if parts > 1
        else None
    )
    partial_words = _words(partial) if partial is not None else (None, None)
    with torch_device_fn.device(source.device):
        _scan[(parts, A * C)](
            *_words(source),
            *_words(result),
            *partial_words,
            B,
            C,
            parts,
            floating,
            parts > 1,
            block,
            block.bit_length() - 1,
            num_warps=1,
        )
    if parts > 1:
        prefix = _scan_owned(partial, A, parts, C, floating)
        with torch_device_fn.device(source.device):
            _fan[(triton.cdiv(source.numel(), 512),)](
                *_words(result),
                *_words(prefix),
                source.numel(),
                B,
                C,
                parts,
                block,
                floating,
                512,
                num_warps=1,
            )
    return result


@libentry()
@triton.jit
def _emit(
    Low,
    High,
    OutLow,
    OutHigh,
    N: tl.constexpr,
    SHAPE: tl.constexpr,
    STRIDES: tl.constexpr,
    FLOAT: tl.constexpr,
    OUT_WIDE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = index < N
    position = tl.where(valid, index, 0)
    destination = tl.full((BLOCK,), 0, tl.int32)
    for axis in tl.static_range(len(SHAPE) - 1, -1, -1):
        destination += (position % SHAPE[axis]) * STRIDES[axis]
        position = position // SHAPE[axis]
    source = tl.where(valid, index, 0)
    value = tl.load(Low + (source if FLOAT else 2 * source))
    tl.store(OutLow + destination, value, valid)
    if OUT_WIDE:
        high = tl.load(High + 2 * source)
        tl.store(OutHigh + destination, high, valid)


_REAL = (
    torch.float16,
    torch.bfloat16,
    torch.float32,
    torch.int8,
    torch.uint8,
    torch.int16,
    torch.int32,
    torch.int64,
    torch.bool,
)


def _product(inp, dim, dtype, inplace):
    if inp.device.type != "lpu" or inp.dtype not in _REAL:
        raise NotImplementedError("EVAS cumprod requires a supported real LPU input")
    ndim = inp.ndim
    if dim < -max(ndim, 1) or dim >= max(ndim, 1):
        raise IndexError("Dimension out of range")
    dim = dim % ndim if ndim else 0
    output_dtype = (
        dtype
        if dtype is not None
        else inp.dtype if inp.dtype.is_floating_point else torch.int64
    )
    if inplace:
        if dtype is not None and dtype != inp.dtype:
            raise RuntimeError(
                "Bad in-place call: input tensor dtype and output tensor dtype should match"
            )
        if inp.dtype == torch.bool:
            raise NotImplementedError(
                "In-place cumprod is not supported for boolean tensors"
            )
        if inp.numel() and _has_internal_overlap_from_strides(inp):
            raise RuntimeError("input has internal overlap")
        output_dtype = inp.dtype
    if output_dtype not in _REAL or output_dtype == torch.bool:
        raise NotImplementedError(
            "EVAS cumprod requires a supported numeric output dtype"
        )
    floating = output_dtype.is_floating_point
    result = (
        inp
        if inplace
        else torch.empty(inp.shape, dtype=output_dtype, device=inp.device)
    )
    if not inp.numel():
        return result
    span = sum((size - 1) * stride for size, stride in zip(inp.shape, inp.stride()))
    if 2 * max(inp.numel(), span + 1) > 2147483647:
        raise OverflowError("EVAS cumprod component offsets exceed int32")
    compute = torch.empty(
        inp.shape, dtype=torch.float32 if floating else torch.int64, device=inp.device
    )
    factor = 2 if inp.dtype == torch.int64 else 1
    triton_dtype = {
        torch.float16: tl.float16,
        torch.bfloat16: tl.bfloat16,
        torch.float32: tl.float32,
        torch.int8: tl.int8,
        torch.uint8: tl.uint8,
        torch.int16: tl.int16,
        torch.int32: tl.int32,
        torch.int64: tl.int64,
    }[output_dtype]
    with torch_device_fn.device(inp.device):
        _convert[(triton.cdiv(inp.numel(), 512),)](
            *_words(inp),
            *_words(compute),
            inp.numel(),
            tuple(inp.shape),
            tuple(factor * s for s in inp.stride()),
            factor == 2,
            inp.dtype == torch.bool,
            inp.dtype.is_floating_point,
            floating,
            triton_dtype,
            512,
            num_warps=1,
        )
    A = math.prod(inp.shape[:dim]) if ndim else 1
    B = inp.shape[dim] if ndim else 1
    C = math.prod(inp.shape[dim + 1 :]) if ndim else 1
    prefix = _scan_owned(compute, A, B, C, floating)
    factor = 2 if output_dtype == torch.int64 else 1
    with torch_device_fn.device(inp.device):
        _emit[(triton.cdiv(inp.numel(), 512),)](
            *_words(prefix),
            *_words(result),
            inp.numel(),
            tuple(inp.shape),
            tuple(factor * s for s in result.stride()),
            floating,
            factor == 2,
            512,
            num_warps=1,
        )
    return result


def cumprod(inp, dim, *, dtype=None):
    logger.debug("GEMS_EVAS CUMPROD")
    return _product(inp, dim, dtype, False)


def cumprod_(inp, dim, *, dtype=None):
    logger.debug("GEMS_EVAS CUMPROD_")
    return _product(inp, dim, dtype, True)
