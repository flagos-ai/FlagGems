"""Signed int64 division using exact unsigned two-word long division."""

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils.tensor_wrapper import StridedBuffer

from ..utils.indices import _is_stream_capturing
from .wide_arithmetic import (
    _expand_contiguous,
    _validate_out,
    has_int64_tensor,
    scalar_device_tensor,
    to_fp32,
)


@triton.jit
def _unsigned_less(a0, a1, b0, b1):
    # Ordered SDK comparisons convert through FP32. Compare 16-bit pieces.
    less = (a0 & 65535) < (b0 & 65535)
    xa, xb = a0 >> 16, b0 >> 16
    less = (xa < xb) | ((xa == xb) & less)
    xa, xb = a1 & 65535, b1 & 65535
    less = (xa < xb) | ((xa == xb) & less)
    xa, xb = a1 >> 16, b1 >> 16
    return (xa < xb) | ((xa == xb) & less)


@triton.jit
def _divide_words(a0, a1, b0, b1, floor: tl.constexpr):
    a0, a1 = a0.to(tl.uint32), a1.to(tl.uint32)
    b0, b1 = b0.to(tl.uint32), b1.to(tl.uint32)
    negative_a, negative_b = a1.to(tl.int32) < 0, b1.to(tl.int32) < 0
    ah = tl.where(negative_a, ~a1 + (a0 == 0).to(tl.uint32), a1)
    al = tl.where(negative_a, ~a0 + 1, a0)
    bh = tl.where(negative_b, ~b1 + (b0 == 0).to(tl.uint32), b1)
    bl = tl.where(negative_b, ~b0 + 1, b0)
    ql = tl.full(a0.shape, 0, tl.uint32)
    qh = tl.full(a0.shape, 0, tl.uint32)
    rl = tl.full(a0.shape, 0, tl.uint32)
    rh = tl.full(a0.shape, 0, tl.uint32)
    # Signed magnitudes are at most 2**63, so shifting a remainder smaller
    # than the divisor never requires a 65th bit.
    for bit in range(63, -1, -1):
        incoming = (tl.where(bit < 32, al, ah) >> (bit & 31)) & 1
        rh = (rh << 1) | (rl >> 31)
        rl = (rl << 1) | incoming
        subtract = ~_unsigned_less(rl, rh, bl, bh)
        low_difference = rl - bl
        borrow = ((~rl & bl) | (~(rl ^ bl) & low_difference)) >> 31
        high_difference = rh - bh - borrow
        rl = tl.where(subtract, low_difference, rl)
        rh = tl.where(subtract, high_difference, rh)
        qh = (qh << 1) | (ql >> 31)
        ql = (ql << 1) | subtract.to(tl.uint32)
    negative = negative_a ^ negative_b
    if floor:
        increment = (negative & ((rl | rh) != 0)).to(tl.uint32)
        qh += ((ql == 0xFFFFFFFF) & (increment != 0)).to(tl.uint32)
        ql += increment
    high = tl.where(negative, ~qh + (ql == 0).to(tl.uint32), qh)
    low = tl.where(negative, ~ql + 1, ql)
    return low, high


@triton.jit
def _integer_divide(a, b, out, n, floor: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n
    al = tl.load(a + 2 * offsets, mask, 0)
    ah = tl.load(a + 2 * offsets + 1, mask, 0)
    bl = tl.load(b + 2 * offsets, mask, 1)
    bh = tl.load(b + 2 * offsets + 1, mask, 0)
    low, high = _divide_words(al, ah, bl, bh, floor)
    tl.store(out + 2 * offsets, low, mask)
    tl.store(out + 2 * offsets + 1, high, mask)


@triton.jit
def _remainder_words(a0, a1, b0, b1):
    a0, a1 = a0.to(tl.uint32), a1.to(tl.uint32)
    b0, b1 = b0.to(tl.uint32), b1.to(tl.uint32)
    negative_a, negative_b = a1.to(tl.int32) < 0, b1.to(tl.int32) < 0
    ah = tl.where(negative_a, ~a1 + (a0 == 0).to(tl.uint32), a1)
    al = tl.where(negative_a, ~a0 + 1, a0)
    bh = tl.where(negative_b, ~b1 + (b0 == 0).to(tl.uint32), b1)
    bl = tl.where(negative_b, ~b0 + 1, b0)
    rl = tl.full(a0.shape, 0, tl.uint32)
    rh = tl.full(a0.shape, 0, tl.uint32)
    for bit in range(63, -1, -1):
        incoming = (tl.where(bit < 32, al, ah) >> (bit & 31)) & 1
        rh = (rh << 1) | (rl >> 31)
        rl = (rl << 1) | incoming
        subtract = ~_unsigned_less(rl, rh, bl, bh)
        low_difference = rl - bl
        borrow = ((~rl & bl) | (~(rl ^ bl) & low_difference)) >> 31
        high_difference = rh - bh - borrow
        rl = tl.where(subtract, low_difference, rl)
        rh = tl.where(subtract, high_difference, rh)
    nonzero = (rl | rh) != 0
    diff_sign = (negative_a ^ negative_b) & nonzero
    adj_low = bl - rl
    adj_borrow = ((~bl & rl) | (~(bl ^ rl) & adj_low)) >> 31
    adj_high = bh - rh - adj_borrow
    ml = tl.where(diff_sign, adj_low, rl)
    mh = tl.where(diff_sign, adj_high, rh)
    neg_res = negative_b & nonzero
    high = tl.where(neg_res, ~mh + (ml == 0).to(tl.uint32), mh)
    low = tl.where(neg_res, ~ml + 1, ml)
    return low, high


@triton.jit
def _integer_remainder(a, b, out, n, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n
    al = tl.load(a + 2 * offsets, mask, 0)
    ah = tl.load(a + 2 * offsets + 1, mask, 0)
    bl = tl.load(b + 2 * offsets, mask, 1)
    bh = tl.load(b + 2 * offsets + 1, mask, 0)
    low, high = _remainder_words(al, ah, bl, bh)
    tl.store(out + 2 * offsets, low, mask)
    tl.store(out + 2 * offsets + 1, high, mask)


@triton.jit
def _check_divisor(source, flags, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK + tl.arange(0, BLOCK)
    low = tl.load(source + 2 * offsets, offsets < n, 1)
    high = tl.load(source + 2 * offsets + 1, offsets < n, 0)
    zero = (low == 0) & (high == 0) & (offsets < n)
    tl.store(flags + pid, tl.sum(zero.to(tl.int32), 0))


def _word_buffer(tensor):
    return StridedBuffer(
        tensor, shape=(2 * tensor.numel(),), strides=(1,), dtype=torch.int32
    )


def integer_divide(a, b, *, floor, out=None):
    if not has_int64_tensor(a, b) or torch.result_type(a, b) != torch.int64:
        return NotImplemented
    tensors = [value for value in (a, b) if isinstance(value, torch.Tensor)]
    device = next(
        (value.device for value in tensors if value.device.type == "lpu"), None
    )
    if device is None:
        return NotImplemented

    def operand(value):
        if isinstance(value, torch.Tensor):
            if value.device != device and not (
                value.device.type == "cpu" and value.ndim == 0
            ):
                raise RuntimeError("Expected all tensors to be on the same device")
            if value.device.type == "cpu" and value.ndim == 0:
                return scalar_device_tensor(value, torch.int64, device)
            return value.to(device=device, dtype=torch.int64)
        return scalar_device_tensor(value, torch.int64, device)

    a, b = operand(a), operand(b)
    shape = torch.broadcast_shapes(a.shape, b.shape)
    if out is not None:
        _validate_out(out, shape, torch.int64, device)
    direct = out is not None and out.dtype == torch.int64 and out.is_contiguous()
    result = out if direct else torch.empty(shape, dtype=torch.int64, device=device)
    if result.numel():
        b = b.contiguous()
        if not _is_stream_capturing(device):
            flags = torch.empty(
                triton.cdiv(b.numel(), 1024), dtype=torch.int32, device=device
            )
            with torch_device_fn.device(device):
                _check_divisor[(flags.numel(),)](
                    _word_buffer(b), flags, b.numel(), BLOCK=1024
                )
            if flags.any().item():
                raise RuntimeError("ZeroDivisionError")
        a, b = _expand_contiguous(a, shape), _expand_contiguous(b, shape)
        with torch_device_fn.device(device):
            _integer_divide[(triton.cdiv(result.numel(), 256),)](
                _word_buffer(a),
                _word_buffer(b),
                _word_buffer(result),
                result.numel(),
                floor,
                BLOCK=256,
            )
    if out is not None and result is not out:
        out.copy_(result)
        return out
    return result


def integer_remainder(a, b, *, out=None):
    if not has_int64_tensor(a, b) or torch.result_type(a, b) != torch.int64:
        return NotImplemented
    tensors = [value for value in (a, b) if isinstance(value, torch.Tensor)]
    device = next(
        (value.device for value in tensors if value.device.type == "lpu"), None
    )
    if device is None:
        return NotImplemented

    def operand(value):
        if isinstance(value, torch.Tensor):
            if value.device != device and not (
                value.device.type == "cpu" and value.ndim == 0
            ):
                raise RuntimeError("Expected all tensors to be on the same device")
            if value.device.type == "cpu" and value.ndim == 0:
                return scalar_device_tensor(value, torch.int64, device)
            return value.to(device=device, dtype=torch.int64)
        return scalar_device_tensor(value, torch.int64, device)

    a, b = operand(a), operand(b)
    shape = torch.broadcast_shapes(a.shape, b.shape)
    if out is not None:
        _validate_out(out, shape, torch.int64, device)
    direct = out is not None and out.dtype == torch.int64 and out.is_contiguous()
    result = out if direct else torch.empty(shape, dtype=torch.int64, device=device)
    if result.numel():
        b = b.contiguous()
        if not _is_stream_capturing(device):
            flags = torch.empty(
                triton.cdiv(b.numel(), 1024), dtype=torch.int32, device=device
            )
            with torch_device_fn.device(device):
                _check_divisor[(flags.numel(),)](
                    _word_buffer(b), flags, b.numel(), BLOCK=1024
                )
            if flags.any().item():
                raise RuntimeError("ZeroDivisionError")
        a, b = _expand_contiguous(a, shape), _expand_contiguous(b, shape)
        with torch_device_fn.device(device):
            _integer_remainder[(triton.cdiv(result.numel(), 256),)](
                _word_buffer(a),
                _word_buffer(b),
                _word_buffer(result),
                result.numel(),
                BLOCK=256,
            )
    if out is not None and result is not out:
        out.copy_(result)
        return out
    return result


def floating_divide(a, b, kernel, *, mode="true", out=None):
    if not has_int64_tensor(a, b):
        return NotImplemented
    dtype = torch.result_type(a, b)
    if dtype == torch.int64 and mode == "true":
        dtype = torch.get_default_dtype()
    if not dtype.is_floating_point or dtype == torch.float64:
        return NotImplemented
    tensors = [value for value in (a, b) if isinstance(value, torch.Tensor)]
    device = next(
        (value.device for value in tensors if value.device.type == "lpu"), None
    )
    if device is None:
        return NotImplemented

    def operand(value):
        if isinstance(value, torch.Tensor):
            if value.device != device and not (
                value.device.type == "cpu" and value.ndim == 0
            ):
                raise RuntimeError("Expected all tensors to be on the same device")
            if value.device.type == "cpu" and value.ndim == 0:
                return scalar_device_tensor(value, dtype, device)
            value = value.to(device)
            if value.dtype == torch.int64:
                value = to_fp32(value)
            return value.to(dtype)
        return scalar_device_tensor(value, dtype, device)

    a, b = operand(a), operand(b)
    shape = torch.broadcast_shapes(a.shape, b.shape)
    if out is not None:
        _validate_out(out, shape, dtype, device)
    result = out if out is not None else torch.empty(shape, dtype=dtype, device=device)
    if result.numel():
        kernel(a, b, out0=result)
    return result
