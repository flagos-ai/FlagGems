"""Checked device index conversion for EVAS's 32-bit addressing kernels."""

import torch
import triton
import triton.language as tl

from flag_gems.utils import libentry
from flag_gems.utils.tensor_wrapper import StridedBuffer

from .int64 import compare_words


def _is_stream_capturing(device) -> bool:
    if device.type != "lpu":
        return False
    lpu = getattr(torch, "lpu", None)
    fn = getattr(lpu, "is_current_stream_capturing", None)
    if fn is None:
        return False
    return bool(fn())


@libentry()
@triton.jit(do_not_specialize=["size", "upper"])
def _validate_index_bounds(
    indices,
    flags,
    size,
    upper,
    WIDE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = offsets < size
    if WIDE:
        low = tl.load(indices + 2 * offsets, valid, other=0)
        high = tl.load(indices + 2 * offsets + 1, valid, other=0)
    else:
        low = tl.load(indices + offsets, valid, other=0)
        high = tl.where(low < 0, -1, 0)
    zero = tl.full((BLOCK,), 0, tl.uint32)
    bound = tl.full((BLOCK,), upper, tl.uint32)
    invalid = compare_words(low, high, zero, zero, "lt") | compare_words(
        low, high, bound, zero, "ge"
    )
    tl.store(flags + tl.program_id(0), tl.sum((invalid & valid).to(tl.int32), 0))


@libentry()
@triton.jit(do_not_specialize=["size", "upper"])
def _clamp_indices_to_i32(
    indices,
    out,
    size,
    upper,
    WIDE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = offsets < size
    if WIDE:
        low = tl.load(indices + 2 * offsets, valid, other=0)
        high = tl.load(indices + 2 * offsets + 1, valid, other=0)
    else:
        low = tl.load(indices + offsets, valid, other=0)
        high = tl.where(low < 0, -1, 0)
    zero = tl.full((BLOCK,), 0, tl.uint32)
    max_val = tl.maximum(upper - 1, 0)
    bound = tl.full((BLOCK,), max_val, tl.uint32)
    below = compare_words(low, high, zero, zero, "lt")
    above = compare_words(low, high, bound, zero, "gt")
    clamped = tl.where(below, 0, tl.where(above, max_val, low)).to(tl.int32)
    tl.store(out + offsets, clamped, mask=valid)


def checked_indices(indices, upper, operation, *, check_bounds=None):
    if indices.dtype not in (torch.int32, torch.int64):
        raise RuntimeError(f"{operation}: expected int32 or int64 indices")
    if not 0 <= upper <= 2**31:
        raise NotImplementedError(f"EVAS {operation} supports dimensions up to 2**31")
    indices = indices.contiguous()
    if check_bounds is None:
        check_bounds = not _is_stream_capturing(indices.device)
    if not check_bounds:
        out = torch.empty(indices.shape, dtype=torch.int32, device=indices.device)
        if indices.numel():
            wide = indices.dtype == torch.int64
            pointer = indices
            if wide:
                pointer = StridedBuffer(
                    indices,
                    shape=(2 * indices.numel(),),
                    strides=(1,),
                    dtype=torch.int32,
                )
            blocks = triton.cdiv(indices.numel(), 1024)
            _clamp_indices_to_i32[(blocks,)](
                pointer,
                out,
                indices.numel(),
                upper,
                WIDE=wide,
                BLOCK=1024,
                num_warps=1,
                num_stages=1,
            )
        return out
    if indices.numel():
        wide = indices.dtype == torch.int64
        pointer = indices
        if wide:
            pointer = StridedBuffer(
                indices,
                shape=(2 * indices.numel(),),
                strides=(1,),
                dtype=torch.int32,
            )
        blocks = triton.cdiv(indices.numel(), 1024)
        flags = torch.empty((blocks,), dtype=torch.int32, device=indices.device)
        _validate_index_bounds[(blocks,)](
            pointer,
            flags,
            indices.numel(),
            upper,
            WIDE=wide,
            BLOCK=1024,
            num_warps=1,
            num_stages=1,
        )
        if flags.any().item():
            raise RuntimeError(
                f"{operation}: index out of bounds for dimension of size {upper}"
            )
    # The complete two-word validation proves this device cast is lossless.
    return indices.to(torch.int32)
