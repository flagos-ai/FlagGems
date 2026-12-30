"""Validate complete signed advanced indices before private int32 addressing."""

import torch
import triton
import triton.language as tl

from flag_gems.utils import libentry
from flag_gems.utils.tensor_wrapper import StridedBuffer

from .double_die import is_stream_capturing
from .indices import _validate_index_bounds_fast
from .int64 import compare_words


@libentry()
@triton.jit
def _clamp_normalize_advanced(
    indices,
    normalized,
    size,
    upper: tl.constexpr,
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
    lower_low = tl.full((BLOCK,), (-upper) & 0xFFFFFFFF, tl.uint32)
    lower_high = tl.full((BLOCK,), -1 if upper else 0, tl.int32)
    bound = tl.full((BLOCK,), upper, tl.uint32)
    below = compare_words(low, high, lower_low, lower_high, "lt")
    above = compare_words(low, high, bound, zero, "ge")
    coordinate = tl.where(
        high.to(tl.int32) < 0, low.to(tl.uint32) + upper, low.to(tl.uint32)
    ).to(tl.int32)
    max_val = upper - 1 if upper > 0 else 0
    coordinate = tl.where(below, 0, tl.where(above, max_val, coordinate)).to(tl.int32)
    tl.store(normalized + offsets, coordinate, valid)


@libentry()
@triton.jit
def _validate_normalize_advanced(
    indices,
    normalized,
    flags,
    size,
    upper: tl.constexpr,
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
    lower_low = tl.full((BLOCK,), (-upper) & 0xFFFFFFFF, tl.uint32)
    lower_high = tl.full((BLOCK,), -1 if upper else 0, tl.int32)
    bound = tl.full((BLOCK,), upper, tl.uint32)
    invalid = compare_words(low, high, lower_low, lower_high, "lt") | compare_words(
        low, high, bound, zero, "ge"
    )
    tl.store(flags + tl.program_id(0), tl.sum((invalid & valid).to(tl.int32), 0))
    coordinate = tl.where(
        high.to(tl.int32) < 0, low.to(tl.uint32) + upper, low.to(tl.uint32)
    ).to(tl.int32)
    tl.store(normalized + offsets, coordinate, valid)


def checked_advanced_indices(indices, upper, operation, *, check_bounds=None):
    if indices.dtype not in (torch.int32, torch.int64):
        raise IndexError(f"{operation}: expected int32 or int64 indices")
    if not 0 <= upper <= 2**31:
        raise NotImplementedError(f"EVAS {operation} supports dimensions up to 2**31")
    indices = indices.contiguous()
    if check_bounds is None:
        check_bounds = not is_stream_capturing(indices.device)
    normalized = torch.empty_like(indices, dtype=torch.int32)
    if indices.numel():
        wide = indices.dtype == torch.int64
        pointer = indices
        if wide:
            pointer = StridedBuffer(
                indices, shape=(2 * indices.numel(),), strides=(1,), dtype=torch.int32
            )
        blocks = triton.cdiv(indices.numel(), 1024)
        if not check_bounds:
            _clamp_normalize_advanced[(blocks,)](
                pointer,
                normalized,
                indices.numel(),
                upper,
                WIDE=wide,
                BLOCK=1024,
                num_warps=1,
            )
            return normalized
        # Fast contiguous 1D check for the common non-negative [0, upper) case.
        # Falls back to exact paired validation/normalization whenever any negative
        # or out-of-bounds value is present.
        n_words = 2 * indices.numel() if wide else indices.numel()
        block_fast = 16384 if n_words >= 32768 else (4096 if n_words >= 4096 else 1024)
        grid_n = min(triton.cdiv(n_words, block_fast), 32)
        fast_flags = torch.empty((grid_n,), dtype=torch.int32, device=indices.device)
        _validate_index_bounds_fast[(grid_n,)](
            pointer,
            fast_flags,
            n_words,
            upper & 65535,
            (upper >> 16) & 65535,
            WIDE=wide,
            BLOCK=block_fast,
            num_warps=1,
            num_stages=1,
        )
        if not bool(fast_flags.cpu().any().item()):
            return indices if not wide else indices.to(torch.int32)

        flags = torch.empty((blocks,), dtype=torch.int32, device=indices.device)
        _validate_normalize_advanced[(blocks,)](
            pointer,
            normalized,
            flags,
            indices.numel(),
            upper,
            WIDE=wide,
            BLOCK=1024,
            num_warps=1,
        )
        if flags.any().item():
            sample = indices.reshape(-1)[:16].cpu().tolist()
            flag_vals = flags.reshape(-1)[:8].cpu().tolist()
            raise IndexError(
                f"{operation}: index out of bounds for dimension of size {upper} "
                f"(sample={sample}, flags={flag_vals})"
            )
    return normalized
