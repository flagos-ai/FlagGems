"""Checked device index conversion for EVAS's 32-bit addressing kernels."""

import torch
import triton
import triton.language as tl

from flag_gems.utils import libentry
from flag_gems.utils.tensor_wrapper import StridedBuffer

from .double_die import is_stream_capturing
from .int64 import compare_words


@libentry()
@triton.jit(do_not_specialize=["size", "u0", "u1"])
def _validate_index_bounds_fast(
    indices,
    flags,
    size,
    u0,
    u1,
    WIDE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    offs = tl.arange(0, BLOCK)
    u0_u = u0.to(tl.uint32)
    u1_u = u1.to(tl.uint32)
    bad_vec = tl.zeros((BLOCK,), dtype=tl.int32)
    if WIDE:
        is_high = (offs & 1) != 0
    for start in range(pid * BLOCK, size, num_progs * BLOCK):
        idx = start + offs
        valid = idx < size
        raw = tl.load(indices + idx, mask=valid, other=0)
        raw_u = raw.to(tl.uint32)
        r0 = raw_u & 65535
        r1 = raw_u >> 16
        ge_upper = (r1 > u1_u) | ((r1 == u1_u) & (r0 >= u0_u))
        if WIDE:
            invalid = tl.where(is_high, raw != 0, ge_upper)
        else:
            invalid = ge_upper
        bad_vec = bad_vec | (invalid & valid).to(tl.int32)
    tl.store(flags + pid, tl.sum(bad_vec, 0))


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
        check_bounds = not is_stream_capturing(indices.device)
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
        n_words = 2 * indices.numel() if wide else indices.numel()
        pointer = indices
        if wide:
            pointer = StridedBuffer(
                indices,
                shape=(n_words,),
                strides=(1,),
                dtype=torch.int32,
            )
        block = 16384 if n_words >= 32768 else (4096 if n_words >= 4096 else 1024)
        grid_n = min(triton.cdiv(n_words, block), 32)
        flags = torch.empty((grid_n,), dtype=torch.int32, device=indices.device)
        _validate_index_bounds_fast[(grid_n,)](
            pointer,
            flags,
            n_words,
            upper & 65535,
            (upper >> 16) & 65535,
            WIDE=wide,
            BLOCK=block,
            num_warps=1,
            num_stages=1,
        )
        if bool(flags.cpu().any().item()):
            raise RuntimeError(
                f"{operation}: index out of bounds for dimension of size {upper}"
            )
    # The complete two-word validation proves this device cast is lossless.
    return indices if indices.dtype == torch.int32 else indices.to(torch.int32)
