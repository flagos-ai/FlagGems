import logging

import torch
import triton
import triton.language as tl

from flag_gems.utils import libentry
from flag_gems.utils.tensor_wrapper import StridedBuffer

logger = logging.getLogger(__name__)


@triton.jit
def _validate_indices(inp, flags, n, INT64_WORDS: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = offsets < n
    if INT64_WORDS:
        low = tl.load(inp + 2 * offsets, valid, other=0)
        high = tl.load(inp + 2 * offsets + 1, valid, other=0)
        invalid = (high != 0) | (low < 0)
    else:
        invalid = tl.load(inp + offsets, valid, other=0) < 0
    tl.store(flags + tl.program_id(0), tl.sum(invalid.to(tl.int32), 0))


def _checked_index_storage(inp):
    inp = inp.contiguous()
    is_int64 = inp.dtype == torch.int64
    pointer = inp
    if is_int64:
        pointer = StridedBuffer(
            inp, shape=(2 * inp.numel(),), strides=(1,), dtype=torch.int32
        )
    blocks = triton.cdiv(inp.numel(), 1024)
    flags = torch.empty((blocks,), dtype=torch.int32, device=inp.device)
    _validate_indices[(blocks,)](
        pointer, flags, inp.numel(), INT64_WORDS=is_int64, BLOCK=1024
    )
    if flags.any().item():
        raise RuntimeError("EVAS bincount requires indices between 0 and 2147483647")
    # The word validation proves that this native device cast loses no bits.
    # Narrow input dtypes must also be widened: casting a bin number to i8
    # would otherwise wrap and count the same input again every 256 bins.
    return inp.to(torch.int32)


@libentry()
@triton.jit
def bincount_kernel(
    inp_ptr,
    out_ptr,
    N,
    output_size,
    BLOCK_SIZE: tl.constexpr,
    BLOCK_BINS: tl.constexpr,
):
    # Each program owns a bin tile; scan inputs with vector compare+sum.
    # No atomic: bin tiles do not overlap. EVAS has no tt.atomic_rmw path.
    pid_bin = tl.program_id(0)
    bin_offsets = pid_bin * BLOCK_BINS + tl.arange(0, BLOCK_BINS)
    bin_mask = bin_offsets < output_size
    acc = tl.zeros([BLOCK_BINS], dtype=tl.int32)

    for tile_start in range(0, N, BLOCK_SIZE):
        input_offsets = tile_start + tl.arange(0, BLOCK_SIZE)
        input_mask = input_offsets < N
        vals = tl.load(inp_ptr + input_offsets, mask=input_mask, other=0)
        bins = bin_offsets.to(vals.dtype)
        matches = (
            bin_mask[:, None] & input_mask[None, :] & (bins[:, None] == vals[None, :])
        )
        acc += tl.sum(matches.to(tl.int32), axis=1)

    tl.store(out_ptr + bin_offsets, acc, mask=bin_mask)


@libentry()
@triton.jit
def bincount_weights_kernel(
    inp_ptr,
    weights_ptr,
    out_ptr,
    N,
    output_size,
    BLOCK_SIZE: tl.constexpr,
    BLOCK_BINS: tl.constexpr,
):
    pid_bin = tl.program_id(0)
    bin_offsets = pid_bin * BLOCK_BINS + tl.arange(0, BLOCK_BINS)
    bin_mask = bin_offsets < output_size
    acc = tl.zeros([BLOCK_BINS], dtype=tl.float32)

    for tile_start in range(0, N, BLOCK_SIZE):
        input_offsets = tile_start + tl.arange(0, BLOCK_SIZE)
        input_mask = input_offsets < N
        vals = tl.load(inp_ptr + input_offsets, mask=input_mask, other=0)
        w = tl.load(weights_ptr + input_offsets, mask=input_mask, other=0.0).to(
            tl.float32
        )
        bins = bin_offsets.to(vals.dtype)
        matches = (
            bin_mask[:, None] & input_mask[None, :] & (bins[:, None] == vals[None, :])
        )
        acc += tl.sum(tl.where(matches, w[None, :], 0.0), axis=1)

    tl.store(out_ptr + bin_offsets, acc, mask=bin_mask)


def bincount(inp, weights=None, minlength=0):
    logger.debug("GEMS BINCOUNT (evas, compare-count)")

    assert inp.ndim == 1, "bincount only supports 1-d tensors"
    assert inp.dtype in (
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
        torch.uint8,
    ), "bincount only supports integer tensors"
    if minlength < 0:
        raise RuntimeError("minlength should be >= 0")

    N = inp.numel()

    if N == 0:
        if weights is not None:
            return torch.zeros(minlength, dtype=weights.dtype, device=inp.device)
        return torch.full((minlength,), 0, dtype=torch.int64, device=inp.device)

    inp = _checked_index_storage(inp)
    max_val = int(inp.max().item())
    output_size = max(max_val + 1, minlength)
    inp = inp.contiguous()

    # ponytail: small tiles so BLOCK_BINS×BLOCK_SIZE fits MM (no spill).
    BLOCK_SIZE = 64
    BLOCK_BINS = 16
    grid = (triton.cdiv(output_size, BLOCK_BINS),)

    if weights is not None:
        assert weights.shape == inp.shape, "weights must have same shape as input"
        weights = weights.contiguous()
        weights_dtype = weights.dtype
        if weights_dtype in (torch.float16, torch.bfloat16):
            weights = weights.to(torch.float32)
            out = torch.zeros(output_size, dtype=torch.float32, device=inp.device)
        else:
            out = torch.zeros(output_size, dtype=weights.dtype, device=inp.device)

        bincount_weights_kernel[grid](
            inp,
            weights,
            out,
            N,
            output_size,
            BLOCK_SIZE=BLOCK_SIZE,
            BLOCK_BINS=BLOCK_BINS,
        )
        if weights_dtype in (torch.float16, torch.bfloat16):
            out = out.to(weights_dtype)
        return out

    # EVAS: i32 hist; return i64 like torch.bincount.
    out = torch.zeros(output_size, dtype=torch.int32, device=inp.device)
    bincount_kernel[grid](
        inp,
        out,
        N,
        output_size,
        BLOCK_SIZE=BLOCK_SIZE,
        BLOCK_BINS=BLOCK_BINS,
    )
    return out.to(torch.int64)
