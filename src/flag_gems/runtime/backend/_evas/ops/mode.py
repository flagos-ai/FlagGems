"""EVAS mode preserves the existing scan with bounded I32 counters/index storage."""

import logging
from collections import namedtuple

import torch
import triton
import triton.language as tl

from flag_gems import runtime
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry, libtuner
from flag_gems.utils import triton_lang_extension as tle
from flag_gems.utils.tensor_wrapper import StridedBuffer

logger = logging.getLogger(__name__)


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("naive_reduction"),
    key=["M", "N"],
)
@triton.jit
def mode_kernel(
    sorted_inp,
    sorted_indices,
    out_value,
    out_index,
    M,
    N,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tle.program_id(0)
    m_offset = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = m_offset < M

    # Load first element
    n0 = tl.arange(0, 1)
    offset0 = m_offset[:, None] * N + n0[None, :]
    mask0 = mask_m[:, None] & (n0[None, :] < N)
    val0 = tl.load(sorted_inp + offset0, mask=mask0, other=0)
    idx0 = tl.load(sorted_indices + offset0, mask=mask0, other=0)

    # Squeeze the n-dimension (size 1)
    cur_value = val0.reshape([BLOCK_M])
    cur_index = idx0.reshape([BLOCK_M])
    cur_count = tl.full([BLOCK_M], 1, dtype=tl.int32)
    best_value = cur_value
    best_index = cur_index
    best_count = tl.full([BLOCK_M], 1, dtype=tl.int32)

    # Scan remaining elements one by one
    for i in range(1, N):
        ni = tl.full([1], i, dtype=tl.int32)
        offset_i = m_offset[:, None] * N + ni[None, :]
        mask_i = mask_m[:, None] & (ni[None, :] < N)
        val_i = tl.load(sorted_inp + offset_i, mask=mask_i, other=0).reshape([BLOCK_M])
        idx_i = tl.load(sorted_indices + offset_i, mask=mask_i, other=0).reshape(
            [BLOCK_M]
        )

        same = val_i == cur_value
        cur_count = tl.where(same, cur_count + 1, tl.full([BLOCK_M], 1, dtype=tl.int32))
        cur_value = tl.where(same, cur_value, val_i)
        cur_index = idx_i  # Always track the latest index in the run

        better = cur_count > best_count
        best_count = tl.where(better, cur_count, best_count)
        best_value = tl.where(better, cur_value, best_value)
        best_index = tl.where(better, cur_index, best_index)

    tl.store(out_value + m_offset, best_value, mask=mask_m)
    tl.store(out_index + m_offset, best_index, mask=mask_m)


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("naive_reduction"),
    key=["M", "N"],
)
@triton.jit
def mode_i64_kernel(
    sorted_words,
    sorted_indices,
    out_words,
    out_index,
    M,
    N,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tle.program_id(0)
    m_offset = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = m_offset < M

    n0 = tl.arange(0, 1)
    offset0 = m_offset[:, None] * N + n0[None, :]
    mask0 = mask_m[:, None] & (n0[None, :] < N)
    lo0 = tl.load(sorted_words + offset0 * 2, mask=mask0, other=0)
    hi0 = tl.load(sorted_words + offset0 * 2 + 1, mask=mask0, other=0)
    idx0 = tl.load(sorted_indices + offset0, mask=mask0, other=0)

    cur_lo = lo0.reshape([BLOCK_M])
    cur_hi = hi0.reshape([BLOCK_M])
    cur_index = idx0.reshape([BLOCK_M])
    cur_count = tl.full([BLOCK_M], 1, dtype=tl.int32)
    best_lo = cur_lo
    best_hi = cur_hi
    best_index = cur_index
    best_count = tl.full([BLOCK_M], 1, dtype=tl.int32)

    for i in range(1, N):
        ni = tl.full([1], i, dtype=tl.int32)
        offset_i = m_offset[:, None] * N + ni[None, :]
        mask_i = mask_m[:, None] & (ni[None, :] < N)
        lo_i = tl.load(sorted_words + offset_i * 2, mask=mask_i, other=0).reshape(
            [BLOCK_M]
        )
        hi_i = tl.load(sorted_words + offset_i * 2 + 1, mask=mask_i, other=0).reshape(
            [BLOCK_M]
        )
        idx_i = tl.load(sorted_indices + offset_i, mask=mask_i, other=0).reshape(
            [BLOCK_M]
        )

        same = (lo_i == cur_lo) & (hi_i == cur_hi)
        cur_count = tl.where(same, cur_count + 1, tl.full([BLOCK_M], 1, dtype=tl.int32))
        cur_lo = tl.where(same, cur_lo, lo_i)
        cur_hi = tl.where(same, cur_hi, hi_i)
        cur_index = idx_i

        better = cur_count > best_count
        best_count = tl.where(better, cur_count, best_count)
        best_lo = tl.where(better, cur_lo, best_lo)
        best_hi = tl.where(better, cur_hi, best_hi)
        best_index = tl.where(better, cur_index, best_index)

    tl.store(out_words + m_offset * 2, best_lo, mask=mask_m)
    tl.store(out_words + m_offset * 2 + 1, best_hi, mask=mask_m)
    tl.store(out_index + m_offset, best_index, mask=mask_m)


def mode(inp, dim=-1, keepdim=False):
    logger.debug("GEMS_EVAS MODE")
    assert dim >= -inp.ndim and dim < inp.ndim, "Invalid dim"
    shape = list(inp.shape)
    dim = dim % inp.ndim
    N = shape[dim]
    M = inp.numel() // N

    from .sort import sort as gems_sort

    sorted_inp, sorted_indices = gems_sort(inp, dim=dim)
    sorted_indices = sorted_indices.to(torch.int32)

    # Move dim to last for 2D processing
    sorted_inp = torch.movedim(sorted_inp, dim, -1).contiguous()
    sorted_indices = torch.movedim(sorted_indices, dim, -1).contiguous()

    sorted_flat = sorted_inp.reshape(M, N)
    indices_flat = sorted_indices.reshape(M, N)

    out_index = torch.empty(M, dtype=torch.int32, device=inp.device)

    grid = lambda meta: (triton.cdiv(M, meta["BLOCK_M"]),)
    if inp.dtype == torch.int64:
        out_value = torch.empty(M, dtype=torch.int64, device=inp.device)
        sorted_words = StridedBuffer(
            sorted_flat, shape=(M, 2 * N), strides=(2 * N, 1), dtype=torch.int32
        )
        out_words = StridedBuffer(
            out_value, shape=(2 * M,), strides=(1,), dtype=torch.int32
        )
        with torch_device_fn.device(inp.device):
            mode_i64_kernel[grid](
                sorted_words, indices_flat, out_words, out_index, M, N
            )
    else:
        scan_dtype = inp.dtype
        if inp.dtype in (torch.int8, torch.uint8, torch.int16):
            scan_dtype = torch.int32
            sorted_flat = sorted_flat.to(scan_dtype)
        elif inp.dtype in (torch.float16, torch.bfloat16):
            scan_dtype = torch.float32
            sorted_flat = sorted_flat.to(scan_dtype)
        out_value = torch.empty(M, dtype=scan_dtype, device=inp.device)
        with torch_device_fn.device(inp.device):
            mode_kernel[grid](sorted_flat, indices_flat, out_value, out_index, M, N)
        if scan_dtype != inp.dtype:
            out_value = out_value.to(inp.dtype)

    out_index = out_index.to(torch.int64)

    out_shape = list(shape)
    out_shape[dim] = 1
    out_value = out_value.reshape(out_shape)
    out_index = out_index.reshape(out_shape)

    if not keepdim:
        out_value = out_value.squeeze(dim)
        out_index = out_index.squeeze(dim)

    Mode_out = namedtuple("mode", ["values", "indices"])
    return Mode_out(values=out_value, indices=out_index)
