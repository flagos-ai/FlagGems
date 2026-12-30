import logging

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry, pointwise_dynamic
from flag_gems.utils import triton_lang_extension as ext
from flag_gems.utils.tensor_wrapper import StridedBuffer

from .cumsum import cumsum
from .wide_arithmetic import _buffer, _launch, _word_config

logger = logging.getLogger(__name__)


@pointwise_dynamic(
    is_tensor=[True], promotion_methods=[(0, "ALWAYS_BOOL")], config=_word_config
)
@triton.jit
def _is_nonzero(value):
    return value != 0


@pointwise_dynamic(
    is_tensor=[True, True], promotion_methods=[(0, "ALWAYS_BOOL")], config=_word_config
)
@triton.jit
def _is_nonzero_int64(low, high):
    return (low != 0) | (high != 0)


@libentry()
@triton.jit
def nonzero_kernel(
    inp,
    prefix_sum,
    out,
    n_elements,
    shape: tl.constexpr,
    ndim: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = ext.program_id(0).to(tl.int32)

    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offset < n_elements

    inp_vals = tl.load(inp + offset, mask=mask, other=0).to(tl.int1)
    out_offset = tl.load(prefix_sum + offset, mask=mask, other=0) - 1

    nonzero_mask = mask & inp_vals

    idx_flat = offset
    for dim in tl.static_range(ndim - 1, -1, -1):
        dim_size = shape[dim]
        remainder = idx_flat % dim_size
        idx_flat //= dim_size
        safe_offset = tl.where(nonzero_mask, out_offset * ndim + dim, 0)
        tl.store(out + safe_offset, remainder, mask=nonzero_mask)


@libentry()
@triton.jit(do_not_specialize=["n_elements"])
def _nonzero_block_count_kernel(inp, counts, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    off = pid * BLOCK + tl.arange(0, BLOCK)
    mask = off < n_elements
    v = tl.load(inp + off, mask=mask, other=0)
    nz = mask & (v != 0)
    c = tl.sum(nz.to(tl.int32), axis=0)
    tl.store(counts + pid, c)


@libentry()
@triton.jit(do_not_specialize=["num_blocks"])
def _nonzero_block_scan_kernel(counts, offsets, num_blocks, BLOCK: tl.constexpr):
    lanes = tl.arange(0, BLOCK)
    mask = lanes < num_blocks
    c = tl.load(counts + lanes, mask=mask, other=0)
    off = tl.cumsum(c, axis=0)
    tl.store(offsets + lanes, off, mask=mask)


@libentry()
@triton.jit(do_not_specialize=["n_elements", "n_cols"])
def _nonzero_compact_2d_kernel(
    inp,
    counts,
    block_ends,
    out_i32,
    n_elements,
    n_cols,
    BLOCK: tl.constexpr,
    LOG_BLOCK: tl.constexpr,
    OUT_BLK: tl.constexpr,
):
    pid = tl.program_id(0)
    cnt = tl.load(counts + pid)
    if cnt > 0:
        base_out = tl.load(block_ends + pid) - cnt
        lanes = tl.arange(0, BLOCK)
        off = pid * BLOCK + lanes
        mask = off < n_elements
        v = tl.load(inp + off, mask=mask, other=0)
        nz = (mask & (v != 0)).to(tl.int32)
        pos = tl.cumsum(nz, axis=0)
        out_ar = tl.arange(0, OUT_BLK)
        store_ar = tl.arange(0, 2 * OUT_BLK)
        block_base = pid * BLOCK
        for out_start in range(0, cnt, OUT_BLK):
            target = out_start + out_ar + 1
            lo = tl.zeros((OUT_BLK,), dtype=tl.int32)
            for bit in tl.static_range(LOG_BLOCK - 1, -1, -1):
                step = 1 << bit
                mid = lo + step
                val = tl.gather(pos, mid - 1, axis=0)
                lo = tl.where(val < target, mid, lo)
            flat = block_base + lo
            r = flat // n_cols
            c = flat % n_cols
            rc = tl.join(r, c).reshape((2 * OUT_BLK,))
            rem = tl.minimum(cnt - out_start, OUT_BLK)
            tl.store(
                out_i32 + (base_out + out_start) * 2 + store_ar,
                rc,
                mask=store_ar < rem * 2,
            )


@libentry()
@triton.jit(do_not_specialize=["n_elements"])
def _nonzero_compact_1d_kernel(
    inp,
    counts,
    block_ends,
    out_i32,
    n_elements,
    BLOCK: tl.constexpr,
    LOG_BLOCK: tl.constexpr,
    OUT_BLK: tl.constexpr,
):
    pid = tl.program_id(0)
    cnt = tl.load(counts + pid)
    if cnt > 0:
        base_out = tl.load(block_ends + pid) - cnt
        lanes = tl.arange(0, BLOCK)
        off = pid * BLOCK + lanes
        mask = off < n_elements
        v = tl.load(inp + off, mask=mask, other=0)
        nz = (mask & (v != 0)).to(tl.int32)
        pos = tl.cumsum(nz, axis=0)
        out_ar = tl.arange(0, OUT_BLK)
        block_base = pid * BLOCK
        for out_start in range(0, cnt, OUT_BLK):
            target = out_start + out_ar + 1
            lo = tl.zeros((OUT_BLK,), dtype=tl.int32)
            for bit in tl.static_range(LOG_BLOCK - 1, -1, -1):
                step = 1 << bit
                mid = lo + step
                val = tl.gather(pos, mid - 1, axis=0)
                lo = tl.where(val < target, mid, lo)
            flat = block_base + lo
            rem = tl.minimum(cnt - out_start, OUT_BLK)
            tl.store(
                out_i32 + base_out + out_start + out_ar,
                flat,
                mask=out_ar < rem,
            )


def nonzero(inp, *, as_tuple=False):
    logger.debug("GEMS_EVAS NONZERO")

    # PyTorch treats a scalar as a one-element vector for as_tuple=True.
    if as_tuple and inp.ndim == 0:
        inp = inp.reshape(1)
    inp_ndim = inp.ndim

    inp = inp.contiguous()
    n_elements = inp.numel()

    if n_elements == 0:
        out = torch.empty((0, inp_ndim), dtype=torch.int64, device=inp.device)
        return torch.unbind(out, dim=1) if as_tuple else out

    # Fast 2-pass in-MM binary-search compaction for 1D/2D non-int64 tensors.
    if (
        inp_ndim in (1, 2)
        and inp.dtype != torch.int64
        and n_elements < 2**31
        and inp.storage_offset() == 0
    ):
        block = 1024 if n_elements >= 4096 else 256
        log_block = 10 if block == 1024 else 8
        out_blk = 256 if block == 1024 else 64
        num_blocks = triton.cdiv(n_elements, block)
        counts = torch.empty((num_blocks,), dtype=torch.int32, device=inp.device)
        with torch_device_fn.device(inp.device):
            _nonzero_block_count_kernel[(num_blocks,)](
                inp, counts, n_elements, BLOCK=block, num_warps=1, num_stages=1
            )
            if num_blocks <= 4096:
                block_ends = torch.empty(
                    (num_blocks,), dtype=torch.int32, device=inp.device
                )
                scan_blk = max(64, triton.next_power_of_2(num_blocks))
                _nonzero_block_scan_kernel[(1,)](
                    counts,
                    block_ends,
                    num_blocks,
                    BLOCK=scan_blk,
                    num_warps=1,
                    num_stages=1,
                )
            else:
                block_ends = cumsum(counts, dim=0, dtype=torch.int32)
            total_nnz = int(block_ends[num_blocks - 1].item())
            if total_nnz == 0:
                out = torch.empty((0, inp_ndim), dtype=torch.int64, device=inp.device)
                return torch.unbind(out, dim=1) if as_tuple else out
            out_i32 = torch.empty(
                (total_nnz, inp_ndim), dtype=torch.int32, device=inp.device
            )
            if inp_ndim == 2:
                _nonzero_compact_2d_kernel[(num_blocks,)](
                    inp,
                    counts,
                    block_ends,
                    out_i32,
                    n_elements,
                    inp.shape[1],
                    BLOCK=block,
                    LOG_BLOCK=log_block,
                    OUT_BLK=out_blk,
                    num_warps=1,
                    num_stages=1,
                )
            else:
                _nonzero_compact_1d_kernel[(num_blocks,)](
                    inp,
                    counts,
                    block_ends,
                    out_i32,
                    n_elements,
                    BLOCK=block,
                    LOG_BLOCK=log_block,
                    OUT_BLK=out_blk,
                    num_warps=1,
                    num_stages=1,
                )
        out = out_i32.to(torch.int64)
        return torch.unbind(out, dim=1) if as_tuple else out

    # Allocate the flat mask directly. A flatten below Autograd can lose the
    # base of singleton split allocations, whose unzip API is unsupported.
    shape = (n_elements,)
    inp_bool = torch.empty(shape, dtype=torch.bool, device=inp.device)
    if inp.dtype == torch.int64:
        words = [
            StridedBuffer(inp, shape=shape, strides=(2,), dtype=torch.int32, offset=i)
            for i in (0, 1)
        ]
        _launch(_is_nonzero_int64, words, (), [_buffer(inp_bool, shape)], shape)
    else:
        source = StridedBuffer(inp, shape=shape, strides=(1,))
        _launch(_is_nonzero, [source], (), [_buffer(inp_bool, shape)], shape)

    # This helper is also called directly by index_put, outside use_gems().
    prefix_sum = cumsum(inp_bool, dim=0, dtype=torch.int32)

    num_nonzeros = n_elements
    out = torch.empty(num_nonzeros, inp_ndim, dtype=torch.int32, device=inp.device)

    block_size = 1024
    grid = (triton.cdiv(n_elements, block_size),)
    if inp_ndim:
        with torch_device_fn.device(inp.device):
            nonzero_kernel[grid](
                inp_bool,
                prefix_sum,
                out,
                n_elements,
                tuple(inp.shape),
                inp_ndim,
                BLOCK_SIZE=block_size,
                num_warps=1,
                num_stages=1,
            )

    num_nonzeros = prefix_sum[n_elements - 1].item()
    out = out[0:num_nonzeros].to(torch.int64)

    if as_tuple:
        return torch.unbind(out, dim=1)
    else:
        return out


def nonzero_numpy(inp):
    # Keep the backend's i32 index kernel and widen the completed result.
    # The generic wrapper imports the generic i64 kernel directly.
    logger.debug("GEMS_EVAS NONZERO_NUMPY")
    return list(nonzero(inp, as_tuple=True))
