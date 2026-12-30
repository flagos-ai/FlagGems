"""EVAS index selection with validated indices and complete storage copies."""

import logging
import math

import torch
import triton
import triton.language as tl

from flag_gems.utils import libentry

from ..utils.indices import checked_indices
from .embedding import (
    _embedding_shard_kernel,
    _select_embedding_block_m,
    _try_unzip_row_shards,
)
from .gather import _word_buffer

logger = logging.getLogger(__name__)


@libentry()
@triton.jit(do_not_specialize=["idx_len", "stride_dim", "inner"])
def _index_select_row_kernel(
    inp,
    out,
    index,
    idx_len,
    stride_dim,
    inner,
    WORDS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK: tl.constexpr,
):
    blocks = tl.cdiv(inner, BLOCK)
    pid = tl.program_id(0)
    m_blk = pid // blocks
    col_blk = pid % blocks
    cols = col_blk * BLOCK + tl.arange(0, BLOCK)
    valid = cols < inner
    base = m_blk * BLOCK_M
    for i in range(BLOCK_M):
        row_out = base + i
        if row_out < idx_len:
            sel = tl.load(index + row_out).to(tl.int32)
            src_base = sel * stride_dim
            dst_base = row_out * inner
            for word in tl.static_range(WORDS):
                val = tl.load(
                    inp + (src_base + cols) * WORDS + word, mask=valid, other=0
                )
                tl.store(out + (dst_base + cols) * WORDS + word, val, mask=valid)


@libentry()
@triton.jit(do_not_specialize=["dim_size", "idx_len", "inner", "numel"])
def _index_select_contig_kernel(
    inp,
    out,
    index,
    dim_size,
    idx_len,
    inner,
    numel,
    WORDS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = offsets < numel
    safe_off = tl.where(valid, offsets, 0)
    in_idx = safe_off % inner
    tmp = safe_off // inner
    i_idx = tmp % idx_len
    o_idx = tmp // idx_len
    sel = tl.load(index + i_idx, mask=valid, other=0).to(tl.int32)
    source = tl.where(valid, (o_idx * dim_size + sel) * inner + in_idx, 0)
    for word in tl.static_range(WORDS):
        val = tl.load(inp + source * WORDS + word, mask=valid, other=0)
        tl.store(out + safe_off * WORDS + word, val, mask=valid)


@libentry()
@triton.jit
def index_select_kernel(
    inp,
    out,
    index,
    shape: tl.constexpr,
    strides: tl.constexpr,
    dim: tl.constexpr,
    numel: tl.constexpr,
    WORDS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = offsets < numel
    remaining = offsets
    source = tl.full((BLOCK,), 0, tl.int32)
    index_offset = tl.full((BLOCK,), 0, tl.int32)
    for axis in tl.static_range(len(shape) - 1, -1, -1):
        coord = remaining % shape[axis]
        remaining = remaining // shape[axis]
        if axis == dim:
            index_offset = coord
        else:
            source += coord * strides[axis]
    selected = tl.load(index + tl.where(valid, index_offset, 0), valid, other=0)
    source = tl.where(valid, source + selected * strides[dim], 0)
    for word in tl.static_range(WORDS):
        value = tl.load(inp + source * WORDS + word, valid, other=0)
        tl.store(out + offsets * WORDS + word, value, valid)


def launch_contiguous_index_select(inp, dim, index, out):
    """Runtime-shape index_select fast path avoiding per-shape Triton recompilation."""
    words = max(inp.element_size() // 4, 1)
    dim_size = inp.shape[dim] if inp.ndim > 0 else 1
    outer = math.prod(inp.shape[:dim]) if inp.ndim > 0 else 1
    inner = math.prod(inp.shape[dim + 1 :]) if inp.ndim > 0 else 1
    idx_len = index.numel()
    limit = 2**31 - 1
    if (
        out.numel() == 0
        or inp.storage_offset() != 0
        or not inp.is_contiguous()
        or not index.is_contiguous()
        or inp.numel() * words > limit
        or out.numel() * words > limit
    ):
        return False
    idx_flat = index.reshape(-1)
    if outer == 1 and inp.ndim == 2:
        shards = _try_unzip_row_shards(inp)
        if shards is not None:
            w0, w1 = shards
            total_cols = inp.shape[1] * words
            block = min(8192, max(64, triton.next_power_of_2(total_cols)))
            block_m = _select_embedding_block_m(idx_len)
            if idx_flat.split_dim() != -1:
                idx_local = torch.ops.lpu.empty_with_format(
                    (idx_len,),
                    dtype=idx_flat.dtype,
                    device=idx_flat.device,
                    split_dim=None,
                    die_affinity=0,
                )
                idx_local.copy_(idx_flat)
            else:
                idx_local = idx_flat
            out_local = torch.ops.lpu.empty_with_format(
                (idx_len, inp.shape[1]),
                dtype=inp.dtype,
                device=inp.device,
                split_dim=None,
                die_affinity=0,
            )
            grid = (triton.cdiv(idx_len, block_m) * triton.cdiv(total_cols, block),)
            split_rows = int(w0.shape[0])
            total_rows = int(inp.shape[0])
            out_buf = _word_buffer(out_local, words)
            _embedding_shard_kernel[grid](
                _word_buffer(w0, words),
                idx_local,
                out_buf,
                idx_len,
                0,
                split_rows,
                total_cols,
                BLOCK_M=block_m,
                BLOCK=block,
                num_warps=1,
                num_stages=1,
            )
            _embedding_shard_kernel[grid](
                _word_buffer(w1, words),
                idx_local,
                out_buf,
                idx_len,
                split_rows,
                total_rows,
                total_cols,
                BLOCK_M=block_m,
                BLOCK=block,
                num_warps=1,
                num_stages=1,
            )
            out.copy_(out_local)
            return True
    if outer == 1 and inner >= 32:
        block = min(8192, max(256, triton.next_power_of_2(inner)))
        if idx_len >= 1024:
            block_m = 64
        elif idx_len >= 256:
            block_m = 16
        elif idx_len >= 64:
            block_m = 4
        else:
            block_m = 1
        _index_select_row_kernel[
            (triton.cdiv(idx_len, block_m) * triton.cdiv(inner, block),)
        ](
            _word_buffer(inp, words),
            _word_buffer(out, words),
            idx_flat,
            idx_len,
            inner,
            inner,
            WORDS=words,
            BLOCK_M=block_m,
            BLOCK=block,
            num_warps=1,
            num_stages=1,
        )
        return True
    _index_select_contig_kernel[(triton.cdiv(out.numel(), 512),)](
        _word_buffer(inp, words),
        _word_buffer(out, words),
        idx_flat,
        dim_size,
        idx_len,
        inner,
        out.numel(),
        WORDS=words,
        BLOCK=512,
        num_warps=1,
        num_stages=1,
    )
    return True


def index_select(inp, dim, index):
    logger.debug("GEMS_EVAS INDEX_SELECT")
    rank = max(inp.ndim, 1)
    if not -rank <= dim < rank:
        raise IndexError("index_select dimension out of range")
    if index.ndim > 1:
        raise IndexError("index_select index must be a scalar or a vector")
    if inp.device != index.device:
        raise RuntimeError("index_select input and indices must be on the same device")
    dim %= rank
    shape = list(inp.shape) or [1]
    index = checked_indices(index, shape[dim], "index_select")
    shape[dim] = index.numel()
    if inp.ndim == 0 and index.numel() != 1:
        raise RuntimeError("index_select index to scalar can have only one value")
    out = torch.empty(
        tuple(shape) if inp.ndim else (), dtype=inp.dtype, device=inp.device
    )
    if out.numel():
        if launch_contiguous_index_select(inp, dim, index, out):
            return out
        words = max(inp.element_size() // 4, 1)
        index_select_kernel[(triton.cdiv(out.numel(), 512),)](
            _word_buffer(inp, words),
            _word_buffer(out, words),
            index,
            tuple(shape),
            tuple(inp.stride()) or (1,),
            dim,
            out.numel(),
            WORDS=words,
            BLOCK=512,
            num_warps=1,
        )
    return out
