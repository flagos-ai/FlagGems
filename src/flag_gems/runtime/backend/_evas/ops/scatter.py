"""Output-owned scatter tiles for EVAS, without cross-program atomics."""

import logging
import math

import torch
import triton
import triton.language as tl

from flag_gems.utils import libentry
from flag_gems.utils.shape_utils import MemOverlap, has_internal_overlapping

from ..utils.indices import checked_indices
from .gather import _word_buffer

logger = logging.getLogger(__name__)


@triton.jit
def _multiply(a, b):
    return a * b


@triton.jit
def _isnan(value):
    bits = value.to(tl.int32, bitcast=True)
    return ((bits & 0x7F800000) == 0x7F800000) & ((bits & 0x7FFFFF) != 0)


@libentry()
@triton.jit
def _scatter_kernel(
    out,
    index,
    src,
    shape: tl.constexpr,
    index_strides: tl.constexpr,
    source_strides: tl.constexpr,
    output_strides: tl.constexpr,
    dim: tl.constexpr,
    width: tl.constexpr,
    REDUCE: tl.constexpr,
    INCLUDE_SELF: tl.constexpr,
    WORDS: tl.constexpr,
    BLOCK_OUTPUT: tl.constexpr,
    BLOCK_INDEX: tl.constexpr,
):
    remaining = tl.program_id(0)
    index_base = tl.full((), 0, tl.int32)
    source_base = tl.full((), 0, tl.int32)
    output_base = tl.full((), 0, tl.int32)
    for axis in tl.static_range(len(shape) - 1, -1, -1):
        if axis != dim:
            coord = remaining % shape[axis]
            remaining = remaining // shape[axis]
            index_base += coord * index_strides[axis]
            source_base += coord * source_strides[axis]
            output_base += coord * output_strides[axis]

    columns = tl.program_id(1) * BLOCK_OUTPUT + tl.arange(0, BLOCK_OUTPUT)
    valid_output = columns < width
    output_offsets = (
        output_base + tl.where(valid_output, columns, 0) * output_strides[dim]
    )
    counts = tl.zeros((BLOCK_OUTPUT,), tl.int32)
    if REDUCE == "copy":
        last = tl.full((BLOCK_OUTPUT,), -1, tl.int32)
    else:
        if REDUCE == "prod":
            accumulator = tl.full((BLOCK_OUTPUT,), 1, tl.float32)
        elif REDUCE == "amax":
            accumulator = tl.full((BLOCK_OUTPUT,), float("-inf"), tl.float32)
        elif REDUCE == "amin":
            accumulator = tl.full((BLOCK_OUTPUT,), float("inf"), tl.float32)
        else:
            accumulator = tl.zeros((BLOCK_OUTPUT,), tl.float32)
        nan_seen = tl.full((BLOCK_OUTPUT,), False, tl.int1)

    for start in range(triton.cdiv(shape[dim], BLOCK_INDEX)):
        lanes = tl.arange(0, BLOCK_INDEX)
        positions = start * BLOCK_INDEX + lanes
        valid_index = positions < shape[dim]
        safe_positions = tl.minimum(positions, shape[dim] - 1)
        indices = tl.load(
            index + index_base + safe_positions * index_strides[dim],
            valid_index,
            other=-1,
        )
        matches = (
            valid_index[:, None]
            & valid_output[None, :]
            & (indices[:, None] == columns[None, :])
        )
        if REDUCE == "copy":
            selected_lane = tl.max(tl.where(matches, lanes[:, None], -1), axis=0)
            last = tl.where(
                selected_lane >= 0, start * BLOCK_INDEX + selected_lane, last
            )
        else:
            values = tl.load(
                src + source_base + safe_positions * source_strides[dim],
                valid_index,
                other=0,
            ).to(tl.float32)
            counts += tl.sum(matches.to(tl.int32), axis=0)
            nan_seen |= (
                tl.sum((matches & _isnan(values[:, None])).to(tl.int32), axis=0) != 0
            )
            if REDUCE == "prod":
                accumulator *= tl.reduce(
                    tl.where(matches, values[:, None], 1.0), 0, _multiply
                )
            elif REDUCE == "amax":
                accumulator = tl.maximum(
                    accumulator,
                    tl.max(tl.where(matches, values[:, None], float("-inf")), axis=0),
                )
            elif REDUCE == "amin":
                accumulator = tl.minimum(
                    accumulator,
                    tl.min(tl.where(matches, values[:, None], float("inf")), axis=0),
                )
            else:
                accumulator += tl.sum(tl.where(matches, values[:, None], 0.0), axis=0)

    if REDUCE == "copy":
        hit = last >= 0
        source_offsets = source_base + tl.where(hit, last, 0) * source_strides[dim]
        for word in tl.static_range(WORDS):
            old = tl.load(out + output_offsets * WORDS + word, valid_output, other=0)
            value = tl.load(
                src + source_offsets * WORDS + word, valid_output & hit, other=0
            )
            tl.store(
                out + output_offsets * WORDS + word,
                tl.where(hit, value, old),
                valid_output,
            )
    else:
        old = tl.load(out + output_offsets, valid_output, other=0).to(tl.float32)
        if INCLUDE_SELF:
            if REDUCE == "prod":
                accumulator *= old
            elif REDUCE == "amax":
                accumulator = tl.maximum(accumulator, old)
            elif REDUCE == "amin":
                accumulator = tl.minimum(accumulator, old)
            else:
                accumulator += old
            nan_seen |= _isnan(old)
        if REDUCE == "mean":
            accumulator /= tl.maximum(counts + int(INCLUDE_SELF), 1).to(tl.float32)
        accumulator = tl.where(nan_seen, float("nan"), accumulator)
        result = tl.where(counts > 0, accumulator, old)
        tl.store(out + output_offsets, result, valid_output)


@libentry()
@triton.jit(do_not_specialize=["M", "N", "K", "src_row_stride"])
def _scatter_last_dim_copy_kernel(
    inp,
    out,
    index,
    src,
    M,
    N,
    K,
    src_row_stride,
    INPLACE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    base_m = pid * BLOCK_M
    for i in range(BLOCK_M):
        m = base_m + i
        if m < M:
            out_row = m * N
            if not INPLACE:
                for col_start in range(0, N, BLOCK_N):
                    cols = col_start + tl.arange(0, BLOCK_N)
                    valid_n = cols < N
                    v = tl.load(inp + out_row + cols, mask=valid_n, other=0)
                    tl.store(out + out_row + cols, v, mask=valid_n)
            idx_row = m * K
            src_row = m * src_row_stride
            for k_start in range(0, K, BLOCK_K):
                ks = k_start + tl.arange(0, BLOCK_K)
                valid_k = ks < K
                dst_cols = tl.load(index + idx_row + ks, mask=valid_k, other=0)
                val = tl.load(src + src_row + ks, mask=valid_k, other=0)
                dst_off = tl.where(valid_k, out_row + dst_cols, 0)
                tl.store(out + dst_off, val, mask=valid_k)


def _select_scatter_block_m(rows: int) -> int:
    if rows >= 2048:
        return 32
    if rows >= 512:
        return 16
    if rows >= 128:
        return 4
    return 1


def _scatter(inp, dim, index, src, reduce, include_self, inplace):
    rank = max(inp.ndim, 1)
    if not -rank <= dim < rank:
        raise IndexError("scatter dimension out of range")
    dim %= rank
    if not isinstance(src, torch.Tensor):
        src = torch.full(index.shape, src, dtype=inp.dtype, device=inp.device)
    if rank != max(index.ndim, 1) or rank != max(src.ndim, 1):
        raise RuntimeError("scatter input, source and index must have the same rank")
    if inp.dtype != src.dtype or inp.device != src.device or inp.device != index.device:
        raise RuntimeError(
            "scatter input, source and index must have matching devices and data dtypes"
        )
    input_shape = tuple(inp.shape) or (1,)
    source_shape = tuple(src.shape) or (1,)
    shape = tuple(index.shape) or (1,)
    for axis in range(rank):
        if shape[axis] > source_shape[axis] or (
            axis != dim and shape[axis] > input_shape[axis]
        ):
            raise RuntimeError("scatter index size exceeds source or input size")
    if reduce != "copy" and inp.dtype not in (
        torch.float16,
        torch.bfloat16,
        torch.float32,
    ):
        raise NotImplementedError(
            "EVAS scatter reductions support float16, bfloat16 and float32"
        )
    if inplace:
        if has_internal_overlapping(inp) == MemOverlap.Yes:
            raise RuntimeError("scatter output has internal overlap")
        if torch._C._overlaps(inp, src):
            raise RuntimeError("scatter source and output overlap")
    index = checked_indices(index, input_shape[dim], "scatter")
    words = max(inp.element_size() // 4, 1) if reduce == "copy" else 1
    if (
        reduce == "copy"
        and dim == rank - 1
        and words == 1
        and index.numel() > 0
        and inp.is_contiguous()
        and src.is_contiguous()
        and index.is_contiguous()
        and inp.storage_offset() == 0
        and src.storage_offset() == 0
        and index.storage_offset() == 0
        and shape[:-1] == input_shape[:-1]
        and shape[:-1] == source_shape[:-1]
        and inp.numel() <= 2**31 - 1
        and src.numel() <= 2**31 - 1
        and index.numel() <= 2**31 - 1
    ):
        out = inp if inplace else torch.empty_like(inp)
        M = math.prod(shape[:-1])
        N = input_shape[-1]
        K = shape[-1]
        src_row_stride = source_shape[-1]
        block_m = _select_scatter_block_m(M)
        block_n = min(8192, max(64, triton.next_power_of_2(N)))
        block_k = min(2048, max(64, triton.next_power_of_2(K)))
        _scatter_last_dim_copy_kernel[(triton.cdiv(M, block_m),)](
            inp,
            out,
            index,
            src,
            M,
            N,
            K,
            src_row_stride,
            INPLACE=inplace,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            num_warps=1,
            num_stages=1,
        )
        return out
    out = inp if inplace else inp.clone()
    if index.numel():
        _scatter_kernel[
            (
                math.prod(shape[:dim] + shape[dim + 1 :]),
                triton.cdiv(input_shape[dim], 32),
            )
        ](
            _word_buffer(out, words) if reduce == "copy" else out,
            index,
            _word_buffer(src, words) if reduce == "copy" else src,
            shape,
            tuple(index.stride()) or (1,),
            tuple(src.stride()) or (1,),
            tuple(out.stride()) or (1,),
            dim,
            input_shape[dim],
            REDUCE=reduce,
            INCLUDE_SELF=include_self,
            WORDS=words,
            BLOCK_OUTPUT=32,
            BLOCK_INDEX=32,
            num_warps=1,
        )
    return out


def scatter(inp, dim, index, src, reduce=None):
    logger.debug("GEMS_EVAS SCATTER")
    mode = {None: "copy", "add": "sum", "multiply": "prod"}.get(reduce)
    if mode is None:
        raise RuntimeError("scatter reduce must be add or multiply")
    return _scatter(inp, dim, index, src, mode, True, False)


def scatter_(inp, dim, index, src, reduce=None):
    logger.debug("GEMS_EVAS SCATTER_")
    mode = {None: "copy", "add": "sum", "multiply": "prod"}.get(reduce)
    if mode is None:
        raise RuntimeError("scatter reduce must be add or multiply")
    return _scatter(inp, dim, index, src, mode, True, True)


def scatter_add_(inp, dim, index, src):
    logger.debug("GEMS_EVAS SCATTER_ADD_")
    return _scatter(inp, dim, index, src, "sum", True, True)


def scatter_reduce(inp, dim, index, src, reduce, *, include_self=True):
    logger.debug("GEMS_EVAS SCATTER_REDUCE")
    assert inp.ndim <= 5, "scatter_reduce supports up to 5D tensors"
    if reduce not in ("sum", "prod", "mean", "amax", "amin"):
        raise RuntimeError(
            "scatter_reduce reduce must be sum, prod, mean, amax or amin"
        )
    return _scatter(inp, dim, index, src, reduce, include_self, False)


def scatter_reduce_(inp, dim, index, src, reduce, *, include_self=True):
    logger.debug("GEMS_EVAS SCATTER_REDUCE_")
    assert inp.ndim <= 5, "scatter_reduce supports up to 5D tensors"
    if reduce not in ("sum", "prod", "mean", "amax", "amin"):
        raise RuntimeError(
            "scatter_reduce reduce must be sum, prod, mean, amax or amin"
        )
    return _scatter(inp, dim, index, src, reduce, include_self, True)


def scatter_reduce_out(inp, dim, index, src, reduce, *, include_self=True, out=None):
    logger.debug("GEMS_EVAS SCATTER_REDUCE_OUT")
    result = scatter_reduce(inp, dim, index, src, reduce, include_self=include_self)
    if out is None:
        return result
    if out.dtype != inp.dtype or out.device != inp.device:
        raise RuntimeError("scatter_reduce out must have the input dtype and device")
    if out.shape != inp.shape:
        out.resize_(inp.shape)
    out.copy_(result)
    return out
