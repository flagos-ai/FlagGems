"""EVAS median selection with stable radix ordering and exact value words."""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.ops.median import (
    MedianResult,
    _anonymous,
    _canonical_dim,
    _copy_out,
    _empty_result_value,
    _has_names,
    _kept_names,
    _name_to_dim,
    _raise_dim_dtype,
)
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils.tensor_wrapper import StridedBuffer

from .sort import sort_stable as _sort

logger = logging.getLogger(__name__)


@triton.jit
def _f64_key(low, high):
    low, high = low.to(tl.uint32), high.to(tl.uint32)
    nan = ((high & 0x7FF00000) == 0x7FF00000) & (((high & 0xFFFFF) | low) != 0)
    zero = ((high & 0x7FFFFFFF) | low) == 0
    low, high = tl.where(zero, 0, low).to(tl.uint32), tl.where(zero, 0, high).to(
        tl.uint32
    )
    negative = (high >> 31) != 0
    key_low = tl.where(negative, ~low, low)
    key_high = tl.where(negative, ~high ^ 0x80000000, high)
    # Signed Int64 ordering: NaNs follow every finite value and infinity.
    return tl.where(nan, 0xFFFFFFFF, key_low), tl.where(nan, 0x7FFFFFFF, key_high)


@libentry()
@triton.jit
def _pack_f64(source, keys, N: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = i < N
    low = tl.load(source + 2 * i, valid, other=0)
    high = tl.load(source + 2 * i + 1, valid, other=0)
    low, high = _f64_key(low, high)
    tl.store(keys + 2 * i, low, valid)
    tl.store(keys + 2 * i + 1, high, valid)


@libentry()
@triton.jit
def _match_chunks(
    source,
    ordered,
    partial,
    WIDTH: tl.constexpr,
    PARTS: tl.constexpr,
    WIDE: tl.constexpr,
    F64: tl.constexpr,
    FLOAT: tl.constexpr,
    BOOL: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row, part = tl.program_id(0), tl.program_id(1)
    column = part * BLOCK + tl.arange(0, BLOCK)
    valid = column < WIDTH
    rank: tl.constexpr = (WIDTH - 1) // 2
    if WIDE:
        target = row * WIDTH + rank
        low = tl.load(source + 2 * (row * WIDTH + column), valid, other=0).to(tl.uint32)
        high = tl.load(source + 2 * (row * WIDTH + column) + 1, valid, other=0).to(
            tl.uint32
        )
        target_low = tl.load(ordered + 2 * target).to(tl.uint32)
        target_high = tl.load(ordered + 2 * target + 1).to(tl.uint32)
        if F64:
            last = row * WIDTH + WIDTH - 1
            last_low = tl.load(ordered + 2 * last).to(tl.uint32)
            last_high = tl.load(ordered + 2 * last + 1).to(tl.uint32)
            has_nan = ((last_low ^ 0xFFFFFFFF) | (last_high ^ 0x7FFFFFFF)) == 0
            target_low = tl.where(has_nan, last_low, target_low)
            target_high = tl.where(has_nan, last_high, target_high)
            low, high = _f64_key(low, high)
        match = ((low ^ target_low) | (high ^ target_high)) == 0
    else:
        value = tl.load(source + row * WIDTH + column, valid, other=0)
        target = tl.load(ordered + row * WIDTH + rank)
        if FLOAT:
            # Explicit conversion also makes BF16 interpretation unambiguous.
            value, target = value.to(tl.float32), target.to(tl.float32)
            last = tl.load(ordered + row * WIDTH + WIDTH - 1).to(tl.float32)
            has_nan = (last != last).to(tl.int32)
            nan_mask = (value != value).to(tl.int32)
            equal = (value == target).to(tl.int32)
            match = ((has_nan & nan_mask) | ((has_nan ^ 1) & equal)) != 0
        elif BOOL:
            match = (value.to(tl.int32) != 0) == (target.to(tl.int32) != 0)
        else:
            match = (value.to(tl.int32) ^ target.to(tl.int32)) == 0
    first = tl.min(tl.where(valid & match, column, WIDTH), axis=0)
    tl.store(partial + row * PARTS + part, first)


@libentry()
@triton.jit
def _reduce_first(
    source, out, N: tl.constexpr, PARTS: tl.constexpr, BLOCK: tl.constexpr
):
    row, part = tl.program_id(0), tl.program_id(1)
    i = part * BLOCK + tl.arange(0, BLOCK)
    value = tl.load(source + row * N + i, i < N, other=2147483647)
    tl.store(out + row * PARTS + part, tl.min(value, 0))


@libentry()
@triton.jit
def _copy_selected(
    source,
    selected,
    values,
    indices,
    ROWS: tl.constexpr,
    WIDTH: tl.constexpr,
    FACTOR: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = i < ROWS
    column = tl.load(selected + i, valid, other=0)
    value = tl.load(source + (i * WIDTH + column) * FACTOR, valid, other=0)
    tl.store(values + i * FACTOR, value, valid)
    if FACTOR == 2:
        high = tl.load(source + (i * WIDTH + column) * FACTOR + 1, valid, other=0)
        tl.store(values + i * FACTOR + 1, high, valid)
    # All search metadata is Int32; only the public index storage is Int64.
    tl.store(indices + 2 * i, column, valid)
    tl.store(indices + 2 * i + 1, tl.full((BLOCK,), 0, tl.int32), valid)


def _words(tensor):
    word = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int32}[
        tensor.element_size()
    ]
    factor = max(tensor.element_size() // 4, 1)
    return StridedBuffer(
        tensor, shape=(factor * tensor.numel(),), strides=(1,), dtype=word
    )


def _rows(row_data, output_shape):
    width = row_data.shape[-1]
    rows = row_data.numel() // width
    # Preserve the public output allocation geometry, including replicated
    # singleton axes. The ordinary buffer bridge owns all physical staging.
    values = torch.empty(output_shape, dtype=row_data.dtype, device=row_data.device)
    indices = torch.empty(output_shape, dtype=torch.int64, device=row_data.device)
    if not rows:
        return values, indices
    if 2 * row_data.numel() > 2147483647:
        raise OverflowError("EVAS median word offsets exceed int32")
    row_data = row_data.reshape(rows, width).contiguous()
    f64 = row_data.dtype == torch.float64
    wide = row_data.dtype in (torch.int64, torch.float64)
    with torch_device_fn.device(row_data.device):
        sortable = row_data
        if f64:
            sortable = torch.empty(
                row_data.shape, dtype=torch.int64, device=row_data.device
            )
            _pack_f64[(triton.cdiv(row_data.numel(), 256),)](
                _words(row_data), _words(sortable), row_data.numel(), 256
            )
        ordered, _ = _sort(sortable, stable=True, dim=-1)
        parts = triton.cdiv(width, 512)
        partial = torch.empty((rows, parts), dtype=torch.int32, device=row_data.device)
        _match_chunks[(rows, parts)](
            _words(row_data) if wide else row_data,
            _words(ordered) if wide else ordered,
            partial,
            width,
            parts,
            wide,
            f64,
            row_data.dtype.is_floating_point,
            row_data.dtype == torch.bool,
            512,
        )
        while parts > 1:
            count = triton.cdiv(parts, 512)
            reduced = torch.empty(
                (rows, count), dtype=torch.int32, device=row_data.device
            )
            _reduce_first[(rows, count)](partial, reduced, parts, count, 512)
            partial, parts = reduced, count
        _copy_selected[(triton.cdiv(rows, 256),)](
            _words(row_data),
            partial,
            _words(values),
            _words(indices),
            rows,
            width,
            max(row_data.element_size() // 4, 1),
            256,
        )
    return values, indices


def median(inp):
    logger.debug("GEMS_EVAS MEDIAN")
    inp = _anonymous(inp)
    if inp.numel() == 0:
        # The empty-input result is a dtype-specific constant, not host data
        # evaluation. This also handles the native SDK's missing FP64 fill.
        return _empty_result_value(torch.empty((0,), dtype=inp.dtype, device="cpu")).to(
            inp.device
        )
    if inp.dtype.is_complex:
        raise RuntimeError("Sort does not support complex dtypes on CPU")
    values, _ = _rows(inp.contiguous().reshape(1, -1), ())
    return values


def median_out(inp, *, out):
    logger.debug("GEMS_EVAS MEDIAN_OUT")
    return _copy_out(median(inp), out, "out")


def median_dim(inp, dim=0, keepdim=False):
    logger.debug("GEMS_EVAS MEDIAN_DIM")
    if isinstance(dim, str):
        dim = _name_to_dim(inp, dim)
    dim = _canonical_dim(inp.ndim, dim)
    names = inp.names if _has_names(inp) else None
    work = _anonymous(inp)
    if work.ndim == 0:
        if work.dtype.is_complex:
            _raise_dim_dtype(work.dtype)
        return MedianResult(*_rows(work.reshape(1, 1), ()))
    if work.shape[dim] == 0:
        raise IndexError(
            f"median(): Expected reduction dim {dim} to have non-zero size."
        )
    output_shape = list(work.shape)
    if keepdim:
        output_shape[dim] = 1
    else:
        del output_shape[dim]
    output_names = _kept_names(names, dim, keepdim)
    if work.numel() == 0:
        values = torch.empty(output_shape, dtype=work.dtype, device=work.device)
        indices = torch.empty(output_shape, dtype=torch.int64, device=work.device)
    else:
        if work.dtype.is_complex:
            _raise_dim_dtype(work.dtype)
        rows = torch.movedim(work, dim, -1).contiguous()
        values, indices = _rows(rows, output_shape)
    if output_names is not None:
        values, indices = values.refine_names(*output_names), indices.refine_names(
            *output_names
        )
    return MedianResult(values=values, indices=indices)


def median_dim_values(inp, dim=0, keepdim=False, *, values, indices):
    logger.debug("GEMS_EVAS MEDIAN_DIM_VALUES")
    result = median_dim(inp, dim=dim, keepdim=keepdim)
    _copy_out(result.values, values, "values")
    _copy_out(result.indices, indices, "indices")
    return MedianResult(values=values, indices=indices)
