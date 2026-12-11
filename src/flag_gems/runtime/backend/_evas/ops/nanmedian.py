"""EVAS NaN-ignoring median with exact value words and Int32 search metadata."""

import logging
import math

import torch
import triton
import triton.language as tl

from flag_gems.ops.nanmedian import NanMedian, _check_supported_dtype, _normalize_dim
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import dim_compress, libentry

from .median import _copy_selected, _f64_key, _pack_f64, _reduce_first
from .median import _rows as _median_rows
from .median import _words
from .median import median as _empty_flat_value
from .sort import sort_stable as _sort

logger = logging.getLogger(__name__)


@libentry()
@triton.jit
def _first_nan_chunks(
    ordered,
    partial,
    WIDTH: tl.constexpr,
    PARTS: tl.constexpr,
    F64: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row, part = tl.program_id(0), tl.program_id(1)
    column = part * BLOCK + tl.arange(0, BLOCK)
    valid = column < WIDTH
    if F64:
        low = tl.load(ordered + 2 * (row * WIDTH + column), valid, other=0).to(
            tl.uint32
        )
        high = tl.load(ordered + 2 * (row * WIDTH + column) + 1, valid, other=0).to(
            tl.uint32
        )
        nan = ((low ^ 0xFFFFFFFF) | (high ^ 0x7FFFFFFF)) == 0
    else:
        value = tl.load(ordered + row * WIDTH + column, valid, other=0).to(tl.float32)
        nan = value != value
    # Stable ordering puts all NaNs after numeric values, including +infinity.
    first = tl.min(tl.where(valid & nan, column, WIDTH), 0)
    tl.store(partial + row * PARTS + part, first)


@libentry()
@triton.jit
def _match_nanmedian_chunks(
    source,
    ordered,
    counts,
    partial,
    WIDTH: tl.constexpr,
    PARTS: tl.constexpr,
    F64: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row, part = tl.program_id(0), tl.program_id(1)
    column = part * BLOCK + tl.arange(0, BLOCK)
    valid = column < WIDTH
    count = tl.load(counts + row)
    rank = tl.maximum((count - 1) // 2, 0)
    target = row * WIDTH + rank
    if F64:
        low = tl.load(source + 2 * (row * WIDTH + column), valid, other=0).to(tl.uint32)
        high = tl.load(source + 2 * (row * WIDTH + column) + 1, valid, other=0).to(
            tl.uint32
        )
        low, high = _f64_key(low, high)
        target_low = tl.load(ordered + 2 * target).to(tl.uint32)
        target_high = tl.load(ordered + 2 * target + 1).to(tl.uint32)
        match = ((low ^ target_low) | (high ^ target_high)) == 0
    else:
        value = tl.load(source + row * WIDTH + column, valid, other=0).to(tl.float32)
        selected = tl.load(ordered + target).to(tl.float32)
        # Int32 predicates avoid unsupported tuple-reduction Bool conversions.
        target_nan = (selected != selected).to(tl.int32)
        nan_mask = (value != value).to(tl.int32)
        equal = (value == selected).to(tl.int32)
        match = ((target_nan & nan_mask) | ((target_nan ^ 1) & equal)) != 0
    first = tl.min(tl.where(valid & match, column, WIDTH), 0)
    tl.store(partial + row * PARTS + part, first)


def _fold_minimum(partial, rows):
    parts = partial.shape[-1]
    while parts > 1:
        count = triton.cdiv(parts, 512)
        reduced = torch.empty((rows, count), dtype=torch.int32, device=partial.device)
        _reduce_first[(rows, count)](partial, reduced, parts, count, 512)
        partial, parts = reduced, count
    return partial


def _nan_rows(row_data, output_shape):
    _check_supported_dtype(row_data)
    if row_data.dtype.is_complex:
        raise RuntimeError("nanmedian does not support complex dtypes")
    if not row_data.dtype.is_floating_point:
        # For integers, NaN-ignoring selection is ordinary median selection.
        return _median_rows(row_data, output_shape)
    width = row_data.shape[-1]
    rows = row_data.numel() // width
    values = torch.empty(output_shape, dtype=row_data.dtype, device=row_data.device)
    indices = torch.empty(output_shape, dtype=torch.int64, device=row_data.device)
    if not rows:
        return values, indices
    if 2 * row_data.numel() > 2147483647:
        raise OverflowError("EVAS nanmedian word offsets exceed int32")
    row_data = row_data.reshape(rows, width).contiguous()
    f64 = row_data.dtype == torch.float64
    with torch_device_fn.device(row_data.device):
        sortable = row_data
        if f64:
            sortable = torch.empty(
                row_data.shape, dtype=torch.int64, device=row_data.device
            )
            _pack_f64[(triton.cdiv(row_data.numel(), 256),)](
                _words(row_data),
                _words(sortable),
                row_data.numel(),
                256,
            )
        ordered, _ = _sort(sortable, stable=True, dim=-1)
        ordered_words = _words(ordered) if f64 else ordered
        parts = triton.cdiv(width, 512)
        first_nan = torch.empty(
            (rows, parts), dtype=torch.int32, device=row_data.device
        )
        _first_nan_chunks[(rows, parts)](
            ordered_words, first_nan, width, parts, f64, 512
        )
        counts = _fold_minimum(first_nan, rows)
        partial = torch.empty((rows, parts), dtype=torch.int32, device=row_data.device)
        _match_nanmedian_chunks[(rows, parts)](
            _words(row_data) if f64 else row_data,
            ordered_words,
            counts,
            partial,
            width,
            parts,
            f64,
            512,
        )
        selected = _fold_minimum(partial, rows)
        _copy_selected[(triton.cdiv(rows, 256),)](
            _words(row_data),
            selected,
            _words(values),
            _words(indices),
            rows,
            width,
            max(row_data.element_size() // 4, 1),
            256,
        )
    return values, indices


def _nanmedian_dim_impl(inp, dim, keepdim, out=None):
    dim = _normalize_dim(dim, inp.ndim)
    _check_supported_dtype(inp)
    if inp.ndim == 0:
        if out is None:
            values = inp.clone()
            indices = torch.zeros((), dtype=torch.long, device=inp.device)
        else:
            values, indices = out
            values.copy_(inp)
            indices.zero_()
        return NanMedian(values=values, indices=indices)

    shape = list(inp.shape)
    N = shape[dim]
    out_shape = shape[:dim] + shape[dim + 1 :]
    M = math.prod(out_shape)
    keepdim_shape = shape.copy()
    keepdim_shape[dim] = 1
    output_shape = keepdim_shape if keepdim else out_shape
    compute_shape = output_shape if out is not None else keepdim_shape
    if N == 0 and M != 0:
        raise IndexError(
            f"median(): Expected reduction dim {dim} to have non-zero size."
        )
    if M == 0:
        if out is None:
            values = torch.empty(compute_shape, dtype=inp.dtype, device=inp.device)
            indices = torch.empty(compute_shape, dtype=torch.long, device=inp.device)
            if not keepdim:
                values = torch.squeeze(values, dim)
                indices = torch.squeeze(indices, dim)
        else:
            values, indices = out
        return NanMedian(values=values, indices=indices)

    rows = dim_compress(inp, dim).reshape(M, N)
    computed_values, computed_indices = _nan_rows(rows, compute_shape)
    if out is None:
        values, indices = computed_values, computed_indices
        if not keepdim:
            # Keep the original allocation geometry and its native placement:
            # nanmedian allocates keepdim_shape before removing the singleton.
            values = torch.squeeze(values, dim)
            indices = torch.squeeze(indices, dim)
    else:
        values, indices = out
        values.copy_(computed_values)
        indices.copy_(computed_indices)
    return NanMedian(values=values, indices=indices)


def _nanmedian_flat_impl(inp, out=None):
    n = inp.numel()
    if n == 0:
        # The empty result is a dtype-specific constant from empty metadata.
        result = _empty_flat_value(inp)
        if out is not None:
            out.copy_(result)
            return out
        return result
    flat = inp.reshape(-1)
    if out is None:
        return _nanmedian_dim_impl(flat, 0, False).values
    indices = torch.empty((), dtype=torch.long, device=inp.device)
    _nanmedian_dim_impl(flat, 0, False, out=(out, indices))
    return out


def nanmedian(inp):
    logger.debug("GEMS_EVAS NANMEDIAN")
    _check_supported_dtype(inp)
    return _nanmedian_flat_impl(inp)


def nanmedian_out(inp, *, out):
    logger.debug("GEMS_EVAS NANMEDIAN_OUT")
    _check_supported_dtype(inp)
    return _nanmedian_flat_impl(inp, out=out)


def nanmedian_dim(inp, dim=-1, keepdim=False):
    logger.debug("GEMS_EVAS NANMEDIAN_DIM")
    _check_supported_dtype(inp)
    return _nanmedian_dim_impl(inp, dim, keepdim)


def nanmedian_dim_values(inp, dim=-1, keepdim=False, *, values, indices):
    logger.debug("GEMS_EVAS NANMEDIAN_DIM_VALUES")
    return _nanmedian_dim_impl(inp, dim, keepdim, out=(values, indices))
