"""EVAS segment reduction: bounded Int32 metadata and rank-consistent loops."""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.ops.segment_reduce import (
    _check_index_tensor,
    _check_reduce_and_dtype,
    _get_block_size,
    _is_unit_lengths,
    _make_initial,
    _prod,
    _segment_reduce_uniform_lengths,
    _validate_lengths,
    _wrap_axis,
)
from flag_gems.ops.segment_reduce import segment_reduce as _generic_segment_reduce
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)


def _index32_fits(data, metadata, axis):
    # Bounds include masked addresses in the fixed-bound general-kernel loops.
    # Larger and unsafe Long-metadata inputs retain the original host route.
    inner = _prod(data.shape[axis + 1 :])
    maximum = 2 * data.numel() + _get_block_size(data.device) * inner
    output_upper = 0 if metadata is None else metadata.numel() * inner
    return max(maximum, output_upper) <= 2147483647


@libentry()
@triton.jit
def _lengths_to_offsets_kernel(lengths, offsets, outer_count, segment_count):
    pid = tl.expand_dims(tl.program_id(0), 0)
    acc = tl.full((1,), 0, dtype=tl.int32)
    base_lengths = pid * segment_count
    base_offsets = pid * (segment_count + 1)
    tl.store(offsets + base_offsets, acc)
    for idx in range(0, segment_count):
        length = tl.load(lengths + base_lengths + idx)
        acc += length
        tl.store(offsets + base_offsets + idx + 1, acc)


@libentry()
@triton.jit
def _segment_reduce_forward_kernel(
    data,
    offsets,
    output,
    segment_count,
    inner_size,
    data_size_axis,
    IS_SUM: tl.constexpr,
    IS_MEAN: tl.constexpr,
    IS_MAX: tl.constexpr,
    IS_MIN: tl.constexpr,
    IS_PROD: tl.constexpr,
    HAS_INITIAL: tl.constexpr,
    INITIAL_VALUE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.expand_dims(tl.program_id(0), 0)
    data_dtype = data.dtype.element_ty
    compute_dtype = tl.float64 if data_dtype is tl.float64 else tl.float32
    inner_idx = pid % inner_size
    row_idx = pid // inner_size
    dim_idx = row_idx % segment_count
    outer_idx = row_idx // segment_count
    offsets_base = outer_idx * (segment_count + 1) + dim_idx
    segment_start = tl.load(offsets + offsets_base)
    segment_end = tl.load(offsets + offsets_base + 1)
    segment_length = segment_end - segment_start
    acc = tl.full((1,), INITIAL_VALUE, dtype=compute_dtype)
    if IS_PROD:
        pos = segment_start
        for step in range(0, data_size_axis, 1):
            pos = segment_start + step
            data_offset = (
                outer_idx * data_size_axis * inner_size + pos * inner_size + inner_idx
            )
            value = tl.load(data + data_offset, mask=pos < segment_end, other=1.0).to(
                compute_dtype
            )
            acc *= value
    else:
        pos = segment_start
        for step in range(0, data_size_axis, BLOCK_SIZE):
            pos = segment_start + step
            previous_acc = acc
            segment_offsets = pos + tl.arange(0, BLOCK_SIZE)
            mask = segment_offsets < segment_end
            data_offsets = (
                outer_idx * data_size_axis * inner_size
                + segment_offsets * inner_size
                + inner_idx
            )
            if IS_SUM or IS_MEAN:
                values = tl.load(data + data_offsets, mask=mask, other=0.0).to(
                    compute_dtype
                )
                acc += tl.sum(tl.where(mask, values, 0.0), axis=0)
            elif IS_MAX:
                values = tl.load(
                    data + data_offsets, mask=mask, other=float("-inf")
                ).to(compute_dtype)
                nan_mask = (values != values) & mask
                has_nan = tl.sum(nan_mask.to(tl.int32), axis=0) > 0
                nan_value = tl.sum(tl.where(nan_mask, values, 0.0), axis=0)
                chunk = tl.max(
                    tl.where(mask & ~nan_mask, values, float("-inf")), axis=0
                )
                chunk = tl.where(has_nan, nan_value, chunk)
                acc = tl.where(has_nan, chunk, tl.maximum(acc, chunk))
            elif IS_MIN:
                values = tl.load(data + data_offsets, mask=mask, other=float("inf")).to(
                    compute_dtype
                )
                nan_mask = (values != values) & mask
                has_nan = tl.sum(nan_mask.to(tl.int32), axis=0) > 0
                nan_value = tl.sum(tl.where(nan_mask, values, 0.0), axis=0)
                chunk = tl.min(tl.where(mask & ~nan_mask, values, float("inf")), axis=0)
                chunk = tl.where(has_nan, nan_value, chunk)
                acc = tl.where(has_nan, chunk, tl.minimum(acc, chunk))
            acc = tl.where(pos < segment_end, acc, previous_acc)
    if IS_MEAN:
        acc_is_nan = acc != acc
        nan_value = acc / acc
        if not HAS_INITIAL:
            acc = tl.where(segment_length == 0, nan_value, acc)
        acc = tl.where((segment_length > 0) & ~acc_is_nan, acc / segment_length, acc)
    tl.store(output + pid, acc)


def _lengths_to_offsets(lengths):
    lengths = lengths.to(torch.int32)
    segment_count = lengths.shape[-1]
    offsets_shape = lengths.shape[:-1] + (segment_count + 1,)
    offsets = torch.empty(offsets_shape, dtype=lengths.dtype, device=lengths.device)
    outer_count = _prod(lengths.shape[:-1])
    if offsets.numel() > 0:
        with torch_device_fn.device(lengths.device):
            _lengths_to_offsets_kernel[outer_count,](
                lengths, offsets, outer_count, segment_count
            )
    return offsets


def _prepare_common(data, reduce, lengths, offsets, indices, axis, unsafe):
    _check_reduce_and_dtype(data, reduce)
    axis = _wrap_axis(axis, data.dim())
    if indices is not None:
        raise RuntimeError(
            "segment_reduce(): indices based reduction is not supported yet."
        )
    if offsets is not None:
        _check_index_tensor(data, offsets, "offsets", axis)
        offsets_contig = offsets.contiguous().to(torch.int32)
        segment_count = offsets_contig.shape[-1] - 1
        output_shape = (
            offsets_contig.shape[:-1] + (segment_count,) + data.shape[axis + 1 :]
        )
        return (axis, offsets_contig, output_shape, True)
    if lengths is None:
        raise RuntimeError(
            "segment_reduce(): Either lengths or offsets must be defined."
        )
    _validate_lengths(data, lengths, axis, unsafe)
    lengths_contig = lengths.contiguous()
    offsets_contig = _lengths_to_offsets(lengths_contig)
    output_shape = lengths_contig.shape + data.shape[axis + 1 :]
    return (axis, offsets_contig, output_shape, False)


def segment_reduce(
    data,
    reduce,
    *,
    lengths=None,
    indices=None,
    offsets=None,
    axis=0,
    unsafe=False,
    initial=None,
):
    logger.debug("GEMS_EVAS SEGMENT_REDUCE")
    _check_reduce_and_dtype(data, reduce)
    axis = _wrap_axis(axis, data.dim())
    if indices is not None:
        raise RuntimeError(
            "segment_reduce(): indices based reduction is not supported yet."
        )
    metadata = offsets if offsets is not None else lengths
    if not _index32_fits(data, metadata, axis) or (
        unsafe and metadata is not None and (metadata.dtype == torch.int64)
    ):
        return _generic_segment_reduce(
            data,
            reduce,
            lengths=lengths,
            indices=indices,
            offsets=offsets,
            axis=axis,
            unsafe=unsafe,
            initial=initial,
        )
    if initial is None and lengths is not None and (offsets is None):
        _check_index_tensor(data, lengths, "lengths", axis)
        if _is_unit_lengths(data, lengths, axis):
            return data.contiguous()
        data_contig = data.contiguous()
        uniform_result = _segment_reduce_uniform_lengths(
            data_contig, reduce, lengths, axis
        )
        if uniform_result is not None:
            return uniform_result
    axis, offsets_contig, output_shape, _ = _prepare_common(
        data, reduce, lengths, offsets, indices, axis, unsafe
    )
    data_contig = data.contiguous()
    output = torch.empty(output_shape, dtype=data.dtype, device=data.device)
    if output.numel() == 0:
        return output
    segment_count = output_shape[axis]
    inner_size = _prod(data_contig.shape[axis + 1 :])
    data_size_axis = data_contig.shape[axis]
    has_initial, initial_value = _make_initial(reduce, initial)
    grid = (output.numel(),)
    with torch_device_fn.device(data.device):
        _segment_reduce_forward_kernel[grid](
            data_contig,
            offsets_contig,
            output,
            segment_count,
            inner_size,
            data_size_axis,
            reduce == "sum",
            reduce == "mean",
            reduce == "max",
            reduce == "min",
            reduce == "prod",
            has_initial,
            initial_value,
            BLOCK_SIZE=_get_block_size(data.device),
        )
    return output


def segment_reduce_out(
    data,
    reduce,
    *,
    lengths=None,
    indices=None,
    offsets=None,
    axis=0,
    unsafe=False,
    initial=None,
    out,
):
    logger.debug("GEMS_EVAS SEGMENT_REDUCE_OUT")
    result = segment_reduce(
        data,
        reduce,
        lengths=lengths,
        indices=indices,
        offsets=offsets,
        axis=axis,
        unsafe=unsafe,
        initial=initial,
    )
    if out.shape != result.shape:
        out.resize_(result.shape)
    out.copy_(result)
    return out
