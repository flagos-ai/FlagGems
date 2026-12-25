# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Ascend TensorView override for index_put / index_put_.

Only the narrow case of a single dim-0 integer index into a 2-D (or
row-collapsible) contiguous tensor is handled here. ``torch.index_put_``
accepts far more than that -- bool masks, several index tensors, broadcasting,
None placeholders -- and all of it routes to the generic implementation in
``flag_gems.ops.index_put``.
"""

import logging
import math

import torch
import triton
import triton.language as tl

from flag_gems.ops.index_put import (
    VendorIndexPutImplBackwardFunction,
    _index_put_needs_autograd,
    _integer_row_index,
    _normalized_rows,
    _prepare,
)
from flag_gems.ops.index_put import index_put as _index_put_generic
from flag_gems.ops.index_put import index_put_ as _index_put__generic
from flag_gems.runtime import torch_device_fn
from flag_gems.runtime.backend._ascend.tensorview import (
    HAS_TENSORVIEW,
    has_no_duplicates,
    next_pow2,
    tensorview_call,
    tile_fits_ub,
    tile_rows_for_ub,
)
from flag_gems.utils.memory_overlap import assert_no_overlap

logger = logging.getLogger(__name__)

if HAS_TENSORVIEW:
    import triton.experimental.tle as tle_exp
    from triton.experimental.tle import tile_load, tile_store

TV_BLOCK_T = 32

# Smallest row the accumulate kernel can read-modify-write without disturbing
# the neighbouring row, which shares the granule below this size.
_SCATTER_GRANULE_BYTES = 32

if HAS_TENSORVIEW:

    @triton.jit
    def index_put_tv_kernel(
        dst,
        values,
        index,
        num_indices,
        num_rows,
        WIDTH: tl.constexpr,
        BLOCK_T: tl.constexpr,
        BLOCK_WIDTH: tl.constexpr,
    ):
        tile = tl.program_id(0)
        offsets = tile * BLOCK_T + tl.arange(0, BLOCK_T)
        valid = offsets < num_indices
        rows = tl.load(index + offsets, mask=valid, other=-1).to(tl.int32)
        # Negative indices are offsets from the end of the row dimension, as in
        # PyTorch. Wrapping only the loaded lanes keeps the -1 sentinel (out of
        # bounds for the store) on the tile tail. See Issue #7205.
        rows = tl.where(valid & (rows < 0), rows + num_rows, rows)

        values_view = tle_exp.make_partition_view(
            values,
            shape=[num_indices, WIDTH],
            strides=[WIDTH, 1],
            tile=[BLOCK_T, BLOCK_WIDTH],
        )
        tile_values = tile_load(
            values_view, index=(tile, 0), dst_space=tle_exp.language.dsa.ascend.UB
        )

        dst_view = tle_exp.make_gather_scatter_view(
            dst,
            shape=[num_rows, WIDTH],
            strides=[WIDTH, 1],
            tile=[BLOCK_T, BLOCK_WIDTH],
            sparse_dim=[0],
            bounds_check=True,
        )
        tile_store(
            dst_view,
            value=tile_values,
            index=(rows, 0),
            src_space=tle_exp.language.dsa.ascend.UB,
        )

    @triton.jit
    def index_put_accumulate_tv_kernel(
        dst,
        values,
        index,
        num_indices,
        num_rows,
        WIDTH: tl.constexpr,
        BLOCK_T: tl.constexpr,
        BLOCK_WIDTH: tl.constexpr,
    ):
        tile = tl.program_id(0)
        offsets = tile * BLOCK_T + tl.arange(0, BLOCK_T)
        valid = offsets < num_indices
        rows = tl.load(index + offsets, mask=valid, other=-1).to(tl.int32)
        # Negative indices wrap. The accumulate gate rejects them and takes the
        # generic path, but keep the kernel consistent for direct callers.
        rows = tl.where(valid & (rows < 0), rows + num_rows, rows)

        values_view = tle_exp.make_partition_view(
            values,
            shape=[num_indices, WIDTH],
            strides=[WIDTH, 1],
            tile=[BLOCK_T, BLOCK_WIDTH],
        )
        tile_values = tile_load(
            values_view, index=(tile, 0), dst_space=tle_exp.language.dsa.ascend.UB
        )

        dst_view = tle_exp.make_gather_scatter_view(
            dst,
            shape=[num_rows, WIDTH],
            strides=[WIDTH, 1],
            tile=[BLOCK_T, BLOCK_WIDTH],
            sparse_dim=[0],
            bounds_check=True,
        )
        current = tile_load(
            dst_view, index=(rows, 0), dst_space=tle_exp.language.dsa.ascend.UB
        )
        tile_store(
            dst_view,
            value=current + tile_values,
            index=(rows, 0),
            src_space=tle_exp.language.dsa.ascend.UB,
        )

    def _launch_index_put_tv(out, index, values, accumulate, block_t=None):
        num_rows = out.shape[0]
        # Trailing dimensions collapse into one contiguous row.
        width = math.prod(out.shape[1:]) if out.dim() > 1 else 1
        if block_t is None:
            # Accumulating also keeps the destination tile live.
            block_t = tile_rows_for_ub(
                next_pow2(width) * out.element_size(),
                2 if accumulate else 1,
                TV_BLOCK_T,
            )
        num_indices = index.numel()
        # The values PartitionView is addressed by tile index over
        # ``[num_indices, WIDTH]``, so there has to be one real row per index
        # already in memory. The eligibility check requires that shape, which
        # is why no broadcast happens here: expanding a single row to
        # num_indices rows would be a PyTorch copy in a host function, and
        # those shapes go to the generic path instead.
        values = values.reshape(num_indices, width).contiguous()
        grid = (-(-num_indices // block_t),)
        kernel = index_put_accumulate_tv_kernel if accumulate else index_put_tv_kernel
        with torch_device_fn.device(out.device):
            kernel[grid](
                out,
                values,
                index,
                num_indices,
                num_rows,
                WIDTH=width,
                BLOCK_T=block_t,
                BLOCK_WIDTH=next_pow2(width),
            )
        return out

    def _index_put_tensorview(inp, indices, values, accumulate=False):
        logger.debug("GEMS_ASCEND INDEX_PUT(TENSORVIEW)")
        out = inp.contiguous().clone()
        return _launch_index_put_tv(out, indices[0].contiguous(), values, accumulate)

    def _index_put__tensorview(inp, indices, values, accumulate=False):
        logger.debug("GEMS_ASCEND INDEX_PUT_(TENSORVIEW)")
        index = indices[0].contiguous()
        if inp.is_contiguous():
            return _launch_index_put_tv(inp, index, values, accumulate)
        work = inp.contiguous()
        _launch_index_put_tv(work, index, values, accumulate)
        inp.copy_(work)
        return inp

    def _tv_eligible(inp, indices, values, accumulate):
        indices = list(indices)
        if len(indices) != 1:
            return False
        index = indices[0]
        if index is None or not torch.is_tensor(index):
            return False
        # Bool/byte masks expand into a different number of indices; leave the
        # whole preprocessing pipeline to the generic path.
        if index.dtype not in (torch.int32, torch.int64):
            return False
        if index.ndim != 1 or index.numel() == 0:
            return False
        if inp.ndim < 2 or inp.numel() == 0:
            return False
        if not torch.is_tensor(values) or values.dtype != inp.dtype:
            return False
        # The row width must match, and there has to be one row per index
        # already materialized: the kernel reads values through a
        # PartitionView over [num_indices, WIDTH], and broadcasting a single
        # row up to num_indices rows would mean a PyTorch copy in the host
        # function. A values tensor that needs that broadcast goes to the
        # generic path, which handles it.
        row_shape = tuple(inp.shape[1:])
        if tuple(values.shape[-len(row_shape) :]) != row_shape:
            return False
        if values.numel() != index.numel() * math.prod(row_shape):
            return False
        # A wide collapsed row overflows UB, which is a compile error. Same
        # row_bytes and live_tiles the launch uses.
        if not tile_fits_ub(
            next_pow2(math.prod(row_shape)) * inp.element_size(),
            2 if accumulate else 1,
        ):
            return False
        if accumulate:
            # The accumulate kernel is a read-modify-write, so it needs the two
            # restrictions a pure scatter does not.
            #
            # A row narrower than one write granule shares that granule with the
            # next row, and the read-modify-write then loses one of two updates
            # to neighbouring destinations. Measured on this part: 16 B rows
            # lose an update, 24 B and wider do not. A pure scatter is unaffected
            # at every width, which is why this sits inside the accumulate
            # branch.
            if math.prod(row_shape) * inp.element_size() < _SCATTER_GRANULE_BYTES:
                return False
            # This check reads the index values, so a captured graph could
            # replay with indices that repeat a row the capture saw as unique,
            # and has_no_duplicates would have to synchronize, which capture
            # does not allow. The generic path stays correct across replays.
            if inp.device.type != "cpu":
                with torch_device_fn.device(inp.device):
                    if torch_device_fn.is_current_stream_capturing():
                        return False
            # has_no_duplicates scatters the raw index, which rejects negative
            # values, and wrapping changes which rows collide (-1 and
            # num_rows-1 name the same row). Let the generic path, which wraps
            # in-kernel, handle them.
            if bool((index < 0).any().item()):
                return False
            # Concurrent tiles read the destination row before either writes it,
            # so a repeated index would drop one of the accumulates.
            if not has_no_duplicates(index, inp.shape[0]):
                return False
        return True

    def _index_put_vendor_forward(inp, indices, values, accumulate):
        if not _tv_eligible(inp, indices, values, accumulate):
            return _index_put_row_fallback(inp, indices, values, accumulate)
        return tensorview_call(
            "INDEX_PUT",
            _index_put_tensorview,
            _index_put_row_fallback,
            inp,
            indices,
            values,
            accumulate,
        )

    def _index_put_vendor_inplace(inp, indices, values, accumulate=False):
        if not _tv_eligible(inp, indices, values, accumulate):
            return _index_put_row_fallback_(inp, indices, values, accumulate)
        return tensorview_call(
            "INDEX_PUT_",
            _index_put__tensorview,
            _index_put_row_fallback_,
            inp,
            indices,
            values,
            accumulate,
        )

else:

    def _index_put_vendor_forward(inp, indices, values, accumulate):
        return _index_put_row_fallback(inp, indices, values, accumulate)

    def _index_put_vendor_inplace(inp, indices, values, accumulate=False):
        return _index_put_row_fallback_(inp, indices, values, accumulate)


def _fp32_row_accumulate_eligible(inp, indices, values, accumulate):
    from .index_add import _contiguous_suffix_block_config

    if (
        not accumulate
        or inp.ndim < 2
        or inp.numel() == 0
        or not inp.is_contiguous()
        or inp.dtype not in (torch.float16, torch.bfloat16)
        or not _integer_row_index(indices)
        or indices[0].ndim != 1
        or indices[0].numel() <= 2
        or not isinstance(values, torch.Tensor)
        or values.dtype != inp.dtype
    ):
        return False
    # Use the existing row-tiled index_add provider, not its short-index or
    # narrow flat schedule. Its launch configuration defines the supported
    # complete-row shape (and launch-axis limits) for fp32 accumulation.
    width = math.prod(inp.shape[1:])
    count = indices[0].numel()
    # The row kernel computes source offsets from int32 row/column coordinates.
    # Larger selections retain the shared int64 logical-coordinate path.
    if width < 16 or max(inp.numel(), count * width) > (1 << 31) - 1:
        return False
    config = _contiguous_suffix_block_config(count, width, 4)
    if config is None:
        return False
    _, _, row_blocks, row_blocks_per_program = config
    # The launch includes one intentionally unused group.
    if triton.cdiv(row_blocks, row_blocks_per_program) + 1 > 65535:
        return False
    if inp.device.type == "npu":
        with torch_device_fn.device(inp.device):
            if torch_device_fn.is_current_stream_capturing():
                # index_add's eager bounds validation cannot run on replay.
                return False
    return True


def _index_put_row_fallback(inp, indices, values, accumulate):
    if _fp32_row_accumulate_eligible(inp, indices, values, accumulate):
        return _row_index_put_forward(
            inp, indices, values, accumulate, fp32_accumulate=True
        )
    return _index_put_generic(inp, indices, values, accumulate)


def _index_put_row_fallback_(inp, indices, values, accumulate=False):
    if _fp32_row_accumulate_eligible(inp, indices, values, accumulate):
        return _row_index_put_forward(
            inp, indices, values, accumulate, inplace=True, fp32_accumulate=True
        )
    return _index_put__generic(inp, indices, values, accumulate)


def _narrow_row_overwrite(inp, indices, values, accumulate):
    # For rows below the backend's write granule use the existing normalized
    # row-copy path. A one-dimensional leading mask has the same row-copy
    # contract after _prepare converts it to unique, ordered row indices.
    # Scalar masks retain the existing dense select path.
    if (
        accumulate
        or inp.ndim < 1
        or not inp.is_contiguous()
        or inp.dtype not in (torch.float16, torch.bfloat16, torch.float32)
        or len(indices) != 1
        or not isinstance(indices[0], torch.Tensor)
        or indices[0].ndim != 1
        or not (
            0 < math.prod(inp.shape[1:]) * inp.element_size() < _SCATTER_GRANULE_BYTES
        )
    ):
        return False
    return _integer_row_index(indices) or (
        indices[0].dtype == torch.bool
        and inp.numel() > 0
        and isinstance(values, torch.Tensor)
        and values.ndim > 0
    )


def _expanded_input(inp):
    return any(
        size > 1 and stride == 0 for size, stride in zip(inp.shape, inp.stride())
    )


def _expanded_short_row_update_eligible(inp, indices, values):
    # A short, dense-enough update of a read-only expanded FP32 view can
    # produce the independent destination directly. Do not pass that view to
    # the TensorView clone/scatter path, or write to its aliased backing rows.
    if (
        inp.dtype != torch.float32
        or inp.ndim < 1
        or inp.numel() == 0
        or not _expanded_input(inp)
        or not _integer_row_index(indices)
        or indices[0].ndim != 1
        or not 1 <= indices[0].numel() <= 2
        or not isinstance(values, torch.Tensor)
        or values.dtype != inp.dtype
    ):
        return False
    width = math.prod(inp.shape[1:])
    count = indices[0].numel()
    if not 0 < width * inp.element_size() < _SCATTER_GRANULE_BYTES:
        return False
    dense_bytes = inp.numel() * (inp.element_size() + 1) + count * inp.shape[0]
    if dense_bytes > count * width * _SCATTER_GRANULE_BYTES:
        return False
    if inp.device.type == "npu":
        with torch_device_fn.device(inp.device):
            if torch_device_fn.is_current_stream_capturing():
                return False
    return True


def _expanded_short_row_update(inp, indices, values, accumulate):
    from flag_gems import add, arange, eq, where_self

    from .index_add import _assert_index_in_bounds

    _, axes, tensors, prepared = _prepare(inp, indices, values)
    assert axes == (0,)
    rows = _normalized_rows(inp, tensors[0])
    _assert_index_in_bounds(rows, inp.size(0))
    positions = arange(inp.size(0), dtype=torch.int64, device=inp.device)
    positions = positions.reshape((-1, *((1,) * (inp.ndim - 1))))
    result = inp
    # Distinct and repeated rows both retain logical index order. Passing the
    # original FP32 view to the typed pointwise select is read-only; every
    # output is a fresh dense tensor, including untouched rows.
    for i in range(rows.numel()):
        mask = eq(positions, rows[i]).expand(inp.shape).contiguous()
        value = prepared[i]
        result = where_self(mask, add(result, value) if accumulate else value, result)
    return result


def _check_index_put_write_operands(inp, indices, values):
    if not isinstance(values, torch.Tensor):
        raise TypeError("values must be a tensor")
    assert_no_overlap(inp, values)
    for index in indices:
        if index is not None:
            assert_no_overlap(inp, index)
    if torch._debug_has_internal_overlap(inp) == 1:
        raise RuntimeError("index_put destination has internal overlap")


def _single_nonleading_axis(inp, indices, values, accumulate):
    # A single index along a nonleading axis with exact slice-shaped values
    # is an index_copy, rather than a general advanced-index scatter.
    if (
        accumulate
        or not inp.is_contiguous()
        or inp.dtype not in (torch.float16, torch.bfloat16, torch.float32)
        or not isinstance(values, torch.Tensor)
        or values.dtype != inp.dtype
        or not values.is_contiguous()
    ):
        return None
    indexed = [(axis, index) for axis, index in enumerate(indices) if index is not None]
    if len(indexed) != 1:
        return None
    axis, index = indexed[0]
    if (
        not 0 < axis < inp.ndim
        or len(indices) > inp.ndim
        or not isinstance(index, torch.Tensor)
        or index.dtype not in (torch.int32, torch.int64)
        or index.ndim != 1
        or index.numel() != 1
        or inp.size(axis) == 0
    ):
        return None
    shape = (*inp.shape[:axis], 1, *inp.shape[axis + 1 :])
    return axis if tuple(values.shape) == shape else None


def _short_scalar_add_axis(inp, indices, values, accumulate):
    # Reuse the non-atomic index_add short-index writer for a scalar applied
    # to one or two whole slices. Its duplicate-index order is explicit.
    if (
        not accumulate
        or inp.dtype != torch.float32
        or not inp.is_contiguous()
        or inp.numel() == 0
        or not isinstance(values, torch.Tensor)
        or values.dtype != inp.dtype
        or values.ndim != 0
    ):
        return None
    indexed = [(axis, index) for axis, index in enumerate(indices) if index is not None]
    if len(indexed) != 1:
        return None
    axis, index = indexed[0]
    if (
        not 0 < axis < inp.ndim
        or len(indices) > inp.ndim
        or not isinstance(index, torch.Tensor)
        or index.dtype not in (torch.int32, torch.int64)
        or index.ndim != 1
        or not 1 <= index.numel() <= 2
    ):
        return None
    return axis


def _dense_scalar_axes(inp, indices, values, accumulate):
    # A dense-enough scalar multi-axis selection can use joint logical
    # predicates instead of indirect sub-granule stores. The short FP32
    # accumulate route evaluates at most two ordered adds, matching the
    # existing short single-axis index_add contract.
    if (
        inp.ndim < 2
        or inp.numel() == 0
        or not inp.is_contiguous()
        or inp.dtype not in (torch.float16, torch.bfloat16, torch.float32)
        or not isinstance(values, torch.Tensor)
        or values.ndim != 0
        or len(indices) > inp.ndim
    ):
        return None
    indexed = [(axis, index) for axis, index in enumerate(indices) if index is not None]
    if (
        len(indexed) < 2
        or indexed[-1][0] != inp.ndim - 1
        or any(
            not isinstance(index, torch.Tensor)
            or index.dtype not in (torch.int32, torch.int64)
            for _, index in indexed
        )
    ):
        return None
    try:
        index_shape = torch.broadcast_shapes(*(index.shape for _, index in indexed))
    except RuntimeError:
        return None  # Let the normal normalization path report its index error.
    count = math.prod(index_shape)
    if count == 0:
        return None
    if accumulate and (inp.dtype != torch.float32 or count > 2):
        # The general accumulation path owns wide scratch and long lists.
        return None
    axes = tuple(axis for axis, _ in indexed)
    indexed_volume = math.prod(inp.size(axis) for axis in axes)
    selected = count * (inp.numel() // indexed_volume)
    # Bound dense materialization (one result and the boolean predicate)
    # against the write-granule volume of the sparse selection. This is a
    # workspace/workload guard, not a claim that dense execution is cheaper.
    dense_bytes = inp.numel() * (inp.element_size() + 1) + count * indexed_volume
    if dense_bytes > selected * _SCATTER_GRANULE_BYTES:
        return None
    if inp.device.type == "npu":
        with torch_device_fn.device(inp.device):
            if torch_device_fn.is_current_stream_capturing():
                # The eager bounds check below must not be elided on replay.
                return None
    return axes


def _dense_scalar_axes_update(
    inp, indices, values, axes, *, accumulate=False, inplace=False
):
    from flag_gems import add, any_dim, arange, copy_, eq, logical_and, where_self

    from .index_add import _assert_index_in_bounds

    if inplace:
        _check_index_put_write_operands(inp, indices, values)
    _, normalized_axes, tensors, prepared = _prepare(inp, indices, values)
    assert normalized_axes == axes
    rows = []
    for axis, index in zip(axes, tensors):
        row = _normalized_rows(inp, index, axis=axis)
        _assert_index_in_bounds(row, inp.size(axis))
        rows.append(row)
    # Keep tuple identity across axes. Reducing each axis independently
    # would erroneously select the Cartesian product of distinct tuples.
    predicate = None
    for axis, row in zip(axes, rows):
        shape = [1] * (inp.ndim + 1)
        shape[axis + 1] = inp.size(axis)
        positions = arange(
            inp.size(axis), dtype=torch.int64, device=inp.device
        ).reshape(shape)
        selected = eq(positions, row.reshape((-1, *((1,) * inp.ndim))))
        predicate = selected if predicate is None else logical_and(predicate, selected)
    # _prepare has already validated and moved the scalar, and its expanded
    # view has the same value in every legal selection position.
    scalar = prepared[(0,) * prepared.ndim]
    if accumulate:
        # One dense update per short logical tuple. Repeated tuple indices
        # must add once per occurrence (not OR their predicates or multiply
        # the scalar by the count), and each FP32 addition rounds as before.
        # These are ordinary contiguous pointwise operations with no atomics
        # or indirect sub-granule writes.
        result = inp
        for i in range(predicate.shape[0]):
            condition = predicate[i].expand(inp.shape).contiguous()
            result = where_self(condition, add(result, scalar), result)
    else:
        condition = any_dim(predicate, dim=0).expand(inp.shape).contiguous()
        result = where_self(condition, scalar, inp)
    if inplace:
        return copy_(inp, result)
    if result.stride() == inp.stride():
        return result
    out = torch.empty_like(inp, memory_format=torch.preserve_format)
    return copy_(out, result)


def _axis_index_put(inp, indices, values, axis, *, accumulate=False, inplace=False):
    from .index_add import _assert_index_in_bounds, index_add, index_add_
    from .index_copy_ import index_copy, index_copy_

    if inplace:
        _check_index_put_write_operands(inp, indices, values)
    _, axes, tensors, prepared = _prepare(inp, indices, values)
    assert axes == (axis,)
    if prepared.numel() == 0:
        return inp if inplace else inp.clone()
    rows = _normalized_rows(inp, tensors[0], axis=axis)
    _assert_index_in_bounds(rows, inp.size(axis))
    prepared = prepared.contiguous()
    if accumulate:
        return (index_add_ if inplace else index_add)(inp, axis, rows, prepared)
    return (index_copy_ if inplace else index_copy)(inp, axis, rows, prepared)


def _row_index_put_forward(
    inp, indices, values, accumulate, *, inplace=False, fp32_accumulate=False
):
    from .index_add import _assert_index_in_bounds, index_add, index_add_
    from .index_copy_ import index_copy, index_copy_

    # Reuse the existing index-put metadata and broadcast contract, then the
    # established backend row copy/add operations.
    if inplace:
        _check_index_put_write_operands(inp, indices, values)
    _, axes, tensors, values = _prepare(inp, indices, values)
    assert axes == (0,)
    rows = _normalized_rows(inp, tensors[0])
    if rows.numel() == 0 or values.numel() == 0:
        return inp if inplace else inp.clone()
    values = values.reshape((rows.numel(), *inp.shape[1:])).contiguous()
    if accumulate:
        if fp32_accumulate:
            # The generic index_put accumulate uses fp32 scratch for half
            # storage. Keep that precision and reuse the row-contiguous
            # index_add kernel; each complete source row has a contiguous
            # one-dimensional atomic update. Cast back exactly once.
            work = inp.float()
            index_add_(work, 0, rows, values.float())
            if inplace:
                from flag_gems import copy_

                return copy_(inp, work)
            return work.to(inp.dtype)
        return (index_add_ if inplace else index_add)(inp, 0, rows, values)
    # The index-copy device path masks invalid positions. Preserve eager
    # index-put validation by reusing the backend bounds check before writing.
    _assert_index_in_bounds(rows, inp.size(0))
    if inplace:
        return index_copy_(inp, 0, rows, values)
    return index_copy(inp, 0, rows, values)


def _index_put_grad_forward(inp, indices, values, accumulate):
    if _expanded_short_row_update_eligible(inp, indices, values):
        return _expanded_short_row_update(inp, indices, values, accumulate)
    axes = _dense_scalar_axes(inp, indices, values, accumulate) if accumulate else None
    if axes is not None:
        return _dense_scalar_axes_update(
            inp, indices, values, axes, accumulate=accumulate
        )
    if _integer_row_index(indices) or _narrow_row_overwrite(
        inp, indices, values, accumulate
    ):
        # The standalone row operations retain the established backend
        # precision and validation; do not force the generic index-put kernel.
        return _row_index_put_forward(
            inp,
            indices,
            values,
            accumulate,
            fp32_accumulate=_fp32_row_accumulate_eligible(
                inp, indices, values, accumulate
            ),
        )
    return _index_put_vendor_forward(inp, indices, values, accumulate)


def index_put(inp, indices, values, accumulate=False):
    logger.debug("GEMS_ASCEND INDEX_PUT")
    indices = list(indices)
    if _index_put_needs_autograd(inp, values):
        return VendorIndexPutImplBackwardFunction.apply(
            inp, indices, values, accumulate, _index_put_grad_forward
        )
    if _expanded_short_row_update_eligible(inp, indices, values):
        return _expanded_short_row_update(inp, indices, values, accumulate)
    axes = _dense_scalar_axes(inp, indices, values, accumulate)
    if axes is not None:
        return _dense_scalar_axes_update(
            inp, indices, values, axes, accumulate=accumulate
        )
    if _narrow_row_overwrite(inp, indices, values, accumulate):
        return _row_index_put_forward(inp, indices, values, accumulate)
    axis = _single_nonleading_axis(inp, indices, values, accumulate)
    if axis is None:
        axis = _short_scalar_add_axis(inp, indices, values, accumulate)
    if axis is not None:
        return _axis_index_put(inp, indices, values, axis, accumulate=accumulate)
    return _index_put_vendor_forward(inp, indices, values, accumulate)


def index_put_(inp, indices, values, accumulate=False):
    logger.debug("GEMS_ASCEND INDEX_PUT_")
    indices = list(indices)
    if _expanded_input(inp):
        raise RuntimeError("index_put destination has internal overlap")
    axes = _dense_scalar_axes(inp, indices, values, accumulate)
    if axes is not None:
        return _dense_scalar_axes_update(
            inp, indices, values, axes, accumulate=accumulate, inplace=True
        )
    if _narrow_row_overwrite(inp, indices, values, accumulate):
        return _row_index_put_forward(inp, indices, values, accumulate, inplace=True)
    axis = _single_nonleading_axis(inp, indices, values, accumulate)
    if axis is None:
        axis = _short_scalar_add_axis(inp, indices, values, accumulate)
    if axis is not None:
        return _axis_index_put(
            inp, indices, values, axis, accumulate=accumulate, inplace=True
        )
    return _index_put_vendor_inplace(inp, indices, values, accumulate)


def _index_put_impl_(inp, indices, values, accumulate=False, unsafe=False):
    logger.debug("GEMS_ASCEND _INDEX_PUT_IMPL_")
    # Match the common checked implementation's unsafe contract, while
    # preserving the same Ascend selection as the public in-place operator.
    return index_put_(inp, indices, values, accumulate)
