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

"""Ascend index_put providers sharing one functional and in-place dispatch."""

import logging
import math

import torch
import triton
import triton.language as tl

from flag_gems.ops.index_put import (
    VendorIndexPutImplBackwardFunction,
    _check_index_put_write_operands,
    _finish_index_put,
    _index_put_common_forward,
    _index_put_inplace_checked,
    _index_put_needs_autograd,
    _integer_row_index,
    _normalized_rows,
    _prepare,
)
from flag_gems.runtime import torch_device_fn
from flag_gems.runtime.backend._ascend.tensorview import (
    HAS_TENSORVIEW,
    has_no_duplicates,
    next_pow2,
    tensorview_available,
    tensorview_call,
    tile_fits_ub,
    tile_rows_for_ub,
)
from flag_gems.runtime.backend._ascend.utils import CORE_NUM
from flag_gems.runtime.backend._ascend.utils.launch_cache import launch

from .index_put_mixed import mixed_overwrite as _mixed_overwrite
from .index_put_mixed import mixed_overwrite_eligible

logger = logging.getLogger(__name__)

if HAS_TENSORVIEW:
    import triton.experimental.tle as tle_exp
    from triton.experimental.tle import tile_load, tile_store

TV_BLOCK_T = 32
_MAX_GRID = 65535

# Smallest row the accumulate kernel can read-modify-write without disturbing
# the neighbouring row, which shares the granule below this size.
_SCATTER_GRANULE_BYTES = 32


def _check_index_put_bounds(index, upper_bound):
    from .index_add import _assert_index_in_bounds

    _assert_index_in_bounds(index, upper_bound, error_type=IndexError)


def _tensorview_complete_tiles(width, element_size, count, accumulate):
    # PartitionView's payload has only `count` logical rows. Do not stage a
    # padded last tile, or pad columns into the destination row. The existing
    # bounded contiguous row and logical-coordinate providers cover tails.
    if width <= 0 or width != next_pow2(width) or count <= 0:
        return False
    row_bytes = width * element_size
    live_tiles = 2 if accumulate else 1
    if not tile_fits_ub(row_bytes, live_tiles):
        return False
    block_t = tile_rows_for_ub(row_bytes, live_tiles, TV_BLOCK_T)
    return count % block_t == 0 and count // block_t <= _MAX_GRID


def _aligned_row_update(inp, indices, values, accumulate):
    # Whole contiguous rows whose boundaries coincide with the backend write
    # granule can use the existing ordinary Triton row-copy kernel for ragged
    # TensorView tiles. Values are normalized and broadcast by _prepare.
    return (
        (not accumulate or inp.dtype == torch.float32)
        and inp.ndim >= 2
        and inp.numel() > 0
        and inp.is_contiguous()
        and inp.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and _integer_row_index(indices)
        and indices[0].ndim == 1
        and isinstance(values, torch.Tensor)
        and values.dtype == inp.dtype
        and inp.storage_offset() * inp.element_size() % _SCATTER_GRANULE_BYTES == 0
        and math.prod(inp.shape[1:]) * inp.element_size() % _SCATTER_GRANULE_BYTES == 0
    )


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
        # Row coordinates were normalized and checked in int64 before launch.
        rows = tl.load(index + offsets, mask=valid, other=-1).to(tl.int32)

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
        # Row coordinates were normalized and checked in int64 before launch.
        rows = tl.load(index + offsets, mask=valid, other=-1).to(tl.int32)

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

    def _index_put_tensorview(inp, indices, values, accumulate, *, inplace):
        logger.debug("GEMS_ASCEND INDEX_PUT%s(TENSORVIEW)", "_" if inplace else "")
        out = inp if inplace else inp.clone()
        return _launch_index_put_tv(out, indices[0], values, accumulate)


def _tv_eligible(inp, indices, values, accumulate):
    # TensorView addresses whole contiguous rows and narrows row IDs to int32.
    # Leave broadcasting, device transfers and strided layouts to checked paths.
    if (
        inp.ndim < 2
        or not inp.is_contiguous()
        or inp.numel() == 0
        or not _integer_row_index(indices)
        or indices[0].ndim != 1
        or indices[0].device != inp.device
        or not isinstance(values, torch.Tensor)
        or values.dtype != inp.dtype
        or values.device != inp.device
        or not values.is_contiguous()
        or values.shape != (indices[0].numel(), *inp.shape[1:])
        or max(inp.size(0), indices[0].numel()) > (1 << 31) - 1
    ):
        return False
    width = math.prod(inp.shape[1:])
    if not _tensorview_complete_tiles(
        width, inp.element_size(), indices[0].numel(), accumulate
    ):
        return False
    if accumulate and width * inp.element_size() < _SCATTER_GRANULE_BYTES:
        return False
    # Bounds and uniqueness must hold for the *current* coordinates, including
    # after negative indexing. An eager check cannot protect a later replay.
    if inp.device.type == "npu":
        with torch_device_fn.device(inp.device):
            if torch_device_fn.is_current_stream_capturing():
                return False
    return True


def _index_put_rows(inp, indices, values, accumulate, *, inplace):
    if tensorview_available() and _tv_eligible(inp, indices, values, accumulate):
        rows = _normalized_rows(inp, indices[0])
        _check_index_put_bounds(rows, inp.size(0))
        # Only the read-modify-write kernel requires unique destinations.
        # Check normalized rows so -1 and n-1 count as the same destination.
        if not accumulate or has_no_duplicates(rows, inp.size(0)):
            return tensorview_call(
                "INDEX_PUT_" if inplace else "INDEX_PUT",
                _index_put_tensorview,
                _index_put_row_fallback,
                inp,
                [rows],
                values,
                accumulate,
                inplace=inplace,
            )
    return _index_put_row_fallback(inp, indices, values, accumulate, inplace=inplace)


def _row_accumulate_eligible(inp, indices, values):
    from .index_add import (
        _contiguous_suffix_block_config,
        _flat_contiguous_suffix_block_config,
    )

    if (
        inp.ndim < 2
        or not inp.is_contiguous()
        or inp.numel() == 0
        or not _integer_row_index(indices)
        or indices[0].ndim != 1
        or inp.dtype not in (torch.float16, torch.bfloat16, torch.float32)
    ):
        return False
    count = indices[0].numel()
    width = math.prod(inp.shape[1:])
    # Row providers require packed values. Keep a broadcast view when packing
    # it would require more elements than the entire destination.
    if count > inp.size(0) and (
        _expanded_input(values) or values.numel() < count * width
    ):
        return False
    if not count or max(inp.numel(), count * width) > (1 << 31) - 1:
        return False
    if inp.dtype == torch.float32:
        if not _aligned_row_update(inp, indices, values, True):
            return False
    elif count <= 2 or width < 16:
        # Low-precision rows require the tiled fp32 accumulation provider.
        return False
    if inp.device.type == "npu":
        with torch_device_fn.device(inp.device):
            if torch_device_fn.is_current_stream_capturing():
                return False

    # Match index_add's launch geometry. The unused final group counts toward
    # the total Ascend grid limit, including every column block.
    if count <= 2:
        return True  # The short-index kernel already caps its grid.
    if width < 16:
        config = _flat_contiguous_suffix_block_config(count * width)
        if config is None:
            return False
        _, blocks, per_program = config
        return triton.cdiv(blocks, per_program) + 1 <= _MAX_GRID
    config = _contiguous_suffix_block_config(count, width, 4)
    if config is None:
        return False
    _, block_n, blocks, per_program = config
    groups = triton.cdiv(blocks, per_program) + 1
    return groups * triton.cdiv(width, block_n) <= _MAX_GRID


def _index_put_row_fallback(inp, indices, values, accumulate, *, inplace):
    use_rows = (
        _row_accumulate_eligible(inp, indices, values)
        if accumulate
        else _aligned_row_update(inp, indices, values, False)
    )
    if use_rows:
        return _row_index_put_forward(
            inp,
            indices,
            values,
            accumulate,
            inplace=inplace,
            fp32_accumulate=accumulate and inp.dtype != torch.float32,
        )
    common = _index_put_inplace_checked if inplace else _index_put_common_forward
    return common(inp, indices, values, accumulate)


# A full boolean mask visits each destination at most once. One tile can
# compute the packed source ranks in logical order and write contiguous
# results without indirect destination addresses or atomic updates.
@triton.jit
def _full_mask_accumulate_kernel(
    X,
    Mask,
    Values,
    Out,
    Count,
    N,
    K,
    SCALAR: tl.constexpr,
    EMPTY: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pos = tl.arange(0, BLOCK)
    valid = pos < N
    take = tl.load(Mask + pos, valid, 0).to(tl.int1)
    x = tl.load(X + pos, valid, 0)
    if not SCALAR:
        flags = take.to(tl.int32)
        tl.store(Count, tl.sum(flags, 0))
    if EMPTY:
        result = x
    else:
        if SCALAR:
            v = tl.load(Values)
        else:
            rank = tl.cumsum(flags, 0) - 1
            # Always read a real element, including for leading false bits,
            # padding and mismatched lengths. Check length before publishing.
            safe = tl.where(take & (rank >= 0) & (rank < K), rank, 0)
            v = tl.load(Values + safe)
        added = x.to(tl.float32) + v.to(tl.float32)
        result = tl.where(take, added, x.to(tl.float32))
    tl.store(Out + pos, result, valid)


def _full_mask_accumulate_eligible(inp, indices, values, accumulate):
    if (
        not accumulate
        or len(indices) != 1
        or not isinstance(indices[0], torch.Tensor)
        or indices[0].dtype != torch.bool
        or indices[0].shape != inp.shape
        or indices[0].device != inp.device
        or not indices[0].is_contiguous()
        or inp.ndim == 0
        or not 0 < inp.numel() <= 4096
        or not inp.is_contiguous()
        or inp.dtype not in (torch.float16, torch.bfloat16, torch.float32)
        or not isinstance(values, torch.Tensor)
        or values.device != inp.device
        or values.dtype != inp.dtype
        or values.ndim > 1
        or not values.is_contiguous()
        or inp.is_neg()
        or values.is_neg()
    ):
        return False
    if inp.device.type == "npu":
        with torch_device_fn.device(inp.device):
            if torch_device_fn.is_current_stream_capturing():
                return False
    return True


def _full_mask_accumulate(inp, indices, values, *, inplace=False):
    n, k = inp.numel(), values.numel()
    out = torch.empty_like(inp)
    with torch_device_fn.device(inp.device):
        count = (
            None if k == 1 else torch.empty((), device=inp.device, dtype=torch.int32)
        )
        _full_mask_accumulate_kernel[(1,)](
            inp,
            indices[0],
            values if k else inp,
            out,
            count,
            n,
            k,
            SCALAR=k == 1,
            EMPTY=k == 0,
            BLOCK=triton.next_power_of_2(n),
        )
        # A vector must match mask cardinality exactly. As with nonzero, the
        # eager shape check needs one scalar readback. Never mutate the input
        # until it succeeds. A broadcast scalar has no cardinality constraint.
        if count is not None and count.item() != k:
            raise RuntimeError(
                "shape mismatch: value tensor does not match the number of selected elements"
            )
    if inplace:
        from flag_gems import copy_

        return copy_(inp, out)
    return out


# A sub-granule scalar read/modify/write can share a storage granule with
# another update. A bounded dense composition of existing typed pointwise
# operations avoids the masked atomic path for repeated logical rows.
_OWNER_ROW_BLOCK = 128


def _narrow_row_accumulate_eligible(inp, indices, values, accumulate):
    from .index_add import _SUFFIX_BLOCK_BYTES

    if (
        not accumulate
        or inp.ndim < 1
        or inp.numel() == 0
        or inp.dtype not in (torch.float16, torch.bfloat16, torch.float32)
        or not _integer_row_index(indices)
        or not isinstance(values, torch.Tensor)
        or values.dtype != inp.dtype
        or inp.is_neg()
        or values.is_neg()
    ):
        return False
    width = math.prod(inp.shape[1:])
    element_size = inp.element_size()
    count = indices[0].numel()
    numel = inp.numel()
    if not count or not 0 < width * element_size < _SCATTER_GRANULE_BYTES:
        return False
    # Bound the existing typed pointwise chain: at most one FP32 add, one
    # dense select, and one small row predicate per logical update. Total
    # logical bytes below include three tensor moves per add/select and
    # low-precision ingress/egress. Allow at most four scalar RMW granule
    # volumes (a cost cap, not a claim of latency parity), and a single
    # existing row-tile's worth of serial update steps.
    if count > TV_BLOCK_T:
        return False
    dense_bytes = count * (25 * numel + 2 * inp.size(0) + 8)
    dense_bytes += 2 * numel * (element_size + 4)
    scatter_bytes = 2 * count * width * _SCATTER_GRANULE_BYTES
    lane_visits = count * triton.cdiv(numel, _OWNER_ROW_BLOCK) * _OWNER_ROW_BLOCK
    if dense_bytes > 4 * scatter_bytes or 4 * lane_visits > _SUFFIX_BLOCK_BYTES:
        return False
    if inp.device.type == "npu":
        with torch_device_fn.device(inp.device):
            # This composition performs the established eager bounds check.
            # Keep the original captured provider for changing-idx replay.
            if torch_device_fn.is_current_stream_capturing():
                return False
    return True


def _point_accumulate_eligible(inp, indices, values, accumulate):
    # Fully indexed points have no contiguous suffix for the row writer.
    # Bound both the serial update count and the dense working set.
    if (
        not accumulate
        or inp.ndim < 2
        or len(indices) != inp.ndim
        or not inp.is_contiguous()
        or not 0 < inp.numel() <= 4096
        or inp.dtype not in (torch.float16, torch.bfloat16, torch.float32)
        or not isinstance(values, torch.Tensor)
        or values.dtype != inp.dtype
        or inp.is_neg()
        or values.is_neg()
        or any(
            not isinstance(i, torch.Tensor) or i.dtype not in (torch.int32, torch.int64)
            for i in indices
        )
    ):
        return False
    try:
        count = math.prod(torch.broadcast_shapes(*(i.shape for i in indices)))
    except RuntimeError:
        return False
    if not 0 < count <= TV_BLOCK_T:
        return False
    if inp.device.type == "npu":
        with torch_device_fn.device(inp.device):
            if torch_device_fn.is_current_stream_capturing():
                return False
    return True


def _point_accumulate(inp, indices, values, *, inplace=False):
    from flag_gems import add, copy_, mul

    _, axes, tensors, prepared = _prepare(inp, indices, values, accumulate=True)
    assert axes == tuple(range(inp.ndim))
    # Validate each axis before linearization. Otherwise out-of-range
    # coordinates could alias legal points in a neighboring row.
    offsets = None
    for axis, index in enumerate(tensors):
        row = _normalized_rows(inp, index, axis=axis)
        size = inp.size(axis)
        _check_index_put_bounds(row, size)
        offsets = row if offsets is None else add(mul(offsets, size), row)
    result = _ordered_row_add(inp.view(-1), offsets, prepared.reshape(-1).float())
    result = result.view(inp.shape)
    return copy_(inp, result) if inplace else result


def _ordered_row_add(inp, rows, prepared):
    from flag_gems import add, arange, eq, logical_or, where_self

    positions = arange(inp.size(0), dtype=torch.int64, device=inp.device)
    positions = positions.reshape((-1, *((1,) * (inp.ndim - 1))))
    # A strided false operand can lose untouched rows in Ascend where.
    # float() alone leaves FP32 views strided. Use the same dense source
    # for the first update and for restoring untouched low-precision data.
    inp = inp.contiguous()
    result = inp.float()
    touched = None
    # Each ordinary typed select owns its entire fresh dense output; there
    # is no indirect destination access or custom scalar/atomic kernel.
    # Each repeated update is added in logical order in FP32.
    for i in range(rows.numel()):
        row_mask = eq(positions, rows[i])
        mask = row_mask.expand(inp.shape).contiguous()
        result = where_self(mask, add(result, prepared[i]), result)
        if inp.dtype != torch.float32:
            touched = row_mask if touched is None else logical_or(touched, row_mask)
    if inp.dtype != torch.float32:
        # Cast once after all accumulated updates, and use the original
        # storage values for untouched elements (including signed zero).
        mask = touched.expand(inp.shape).contiguous()
        result = where_self(mask, result.to(inp.dtype), inp)
    return result


def _narrow_row_accumulate(inp, indices, values, *, inplace=False):
    _, axes, tensors, prepared = _prepare(inp, indices, values, accumulate=True)
    assert axes == (0,)
    rows = _normalized_rows(inp, tensors[0])
    _check_index_put_bounds(rows, inp.size(0))
    prepared = prepared.reshape((rows.numel(), *inp.shape[1:])).float()
    result = _ordered_row_add(inp, rows, prepared)
    return _finish_index_put(inp, result, inplace=inplace)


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
        or len(indices) != 1
        or not isinstance(indices[0], torch.Tensor)
        or indices[0].ndim != 1
        or not isinstance(values, torch.Tensor)
        or values.dtype != inp.dtype
    ):
        return False
    width = math.prod(inp.shape[1:])
    index = indices[0]
    if _integer_row_index(indices):
        count_bound = index.numel()
        if not 1 <= count_bound <= 2:
            return False
    elif (
        index.dtype == torch.bool
        and index.numel() == inp.size(0)
        and values.ndim != 0  # scalar masks already have a dense select path
    ):
        # A leading 1D boolean mask also denotes rows. Its length is the
        # safe cardinality bound, independent of the values' broadcast
        # layout. _prepare still validates and produces the actual indices.
        count_bound = index.numel()
    else:
        return False
    if not 0 < width * inp.element_size() < _SCATTER_GRANULE_BYTES:
        return False
    dense_bytes = inp.numel() * (inp.element_size() + 1) + count_bound * inp.shape[0]
    if count_bound > 2:
        # The cardinality of a mask with broadcast values is not available
        # from its shape. Bound its entire possible dense-select loop by
        # the cost of the granule-sized scatter writes, rather than assuming
        # the number of selected rows from a singleton value dimension.
        dense_bytes = count_bound * (
            inp.numel() * (inp.element_size() + 1) + inp.shape[0]
        )
    if count_bound and dense_bytes > count_bound * width * _SCATTER_GRANULE_BYTES:
        return False
    if inp.device.type == "npu":
        with torch_device_fn.device(inp.device):
            if torch_device_fn.is_current_stream_capturing():
                return False
    return True


def _expanded_short_row_update(inp, indices, values, accumulate):
    from flag_gems import add, arange, eq, where_self

    _, axes, tensors, prepared = _prepare(inp, indices, values, accumulate)
    assert axes == (0,)
    if indices[0].dtype == torch.bool:
        # normalize_indices has already produced one ordered nonnegative
        # coordinate per selected row. Retain that exact single normalization.
        rows = tensors[0].contiguous()
    else:
        rows = _normalized_rows(inp, tensors[0])
    _check_index_put_bounds(rows, inp.size(0))
    if rows.numel() == 0:
        # Functional index_put must return independent dense storage even
        # when a legal leading mask selects no rows.
        condition = torch.zeros(inp.shape, dtype=torch.bool, device=inp.device)
        return where_self(condition, inp, inp)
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
    # A dense-enough scalar slice selection can use joint logical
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
        not indexed
        or (len(indexed) > 1 and indexed[-1][0] != inp.ndim - 1)
        or any(
            not isinstance(index, torch.Tensor)
            or index.dtype not in (torch.int32, torch.int64)
            for _, index in indexed
        )
    ):
        return None
    if len(indexed) == 1:
        # Keep the established leading-row and ordered-add routes. A scalar
        # overwrite of a nonleading axis can select whole slices in place of
        # a scalar load followed by per-element indirect destination stores.
        axis, index = indexed[0]
        if accumulate or axis == 0 or index.ndim != 1:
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
    from flag_gems import add, any_dim, arange, eq, logical_and, where_self

    _, normalized_axes, tensors, prepared = _prepare(inp, indices, values, accumulate)
    assert normalized_axes == axes
    rows = []
    for axis, index in zip(axes, tensors):
        row = _normalized_rows(inp, index, axis=axis)
        _check_index_put_bounds(row, inp.size(axis))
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
    return _finish_index_put(inp, result, inplace=inplace)


def _axis_index_put(inp, indices, values, axis, *, accumulate=False, inplace=False):
    from .index_add import index_add, index_add_
    from .index_copy_ import index_copy, index_copy_

    _, axes, tensors, prepared = _prepare(inp, indices, values, accumulate)
    assert axes == (axis,)
    if prepared.numel() == 0:
        return inp if inplace else inp.clone()
    rows = _normalized_rows(inp, tensors[0], axis=axis)
    _check_index_put_bounds(rows, inp.size(axis))
    prepared = prepared.contiguous()
    if accumulate:
        return (index_add_ if inplace else index_add)(inp, axis, rows, prepared)
    return (index_copy_ if inplace else index_copy)(inp, axis, rows, prepared)


def _row_index_put_forward(
    inp, indices, values, accumulate, *, inplace=False, fp32_accumulate=False
):
    from .index_add import index_add, index_add_
    from .index_copy_ import (
        _index_copy__generic,
        _index_copy_generic,
        index_copy,
        index_copy_,
    )

    direct_copy = not accumulate and _aligned_row_update(
        inp, indices, values, accumulate
    )
    # Reuse the existing index-put metadata and broadcast contract, then the
    # established backend row copy/add operations.
    _, axes, tensors, values = _prepare(inp, indices, values, accumulate)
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
    _check_index_put_bounds(rows, inp.size(0))
    if direct_copy:
        # Public index_copy may independently choose the same padded
        # GatherScatterView. Call its established ordinary row provider.
        return (_index_copy__generic if inplace else _index_copy_generic)(
            inp, 0, rows, values
        )
    if _tensorview_complete_tiles(
        math.prod(inp.shape[1:]), inp.element_size(), rows.numel(), False
    ):
        return (index_copy_ if inplace else index_copy)(inp, 0, rows, values)
    return _row_copy_without_padded_tile(inp, rows, values, inplace)


def _row_copy_without_padded_tile(inp, rows, values, inplace):
    from .index_copy_ import index_copy_, index_copy_ascend_row_kernel

    # A sub-granule or unaligned row cannot be written by several neighboring
    # programs concurrently. Use the existing row-loop kernel with a single
    # owner for a ragged suffix; retain any prefix of complete TensorView
    # tiles. The ordinary row kernel masks every column and row index.
    out = inp if inplace else inp.clone()
    work = out if out.is_contiguous() else out.contiguous()
    width = math.prod(work.shape[1:])
    count = rows.numel()
    prefix = 0
    if width == next_pow2(width) and tile_fits_ub(width * work.element_size(), 1):
        block_t = tile_rows_for_ub(width * work.element_size(), 1, TV_BLOCK_T)
        prefix = min(count // block_t, _MAX_GRID) * block_t
    if prefix:
        index_copy_(work, 0, rows[:prefix], values[:prefix])
    if prefix < count:
        tail_rows = rows[prefix:].contiguous()
        tail_values = values[prefix:].contiguous()
        with torch_device_fn.device(work.device):
            index_copy_ascend_row_kernel[(1, 1)](
                work,
                tail_values,
                tail_rows,
                work.size(0),
                count - prefix,
                width,
                count - prefix,
                BLOCK_SIZE=256,
            )
    if work is not out:
        from flag_gems import copy_

        copy_(out, work)
    return out


@triton.jit
def _row_bounds_kernel(idx, flags, size, count, BLOCK: tl.constexpr):
    # Negative indices are legal. Validate the raw signed values before the
    # scatter, without materialising normalized indices or sharing an atomic.
    pid = tl.program_id(0)
    valid = tl.full((), 1, tl.int32)
    for start in range(pid * BLOCK, count, tl.num_programs(0) * BLOCK):
        offsets = start + tl.arange(0, BLOCK)
        rows = tl.load(idx + offsets, offsets < count, other=0)
        legal = (rows >= -size) & (rows < size)
        valid = tl.minimum(valid, tl.min(legal.to(tl.int32), 0))
    tl.store(flags + pid, valid)


def _validate_put_rows(idx, size):
    # Return device flags during capture. Each replay rechecks every row
    # before any program writes. Eager callers need a synchronous IndexError.
    with torch_device_fn.device(idx.device):
        capture = torch_device_fn.is_current_stream_capturing()
        count = idx.numel()
        # A single small readback avoids launching a separate reduction.
        if count <= 32 and not capture:
            if not all(-size <= i < size for i in idx.reshape(-1).cpu().tolist()):
                raise IndexError("index_put_ index out of bounds")
            return None
        block = 1024
        grid = min(CORE_NUM, 64, triton.cdiv(count, block))
        flags = torch.empty(grid, dtype=torch.int32, device=idx.device)
        launch(_row_bounds_kernel, grid, (idx, flags), (size, count, block))
        if capture:
            return flags
        if not all(flags.cpu().tolist()):
            raise IndexError("index_put_ index out of bounds")
        return None


@triton.jit
def _put_rows_kernel(
    dst,
    idx,
    src,
    flags,
    size,
    count,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
    CHECKS: tl.constexpr,
):
    if CHECKS:
        lanes = tl.arange(0, 64)
        valid_flags = tl.load(flags + lanes, lanes < CHECKS, other=1)
        if tl.min(valid_flags, 0) == 0:
            return
    # Each iteration writes one contiguous row. A vector of unrelated destination
    # addresses would turn a single row DMA into element-wise stores.
    for row in range(tl.program_id(0), count, tl.num_programs(0)):
        target = tl.load(idx + row)
        target = tl.where(target < 0, target + size, target)
        valid = (target >= 0) & (target < size)
        tl.device_assert(valid, "index_put_ index out of bounds")
        if valid:
            col = tl.arange(0, BLOCK)
            data = tl.load(src + row * WIDTH + col, col < WIDTH, other=0)
            tl.store(dst + target.to(tl.int32) * WIDTH + col, data, col < WIDTH)


def _index_put_forward(inp, indices, values, accumulate, *, inplace=False):
    # The autograd bridge only supplies the VJP. Its forward must choose the
    # same layout, accumulator precision and provider as a no-grad call.
    if (
        not isinstance(values, torch.Tensor)
        or values.dtype != inp.dtype
        or inp.is_neg()
        or values.is_neg()
        or inp.is_conj()
        or values.is_conj()
        or any(isinstance(i, torch.Tensor) and i.is_neg() for i in indices)
    ):
        common = _index_put_inplace_checked if inplace else _index_put_common_forward
        return common(inp, indices, values, accumulate)
    if inplace and not HAS_TENSORVIEW and not accumulate and len(indices) == 1:
        idx = indices[0]
        if (
            isinstance(idx, torch.Tensor)
            and idx.ndim <= 1
            and idx.dtype in (torch.int32, torch.int64)
            and isinstance(values, torch.Tensor)
            and inp.ndim > 0
            and 0 < inp.numel() < 2**31
            and 0 < values.numel() < 2**31
            and values.shape == idx.shape + inp.shape[1:]
            and inp.dtype == values.dtype
            and inp.device == idx.device == values.device
            and inp.is_contiguous()
            and values.is_contiguous()
            and idx.is_contiguous()
            and inp.dtype
            in (torch.float32, torch.float16, torch.bfloat16, torch.int32, torch.int64)
        ):
            width = inp.numel() // inp.size(0)
            if width <= 4096:
                count = idx.numel()
                flags = _validate_put_rows(idx, inp.size(0))
                # Bound the physical grid even when the compiler does not
                # automatically map multiple logical rows to each core.
                launch(
                    _put_rows_kernel,
                    min(count, CORE_NUM),
                    (inp, idx, values, flags if flags is not None else idx),
                    (
                        inp.size(0),
                        count,
                        width,
                        1 << (width - 1).bit_length(),
                        0 if flags is None else flags.numel(),
                    ),
                )
                return inp
    if _full_mask_accumulate_eligible(inp, indices, values, accumulate):
        return _full_mask_accumulate(inp, indices, values, inplace=inplace)
    if _point_accumulate_eligible(inp, indices, values, accumulate):
        return _point_accumulate(inp, indices, values, inplace=inplace)
    if _narrow_row_accumulate_eligible(inp, indices, values, accumulate):
        return _narrow_row_accumulate(inp, indices, values, inplace=inplace)
    if not inplace and _expanded_short_row_update_eligible(inp, indices, values):
        return _expanded_short_row_update(inp, indices, values, accumulate)
    axes = _dense_scalar_axes(inp, indices, values, accumulate)
    if axes is not None:
        return _dense_scalar_axes_update(
            inp, indices, values, axes, accumulate=accumulate, inplace=inplace
        )
    if _narrow_row_overwrite(inp, indices, values, accumulate):
        return _row_index_put_forward(inp, indices, values, accumulate, inplace=inplace)
    axis = _single_nonleading_axis(inp, indices, values, accumulate)
    if axis is None:
        axis = _short_scalar_add_axis(inp, indices, values, accumulate)
    if axis is not None:
        return _axis_index_put(
            inp, indices, values, axis, accumulate=accumulate, inplace=inplace
        )
    if mixed_overwrite_eligible(inp, indices, accumulate):
        return _mixed_overwrite(inp, indices, values, inplace=inplace)
    return _index_put_rows(inp, indices, values, accumulate, inplace=inplace)


def index_put(inp, indices, values, accumulate=False):
    logger.debug("GEMS_ASCEND INDEX_PUT")
    indices = list(indices)
    if _index_put_needs_autograd(inp, values):
        return VendorIndexPutImplBackwardFunction.apply(
            inp, indices, values, accumulate, _index_put_forward
        )
    return _index_put_forward(inp, indices, values, accumulate)


def index_put_(inp, indices, values, accumulate=False):
    logger.debug("GEMS_ASCEND INDEX_PUT_")
    indices = list(indices)
    # Validate the original views before any normalization, readback or write.
    _check_index_put_write_operands(inp, indices, values, accumulate)
    return _index_put_forward(inp, indices, values, accumulate, inplace=True)


def _index_put_impl_(inp, indices, values, accumulate=False, unsafe=False):
    logger.debug("GEMS_ASCEND _INDEX_PUT_IMPL_")
    # Match the common checked implementation's unsafe contract, while
    # preserving the same Ascend selection as the public in-place operator.
    return index_put_(inp, indices, values, accumulate)
