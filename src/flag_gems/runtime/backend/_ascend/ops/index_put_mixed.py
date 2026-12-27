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

"""Small ordered paired-coordinate updates using existing dense selects.

Two dimensions are combined into one logical predicate per pair. The updates
retain logical pair order and do not form a Cartesian product of two axes.
There is intentionally no new indirect destination-store Triton kernel.
"""

import logging

import torch

from flag_gems.runtime import torch_device_fn
from flag_gems.utils.indexing_kernels import clone_strided

logger = logging.getLogger(__name__)

_MAX_PAIRS = 128
_MAX_LOGICAL_VISITS = 4 * (1 << 20)


def mixed_pair_overwrite_eligible(inp, indices, values, accumulate):
    """Metadata-only gate; it deliberately does not read device index values."""
    if (
        accumulate
        or inp.ndim != 3
        or not inp.is_contiguous()
        or inp.numel() == 0
        or inp.dtype not in (torch.float16, torch.bfloat16, torch.float32)
        or inp.is_neg()
        or len(indices) < 2
        or any(not isinstance(index, torch.Tensor) for index in indices[:2])
        or any(index is not None for index in indices[2:])
    ):
        return False
    if any(
        index.device != inp.device
        or index.dtype not in (torch.int32, torch.int64)
        or index.ndim != 1
        or index.is_neg()
        for index in indices[:2]
    ):
        return False
    try:
        shape = torch.broadcast_shapes(indices[0].shape, indices[1].shape)
        count = shape[0]
        target_shape = (count, inp.size(2))
        torch.broadcast_shapes(values.shape, target_shape)
    except (RuntimeError, IndexError):
        return False
    if (
        not 0 < count <= _MAX_PAIRS
        or count * inp.numel() > _MAX_LOGICAL_VISITS
        or (isinstance(values, torch.Tensor) and values.numel() == 0)
    ):
        return False
    if isinstance(values, torch.Tensor) and (
        values.device != inp.device or values.dtype != inp.dtype or values.is_neg()
    ):
        return False
    if inp.device.type == "npu":
        with torch_device_fn.device(inp.device):
            # Both indices must be synchronously checked before any write.
            if torch_device_fn.is_current_stream_capturing():
                return False
    return True


def nonleading_slice_overwrite_eligible(inp, indices, values, accumulate):
    """Accept one small full-slice selection on a nonleading dimension."""
    if (
        accumulate
        or inp.ndim != 4
        or not inp.is_contiguous()
        or inp.numel() == 0
        # The official Ascend CI only exposed a legal FP32 slice case. Keep
        # unrelated low-precision and multidimensional scatter contracts intact.
        or inp.dtype != torch.float32
        or inp.is_neg()
        or len(indices) != inp.ndim
        or not isinstance(values, torch.Tensor)
        or values.ndim == 0
        or values.device != inp.device
        or values.dtype != inp.dtype
        or values.is_neg()
    ):
        return False
    indexed = [(axis, index) for axis, index in enumerate(indices) if index is not None]
    if len(indexed) != 1:
        return False
    axis, index = indexed[0]
    if (
        not 0 < axis < inp.ndim
        or not isinstance(index, torch.Tensor)
        or index.device != inp.device
        or index.dtype not in (torch.int32, torch.int64)
        or index.ndim != 1
        or index.numel() <= 1
        or index.numel() > 128
        or index.is_neg()
    ):
        return False
    count = index.numel()
    shape = (*inp.shape[:axis], count, *inp.shape[axis + 1 :])
    try:
        torch.broadcast_shapes(values.shape, shape)
    except RuntimeError:
        return False
    if count * inp.numel() > _MAX_LOGICAL_VISITS:
        return False
    if inp.device.type == "npu":
        with torch_device_fn.device(inp.device):
            if torch_device_fn.is_current_stream_capturing():
                return False
    return True


def nonleading_slice_overwrite(inp, indices, values, *, inplace=False):
    """Apply whole logical slices in index order, without indirect stores."""
    from flag_gems.ops.index_put import _normalized_rows, _prepare

    from .index_add import _assert_index_in_bounds

    if inplace:
        from .index_put import _check_index_put_write_operands

        _check_index_put_write_operands(inp, indices, values)
    logger.debug("GEMS_ASCEND INDEX_PUT_MIXED_NONLEADING_SLICE")
    _, axes, tensors, prepared = _prepare(inp, indices, values)
    assert len(axes) == 1 and 0 < axes[0] < inp.ndim
    axis = axes[0]
    expected_shape = tuple(inp.size(i) for i in axes)
    assert expected_shape == (inp.size(axis),)
    # _prepare places the advanced index at `axis` when it is the sole index
    # tensor; prefix and suffix remain in their physical order.
    assert tuple(prepared.shape) == (
        *inp.shape[:axis],
        tensors[0].numel(),
        *inp.shape[axis + 1 :],
    )
    if torch.is_grad_enabled() and (inp.requires_grad or values.requires_grad):
        raise RuntimeError("nonleading slice overwrite requires the autograd provider")
    rows = _normalized_rows(inp, tensors[0], axis=axis)
    _assert_index_in_bounds(rows, inp.size(axis))
    from flag_gems import arange, copy_, eq, where_self

    positions = arange(inp.size(axis), dtype=torch.int64, device=inp.device)
    shape = [1] * inp.ndim
    shape[axis] = -1
    positions = positions.reshape(shape)
    result = inp
    for offset, row in enumerate(rows):
        # A single one-dimensional index names one real axis. The prepared
        # payload has prefix/index/suffix layout; no transposition is needed.
        condition = eq(positions, rows[offset]).expand(inp.shape).contiguous()
        # Keep the indexed axis explicit. Removing it would make a rank-4
        # select broadcast a rank-3 payload along the wrong (trailing) axes.
        prepared_slice = prepared[(slice(None),) * axis + (offset,)].unsqueeze(axis)
        result = where_self(condition, prepared_slice, result)
    if inplace:
        return copy_(inp, result)
    return result


def mixed_pair_overwrite(inp, indices, values, *, accumulate=False, inplace=False):
    logger.debug("GEMS_ASCEND INDEX_PUT_MIXED_PAIR")
    from flag_gems.ops.index_put import _normalized_rows, _prepare

    from .index_add import _assert_index_in_bounds

    _, axes, tensors, prepared = _prepare(inp, indices, values)
    assert not accumulate
    if torch.is_grad_enabled() and (inp.requires_grad or values.requires_grad):
        raise RuntimeError("paired overwrite requires the autograd provider")
    assert axes == (0, 1) and len(tensors) == 2
    assert prepared.ndim == 2 and prepared.device == inp.device
    count = tensors[0].shape[0]
    if count == 0:
        return inp if inplace else clone_strided(inp)
    rows = _normalized_rows(inp, tensors[0], axis=0)
    cols = _normalized_rows(inp, tensors[1], axis=1)
    # Both axes are checked before any output allocation or mutation.
    _assert_index_in_bounds(rows, inp.size(0))
    _assert_index_in_bounds(cols, inp.size(1))
    from flag_gems import arange, copy_, eq, logical_and, where_self

    positions = arange(inp.size(0), dtype=torch.int64, device=inp.device)
    positions = positions.reshape((-1, 1, 1))
    col_positions = arange(inp.size(1), dtype=torch.int64, device=inp.device)
    col_positions = col_positions.reshape((1, -1, 1))
    # Broadcast rows and cols here have already been logically expanded by
    # _prepare. This conjunction preserves every exact (row, col) pair.
    selected_rows = rows.reshape((-1, 1, 1, 1))
    selected_cols = cols.reshape((-1, 1, 1, 1))
    predicate = logical_and(
        eq(positions, selected_rows), eq(col_positions, selected_cols)
    )
    result = inp
    for pair in range(predicate.shape[0]):
        condition = predicate[pair].expand(inp.shape).contiguous()
        result = where_self(condition, prepared[pair], result)
    if inplace:
        return copy_(inp, result)
    if result.stride() == inp.stride():
        return result
    out = clone_strided(inp)
    return copy_(out, result)
