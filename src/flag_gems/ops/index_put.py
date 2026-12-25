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

import logging
import math

import torch
import triton
import triton.language as tl

from flag_gems import runtime
from flag_gems.ops.cat import cat
from flag_gems.ops.cumsum import cumsum
from flag_gems.ops.index_fill import index_fill
from flag_gems.ops.index_select import index_select
from flag_gems.runtime import torch_device_fn
from flag_gems.utils.indexing_kernels import (
    clone_strided,
    copy_strided,
    launch_index,
    normalize_indices,
)
from flag_gems.utils.memory_overlap import assert_no_overlap

logger = logging.getLogger(__name__)


def get_max_rank_shape(indices):
    tensors = [x for x in indices if x is not None]
    return list(torch.broadcast_shapes(*(x.shape for x in tensors)))


def broadcast_indices(indices, target_shape):
    for i, tensor in enumerate(indices):
        if tensor is not None:
            indices[i] = tensor.expand(target_shape)


def _prepare(inp, indices, values):
    if not isinstance(values, torch.Tensor):
        raise TypeError("values must be a tensor")
    if values.dtype != inp.dtype:
        raise RuntimeError("source and destination dtypes must match")
    if values.device != inp.device:
        if values.device.type != "cpu" or values.numel() != 1:
            raise RuntimeError("values must be on the input device")
        values = values.to(device=inp.device)
    view, axes, tensors, shape = normalize_indices(inp, list(indices))
    if not axes:
        raise ValueError("At least one non-None index tensor is required")
    # Scalar values remain zero-stride views; never materialize them with item().
    values = values.expand(shape)
    return view, axes, tensors, values


def index_put(inp, indices, values, accumulate=False):
    logger.debug("GEMS INDEX_PUT")
    if (
        torch.is_grad_enabled()
        and isinstance(inp, torch.Tensor)
        and (
            inp.requires_grad
            or (isinstance(values, torch.Tensor) and values.requires_grad)
        )
    ):
        # This Torch build has no standalone ``aten::_index_put_impl_backward_``
        # schema, so a differentiable forward is routed through the FlagGems
        # autograd bridge to reach the Triton backward kernel.
        from flag_gems.ops.index_put_impl_backward_ import IndexPutImplBackwardFunction

        out = inp.clone()
        return IndexPutImplBackwardFunction.apply(
            out, list(indices), values, accumulate
        )

    if runtime.device.vendor_name == "nvidia":
        indices = list(indices)
        cuda = _index_put_cuda_forward(inp, indices, values, accumulate)
        if cuda is not None:
            return cuda

    view, axes, tensors, values = _prepare(inp, indices, values)
    out = clone_strided(inp)
    # normalize_indices only adds singleton axes for scalar boolean indices.
    # Recreate that view on the cloned destination, whose strides may differ
    # from an expanded source. The normalized indices/values are reused.
    out_view = out.view(view.shape) if view.ndim != inp.ndim else out
    return _index_put_prepared(out, out_view, axes, tensors, values, accumulate)


@triton.jit
def _index_put_mask_count(Mask, Counts, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    pos = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    take = tl.load(Mask + pos, pos < N, False)
    tl.store(Counts + pid, tl.sum(take.to(tl.int32), 0))


@triton.jit
def _index_put_masked(
    X,
    Mask,
    Value,
    Counts,
    Out,
    N,
    K,
    ACCUMULATE: tl.constexpr,
    SCALAR: tl.constexpr,
    SINGLE_TILE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    pos = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    valid = pos < N
    take = tl.load(Mask + pos, valid, False)
    x = tl.load(X + pos, valid, 0)
    if SCALAR:
        v = tl.load(Value)
    else:
        local = tl.cumsum(take.to(tl.int32), 0)
        if SINGLE_TILE:
            tl.store(Counts, tl.sum(take.to(tl.int32), 0))
            prior = 0
        else:
            prior = tl.load(Counts + pid - 1, pid > 0, 0)
        index = prior + local - 1
        v = tl.load(Value + index, take & (index < K), 0)
    if ACCUMULATE:
        v = x + v
    tl.store(Out + pos, tl.where(take, v, x), valid)


def _index_put_full_mask(inp, mask, values, accumulate):
    n = inp.numel()
    k = values.numel()
    scalar = k == 1
    out = torch.empty_like(inp)
    if not n:
        if k > 1:
            raise RuntimeError(
                "shape mismatch: value tensor cannot be broadcast to an empty selection"
            )
        return out
    single_tile = n <= 4096
    block = triton.next_power_of_2(n) if single_tile else 1024
    tiles = triton.cdiv(n, block)
    counts = values
    with torch_device_fn.device(inp.device):
        if not scalar:
            counts = torch.empty(tiles, dtype=torch.int32, device=inp.device)
            if not single_tile:
                _index_put_mask_count[(tiles,)](mask, counts, n, block)
                counts = cumsum(
                    counts, 0, dtype=torch.int64 if n >= 2**31 else torch.int32
                )
        _index_put_masked[(tiles,)](
            inp,
            mask,
            values,
            counts,
            out,
            n,
            k,
            accumulate,
            scalar,
            single_tile,
            block,
            num_warps=4,
        )
        if not scalar and k != counts[-1].item():
            raise RuntimeError(
                "shape mismatch: value tensor does not match the number of selected elements"
            )
    return out


@triton.jit(debug=True)
def _index_put_dense(
    X,
    Index,
    V,
    COUNT,
    WIDTH: tl.constexpr,
    SHAPE: tl.constexpr,
    INDEX_SHAPE: tl.constexpr,
    INDEX_STRIDES: tl.constexpr,
    VALUE_SHAPE: tl.constexpr,
    VALUE_STRIDES: tl.constexpr,
    ACCUMULATE: tl.constexpr,
    BLOCK: tl.constexpr,
    WIDE: tl.constexpr,
):
    pid = tl.program_id(0)
    if WIDE:
        pid = pid.to(tl.int64)
    pos = pid * BLOCK + tl.arange(0, BLOCK)
    i = pos // WIDTH
    index_coordinates = ()
    for axis in tl.static_range(len(INDEX_SHAPE) - 1, -1, -1):
        index_coordinates = (i % INDEX_SHAPE[axis],) + index_coordinates
        i //= INDEX_SHAPE[axis]
    valid = pos < COUNT
    dst = tl.full((BLOCK,), 0, pos.dtype)
    for axis in tl.static_range(len(Index)):
        idx_offset = tl.full((BLOCK,), 0, tl.int64)
        for j in tl.static_range(len(INDEX_SHAPE)):
            idx_offset += index_coordinates[j] * INDEX_STRIDES[axis][j]
        idx = tl.load(Index[axis] + idx_offset, pos < COUNT, 0)
        if WIDE:
            idx = idx.to(tl.int64)
        idx = tl.where(idx < 0, idx + SHAPE[axis], idx)
        valid &= (idx >= 0) & (idx < SHAPE[axis])
        tl.device_assert(
            (pos >= COUNT) | ((idx >= 0) & (idx < SHAPE[axis])), "index out of bounds"
        )
        dst = dst * SHAPE[axis] + idx.to(pos.dtype)
    value_offset = tl.full((BLOCK,), 0, tl.int64)
    remaining = pos
    for axis in tl.static_range(len(VALUE_SHAPE) - 1, -1, -1):
        value_offset += (remaining % VALUE_SHAPE[axis]) * VALUE_STRIDES[axis]
        remaining //= VALUE_SHAPE[axis]
    value = tl.load(V + value_offset, valid, 0)
    out = X + dst * WIDTH + pos % WIDTH
    if ACCUMULATE:
        tl.atomic_add(out, value, valid, sem="relaxed")
    else:
        tl.store(out, value, valid)


def _index_put_cuda_dense_forward(inp, indices, values, accumulate):
    if not isinstance(values, torch.Tensor):
        return None
    device, dtype = inp.device, inp.dtype
    n_index = len(indices)
    if not (
        runtime.device.vendor_name == "nvidia"
        and 0 < n_index <= inp.ndim
        and inp.is_contiguous()
        and not inp.is_neg()
        and not values.is_neg()
        and values.device == device
        and values.dtype == dtype
        and dtype
        in (
            torch.float16,
            torch.bfloat16,
            torch.float32,
            torch.float64,
            torch.int32,
            torch.int64,
        )
        and (
            not accumulate
            or dtype in (torch.float32, torch.float64, torch.int32, torch.int64)
        )
        and all(
            isinstance(i, torch.Tensor)
            and not i.is_neg()
            and i.dtype in (torch.int64, torch.int32)
            and i.device == device
            for i in indices
        )
    ):
        return None
    input_shape = inp.shape
    tail_shape = input_shape[n_index:]
    try:
        index_shape = torch.broadcast_shapes(*(i.shape for i in indices))
        indices = tuple(i.broadcast_to(index_shape) for i in indices)
        target = (*index_shape, *tail_shape)
        values = values.broadcast_to(target)
    except RuntimeError:
        # Leave invalid shapes to the common path and its existing errors.
        return None
    count = values.numel()
    input_numel = inp.numel()
    if not input_numel or not count:
        return None
    # Preserve the accepted contiguous CUDA out-of-place clone. Noncontiguous
    # and general checked paths retain their original clone_strided dispatch.
    out = inp.clone()
    width = math.prod(tail_shape)
    block = 128 if count < 4096 else 512
    index_strides = tuple(i.stride() for i in indices)
    value_strides = values.stride()
    # Pointers already include storage_offset. Use the exact maximum relative
    # element offset of each broadcast view; reuse these same strides at launch.
    wide = max(input_numel, count) >= 2**31
    if not wide:
        for shape, strides in zip(
            (index_shape,) * n_index + (target,), (*index_strides, value_strides)
        ):
            end = 0
            for size, stride in zip(shape, strides):
                end += (size - 1) * stride
            if end >= 2**31:
                wide = True
                break
    with torch_device_fn.device(device):
        _index_put_dense[(triton.cdiv(count, block),)](
            out,
            indices,
            values,
            count,
            width,
            tuple(input_shape[:n_index]),
            index_shape,
            index_strides,
            target,
            value_strides,
            accumulate,
            block,
            wide,
            num_warps=4,
        )
    return out


def _index_put_cuda_forward(inp, indices, values, accumulate):
    if (
        runtime.device.vendor_name == "nvidia"
        and isinstance(values, torch.Tensor)
        and len(indices) == 1
        and isinstance(indices[0], torch.Tensor)
        and indices[0].dtype == torch.bool
        and indices[0].ndim > 0
        and indices[0].shape == inp.shape
        and indices[0].is_contiguous()
        and inp.is_contiguous()
        and values.ndim <= 1
        and values.is_contiguous()
        and values.dtype == inp.dtype
        and values.device == indices[0].device == inp.device
        and not inp.is_complex()
        and (not accumulate or inp.dtype != torch.bool)
        and not (inp.is_neg() or values.is_neg())
    ):
        return _index_put_full_mask(inp, indices[0], values, accumulate)
    return _index_put_cuda_dense_forward(inp, indices, values, accumulate)


def index_put_backward(grad_output, indices, inp_size, accumulate=False):
    """Backward of ``index_put`` with respect to ``inp`` and ``values``.

    With accumulation the ``inp`` gradient is the output gradient unchanged
    and the ``values`` gradient gathers it at the indices; without
    accumulation the ``inp`` gradient zeroes the assigned positions first.
    """
    logger.debug("GEMS INDEX_PUT_BACKWARD")
    if accumulate:
        grad_inp = grad_output
    else:
        grad_inp = index_fill(grad_output, 0, cat(list(indices), dim=0), 0)
    grad_values = index_select(grad_output, 0, cat(list(indices), dim=0))
    return grad_inp, grad_values


def index_put_(inp, indices, values, accumulate=False):
    logger.debug("GEMS INDEX_PUT_")
    indices = list(indices)
    if not isinstance(values, torch.Tensor):
        raise TypeError("values must be a tensor")
    # ATen permits a CPU scalar + a single boolean mask to take masked_fill.
    # Normalization snapshots that mask before our write kernel as well.
    masks = [index for index in indices if index is not None]
    scalar_mask_fill = (
        not accumulate
        and values.device.type == "cpu"
        and values.numel() == 1
        and len(masks) == 1
        and isinstance(masks[0], torch.Tensor)
        and masks[0].dtype in (torch.bool, torch.uint8)
        and masks[0].device == inp.device
    )
    if not scalar_mask_fill:
        assert_no_overlap(inp, values)
        for index in indices:
            if isinstance(index, torch.Tensor):
                assert_no_overlap(inp, index)
    if torch._debug_has_internal_overlap(inp) == 1:
        raise RuntimeError("index_put destination has internal overlap")
    view, axes, tensors, values = _prepare(inp, indices, values)
    return _index_put_prepared(inp, view, axes, tensors, values, accumulate)


def _index_put_prepared(inp, view, axes, tensors, values, accumulate):
    # Avoid allocating an accumulation workspace for an empty selection.
    if values.numel() == 0:
        return inp
    # Wider atomic workspaces cover storage dtypes without portable atomics.
    dtype = view.dtype
    workspace_dtype = None
    if accumulate and dtype in (torch.float16, torch.bfloat16):
        workspace_dtype = torch.float32
    elif accumulate and dtype in (torch.bool, torch.uint8, torch.int8, torch.int16):
        workspace_dtype = torch.int32
    if workspace_dtype is not None:
        work = clone_strided(view, dtype=workspace_dtype)
        vals = clone_strided(values, dtype=workspace_dtype)
        launch_index(work, axes, tensors, vals, mode="add")
        copy_strided(work, view)
    else:
        launch_index(view, axes, tensors, values, mode="add" if accumulate else "put")
    return inp


def _index_put_impl_(inp, indices, values, accumulate=False, unsafe=False):
    logger.debug("GEMS _INDEX_PUT_IMPL_")
    # unsafe may relax checks, but never requires bypassing the checked path.
    return index_put_(inp, indices, values, accumulate)
