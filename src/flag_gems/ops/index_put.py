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
from flag_gems.ops.argsort import argsort
from flag_gems.ops.clone import _allocate_preserve_format
from flag_gems.ops.cumsum import cumsum
from flag_gems.runtime import torch_device_fn
from flag_gems.utils.indexing_kernels import (
    clone_strided,
    copy_strided,
    launch_index,
    normalize_indices,
)
from flag_gems.utils.memory_overlap import assert_no_overlap

logger = logging.getLogger(__name__)


@triton.jit
def _offset(position, SHAPE: tl.constexpr, STRIDES: tl.constexpr):
    offset = tl.full(position.shape, 0, tl.int64)
    for axis in tl.static_range(len(SHAPE) - 1, -1, -1):
        offset += (position % SHAPE[axis]) * STRIDES[axis]
        position //= SHAPE[axis]
    return offset


@triton.jit
def _index_put_keys(
    Indices,
    Keys,
    Invalid,
    COUNT,
    INDEX_SHAPE: tl.constexpr,
    INDEX_STRIDES: tl.constexpr,
    OUT_SHAPE: tl.constexpr,
    OUT_STRIDES: tl.constexpr,
    BLOCK: tl.constexpr,
):
    for tile in range(tl.program_id(0), tl.cdiv(COUNT, BLOCK), tl.num_programs(0)):
        position = tile.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        key = tl.full((BLOCK,), 0, tl.int64)
        valid = position < COUNT
        for axis in tl.static_range(len(OUT_SHAPE)):
            cursor = position
            offset = tl.full((BLOCK,), 0, tl.int64)
            for dim in tl.static_range(len(INDEX_SHAPE) - 1, -1, -1):
                offset += (cursor % INDEX_SHAPE[dim]) * INDEX_STRIDES[axis][dim]
                cursor //= INDEX_SHAPE[dim]
            index = tl.load(Indices[axis] + offset, position < COUNT, 0).to(tl.int64)
            index = tl.where(index < 0, index + OUT_SHAPE[axis], index)
            valid &= (index >= 0) & (index < OUT_SHAPE[axis])
            key += index * OUT_STRIDES[axis]
        if tl.sum(((position < COUNT) & ~valid).to(tl.int32), 0) != 0:
            tl.atomic_xchg(Invalid, 1)
        tl.store(Keys + position, key, position < COUNT)


@triton.jit
def _index_put_ordered_kernel(
    Out,
    Values,
    Keys,
    Order,
    COUNT,
    SLICE_SIZE,
    SLICE_TILES,
    INDEX_SHAPE: tl.constexpr,
    SLICE_SHAPE: tl.constexpr,
    OUT_STRIDES: tl.constexpr,
    VALUE_INDEX_STRIDES: tl.constexpr,
    VALUE_SLICE_STRIDES: tl.constexpr,
    ACC_DTYPE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    for tile in range(
        tl.program_id(0).to(tl.int64),
        COUNT.to(tl.int64) * SLICE_TILES,
        tl.num_programs(0),
    ):
        start = tile // SLICE_TILES
        position = tl.load(Order + start).to(tl.int64)
        key = tl.load(Keys + position)
        previous_position = tl.load(Order + start - 1, start > 0, 0).to(tl.int64)
        previous = tl.load(Keys + previous_position, start > 0, -1)
        if (key >= 0) & (key != previous):
            col = (tile % SLICE_TILES) * BLOCK + tl.arange(0, BLOCK)
            dest = key + _offset(col, SLICE_SHAPE, OUT_STRIDES)
            value_col = _offset(col, SLICE_SHAPE, VALUE_SLICE_STRIDES)
            valid = col < SLICE_SIZE
            acc = tl.load(Out + dest, valid, 0).to(ACC_DTYPE)
            row = start
            row_key = key
            while (row < COUNT) & (row_key == key):
                value_row = _offset(position, INDEX_SHAPE, VALUE_INDEX_STRIDES)
                acc += tl.load(Values + value_row + value_col, valid, 0).to(ACC_DTYPE)
                row += 1
                position = tl.load(Order + row, row < COUNT, 0).to(tl.int64)
                row_key = tl.load(Keys + position, row < COUNT, -1)
            tl.store(Out + dest, acc, valid)


def _index_put_ordered(inp, indices, values):
    indexed_dims = len(indices)
    index_shape = tuple(indices[0].shape)
    slice_shape = tuple(inp.shape[indexed_dims:])
    count = indices[0].numel()
    slice_size = values.numel() // count
    keys = torch.empty(count, dtype=torch.int64, device=inp.device)
    block = min(128, triton.next_power_of_2(slice_size))
    slice_tiles = triton.cdiv(slice_size, block)
    with torch_device_fn.device(inp.device):
        invalid = torch.zeros((), device=inp.device, dtype=torch.int32)
        _index_put_keys[(min(triton.cdiv(count, 256), 65535),)](
            tuple(indices),
            keys,
            invalid,
            count,
            index_shape,
            tuple(index.stride() for index in indices),
            tuple(inp.shape[:indexed_dims]),
            inp.stride()[:indexed_dims],
            256,
        )
        # Validate before any write, even with device assertions disabled.
        if invalid.item():
            raise IndexError("index out of bounds")
        # The merge argsort orders equal keys by their original positions.
        order = argsort(keys)
        _index_put_ordered_kernel[(min(count * slice_tiles, 65535),)](
            inp,
            values,
            keys,
            order,
            count,
            slice_size,
            slice_tiles,
            index_shape,
            slice_shape,
            inp.stride()[indexed_dims:],
            values.stride()[: len(index_shape)],
            values.stride()[len(index_shape) :],
            tl.float64 if inp.dtype == torch.float64 else tl.float32,
            block,
            num_warps=1,
        )
    return inp


def get_max_rank_shape(indices):
    tensors = [x for x in indices if x is not None]
    return list(torch.broadcast_shapes(*(x.shape for x in tensors)))


def broadcast_indices(indices, target_shape):
    for i, tensor in enumerate(indices):
        if tensor is not None:
            indices[i] = tensor.expand(target_shape)


def _is_cpu_scalar_mask_fill(inp, indices, values, accumulate):
    if accumulate or values.device.type != "cpu" or values.numel() != 1:
        return False
    masks = [index for index in indices if index is not None]
    masked = (
        len(masks) == 1
        and isinstance(masks[0], torch.Tensor)
        and masks[0].device == inp.device
    )
    if masked and masks[0].dtype == torch.uint8:
        raise RuntimeError("masked_fill_ only supports boolean masks")
    return masked and masks[0].dtype == torch.bool


def _validate_index_put_values(inp, values, indices=(), accumulate=False):
    if not isinstance(values, torch.Tensor):
        raise TypeError("values must be a tensor")
    if _is_cpu_scalar_mask_fill(inp, indices, values, accumulate):
        # ATen masked_fill uses checked scalar conversion. Casting the tensor
        # directly would silently wrap out-of-range integers. Only read CPU data.
        values = values.reshape(())
        if values.dtype != inp.dtype:
            scalar = values.item()
            if (
                inp.dtype in (torch.float16, torch.bfloat16)
                and math.isfinite(scalar.real)
                and abs(scalar.real) > torch.finfo(inp.dtype).max
            ):
                raise RuntimeError(
                    f"value cannot be converted to {inp.dtype} without overflow"
                )
            values = torch.full((), scalar, dtype=inp.dtype, device="cpu")
    elif values.dtype != inp.dtype:
        raise RuntimeError("source and destination dtypes must match")
    if values.device != inp.device:
        if values.device.type != "cpu" or values.ndim != 0:
            raise RuntimeError("values must be on the input device")
        values = values.to(device=inp.device)
    return values


def _canonicalize_mask_slices(inp, indices, values, accumulate):
    # The masked_fill shortcut counts only slices before the mask. A trailing
    # None does not consume another axis after a multidimensional mask.
    if (
        1 < len(indices) <= inp.ndim
        and indices[-1] is None
        and isinstance(values, torch.Tensor)
        and _is_cpu_scalar_mask_fill(inp, indices, values, accumulate)
    ):
        axis = next(i for i, index in enumerate(indices) if index is not None)
        return indices[: axis + 1]
    return indices


def _prepare(inp, indices, values, accumulate=False):
    indices = _canonicalize_mask_slices(inp, indices, values, accumulate)
    values = _validate_index_put_values(inp, values, indices, accumulate)
    view, axes, tensors, shape = normalize_indices(inp, indices)
    if not axes:
        raise ValueError("At least one non-None index tensor is required")
    # Broadcast values remain zero-stride views, including during accumulation.
    values = values.expand(shape)
    return view, axes, tensors, values


def _index_put_needs_autograd(inp, values):
    return (
        torch.is_grad_enabled()
        and isinstance(inp, torch.Tensor)
        and (
            inp.requires_grad
            or (isinstance(values, torch.Tensor) and values.requires_grad)
        )
    )


def index_put(inp, indices, values, accumulate=False):
    logger.debug("GEMS INDEX_PUT")
    if _index_put_needs_autograd(inp, values):
        return VendorIndexPutImplBackwardFunction.apply(
            inp, list(indices), values, accumulate, _index_put_common_forward
        )
    if runtime.device.vendor_name == "nvidia":
        indices = list(indices)
        cuda = _index_put_cuda_forward(inp, indices, values, accumulate)
        if cuda is not None:
            return cuda
    return _index_put_common_forward(inp, indices, values, accumulate)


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


def _index_put_common_forward(inp, indices, values, accumulate):
    indices = list(indices)
    if inp.device.type == "npu":
        masked = _scalar_mask_index_put(inp, indices, values, accumulate, inplace=False)
        if masked is not None:
            return masked
    view, axes, tensors, values = _prepare(inp, indices, values, accumulate)
    # ATen clones with Preserve before the write. In particular, a dense
    # transpose needs its exact strides even if empty_like would pack it.
    out = copy_strided(inp, _allocate_preserve_format(inp))
    # normalize_indices only adds singleton axes for scalar boolean indices.
    # Recreate that view on the cloned destination, whose strides may differ
    # from an expanded source. The normalized indices/values are reused.
    out_view = out.view(view.shape) if view.ndim != inp.ndim else out
    return _index_put_prepared(out, out_view, axes, tensors, values, accumulate)


def _integer_row_index(indices):
    return (
        len(indices) == 1
        and isinstance(indices[0], torch.Tensor)
        and indices[0].dtype in (torch.int32, torch.int64)
    )


def _normalized_rows(inp, index, axis=0):
    # index_put permits negative row indices; index_select/index_copy do not.
    # Keep invalid values invalid rather than silently mapping them into bounds.
    from flag_gems import where_self

    index = index.to(device=inp.device, dtype=torch.int64).reshape(-1)
    if index.numel() == 0:
        return index.contiguous()
    if index.is_neg():
        index = clone_strided(index)
    return where_self(index < 0, index + inp.size(axis), index).contiguous()


def _row_index_put_backward(grad, index, accumulate, need_input=True, need_values=True):
    from flag_gems import index_fill as device_index_fill
    from flag_gems import index_select as device_index_select

    rows = _normalized_rows(grad, index)
    grad_inp = grad_values = None
    if need_input:
        grad_inp = (
            grad
            if accumulate or rows.numel() == 0
            else device_index_fill(grad, 0, rows, 0)
        )
    if need_values:
        shape = (*index.shape, *grad.shape[1:])
        if rows.numel() == 0 or grad.numel() == 0:
            grad_values = torch.empty(shape, dtype=grad.dtype, device=grad.device)
        else:
            grad_values = device_index_select(grad, 0, rows).reshape(shape)
    return grad_inp, grad_values


def _index_put_backward(
    grad, indices, accumulate, need_input=True, need_values=True, forward_impl=None
):
    if _integer_row_index(indices) and not grad.is_neg():
        return _row_index_put_backward(
            grad, indices[0], accumulate, need_input, need_values
        )

    # None slots are basic slices. Adjacent advanced axes keep their position,
    # whereas separated axes move the broadcast dimensions to the front.
    grad_inp = grad if need_input and accumulate else None
    grad_values = None
    if not need_values and (accumulate or not need_input):
        return grad_inp, grad_values
    view, axes, tensors, shape = normalize_indices(grad, indices)
    if not axes:
        raise ValueError("At least one non-None index tensor is required")
    if need_values:
        grad_values = torch.empty(shape, device=grad.device, dtype=grad.dtype)
        launch_index(view, axes, tensors, grad_values, mode="gather")
    if need_input and not accumulate:
        zeros = torch.zeros((), device=grad.device, dtype=grad.dtype).expand(shape)
        if forward_impl is None and grad.device.type == "npu":
            # Explicit backward callers must also avoid indirect slice writes.
            from flag_gems import index_put as forward_impl

        if forward_impl is None or forward_impl is _index_put_common_forward:
            grad_inp = clone_strided(grad)
            target = grad_inp.view(view.shape) if view.ndim != grad.ndim else grad_inp
            launch_index(target, axes, tensors, zeros, mode="put")
        else:
            grad_inp = forward_impl(grad, indices, zeros, False)
    return grad_inp, grad_values


class VendorIndexPutImplBackwardFunction(torch.autograd.Function):
    """Preserve an existing backend forward and implement its actual VJP.

    The raw backend writes into fresh output storage; the bridge registers both
    differentiable operands. For dim-0 integer indexing, use the established
    vendor fill/gather operations instead of a separate scatter flags kernel.
    """

    @staticmethod
    def forward(ctx, inp, indices, values, accumulate, forward_impl):
        indices = _canonicalize_mask_slices(inp, indices, values, accumulate)
        result = forward_impl(inp, indices, values, accumulate)
        ctx.index_slots = tuple(index is not None for index in indices)
        ctx.save_for_backward(*(i for i in indices if i is not None))
        ctx.values_shape = values.shape
        ctx.values_device = values.device
        ctx.values_dtype = values.dtype
        ctx.accumulate = accumulate
        ctx.forward_impl = forward_impl
        return result

    @staticmethod
    def backward(ctx, grad_output):
        saved = iter(ctx.saved_tensors)
        indices = [next(saved) if slot else None for slot in ctx.index_slots]
        need_input, need_values = ctx.needs_input_grad[0], ctx.needs_input_grad[2]
        grad_inp, grad_values = _index_put_backward(
            grad_output,
            indices,
            ctx.accumulate,
            need_input,
            need_values,
            ctx.forward_impl,
        )
        if need_values:
            grad_values = grad_values.sum_to_size(ctx.values_shape).to(
                device=ctx.values_device, dtype=ctx.values_dtype
            )
        return grad_inp, None, grad_values, None, None


def index_put_backward(grad_output, indices, inp_size, accumulate=False):
    """Backward of ``index_put`` with respect to ``inp`` and ``values``.

    With accumulation the ``inp`` gradient is the output gradient unchanged
    and the ``values`` gradient gathers it at the indices; without
    accumulation the ``inp`` gradient zeroes the assigned positions first.
    """
    logger.debug("GEMS INDEX_PUT_BACKWARD")
    return _index_put_backward(grad_output, list(indices), accumulate)


def _scalar_mask_index_put(inp, indices, values, accumulate, *, inplace):
    # A single prefix boolean mask selects each destination at most once.
    # Ascend can use its established dense select/copy path instead of a
    # scatter with shared/noncontiguous coordinate views. This is equivalent
    # for a scalar value and retains the original destination layout.
    if (
        len(indices) != 1
        or not isinstance(indices[0], torch.Tensor)
        or indices[0].dtype != torch.bool
        or indices[0].ndim == 0
        or not isinstance(values, torch.Tensor)
        or values.ndim != 0
        or inp.is_neg()
        or values.is_neg()
    ):
        return None
    values = _validate_index_put_values(inp, values, indices, accumulate)
    mask = indices[0]
    if mask.device != inp.device:
        if mask.device.type != "cpu":
            raise RuntimeError("indices must be on CPU or the input device")
        mask = mask.to(inp.device)
    if tuple(mask.shape) != tuple(inp.shape[: mask.ndim]):
        raise IndexError("boolean mask shape does not match indexed dimensions")
    if inp.numel() == 0:
        # The empty destination has no data to copy. ATen preserves its exact
        # strides, including noncanonical strides on zero-sized dimensions.
        return (
            inp
            if inplace
            else torch.empty_strided(
                inp.shape, inp.stride(), dtype=inp.dtype, device=inp.device
            )
        )

    from flag_gems import add, where_self

    # Materialize the mask in logical order to avoid zero-stride/narrow
    # predicate loads in the vendor pointwise path. The scalar stays on chip.
    condition = mask.reshape((*mask.shape, *((1,) * (inp.ndim - mask.ndim))))
    condition = condition.expand(inp.shape).contiguous()
    data = inp.contiguous()
    update = add(data, values) if accumulate else values
    result = where_self(condition, update, data)
    return _finish_index_put(inp, result, inplace=inplace)


def _finish_index_put(inp, result, *, inplace):
    """Return a freshly computed result with the same layout as a clone."""
    from flag_gems import copy_

    if inplace:
        return copy_(inp, result)
    if result.stride() == inp.stride():
        return result
    out = _allocate_preserve_format(inp)
    if out.stride() == result.stride():
        return result
    return copy_(out, result)


def _check_index_put_write_operands(inp, indices, values, accumulate=False):
    """Check original operands before any backend normalizes or copies them."""
    if not isinstance(values, torch.Tensor):
        raise TypeError("values must be a tensor")
    scalar_mask_fill = _is_cpu_scalar_mask_fill(inp, indices, values, accumulate)
    if not scalar_mask_fill:
        assert_no_overlap(inp, values)
    for index in indices:
        if not isinstance(index, torch.Tensor):
            continue
        # masked_fill permits the destination itself as its mask. A shifted
        # view can only partially overlap the destination and is still illegal.
        if (
            scalar_mask_fill
            and index.dtype == inp.dtype
            and index.shape == inp.shape
            and index.stride() == inp.stride()
            and index.storage_offset() == inp.storage_offset()
        ):
            continue
        assert_no_overlap(inp, index)
    if torch._debug_has_internal_overlap(inp) == 1:
        raise RuntimeError("index_put destination has internal overlap")


def index_put_(inp, indices, values, accumulate=False):
    logger.debug("GEMS INDEX_PUT_")
    indices = list(indices)
    _check_index_put_write_operands(inp, indices, values, accumulate)
    return _index_put_inplace_checked(inp, indices, values, accumulate)


def _index_put_inplace_checked(inp, indices, values, accumulate):
    """Shared in-place implementation after checking the original operands."""
    if inp.device.type == "npu":
        masked = _scalar_mask_index_put(inp, indices, values, accumulate, inplace=True)
        if masked is not None:
            return masked
    view, axes, tensors, values = _prepare(inp, indices, values, accumulate)
    return _index_put_prepared(inp, view, axes, tensors, values, accumulate)


def _index_put_prepared(inp, view, axes, tensors, values, accumulate):
    # Avoid allocating an accumulation workspace for an empty selection.
    if values.numel() == 0:
        return inp
    # Wider atomic workspaces cover storage dtypes without portable atomics.
    dtype = view.dtype
    if (
        accumulate
        and runtime.device.vendor_name == "hygon"
        and axes == tuple(range(len(axes)))
        and (
            dtype in (torch.float16, torch.bfloat16)
            or (
                dtype in (torch.float32, torch.float64)
                and torch.are_deterministic_algorithms_enabled()  # allow-torch-compute: reads a runtime flag
            )
        )
    ):
        _index_put_ordered(view, tensors, values)
        return inp
    workspace_dtype = None
    if accumulate and dtype in (torch.float16, torch.bfloat16):
        workspace_dtype = torch.float32
    elif accumulate and dtype in (torch.bool, torch.uint8, torch.int8, torch.int16):
        workspace_dtype = torch.int32
    if workspace_dtype is not None:
        work = clone_strided(view, dtype=workspace_dtype)
        # Widen after loading to avoid allocating the full broadcast selection.
        launch_index(work, axes, tensors, values, mode="add")
        copy_strided(work, view)
    else:
        launch_index(view, axes, tensors, values, mode="add" if accumulate else "put")
    return inp


def _index_put_impl_(inp, indices, values, accumulate=False, unsafe=False):
    logger.debug("GEMS _INDEX_PUT_IMPL_")
    # unsafe may relax checks, but never requires bypassing the checked path.
    return index_put_(inp, indices, values, accumulate)
