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

import torch

from flag_gems.ops.cat import cat
from flag_gems.ops.index_fill import index_fill
from flag_gems.ops.index_select import index_select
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


def _validate_index_put_values(inp, values):
    if not isinstance(values, torch.Tensor):
        raise TypeError("values must be a tensor")
    if values.dtype != inp.dtype:
        raise RuntimeError("source and destination dtypes must match")
    if values.device != inp.device:
        if values.device.type != "cpu" or values.numel() != 1:
            raise RuntimeError("values must be on the input device")
        values = values.to(device=inp.device)
    return values


def _prepare(inp, indices, values):
    values = _validate_index_put_values(inp, values)
    view, axes, tensors, shape = normalize_indices(inp, list(indices))
    if not axes:
        raise ValueError("At least one non-None index tensor is required")
    # Scalar values remain zero-stride views; never materialize them with item().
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
        indices = list(indices)
        if _integer_row_index(indices):
            return VendorIndexPutImplBackwardFunction.apply(
                inp, indices, values, accumulate, _index_put_common_forward
            )
        # Preserve the existing general Triton backward dispatch.
        from flag_gems.ops.index_put_impl_backward_ import IndexPutImplBackwardFunction

        out = inp.clone()
        return IndexPutImplBackwardFunction.apply(out, indices, values, accumulate)
    return _index_put_common_forward(inp, indices, values, accumulate)


def _index_put_common_forward(inp, indices, values, accumulate):
    indices = list(indices)
    if inp.device.type == "npu":
        masked = _scalar_mask_index_put(inp, indices, values, accumulate, inplace=False)
        if masked is not None:
            return masked
    view, axes, tensors, values = _prepare(inp, indices, values)
    out = clone_strided(inp)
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


class VendorIndexPutImplBackwardFunction(torch.autograd.Function):
    """Preserve an existing backend forward and implement its actual VJP.

    The raw backend writes into fresh output storage; the bridge registers both
    differentiable operands. For dim-0 integer indexing, use the established
    vendor fill/gather operations instead of a separate scatter flags kernel.
    """

    @staticmethod
    def forward(ctx, inp, indices, values, accumulate, forward_impl):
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
        if _integer_row_index(indices):
            grad_inp, grad_values = _row_index_put_backward(
                grad_output, indices[0], ctx.accumulate, need_input, need_values
            )
        else:
            # The general ATen formula preserves None slots, mask indices and
            # broadcast index placement. Reuse the real backend gather/put.
            from flag_gems import index as device_index

            grad_inp = grad_values = None
            selected = None
            if need_values or (need_input and not ctx.accumulate):
                selected = device_index(grad_output, indices)
            if need_input:
                grad_inp = (
                    grad_output
                    if ctx.accumulate
                    else ctx.forward_impl(
                        grad_output, indices, torch.zeros_like(selected), False
                    )
                )
            if need_values:
                grad_values = selected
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
    indices = list(indices)
    if _integer_row_index(indices):
        return _row_index_put_backward(grad_output, indices[0], accumulate)
    joined = cat(indices, dim=0)
    if accumulate:
        grad_inp = grad_output
    else:
        grad_inp = index_fill(grad_output, 0, joined, 0)
    grad_values = index_select(grad_output, 0, joined)
    return grad_inp, grad_values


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
    ):
        return None
    values = _validate_index_put_values(inp, values)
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

    from flag_gems import add, copy_, where_self

    # Materialize the mask in logical order to avoid zero-stride/narrow
    # predicate loads in the vendor pointwise path. The scalar stays on chip.
    condition = mask.reshape((*mask.shape, *((1,) * (inp.ndim - mask.ndim))))
    condition = condition.expand(inp.shape).contiguous()
    data = inp.contiguous()
    update = add(data, values) if accumulate else values
    result = where_self(condition, update, data)
    if inplace:
        return copy_(inp, result)
    if result.stride() == inp.stride():
        return result
    # Match the ordinary out-of-place clone's preserve_format contract.
    out = torch.empty_like(inp, memory_format=torch.preserve_format)
    return copy_(out, result)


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
    if inp.device.type == "npu":
        masked = _scalar_mask_index_put(inp, indices, values, accumulate, inplace=True)
        if masked is not None:
            return masked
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
