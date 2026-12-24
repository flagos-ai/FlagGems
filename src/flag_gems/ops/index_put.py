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
        # This Torch build has no standalone ``aten::_index_put_impl_backward_``
        # schema, so a differentiable forward is routed through the FlagGems
        # autograd bridge to reach the Triton backward kernel.
        from flag_gems.ops.index_put_impl_backward_ import IndexPutImplBackwardFunction

        out = inp.clone()
        return IndexPutImplBackwardFunction.apply(
            out, list(indices), values, accumulate
        )

    view, axes, tensors, values = _prepare(inp, indices, values)
    out = clone_strided(inp)
    # normalize_indices only adds singleton axes for scalar boolean indices.
    # Recreate that view on the cloned destination, whose strides may differ
    # from an expanded source. The normalized indices/values are reused.
    out_view = out.view(view.shape) if view.ndim != inp.ndim else out
    return _index_put_prepared(out, out_view, axes, tensors, values, accumulate)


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
