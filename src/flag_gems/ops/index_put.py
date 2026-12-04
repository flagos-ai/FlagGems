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

from flag_gems.utils.indexing_kernels import (
    clone_strided,
    copy_strided,
    launch_index,
    normalize_indices,
)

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
    indices = list(indices)
    _prepare(inp, indices, values)
    out = clone_strided(inp)
    return index_put_(out, indices, values, accumulate)


def index_put_(inp, indices, values, accumulate=False):
    logger.debug("GEMS INDEX_PUT_")
    view, axes, tensors, values = _prepare(inp, indices, values)
    if torch._debug_has_internal_overlap(inp) == 1:
        raise RuntimeError("index_put destination has internal overlap")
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
