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

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils.indexing import index_plan

from ._unsafe_masked_index_put_accumulate import (
    _as_int32_indices,
    indexed,
    reduce_values,
)


@triton.jit
def _fill_empty(out, n, fill, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(out + i, fill, i < n)


def _broadcast_source(x, mask, indices):
    if 1 not in x.shape:
        return x
    query, _, _, mapping, _, _ = index_plan(x, indices, mask.shape)
    shape = tuple(
        query[axis] if axis >= 0 else x.shape[d] for d, axis in enumerate(mapping)
    )
    return x.expand(shape) if shape != tuple(x.shape) else x


def unsafe_masked_index_backward(grad_output, self, mask, indices):
    indices = _as_int32_indices(indices)
    expanded = _broadcast_source(self, mask, indices)
    grad = indexed(grad_output, expanded, indices, 1, mask, clamp=1)
    return reduce_values(grad, self.shape)


class IndexBackwardFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, mask, indices, fill):
        ctx.indexed_axes = tuple(index is not None for index in indices)
        ctx.input_spec = (tuple(x.shape), x.dtype, x.device)
        ctx.save_for_backward(mask, *(index for index in indices if index is not None))
        return _masked_index_forward(x, mask, indices, fill)

    @staticmethod
    def backward(ctx, grad, *unused):
        if torch.is_grad_enabled():
            return _once_backward(ctx, grad, *unused)
        mask, *saved = ctx.saved_tensors
        shape, dtype, device = ctx.input_spec
        # Only shape/dtype/device are needed. This internal one-element metadata
        # template is never read; indexed() allocates a separate dense gradient.
        x = torch.empty_strided(shape, (0,) * len(shape), dtype=dtype, device=device)
        saved = iter(saved)
        indices = [
            next(saved) if indexed_axis else None for indexed_axis in ctx.indexed_axes
        ]
        return unsafe_masked_index_backward(grad, x, mask, indices), None, None, None


def _once_backward(ctx, grad, *unused):
    with torch.no_grad():
        return IndexBackwardFunction.backward(ctx, grad, *unused)


def _masked_index_forward(self, mask, indices, fill):
    fill = fill.item() if isinstance(fill, torch.Tensor) else fill
    if not self.numel():
        query = index_plan(self, indices, mask.shape)[0]
        out = torch.empty(query, device=self.device, dtype=self.dtype)
        if out.numel():
            with torch_device_fn.device(self.device):
                _fill_empty[(triton.cdiv(out.numel(), 256),)](
                    out, out.numel(), fill, 256
                )
        return out
    expanded = _broadcast_source(self, mask, indices)
    return indexed(expanded, expanded, indices, 0, mask, clamp=1, fill=fill)


def _unsafe_masked_index(self, mask, indices, fill):
    indices = _as_int32_indices(indices)
    if torch.is_grad_enabled() and self.requires_grad:
        return IndexBackwardFunction.apply(self, mask, tuple(indices), fill)
    return _masked_index_forward(self, mask, indices, fill)


__all__ = ["_unsafe_masked_index", "unsafe_masked_index_backward"]
