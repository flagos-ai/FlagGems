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

from flag_gems.ops.row_topk import row_topk


@torch.library.custom_op("flag_gems_row_topk::select", mutates_args=())
def select(
    input: torch.Tensor, k: int, dim: int, largest: bool, sorted: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    # A sorted result also satisfies the unordered TopK contract.
    return row_topk(input, k, dim, largest)


@select.register_fake
def _fake(input, k, dim, largest, sorted):
    shape = list(input.movedim(dim, -1).shape)
    shape[-1] = k
    values = input.new_empty(shape).movedim(-1, dim)
    indices = input.new_empty(shape, dtype=torch.int64).movedim(-1, dim)
    return values, indices


def _setup_context(ctx, inputs, output):
    x, _, dim, _, _ = inputs
    ctx.input_shape = x.shape
    ctx.dim = dim
    ctx.mark_non_differentiable(output[1])
    ctx.save_for_backward(output[1])


def _backward(ctx, grad_values, unused_indices):
    (indices,) = ctx.saved_tensors
    grad_input = grad_values.new_zeros(ctx.input_shape)
    grad_input.scatter_(ctx.dim, indices, grad_values)
    return grad_input, None, None, None, None


select.register_autograd(_backward, setup_context=_setup_context)
