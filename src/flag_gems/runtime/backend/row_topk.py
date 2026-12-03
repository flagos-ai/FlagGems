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

from pathlib import Path

import torch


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


def load_row_topk(module_file):
    library = Path(module_file).with_name("libflag_gems_row_topk.so")
    torch.ops.load_library(str(library))
    name = "flag_gems_row_topk::select"
    # Backends may import their operator module under both package names.
    if not torch._C._dispatch_has_kernel_for_dispatch_key(name, "Meta"):
        torch.library.register_fake(name, _fake)
    if not torch._C._dispatch_has_kernel_for_dispatch_key(name, "Autograd"):
        torch.library.register_autograd(name, _backward, setup_context=_setup_context)
    return torch.ops.flag_gems_row_topk.select.default
