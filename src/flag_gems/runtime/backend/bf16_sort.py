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


def _meta(input, dim, descending):
    shape = input.movedim(dim, -1).shape
    values = input.new_empty(shape)
    indices = input.new_empty(shape, dtype=torch.int64)
    return values.movedim(-1, dim), indices.movedim(-1, dim)


def _setup(ctx, inputs, output):
    _, dim, _ = inputs
    _, indices = output
    ctx.dim = dim
    ctx.save_for_backward(indices)
    ctx.mark_non_differentiable(indices)


def _backward(ctx, grad_values, _):
    (indices,) = ctx.saved_tensors
    return (
        grad_values.new_zeros(grad_values.shape).scatter_(
            ctx.dim, indices, grad_values
        ),
        None,
        None,
    )


def load_bf16_sort(path):
    library = Path(path).with_name("libflag_gems_bf16_sort.so")
    if not library.is_file():
        return None
    torch.ops.load_library(str(library))
    op = "flag_gems_bf16_sort::stable_rows"
    if not torch._C._dispatch_has_kernel_for_dispatch_key(op, "Meta"):
        torch.library.register_fake(op, _meta)
    if not torch._C._dispatch_has_kernel_for_dispatch_key(op, "Autograd"):
        torch.library.register_autograd(op, _backward, setup_context=_setup)
    return torch.ops.flag_gems_bf16_sort.stable_rows.default
