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


"""Opaque PT2 contract for the existing row TopK implementation.

The supported MUSA 5.2 Torch/FlagTree pin lacks both the direct Triton
mutation-analysis ABI and the Inductor mtgpu tuner. Tracing the host launch
chain through PT2 consequently inserts generated copies that cannot run.
Keep the original kernel launch chain opaque to the compiler, in the existing
flag_gems_pt2 namespace. Eager TopK never uses this compiler contract.
"""

import torch

from flag_gems.ops.topk import _row_topk, _row_topk_grad
from flag_gems.pt2.manifest import CompileKind, CompileOpSpec, register_compile_spec


if hasattr(torch.library, "custom_op"):

    @torch.library.custom_op("flag_gems_pt2::topk_rows", mutates_args=())
    def compiled_row_topk(
        x: torch.Tensor, k: int, dim: int, largest: bool, sorted: bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return _row_topk(x, k, dim, largest)

    @compiled_row_topk.register_fake
    def _topk_fake(x, k, dim, largest, sorted):
        shape = (*x.movedim(dim, -1).shape[:-1], k)
        return (
            x.new_empty(shape).movedim(-1, dim),
            x.new_empty(shape, dtype=torch.int64).movedim(-1, dim),
        )

    @torch.library.custom_op("flag_gems_pt2::topk_rows_grad", mutates_args=())
    def _compiled_topk_rows_grad(
        values: torch.Tensor,
        indices: torch.Tensor,
        dim: int,
        shape: list[int],
        gather: bool,
    ) -> torch.Tensor:
        return _row_topk_grad(values, indices, dim, shape, gather)

    @_compiled_topk_rows_grad.register_fake
    def _grad_fake(values, indices, dim, shape, gather):
        id_shape = indices.movedim(dim, -1).shape
        result_shape = id_shape if gather else (*id_shape[:-1], shape[dim])
        return values.new_empty(result_shape).movedim(-1, dim)

    def _topk_context(ctx, inputs, output):
        x, _, dim, _, _ = inputs
        ctx.shape = list(x.shape)
        ctx.dim = dim
        ctx.mark_non_differentiable(output[1])
        ctx.save_for_backward(output[1])

    def _topk_backward(ctx, grad_values, unused_indices):
        (indices,) = ctx.saved_tensors
        return (
            _compiled_topk_rows_grad(grad_values, indices, ctx.dim, ctx.shape, False),
            None,
            None,
            None,
            None,
        )

    def _grad_context(ctx, inputs, output):
        _, indices, ctx.dim, ctx.shape, ctx.gather = inputs
        ctx.save_for_backward(indices)

    def _grad_backward(ctx, grad):
        (indices,) = ctx.saved_tensors
        return (
            _compiled_topk_rows_grad(grad, indices, ctx.dim, ctx.shape, not ctx.gather),
            None,
            None,
            None,
            None,
        )

    compiled_row_topk.register_autograd(_topk_backward, setup_context=_topk_context)
    _compiled_topk_rows_grad.register_autograd(
        _grad_backward, setup_context=_grad_context
    )

else:

    def compiled_row_topk(*args, **kwargs):
        raise RuntimeError(
            "This Torch build lacks torch.library.custom_op for PT2 TopK"
        )


ROW_TOPK_SPEC = register_compile_spec(
    CompileOpSpec(
        op_name="flag_gems_pt2::topk_rows",
        kind=CompileKind.OPAQUE_CUSTOM,
        source_kernel="flag_gems.ops.topk._row_topk",
        requires=("torch.library.custom_op",),
    )
)

ROW_TOPK_GRAD_SPEC = register_compile_spec(
    CompileOpSpec(
        op_name="flag_gems_pt2::topk_rows_grad",
        kind=CompileKind.OPAQUE_CUSTOM,
        source_kernel="flag_gems.ops.topk._row_topk_grad",
        requires=("torch.library.custom_op",),
    )
)
