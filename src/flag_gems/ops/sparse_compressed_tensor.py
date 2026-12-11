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

logger = logging.getLogger(__name__)


class _SparseCompressedTensor(torch.autograd.Function):
    """sparse_compressed_tensor backward matching ATen: the values tensor is
    differentiable (its gradient is the gradient of the output's values, gathered
    in order); the integer index tensors are non-differentiable."""

    @staticmethod
    def forward(ctx, compressed_indices, plain_indices, values, size, layout, dtype):
        ctx.save_for_backward(values)
        # NOTE: no warnings suppression here - manipulating the warning state
        # inside Function.forward makes torch raise SystemError during apply.
        # allow-torch-compute: sparse assembly only, no compute kernel.
        with torch.no_grad():
            return torch.ops.aten.sparse_compressed_tensor(  # allow-torch-compute
                compressed_indices,
                plain_indices,
                values,
                size,
                layout=layout,
                dtype=dtype,
                device=values.device,
            )

    @staticmethod
    def backward(ctx, grad_output):
        (values,) = ctx.saved_tensors
        grad_values = grad_ci = grad_pi = None
        if ctx.needs_input_grad[2]:
            # The output is a sparse tensor holding the values directly; its
            # values' gradient is exactly the values gradient.
            grad_values = grad_output.values()
        return grad_ci, grad_pi, grad_values, None, None, None


def sparse_compressed_tensor(
    compressed_indices, plain_indices, values, size, *, layout, dtype=None
):
    logger.debug("GEMS SPARSE_COMPRESSED_TENSOR")
    if dtype is None:
        dtype = values.dtype
    kwargs = {"layout": layout, "dtype": dtype, "device": values.device}
    if torch.is_grad_enabled() and torch.is_tensor(values) and values.requires_grad:
        return _SparseCompressedTensor.apply(
            compressed_indices, plain_indices, values, size, layout, dtype
        )
    # allow-torch-compute: sparse assembly only, no compute kernel.
    return torch.ops.aten.sparse_compressed_tensor(  # allow-torch-compute
        compressed_indices, plain_indices, values, size, **kwargs
    )
