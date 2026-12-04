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


class _SparseMask(torch.autograd.Function):
    """sparse_mask backward matching ATen: the dense input's gradient is the
    upstream gradient gathered at the mask's nonzero positions (the mask
    itself is non-differentiable); the mask gradient is None."""

    @staticmethod
    def forward(ctx, dense, mask):
        ctx.save_for_backward(dense, mask)
        return torch.ops.aten.sparse_mask(dense, mask)

    @staticmethod
    def backward(ctx, grad_output):
        dense, mask = ctx.saved_tensors
        grad_dense = grad_mask = None
        if ctx.needs_input_grad[0]:
            grad_dense = torch.zeros_like(dense)
            coo = grad_output.to_sparse_coo()
            grad_dense = grad_dense.index_put(
                tuple(coo._indices()), coo._values(), accumulate=True
            )
        return grad_dense, grad_mask


def sparse_mask(dense, mask):
    logger.debug("GEMS SPARSE_MASK")
    if torch.is_grad_enabled() and (
        (torch.is_tensor(dense) and dense.requires_grad)
        or (torch.is_tensor(mask) and mask.requires_grad)
    ):
        return _SparseMask.apply(dense, mask)
    return torch.ops.aten.sparse_mask(dense, mask)
