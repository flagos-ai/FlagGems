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
import warnings

import torch
import triton

from flag_gems.ops._sparse_addmm_backward import _bias_grad as _generic_bias_grad
from flag_gems.ops._sparse_addmm_backward import (
    _bias_reduction,
    _sparse_addmm_bias_reduce_kernel,
    _sparse_mat1_grad,
)
from flag_gems.ops._sparse_addmm_backward import (
    _SparseAddmmFunction as _GenericSparseAddmmFunction,
)
from flag_gems.ops._sparse_addmm_backward import (
    sparse_addmm_backward as _generic_backward,
)
from flag_gems.ops.sparse_addmm import _sparse_addmm_impl
from flag_gems.runtime import torch_device_fn

logger = logging.getLogger(__name__)

_ASCEND_MAX_GRID = 65535


def _bias_grad(bias, grad, beta):
    plan = _bias_reduction(bias, grad)
    if beta == 0 or not grad.numel():
        return torch.zeros_like(bias)
    if plan == "full":
        return _generic_bias_grad(bias, grad, beta)
    if plan == "scalar":
        # The flat scalar reduction requires dense logical order, including
        # when autograd supplies an expanded, zero-stride gradient.
        return _generic_bias_grad(bias, grad.contiguous(), beta)

    # The generic square tile grows to 256 x 256 and overflows Ascend UB.
    # Use the same stride-aware fp32 reduction for all one-axis broadcasts.
    sum_rows = plan in ("row", "vector")
    size = grad.shape[1 if sum_rows else 0]
    block = min(32, triton.next_power_of_2(size))
    out = torch.empty(bias.shape, dtype=grad.dtype, device=grad.device)
    chunk_elems = _ASCEND_MAX_GRID * block
    out_flat = out.reshape(-1)
    with torch_device_fn.device(grad.device):
        for start in range(0, size, chunk_elems):
            end = min(start + chunk_elems, size)
            grad_slice = grad[:, start:end] if sum_rows else grad[start:end, :]
            out_slice = out_flat[start:end]
            _sparse_addmm_bias_reduce_kernel[(triton.cdiv(end - start, block),)](
                grad_slice,
                out_slice,
                beta,
                *grad_slice.shape,
                *grad_slice.stride(),
                SUM_ROWS=sum_rows,
                BLOCK=block,
            )
    return out


def sparse_addmm_backward(
    grad_output, self, mat1, mat2, *, beta=1.0, alpha=1.0, needs_input_grad=None
):
    logger.debug("GEMS_ASCEND SPARSE_ADDMM_BACKWARD")
    needs = (True, True, True) if needs_input_grad is None else needs_input_grad
    if mat1.layout not in (torch.sparse_csr, torch.sparse_csc, torch.sparse_coo):
        raise RuntimeError("_sparse_addmm_backward: mat1 must be CSR, CSC or COO")
    grad_self = _bias_grad(self, grad_output, beta) if needs[0] else None
    if not (needs[1] or needs[2]):
        return grad_self, None, None

    # An empty pattern or a disabled product has no contribution. Preserve
    # the stored pattern without building a dense M x K zero matrix.
    if alpha == 0 or mat1._nnz() == 0:
        grad_mat1 = None
        if needs[1]:
            zero = torch.zeros((), device=mat1.device, dtype=mat1.dtype)
            grad_mat1 = _sparse_mat1_grad(mat1, zero.expand(mat1.shape), 1.0)
        grad_mat2 = torch.zeros_like(mat2) if needs[2] else None
    else:
        _, grad_mat1, grad_mat2 = _generic_backward(
            grad_output,
            self,
            mat1,
            mat2,
            alpha=alpha,
            needs_input_grad=(False, needs[1], needs[2]),
        )
    return grad_self, grad_mat1, grad_mat2


class _SparseAddmmFunction(_GenericSparseAddmmFunction):
    @staticmethod
    def backward(ctx, grad_output):
        grads = sparse_addmm_backward(
            grad_output,
            *ctx.saved_tensors,
            beta=ctx.beta,
            alpha=ctx.alpha,
            needs_input_grad=ctx.needs_input_grad,
        )
        return (*grads, None, None)


def sparse_addmm(self, mat1, mat2, *, beta=1.0, alpha=1.0):
    logger.debug("GEMS_ASCEND SPARSE_ADDMM")
    if torch.is_grad_enabled() and (
        self.requires_grad or mat1.requires_grad or mat2.requires_grad
    ):
        return _SparseAddmmFunction.apply(self, mat1, mat2, beta, alpha)
    return _sparse_addmm_impl(self, mat1, mat2, beta=beta, alpha=alpha)


def _sparse_addmm(self, mat1, mat2, *, beta=1.0, alpha=1.0):
    warnings.warn(
        "_sparse_addmm is deprecated "
        "and will be removed in a future release; "
        "use sparse_addmm instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return sparse_addmm(self, mat1, mat2, beta=beta, alpha=alpha)
