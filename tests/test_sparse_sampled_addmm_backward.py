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

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils

_SKIP_FP64 = pytest.mark.skipif(
    not utils.fp64_is_supported,
    reason="FP64 is not supported on this backend",
)


def _make_csr(shape, dtype, device, requires_grad):
    dense = torch.eye(shape[0], dtype=dtype, device=device)
    s = dense.to_sparse_csr()
    s.requires_grad_(requires_grad)
    return s


def _ref_dtype(dtype):
    # Reference dtype under upcast: fp64 whenever available (always on the
    # --ref cpu path, which upcasts to float64).
    return utils.to_reference(torch.zeros((), dtype=dtype), True).dtype


def _ref_device():
    # to_reference() relocates the reference operands to CPU in --ref cpu
    # mode; the reference CSR must live on the same device.
    return torch.device("cpu") if utils.TO_CPU else flag_gems.device


# The dense-operand gradients are computed with fp32 GEMMs; on GPUs where
# tf32 is enabled the product carries ~2^-11 relative error against the fp64
# reference (measured up to ~4e-3 absolute on these 4x4 cases), so the
# comparison uses a tf32-aware tolerance.
_GRAD_ATOL = 5e-3


@pytest.mark.sparse_sampled_addmm_backward
@pytest.mark.parametrize(
    "dtype", [torch.float32, pytest.param(torch.float64, marks=_SKIP_FP64)]
)
@pytest.mark.parametrize("beta, alpha", [(1.0, 1.0), (1.5, 2.0), (0.0, 1.0)])
def test_sparse_sampled_addmm_backward(beta, alpha, dtype):
    size = (4, 4)
    s = _make_csr(size, dtype, flag_gems.device, True)
    mat1 = torch.randn(size, dtype=dtype, device=flag_gems.device).requires_grad_()
    mat2 = torch.randn(size, dtype=dtype, device=flag_gems.device).requires_grad_()

    ref_s = _make_csr(size, _ref_dtype(dtype), _ref_device(), True)
    ref_mat1 = utils.to_reference(mat1, True)
    ref_mat2 = utils.to_reference(mat2, True)

    ref_out = torch.sparse.sampled_addmm(
        ref_s, ref_mat1, ref_mat2, beta=beta, alpha=alpha
    )
    res_out = flag_gems.sparse_sampled_addmm(s, mat1, mat2, beta=beta, alpha=alpha)
    utils.gems_assert_close(res_out.to_dense(), ref_out.to_dense(), dtype)

    out_grad = torch.randn(size, dtype=dtype, device=flag_gems.device)
    ref_grad = utils.to_reference(out_grad, True)

    ref_gs, ref_g1, ref_g2 = torch.autograd.grad(
        ref_out,
        (ref_s, ref_mat1, ref_mat2),
        ref_grad,
        allow_unused=True,
        materialize_grads=True,
    )
    res_gs, res_g1, res_g2 = torch.autograd.grad(
        res_out,
        (s, mat1, mat2),
        out_grad,
        allow_unused=True,
        materialize_grads=True,
    )

    utils.gems_assert_close(res_gs.to_dense(), ref_gs.to_dense(), dtype)
    utils.gems_assert_close(res_g1, ref_g1, dtype, atol=_GRAD_ATOL)
    utils.gems_assert_close(res_g2, ref_g2, dtype, atol=_GRAD_ATOL)


@pytest.mark.sparse_sampled_addmm_backward
def test_sparse_sampled_addmm_backward_non_contiguous(dtype=torch.float64):
    # Non-contiguous (transposed) dense operands must produce the same
    # gradients as their contiguous counterparts.
    size = (4, 4)
    s = _make_csr(size, dtype, flag_gems.device, False)
    mat1 = torch.randn(size, dtype=dtype, device=flag_gems.device).requires_grad_()
    mat2 = torch.randn(size, dtype=dtype, device=flag_gems.device).requires_grad_()
    mat1 = mat1.t()
    mat2 = mat2.t()
    ref_mat1 = utils.to_reference(mat1.contiguous(), True)
    ref_mat2 = utils.to_reference(mat2.contiguous(), True)
    ref_s = _make_csr(size, _ref_dtype(dtype), _ref_device(), False)

    ref_out = torch.sparse.sampled_addmm(ref_s, ref_mat1, ref_mat2)
    res_out = flag_gems.sparse_sampled_addmm(s, mat1, mat2)
    utils.gems_assert_close(res_out.to_dense(), ref_out.to_dense(), dtype)

    out_grad = torch.randn(size, dtype=dtype, device=flag_gems.device)
    ref_grad = utils.to_reference(out_grad, True)

    ref_g1, ref_g2 = torch.autograd.grad(
        ref_out.to_dense(), (ref_mat1, ref_mat2), ref_grad
    )
    res_g1, res_g2 = torch.autograd.grad(res_out.to_dense(), (mat1, mat2), out_grad)

    utils.gems_assert_close(res_g1, ref_g1, dtype, atol=_GRAD_ATOL)
    utils.gems_assert_close(res_g2, ref_g2, dtype, atol=_GRAD_ATOL)


@pytest.mark.sparse_sampled_addmm_backward
def test_sparse_sampled_addmm_backward_needs_input_grad(dtype=torch.float32):
    size = (3, 3)
    s = _make_csr(size, dtype, flag_gems.device, False)
    mat1 = torch.randn(size, dtype=dtype, device=flag_gems.device).requires_grad_()
    mat2 = torch.randn(size, dtype=dtype, device=flag_gems.device)

    res_out = flag_gems.sparse_sampled_addmm(s, mat1, mat2)
    out_grad = torch.randn_like(res_out.to_dense())
    (res_g1,) = torch.autograd.grad(res_out.to_dense(), mat1, out_grad)
    assert res_g1 is not None
