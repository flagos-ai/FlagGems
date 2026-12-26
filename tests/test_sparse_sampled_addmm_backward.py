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
    if flag_gems.vendor_name == "enflame" and not utils.TO_CPU:
        pytest.skip(
            "enflame GCU SparseCsr has no aten::sparse_sampled_addmm kernel "
            "for the device reference"
        )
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
@_SKIP_FP64
def test_sparse_sampled_addmm_backward_non_contiguous(dtype=torch.float64):
    # Non-contiguous (transposed) dense operands must produce the same
    # gradients as their contiguous counterparts.
    size = (4, 4)
    s = _make_csr(size, dtype, flag_gems.device, False)
    mat1 = torch.randn(size, dtype=dtype, device=flag_gems.device).requires_grad_()
    mat2 = torch.randn(size, dtype=dtype, device=flag_gems.device).requires_grad_()
    mat1 = mat1.t()
    mat2 = mat2.t()
    ref_mat1 = utils.to_reference(mat1, True).contiguous()
    ref_mat2 = utils.to_reference(mat2, True).contiguous()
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
    if flag_gems.vendor_name == "enflame":
        # GCU has no SparseCsr kernel for aten::_to_sparse.sparse_dim (to_dense backward).
        (res_g1,) = torch.autograd.grad(res_out, mat1, out_grad)
    else:
        (res_g1,) = torch.autograd.grad(res_out.to_dense(), mat1, out_grad)
    assert res_g1 is not None


@pytest.mark.sparse_sampled_addmm_backward
@pytest.mark.parametrize("batched", [False, True])
def test_sparse_sampled_addmm_backward_batched_csr_non_contiguous(batched):
    if flag_gems.vendor_name == "enflame" and not utils.TO_CPU:
        pytest.skip(
            "enflame GCU SparseCsr clone and aten::sparse_sampled_addmm are "
            "unavailable for the device reference"
        )
    device = flag_gems.device
    batch_shape = (2,) if batched else ()
    rows, cols, inner = 3, 4, 5
    # Non-unit values and an explicitly stored zero ensure the backward uses
    # CSR structure rather than input values as a mask.
    dense = torch.zeros(batch_shape + (rows, cols), device=device)
    dense[..., 0, 0] = 2.0
    dense[..., 0, 2] = 1.0
    dense[..., 1, 1] = -3.0
    dense[..., 2, 3] = 0.5
    inp = dense.to_sparse_csr()
    # Set (0, 2) to zero after conversion so its CSR entry is retained.
    inp.values()[..., 1] = 0.0
    inp.requires_grad_()
    mat1 = (
        torch.randn(batch_shape + (inner, rows), device=device)
        .transpose(-1, -2)
        .requires_grad_()
    )
    mat2 = (
        torch.randn(batch_shape + (cols, inner), device=device)
        .transpose(-1, -2)
        .requires_grad_()
    )
    ref_inp = (
        inp.detach()
        .to(device=_ref_device(), dtype=_ref_dtype(torch.float32))
        .clone()
        .requires_grad_()
    )
    ref_mat1 = utils.to_reference(mat1, True)
    ref_mat2 = utils.to_reference(mat2, True)
    ref = torch.sparse.sampled_addmm(ref_inp, ref_mat1, ref_mat2, beta=1.5, alpha=2.0)
    result = flag_gems.sparse_sampled_addmm(inp, mat1, mat2, beta=1.5, alpha=2.0)
    utils.gems_assert_close(result.to_dense(), ref.to_dense(), inp.dtype, atol=1e-5)
    grad = torch.randn_like(result.to_dense())
    if batched:
        # ATen implements batched sampled_addmm forward but its backward only
        # accepts matrix dense operands. Validate each batch against the native
        # matrix backward and combine the results.
        expected = [None, [], []]
        input_grads = []
        for batch in range(batch_shape[0]):
            ref_s_b = ref_inp.detach()[batch].requires_grad_()
            ref_m1_b = ref_mat1[batch].detach().requires_grad_()
            ref_m2_b = ref_mat2[batch].detach().requires_grad_()
            ref_b = torch.sparse.sampled_addmm(
                ref_s_b, ref_m1_b, ref_m2_b, beta=1.5, alpha=2.0
            )
            grads_b = torch.autograd.grad(
                ref_b,
                (ref_s_b, ref_m1_b, ref_m2_b),
                utils.to_reference(grad[batch], True),
            )
            input_grads.append(grads_b[0].to_dense())
            expected[1].append(grads_b[1])
            expected[2].append(grads_b[2])
        expected = (
            torch.stack(input_grads),
            torch.stack(expected[1]),
            torch.stack(expected[2]),
        )
    else:
        expected = torch.autograd.grad(
            ref, (ref_inp, ref_mat1, ref_mat2), utils.to_reference(grad, True)
        )
    actual = torch.autograd.grad(result, (inp, mat1, mat2), grad)
    for got, want in zip(actual, expected):
        utils.gems_assert_close(
            got.to_dense(), want.to_dense(), inp.dtype, atol=_GRAD_ATOL
        )


@pytest.mark.sparse_sampled_addmm_backward
@pytest.mark.parametrize("sparse_grad", [False, True])
@pytest.mark.parametrize("beta,alpha", [(1.5, -2.0), (0.0, 1.0), (1.0, 0.0)])
def test_sampled_addmm_structural_mask_dispatch(monkeypatch, sparse_grad, beta, alpha):
    if flag_gems.vendor_name == "enflame" and not utils.TO_CPU:
        pytest.skip(
            "enflame GCU SparseCsr clone and aten::sparse_sampled_addmm are "
            "unavailable for the device reference"
        )
    import importlib

    module = importlib.import_module("flag_gems.ops.sparse_sampled_addmm")
    calls = []
    original = module._SparseSampledAddmm.forward

    def forward(*args):
        calls.append(True)
        return original(*args)

    monkeypatch.setattr(module._SparseSampledAddmm, "forward", forward)
    device = flag_gems.device
    crow = torch.tensor([0, 2, 3], device=device)
    col = torch.tensor([0, 2, 1], device=device)
    values = torch.tensor([2.0, 0.0, -3.0], device=device)
    inp = torch.sparse_csr_tensor(crow, col, values, size=(2, 3)).requires_grad_()
    mat1 = torch.randn(4, 2, device=device).t().requires_grad_()
    mat2 = torch.randn(3, 4, device=device).t().requires_grad_()
    refs = [
        utils.to_reference(x.detach()).clone().requires_grad_()
        for x in (inp, mat1, mat2)
    ]
    ref = torch.sparse.sampled_addmm(*refs, beta=beta, alpha=alpha)
    grad = torch.randn(2, 3, device=device)
    if sparse_grad:
        grad = torch.sparse_csr_tensor(
            crow, col, grad[crow.new_tensor([0, 0, 1]), col], size=(2, 3)
        )
    expected = torch.autograd.grad(ref, refs, utils.to_reference(grad))
    lib = torch.library.Library("aten", "IMPL")
    try:
        flag_gems.only_enable(lib=lib, include=["sparse_sampled_addmm"])
        # A CPU reference must keep native autograd inside this context.
        cpu = torch.eye(2).to_sparse_csr().requires_grad_()
        assert torch.sparse.sampled_addmm(cpu, torch.eye(2), torch.eye(2)).requires_grad
        result = torch.sparse.sampled_addmm(inp, mat1, mat2, beta=beta, alpha=alpha)
    finally:
        lib._destroy()
    assert calls, "torch API did not enter the FlagGems autograd function"
    actual = torch.autograd.grad(result, (inp, mat1, mat2), grad)
    utils.gems_assert_close(result.to_dense(), ref.to_dense(), inp.dtype, atol=1e-5)
    for got, want in zip(actual, expected):
        utils.gems_assert_close(got.to_dense(), want.to_dense(), inp.dtype, atol=1e-5)
