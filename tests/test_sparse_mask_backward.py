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


@pytest.mark.sparse_mask_backward
@pytest.mark.parametrize(
    "dtype", [torch.float32, pytest.param(torch.float64, marks=_SKIP_FP64)]
)
def test_sparse_mask_backward(dtype):
    inp = torch.randn((4, 4), dtype=dtype, device=flag_gems.device).requires_grad_()
    ref_inp = utils.to_reference(inp, True)
    mask = torch.eye(4, dtype=dtype, device=flag_gems.device).to_sparse()
    ref_mask = utils.to_reference(mask, True)

    ref_out = torch.ops.aten.sparse_mask(ref_inp, ref_mask)
    res_out = flag_gems.sparse_mask(inp, mask)
    utils.gems_assert_equal(res_out.to_dense(), ref_out.to_dense().to(dtype))

    out_grad = torch.randn_like(res_out.to_dense())
    ref_grad = utils.to_reference(out_grad, True)

    ref_in_grad = torch.autograd.grad(ref_out.to_dense(), ref_inp, ref_grad)[0]
    res_in_grad = torch.autograd.grad(res_out.to_dense(), inp, out_grad)[0]

    utils.gems_assert_close(res_in_grad, ref_in_grad, dtype)


@pytest.mark.sparse_mask_backward
def test_sparse_mask_backward_non_contiguous(dtype=torch.float64):
    # Non-contiguous (transposed) dense input must produce the same gradients
    # as its contiguous counterpart.
    inp = torch.randn((4, 4), dtype=dtype, device=flag_gems.device).requires_grad_()
    inp_nc = inp.t().requires_grad_()  # (4, 4) non-contiguous
    mask = torch.eye(4, dtype=dtype, device=flag_gems.device).to_sparse()

    ref_inp = utils.to_reference(inp_nc, True)
    ref_mask = utils.to_reference(mask, True)
    ref_out = torch.ops.aten.sparse_mask(ref_inp, ref_mask)
    res_out = flag_gems.sparse_mask(inp_nc, mask)
    utils.gems_assert_equal(res_out.to_dense(), ref_out.to_dense())

    out_grad = torch.randn_like(res_out.to_dense())
    ref_grad = utils.to_reference(out_grad, True)

    ref_in_grad = torch.autograd.grad(ref_out.to_dense(), ref_inp, ref_grad)[0]
    res_in_grad = torch.autograd.grad(res_out.to_dense(), inp_nc, out_grad)[0]

    utils.gems_assert_close(res_in_grad, ref_in_grad, dtype)


@pytest.mark.sparse_mask_backward
def test_sparse_mask_backward_needs_input_grad(dtype=torch.float32):
    inp = torch.randn((4, 4), dtype=dtype, device=flag_gems.device).requires_grad_()
    mask = torch.eye(4, dtype=dtype, device=flag_gems.device).to_sparse()

    res_out = flag_gems.sparse_mask(inp, mask)
    out_grad = torch.randn_like(res_out.to_dense())
    (res_in_grad,) = torch.autograd.grad(res_out.to_dense(), inp, out_grad)
    assert res_in_grad is not None


@pytest.mark.sparse_mask_backward
def test_sparse_mask_backward_uncoalesced_sparse_self(monkeypatch):
    import importlib

    module = importlib.import_module("flag_gems.ops.sparse_mask")
    calls = []
    original = module._SparseMaskGatherSparse.forward

    def forward(*args):
        calls.append(True)
        return original(*args)

    monkeypatch.setattr(module._SparseMaskGatherSparse, "forward", forward)
    device = flag_gems.device
    indices = torch.tensor([[0, 0, 1, 1], [0, 0, 1, 2]], device=device)
    inp = torch.sparse_coo_tensor(
        indices, torch.tensor([1.0, 2.0, 3.0, 4.0], device=device), (2, 3)
    ).requires_grad_()
    assert not inp.is_coalesced()
    mask = torch.sparse_coo_tensor(
        indices, torch.zeros(indices.shape[1], device=device), (2, 3)
    )
    ref_inp = torch.sparse_coo_tensor(
        indices, inp._values().detach().clone(), inp.shape
    ).requires_grad_()
    ref = torch.ops.aten.sparse_mask(ref_inp, mask)
    lib = torch.library.Library("aten", "IMPL")
    try:
        flag_gems.only_enable(lib=lib, include=["sparse_mask"])
        result = torch.ops.aten.sparse_mask(inp, mask)
    finally:
        lib._destroy()
    assert calls, "torch API did not enter the sparse-self FlagGems function"
    torch.testing.assert_close(result.to_dense(), ref.to_dense())
    grad = torch.randn(2, 3, device=device)
    actual = torch.autograd.grad(result.to_dense(), inp, grad)[0]
    expected = torch.autograd.grad(ref.to_dense(), ref_inp, grad)[0]
    utils.gems_assert_close(actual.to_dense(), expected.to_dense(), torch.float32)


@pytest.mark.sparse_mask_backward
@pytest.mark.parametrize("sparse_self", [False, True])
@pytest.mark.parametrize("duplicate", [False, True])
@pytest.mark.parametrize("empty", [False, True])
def test_sparse_mask_dispatch_gradient(monkeypatch, sparse_self, duplicate, empty):
    import importlib

    module = importlib.import_module("flag_gems.ops.sparse_mask")
    calls = []
    cls = module._SparseMaskGatherSparse if sparse_self else module._SparseMaskGather
    original = cls.forward

    def forward(*args):
        calls.append(True)
        return original(*args)

    monkeypatch.setattr(cls, "forward", forward)
    device = flag_gems.device
    indices = torch.tensor([[0, 0, 1], [0, 2, 1]], device=device)
    values = torch.tensor([2.0, 0.0, -3.0], device=device, requires_grad=True)
    inp = (
        torch.sparse_coo_tensor(indices, values, (2, 3))
        if sparse_self
        else torch.randn(3, 2, device=device).t().requires_grad_()
    )
    if duplicate:
        indices = torch.cat((indices, indices[:, :1]), dim=1)
    if empty:
        indices = indices[:, :0]
    mask = torch.sparse_coo_tensor(
        indices, torch.zeros(indices.shape[1], device=device), (2, 3)
    )
    ref_values = values.detach().clone().requires_grad_()
    ref_inp = (
        torch.sparse_coo_tensor(inp._indices(), ref_values, inp.shape)
        if sparse_self
        else inp.detach().clone().requires_grad_()
    )
    ref = ref_inp.sparse_mask(mask)
    grad = torch.randn(2, 3, device=device)
    target = values if sparse_self else inp
    ref_target = ref_values if sparse_self else ref_inp
    expected = torch.autograd.grad(ref.to_dense(), ref_target, grad)[0]
    lib = torch.library.Library("aten", "IMPL")
    try:
        flag_gems.only_enable(lib=lib, include=["sparse_mask"])
        result = inp.sparse_mask(mask)
    finally:
        lib._destroy()
    assert calls, "torch API did not enter the FlagGems autograd function"
    assert result.requires_grad
    actual = torch.autograd.grad(result.to_dense(), target, grad)[0]
    utils.gems_assert_close(result.to_dense(), ref.to_dense(), torch.float32)
    utils.gems_assert_close(actual.to_dense(), expected.to_dense(), torch.float32)
