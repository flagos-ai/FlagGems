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


@pytest.mark.std_backward
@pytest.mark.parametrize(
    "dtype", [torch.float32, pytest.param(torch.float64, marks=_SKIP_FP64)]
)
@pytest.mark.parametrize("unbiased", [True, False])
@pytest.mark.parametrize("shape", [(8,), (4, 5)])
def test_std_backward(shape, unbiased, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device).requires_grad_()
    ref_inp = utils.to_reference(inp, True)

    ref_out = torch.std(ref_inp, unbiased=unbiased)
    res_out = flag_gems.std(inp, correction=1.0 if unbiased else 0.0)
    utils.gems_assert_close(res_out, ref_out, dtype)

    out_grad = torch.randn_like(res_out)
    ref_grad = utils.to_reference(out_grad, True)

    ref_in_grad = torch.autograd.grad(ref_out, ref_inp, ref_grad)[0]
    res_in_grad = torch.autograd.grad(res_out, inp, out_grad)[0]

    utils.gems_assert_close(res_in_grad, ref_in_grad, dtype)


@pytest.mark.std_backward
@pytest.mark.parametrize(
    "dtype", [torch.float32, pytest.param(torch.float64, marks=_SKIP_FP64)]
)
@pytest.mark.parametrize("correction", [0, 1])
@pytest.mark.parametrize("dim", [0, -1])
@pytest.mark.parametrize("keepdim", [False, True])
@pytest.mark.parametrize("shape", [(8,), (4, 5)])
def test_std_backward_dim(shape, dtype, correction, dim, keepdim):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device).requires_grad_()
    ref_inp = utils.to_reference(inp, True)

    ref_out = torch.std(ref_inp, dim=dim, correction=correction, keepdim=keepdim)
    res_out = flag_gems.std(inp, dim=dim, correction=correction, keepdim=keepdim)
    utils.gems_assert_close(res_out, ref_out, dtype)

    out_grad = torch.randn_like(res_out)
    ref_grad = utils.to_reference(out_grad, True)

    ref_in_grad = torch.autograd.grad(ref_out, ref_inp, ref_grad)[0]
    res_in_grad = torch.autograd.grad(res_out, inp, out_grad)[0]

    utils.gems_assert_close(res_in_grad, ref_in_grad, dtype)


@pytest.mark.std_backward
@pytest.mark.parametrize("dim", [None, [], 0, -1, (0, 2)])
@pytest.mark.parametrize("keepdim", [False, True])
@pytest.mark.parametrize("correction", [0, 1, 4])
@pytest.mark.parametrize("constant", [False, True])
def test_std_backward_dispatch(dim, keepdim, correction, constant):
    shape = (2, 3, 4)
    inp = torch.randn(shape, device=flag_gems.device).transpose(0, 2)
    if constant:
        inp.fill_(1)
    inp.requires_grad_()
    # Ascend device ATen returns Inf/zero gradients for constant input with
    # correction greater than the explicit reduction size. Kunlunxin native
    # std backward also disagrees with independent ATen for real reductions
    # (for example, size-two axes with nearly equal inputs). Validate the
    # device result against CPU FP64 on these reference-limited backends.
    use_cpu_ref = flag_gems.vendor_name == "kunlunxin" or (
        flag_gems.vendor_name == "ascend"
        and constant
        and isinstance(dim, int)
        and correction > inp.shape[dim]
    )
    ref_inp = (
        inp.detach().to(device="cpu", dtype=torch.float64).requires_grad_()
        if use_cpu_ref
        else utils.to_reference(inp, True)
    )
    ref = torch.std(ref_inp, dim=dim, keepdim=keepdim, correction=correction)
    lib = torch.library.Library("aten", "IMPL")
    try:
        flag_gems.only_enable(lib=lib, include=["std"])
        res = torch.std(inp, dim=dim, keepdim=keepdim, correction=correction)
    finally:
        lib._destroy()
    assert type(res.grad_fn).__name__ == "_StdBackward"
    if use_cpu_ref:
        utils.gems_assert_close(
            res.cpu(),
            ref.to(dtype=res.dtype),
            res.dtype,
            rtol=2e-4,
            atol=2e-5,
            equal_nan=True,
        )
    outputs, refs = (res,), (ref,)
    grads = (torch.randn_like(res),)
    actual = torch.autograd.grad(outputs, inp, grads)[0]
    expected = torch.autograd.grad(
        refs,
        ref_inp,
        tuple(
            (
                g.to(device=ref_inp.device, dtype=ref_inp.dtype)
                if use_cpu_ref
                else utils.to_reference(g, True)
            )
            for g in grads
        ),
    )[0]
    utils.gems_assert_close(
        actual.cpu(),
        expected.to(dtype=actual.dtype).cpu(),
        actual.dtype,
        rtol=2e-4,
        atol=2e-5,
        equal_nan=True,
    )


@pytest.mark.std_backward
@pytest.mark.parametrize(
    "dtype", [torch.complex64, pytest.param(torch.complex128, marks=_SKIP_FP64)]
)
@pytest.mark.parametrize("dim", [None, -1, []])
@pytest.mark.parametrize("correction", [0, 1])
def test_std_backward_complex(dtype, dim, correction):
    is_ascend = flag_gems.vendor_name == "ascend"
    if is_ascend and dtype == torch.complex128:
        pytest.skip("complex128 is not supported on Ascend")
    if flag_gems.vendor_name == "enflame" and (
        dtype == torch.complex128 or not utils.TO_CPU
    ):
        pytest.skip(
            "enflame GCU has no native FP64 arithmetic for complex128 and "
            "device ATen torch.std aborts on complex inputs; "
            "complex64 runs only with --ref cpu"
        )
    sample_device = "cpu" if is_ascend else flag_gems.device
    sample = torch.randn(3, 4, dtype=dtype, device=sample_device)
    inp = sample.to(flag_gems.device).detach().requires_grad_()
    # Kunlunxin native ATen std does not implement complex input. The
    # registered FlagGems operation and its VJP still execute on the device.
    ref_inp = (
        sample.detach().cpu().to(torch.complex128).requires_grad_()
        if flag_gems.vendor_name == "kunlunxin"
        else utils.to_reference(sample, True).detach().requires_grad_()
    )
    ref = torch.std(ref_inp, dim=dim, correction=correction)
    lib = torch.library.Library("aten", "IMPL")
    try:
        flag_gems.only_enable(lib=lib, include=["std"])
        res = torch.std(inp, dim=dim, correction=correction)
        with torch.no_grad():
            inference = torch.std(inp, dim=dim, correction=correction)
    finally:
        lib._destroy()
    real_dtype = torch.float32 if dtype == torch.complex64 else torch.float64
    assert res.dtype == inference.dtype == real_dtype
    expected_std = ref.detach().to(real_dtype)
    utils.gems_assert_close(res.detach(), expected_std, real_dtype)
    utils.gems_assert_close(inference, expected_std, real_dtype)
    grad = torch.randn_like(res)
    actual = torch.autograd.grad(res, inp, grad)[0]
    expected = torch.autograd.grad(ref, ref_inp, grad.to(ref))[0]
    utils.gems_assert_close(actual, expected.to(dtype=actual.dtype), dtype, atol=2e-5)


@pytest.mark.std_backward
def test_std_backward_cpu_scope():
    inp = torch.randn(3, 4, requires_grad=True)
    lib = torch.library.Library("aten", "IMPL")
    try:
        flag_gems.only_enable(lib=lib, include=["std"])
        out = torch.std(inp, dim=1)
        assert out.requires_grad
        torch.autograd.grad(out.sum(), inp)
    finally:
        lib._destroy()
    assert torch.std(inp, dim=1).requires_grad
