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

import math

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils

_SKIP_FP64 = pytest.mark.skipif(
    not utils.fp64_is_supported,
    reason="FP64 is not supported on this backend",
)


@pytest.mark.std_mean_backward
@pytest.mark.parametrize(
    "dtype", [torch.float32, pytest.param(torch.float64, marks=_SKIP_FP64)]
)
@pytest.mark.parametrize("unbiased", [True, False])
@pytest.mark.parametrize("shape", [(8,), (4, 5)])
def test_std_mean_backward(shape, dtype, unbiased):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device).requires_grad_()
    ref_inp = utils.to_reference(inp, True)

    ref_std, ref_mean = torch.std_mean(ref_inp, unbiased=unbiased)
    res_std, res_mean = flag_gems.std_mean(inp, unbiased=unbiased)
    utils.gems_assert_close(res_std, ref_std, dtype)
    utils.gems_assert_close(res_mean, ref_mean, dtype)

    grad_std = torch.randn_like(res_std)
    grad_mean = torch.randn_like(res_mean)
    ref_gstd = utils.to_reference(grad_std, True)
    ref_gmean = utils.to_reference(grad_mean, True)

    ref_in_grad = torch.autograd.grad(
        (ref_std, ref_mean), ref_inp, (ref_gstd, ref_gmean)
    )[0]
    res_in_grad = torch.autograd.grad((res_std, res_mean), inp, (grad_std, grad_mean))[
        0
    ]

    utils.gems_assert_close(res_in_grad, ref_in_grad, dtype)


@pytest.mark.std_mean_backward
@pytest.mark.parametrize(
    "dtype", [torch.float32, pytest.param(torch.float64, marks=_SKIP_FP64)]
)
@pytest.mark.parametrize("dim", [0, 1])
def test_std_mean_backward_dim(dim, dtype):
    shape = (4, 5)
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device).requires_grad_()
    ref_inp = utils.to_reference(inp, True)

    ref_std, ref_mean = torch.std_mean(ref_inp, dim=dim)
    lib = torch.library.Library("aten", "IMPL")
    try:
        flag_gems.only_enable(lib=lib, include=["std_mean_correction"])
        res_std, res_mean = torch.std_mean(inp, dim=dim)
        assert type(res_std.grad_fn).__name__ == "_StdMeanBackward"
    finally:
        lib._destroy()
    utils.gems_assert_close(res_std, ref_std, dtype)
    utils.gems_assert_close(res_mean, ref_mean, dtype)

    grad_std = torch.randn_like(res_std)
    grad_mean = torch.randn_like(res_mean)
    ref_gstd = utils.to_reference(grad_std, True)
    ref_gmean = utils.to_reference(grad_mean, True)

    ref_in_grad = torch.autograd.grad(
        (ref_std, ref_mean), ref_inp, (ref_gstd, ref_gmean)
    )[0]
    res_in_grad = torch.autograd.grad((res_std, res_mean), inp, (grad_std, grad_mean))[
        0
    ]

    utils.gems_assert_close(res_in_grad, ref_in_grad, dtype)


@pytest.mark.std_mean_backward
@pytest.mark.parametrize("dim", [None, [], 0, -1, (0, 2)])
@pytest.mark.parametrize("keepdim", [False, True])
@pytest.mark.parametrize("correction", [0, 1, 4])
@pytest.mark.parametrize("constant", [False, True])
@pytest.mark.parametrize("output", ["std", "mean", "both"])
def test_std_mean_backward_dispatch(dim, keepdim, correction, constant, output):
    shape = (2, 3, 4)
    inp = torch.randn(shape, device=flag_gems.device).transpose(0, 2)
    if constant:
        inp.fill_(1)
    inp.requires_grad_()
    axes = (
        tuple(range(inp.ndim))
        if dim is None or dim == []
        else (dim,) if isinstance(dim, int) else tuple(dim)
    )
    reduction_count = math.prod(inp.shape[axis] for axis in axes)
    # The nonpositive-DoF result is determined by ATen's IEEE NaN/Inf
    # contract. On Ascend validate it against an independent same-input CPU
    # reference; a device-native numerical disagreement is not the oracle.
    cpu_reference = flag_gems.vendor_name == "ascend" and correction >= reduction_count
    if cpu_reference:
        ref_inp = inp.detach().cpu().double().requires_grad_()
    else:
        ref_inp = utils.to_reference(inp, True)
    ref = torch.std_mean(ref_inp, dim=dim, keepdim=keepdim, correction=correction)
    lib = torch.library.Library("aten", "IMPL")
    try:
        flag_gems.only_enable(lib=lib, include=["std_mean_correction"])
        res = torch.std_mean(inp, dim=dim, keepdim=keepdim, correction=correction)
    finally:
        lib._destroy()
    assert type(res[0].grad_fn).__name__ == "_StdMeanBackward"

    def check_result(got, want, name):
        assert got.shape == want.shape and got.dtype == inp.dtype
        assert got.device == inp.device
        got_cpu = got.detach().cpu()
        want_cpu = want.detach().to(dtype=got.dtype).cpu()
        if cpu_reference:
            for predicate, label in (
                (torch.isnan, "NaN"),
                (torch.isposinf, "+Inf"),
                (torch.isneginf, "-Inf"),
            ):
                actual_mask = predicate(got_cpu)
                expected_mask = predicate(want_cpu)
                try:
                    utils.gems_assert_equal(actual_mask, expected_mask)
                except AssertionError:
                    pytest.fail(
                        f"{name} {label}: actual {actual_mask.sum().item()} / "
                        f"{actual_mask.numel()}, CPU reference "
                        f"{expected_mask.sum().item()} / {expected_mask.numel()}",
                        pytrace=False,
                    )
        utils.gems_assert_close(
            got_cpu, want_cpu, got.dtype, rtol=2e-4, atol=2e-5, equal_nan=True
        )

    if cpu_reference:
        for name, got, want in zip(("std", "mean"), res, ref):
            check_result(got, want, name)
    indices = {"std": (0,), "mean": (1,), "both": (0, 1)}[output]
    outputs = tuple(res[i] for i in indices)
    refs = tuple(ref[i] for i in indices)
    grads = tuple(torch.randn_like(value) for value in outputs)
    actual = torch.autograd.grad(outputs, inp, grads)[0]
    ref_grads = tuple(
        g.detach().cpu().double() if cpu_reference else utils.to_reference(g, True)
        for g in grads
    )
    expected = torch.autograd.grad(refs, ref_inp, ref_grads)[0]
    check_result(actual, expected, "gradient")


@pytest.mark.std_mean_backward
@pytest.mark.parametrize("value", [float("inf"), float("nan")])
@pytest.mark.parametrize("dim", [None, 1])
def test_std_mean_backward_mean_only_nonfinite_std(value, dim):
    inp = torch.full((3, 4), value, device=flag_gems.device, requires_grad=True)
    ref_inp = utils.to_reference(inp, True)
    ref = torch.std_mean(ref_inp, dim=dim, correction=1)
    lib = torch.library.Library("aten", "IMPL")
    try:
        flag_gems.only_enable(lib=lib, include=["std_mean_correction"])
        res = torch.std_mean(inp, dim=dim, correction=1)
    finally:
        lib._destroy()
    grad = torch.randn_like(res[1])
    actual = torch.autograd.grad(res[1], inp, grad)[0]
    expected = torch.autograd.grad(ref[1], ref_inp, utils.to_reference(grad, True))[0]
    utils.gems_assert_close(
        actual, expected.to(dtype=actual.dtype), actual.dtype, atol=2e-5
    )


@pytest.mark.std_mean_backward
@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128])
@pytest.mark.parametrize("output", ["std", "mean", "both"])
@pytest.mark.parametrize("dim", [None, -1])
def test_std_mean_backward_complex(dtype, output, dim):
    is_ascend = flag_gems.vendor_name == "ascend"
    if is_ascend and dtype == torch.complex128:
        pytest.skip("complex128 is not supported on Ascend")
    if flag_gems.vendor_name == "enflame" and dtype == torch.complex128:
        pytest.skip(
            "enflame GCU has no native FP64 arithmetic; "
            "complex128 std_mean cannot be compiled on this backend"
        )
    if (
        flag_gems.vendor_name == "kunlunxin"
        and not utils.fp64_is_supported
        and dtype == torch.complex128
    ):
        pytest.skip("Kunlun narrows complex128 to complex64 on creation and transfer")

    # GCU's normal sampler rejects complex outputs. Copy the real and
    # imaginary components without asking the backend to cast complex data.
    is_gcu = flag_gems.vendor_name == "enflame"
    sample_device = "cpu" if is_ascend or is_gcu else flag_gems.device

    def transfer(tensor, device):
        if is_gcu and tensor.is_complex():
            parts = torch.view_as_real(tensor.detach()).to(device).contiguous()
            return torch.view_as_complex(parts)
        return tensor.to(device)

    sample = torch.randn(3, 4, dtype=dtype, device=sample_device)
    inp = transfer(sample, flag_gems.device).detach().requires_grad_()
    assert sample.dtype == inp.dtype == dtype
    # The native Kunlun complex VJP calls an unsupported mean kernel.
    # Promote the represented components on CPU, outside the tested dispatch.
    parts = torch.view_as_real(inp.detach())
    reference_parts = parts.cpu().to(torch.float64).contiguous()
    ref_inp = torch.view_as_complex(reference_parts).requires_grad_()
    ref = torch.std_mean(ref_inp, dim=dim, correction=1)
    lib = torch.library.Library("aten", "IMPL")
    try:
        flag_gems.only_enable(lib=lib, include=["std_mean_correction"])
        res = torch.std_mean(inp, dim=dim, correction=1)
    finally:
        lib._destroy()
    assert res[0].device == res[1].device == inp.device
    assert res[0].dtype == parts.dtype and res[1].dtype == dtype
    for result, reference in zip(res, ref):
        utils.gems_assert_close(
            transfer(result, "cpu"), reference, result.dtype, atol=2e-5
        )
    indices = {"std": (0,), "mean": (1,), "both": (0, 1)}[output]
    outputs = tuple(res[i] for i in indices)
    refs = tuple(ref[i] for i in indices)
    grads = tuple(
        transfer(
            torch.randn(value.shape, dtype=value.dtype, device=sample_device),
            value.device,
        )
        for value in outputs
    )
    actual = torch.autograd.grad(outputs, inp, grads)[0]
    expected = torch.autograd.grad(
        refs,
        ref_inp,
        tuple(transfer(grad, "cpu").to(value) for grad, value in zip(grads, refs)),
    )[0]
    assert actual.device == inp.device and actual.dtype == dtype
    utils.gems_assert_close(
        transfer(actual, "cpu"), expected.to(dtype=actual.dtype), dtype, atol=2e-5
    )


@pytest.mark.std_mean_backward
def test_std_mean_backward_cpu_scope():
    inp = torch.randn(3, 4, requires_grad=True)
    lib = torch.library.Library("aten", "IMPL")
    try:
        flag_gems.only_enable(lib=lib, include=["std_mean_correction"])
        out = torch.std_mean(inp, dim=1)[0]
        assert out.requires_grad
        torch.autograd.grad(out.sum(), inp)
    finally:
        lib._destroy()
    assert torch.std_mean(inp, dim=1)[0].requires_grad
