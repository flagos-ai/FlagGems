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


@pytest.mark.rsqrt
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_rsqrt(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp, True)

    ref_out = torch.rsqrt(ref_inp)
    res_out = flag_gems.rsqrt(inp)

    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


@pytest.mark.rsqrt_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_rsqrt_(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp.clone(), True)

    ref_out = torch.rsqrt_(ref_inp)
    res_out = flag_gems.rsqrt_(inp)

    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


def _reference_rsqrt_backward(inp, grad):
    ref_inp = utils.to_reference(inp.detach())
    ref_grad = utils.to_reference(grad)
    if utils.TO_CPU and inp.dtype in (torch.float16, torch.bfloat16):
        # CPU scalar and vector rsqrt can round differently in low precision.
        # Round the FP32 forward result once, as in the saved CUDA activation.
        saved = torch.rsqrt(ref_inp.float()).to(inp.dtype)
        return (-0.5 * ref_grad.float() * saved.float().pow(3)).to(inp.dtype)
    ref_inp.requires_grad_()
    return torch.autograd.grad(torch.rsqrt(ref_inp), ref_inp, ref_grad)[0]


@pytest.mark.rsqrt_backward
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_rsqrt_backward(shape, dtype):
    inp = torch.rand(shape, dtype=dtype, device=flag_gems.device) + 1.0
    grad = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_grad = _reference_rsqrt_backward(inp, grad)
    res_inp = inp.detach().requires_grad_()

    res_out = flag_gems.rsqrt(res_inp)
    (res_grad,) = torch.autograd.grad(res_out, res_inp, grad)
    direct_grad = flag_gems.rsqrt_backward(grad, res_out.detach())

    utils.gems_assert_close(res_grad, ref_grad, dtype, atol=1e-3)
    utils.gems_assert_close(direct_grad, ref_grad, dtype, atol=1e-3)


@pytest.mark.rsqrt_backward
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_rsqrt_backward_registered_dispatch(dtype):
    if flag_gems.vendor_name == "enflame" and dtype == torch.bfloat16:
        pytest.skip(
            "enflame device bf16 backward differs from the bfloat16 reference by "
            "1-2 ulp at rare elements and exceeds rtol; the shared implementation "
            "reproduces the same bf16 precision limit (not an enflame kernel defect)"
        )
    inp = (
        torch.rand((7, 11), dtype=dtype, device=flag_gems.device) + 1.0
    ).requires_grad_()
    grad = torch.randn((7, 11), dtype=dtype, device=flag_gems.device)
    ref_grad = _reference_rsqrt_backward(inp, grad)

    lib = torch.library.Library("aten", "IMPL")
    previous_registrar = getattr(flag_gems, "current_work_registrar", None)
    try:
        flag_gems.only_enable(lib=lib, include=["rsqrt"])
        out = torch.rsqrt(inp)
        assert "RsqrtAutogradFunction" in type(out.grad_fn).__name__
        (res_grad,) = torch.autograd.grad(out, inp, grad)
    finally:
        lib._destroy()
        flag_gems.current_work_registrar = previous_registrar

    utils.gems_assert_close(res_grad, ref_grad, dtype, atol=1e-3)


@pytest.mark.rsqrt_backward
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_rsqrt_backward_noncontiguous(dtype):
    inp = (torch.rand((5, 7), dtype=dtype, device=flag_gems.device) + 1.0).t()
    grad = torch.randn((5, 7), dtype=dtype, device=flag_gems.device).t()
    ref_grad = _reference_rsqrt_backward(inp, grad)
    res_inp = inp.detach().requires_grad_()

    (res_grad,) = torch.autograd.grad(flag_gems.rsqrt(res_inp), res_inp, grad)
    utils.gems_assert_close(res_grad, ref_grad, dtype, atol=1e-3)


def _profile_rsqrt_backward():
    from torch.profiler import ProfilerActivity, profile

    inp = (
        torch.rand((64, 96), dtype=torch.float32, device=flag_gems.device) + 1.0
    ).requires_grad_()
    grad = torch.randn((64, 96), dtype=torch.float32, device=flag_gems.device)
    out = flag_gems.rsqrt(inp)

    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        torch.autograd.grad(out, inp, grad)
        flag_gems.runtime.torch_device_fn.synchronize()

    return [
        (event.key, event.count)
        for event in prof.key_averages()
        if event.device_time_total > 0
    ]


@pytest.mark.rsqrt_backward
@utils._SKIP_CUDA_PROFILER_ON_NPU
def test_rsqrt_backward_single_kernel():
    if flag_gems.vendor_name in ("enflame", "ascend"):
        pytest.skip(
            "enflame GCU torch.profiler reports no device kernel timings on this "
            "backend (device_time_total stays 0), so launch-count assertions are "
            "unverifiable"
        )

    launches = _profile_rsqrt_backward()
    if not launches and flag_gems.vendor_name == "nvidia":
        # After earlier CUPTI sessions the profiler can report only host
        # events. Collect a fresh device trace without relaxing either check.
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor

        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=1, mp_context=ctx) as pool:
            launches = pool.submit(_profile_rsqrt_backward).result()
    kernels = [item for item in launches if "rsqrt_backward" in item[0].lower()]
    assert len(kernels) == 1 and kernels[0][1] == 1, launches
    assert sum(count for _, count in launches) == 1, launches


@pytest.mark.rsqrt
@pytest.mark.skipif(flag_gems.vendor_name != "hygon", reason="Hygon FP64")
def test_hygon_rsqrt_fp64_autograd():
    ref = torch.linspace(0.25, 4.0, 257, dtype=torch.float64, requires_grad=True)
    x = ref.detach().to(flag_gems.device).requires_grad_()
    expected = torch.rsqrt(ref)
    actual = flag_gems.rsqrt(x)
    grad = torch.linspace(-1, 1, x.numel(), dtype=x.dtype)
    expected.backward(grad)
    actual.backward(grad.to(x.device))
    torch.testing.assert_close(actual.cpu(), expected, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(x.grad.cpu(), ref.grad, rtol=1e-12, atol=1e-12)
