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

import importlib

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
    vendor = flag_gems.vendor_name
    if vendor in ("ascend", "enflame") and dtype == torch.complex128:
        pytest.skip(f"complex128 is not supported on {vendor}")
    # GCU aborts on complex randn. Generate the same sample for both paths.
    sample_device = "cpu" if vendor in ("ascend", "enflame") else flag_gems.device
    sample = torch.randn(3, 4, dtype=dtype, device=sample_device)
    inp = sample.to(flag_gems.device).detach().requires_grad_()
    # GCU and XPU lack native ATen std for complex input. The
    # registered FlagGems operation and its VJP still execute on the device.
    ref_inp = (
        sample.detach().cpu().to(torch.complex128).requires_grad_()
        if vendor in ("enflame", "kunlunxin")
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


@pytest.mark.std_backward
@pytest.mark.parametrize(
    "layout", ["inner", "outer", "multi_dim", "global", "broadcast"]
)
@pytest.mark.parametrize("correction", [0, 0.25, 1, 1.5])
@pytest.mark.parametrize("keepdim", [False, True])
def test_std_backward_two_value_centered(layout, correction, keepdim):
    # Adjacent representable values expose rounding of the saved float32
    # mean, including the non-contiguous size-two reduction that is flaky
    # under random data. The independent FP64 reference uses the input's
    # actual represented FP32 values, not its pre-quantized originals.
    anchors = torch.tensor([1.0, 128.0, -8.0, 2.0**20, 3.0, -2.0])
    next_values = torch.nextafter(anchors, torch.full_like(anchors, float("inf")))
    next_values[4] = anchors[4]
    next_values[5] = -anchors[5]
    pairs = torch.stack((anchors, next_values), dim=-1)
    if layout == "inner":
        source, dim = pairs.reshape(2, 3, 2).transpose(0, 1), -1
    elif layout == "outer":
        source, dim = pairs.T, 0
    elif layout == "multi_dim":
        source, dim = pairs.reshape(1, 6, 2), (0, 2)
    elif layout == "global":
        source, dim = pairs[3].reshape(1, 2, 1), None
    else:
        source, dim = pairs[:, :1].expand(6, 2), -1

    ref_inp = source.detach().double().requires_grad_()
    inp = source.to(flag_gems.device).detach().requires_grad_()
    reference = torch.std(ref_inp, dim=dim, correction=correction, keepdim=keepdim)
    lib = torch.library.Library("aten", "IMPL")
    try:
        flag_gems.only_enable(lib=lib, include=["std"])
        actual = torch.std(inp, dim=dim, correction=correction, keepdim=keepdim)
        with torch.no_grad():
            inference = torch.std(inp, dim=dim, correction=correction, keepdim=keepdim)
    finally:
        lib._destroy()

    assert type(actual.grad_fn).__name__ == "_StdBackward"
    assert actual.shape == inference.shape == reference.shape
    assert actual.dtype == inference.dtype == torch.float32
    assert actual.device == inference.device == inp.device
    for result in (actual, inference):
        utils.gems_assert_close(
            result.detach().cpu(),
            reference.detach().float(),
            torch.float32,
            rtol=2e-4,
            atol=2e-5,
            equal_nan=True,
        )
    weight = torch.linspace(-1.25, 0.75, reference.numel()).reshape(reference.shape)
    (expected_grad,) = torch.autograd.grad(reference, ref_inp, weight.double())
    (actual_grad,) = torch.autograd.grad(actual, inp, weight.to(inp.device))
    utils.gems_assert_close(
        actual_grad.cpu(),
        expected_grad.float(),
        torch.float32,
        rtol=2e-4,
        atol=2e-5,
        equal_nan=True,
    )


@pytest.mark.std_backward
@pytest.mark.skipif(
    flag_gems.vendor_name != "enflame",
    reason="Enflame-specific launch grid boundary",
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.complex64])
@pytest.mark.parametrize("width", [4095, 4096])
def test_std_backward_enflame_grid_limit(dtype, width):
    # The complex VJP writes two real components per logical element.
    # With 4096 columns both dtype cases require 65536 logical blocks of
    # 256 lanes, exceeding the device's 65535 grid.x limit; 4095 is the
    # neighboring below-limit control. Transpose to retain non-contiguous
    # input strides and compare the registered VJP with independent CPU ATen.
    rows = 2048 if dtype.is_complex else 4096
    generator = torch.Generator(device="cpu").manual_seed(13161)
    source = torch.randn((width, rows), dtype=dtype, generator=generator)
    host = source.T
    ref = host.to(torch.complex128 if dtype.is_complex else torch.float64)
    ref = ref.detach().requires_grad_()
    if dtype.is_complex:
        inp = torch.view_as_complex(torch.view_as_real(source).to(flag_gems.device)).T
    else:
        inp = source.to(flag_gems.device).T
    assert inp.stride() == host.stride()
    inp = inp.detach().requires_grad_()
    upstream = torch.randn(rows, generator=generator)
    expected = torch.std(ref, dim=1, correction=1)
    lib = torch.library.Library("aten", "IMPL")
    try:
        flag_gems.only_enable(lib=lib, include=["std"])
        actual = torch.std(inp, dim=1, correction=1)
    finally:
        lib._destroy()
    assert type(actual.grad_fn).__name__ == "_StdBackward"
    utils.gems_assert_close(
        actual.cpu(), expected.float(), torch.float32, rtol=2e-4, atol=2e-5
    )
    (got,) = torch.autograd.grad(actual, inp, upstream.to(inp.device))
    (want,) = torch.autograd.grad(expected, ref, upstream.double())
    utils.gems_assert_close(got.cpu(), want.to(dtype), dtype, rtol=2e-4, atol=2e-5)


@pytest.mark.std_backward
@pytest.mark.skipif(
    flag_gems.vendor_name != "enflame"
    or flag_gems.runtime.backend.BackendArchEvent().arch != "gcu300",
    reason="GCU300 contiguous complex backward path",
)
@pytest.mark.parametrize(
    "shape,dim,transposed,broadcast,special,fast",
    [
        ((7, 129), 1, False, False, False, True),
        ((3, 17, 5), 1, False, False, False, True),
        ((2, 3, 1, 7, 5), (1, 3), False, False, False, True),
        ((3, 17, 7), (0, 2), False, False, False, False),
        ((3, 17, 7), 1, False, True, False, False),
        ((7, 17), 1, True, False, False, False),
        ((3, 17, 5), 1, False, False, True, True),
    ],
)
def test_std_backward_gcu300_contiguous_complex(
    shape, dim, transposed, broadcast, special, fast, monkeypatch
):
    # Independently verify both the contiguous route and the unmodified
    # fallback using actual public dispatch, arbitrary reduction tails,
    # noncontiguous reductions/upstream, and nonfinite saved states.
    generator = torch.Generator(device="cpu").manual_seed(13161)
    source = torch.randn(shape, dtype=torch.complex64, generator=generator)
    if transposed:
        source = source.T
    if special:
        source[0, :, 0] = complex(-0.0, 0.0)
        source[1, 0, 1] = complex(float("nan"), 1.0)
        source[2, 0, 2] = complex(float("inf"), -1.0)
    ref_inp = source.to(torch.complex128).detach().requires_grad_()
    inp = (
        torch.view_as_complex(torch.view_as_real(source).to(flag_gems.device))
        .detach()
        .requires_grad_()
    )
    assert inp.stride() == source.stride()
    ref = torch.std(ref_inp, dim=dim, correction=1)
    actual = flag_gems.std(inp, dim=dim, correction=1)
    if broadcast:
        scalar = torch.randn((), generator=generator)
        grad_ref = scalar.expand(ref.shape)
        grad = scalar.to(inp.device).expand(actual.shape)
    else:
        grad_ref = torch.randn(ref.shape, generator=generator)
        grad = grad_ref.to(inp.device)
    vendor = importlib.import_module(
        "flag_gems.runtime.backend._enflame.gcu300.ops.std"
    )
    original = vendor._std_backward_complex_contiguous
    hits = []

    def observe(*args, **kwargs):
        result = original(*args, **kwargs)
        hits.append(result is not None)
        return result

    monkeypatch.setattr(vendor, "_std_backward_complex_contiguous", observe)
    (got,) = torch.autograd.grad(actual, inp, grad)
    (want,) = torch.autograd.grad(ref, ref_inp, grad_ref.double())
    expected_hits = (
        [] if not inp.is_contiguous() or not grad.is_contiguous() else [fast]
    )
    assert hits == expected_hits
    utils.gems_assert_close(
        actual.cpu(), ref.float(), torch.float32, rtol=2e-4, atol=2e-5, equal_nan=True
    )
    utils.gems_assert_close(
        got.cpu(),
        want.to(torch.complex64),
        torch.complex64,
        rtol=2e-4,
        atol=2e-5,
        equal_nan=True,
    )
