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

import warnings

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils

REAL_DTYPES = (
    utils.ALL_FLOAT_DTYPES + utils.BYTE_DTYPES + utils.ALL_INT_DTYPES + utils.BOOL_TYPES
)
COMPLEX_SHAPES = [(17,), (7, 11), (3, 5, 7)]
SGN_CASES = [
    (dtype, shape) for dtype in REAL_DTYPES for shape in utils.POINTWISE_SHAPES
] + [(dtype, shape) for dtype in utils.COMPLEX_DTYPES for shape in COMPLEX_SHAPES]


def _make_input(shape, dtype):
    if dtype == torch.bool:
        return torch.randint(
            0, 2, shape, dtype=torch.int32, device=flag_gems.device
        ).bool()
    if dtype in utils.BYTE_DTYPES:
        if dtype == torch.uint8:
            return torch.randint(0, 100, shape, dtype=dtype, device=flag_gems.device)
        return torch.randint(-100, 100, shape, dtype=dtype, device=flag_gems.device)
    if dtype in utils.ALL_INT_DTYPES:
        return torch.randint(-100, 100, shape, dtype=dtype, device=flag_gems.device)
    if dtype == torch.complex32:
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="ComplexHalf support is experimental.*",
                category=UserWarning,
            )
            return utils.randn(shape, dtype=dtype, device=flag_gems.device)
    return utils.randn(shape, dtype=dtype, device=flag_gems.device)


_DEVICE_REF_UNSUPPORTED = (
    torch.int8,
    torch.uint8,
    torch.int16,
    torch.complex32,
    torch.complex64,
)


def _to_reference(inp):
    if flag_gems.vendor_name == "kunlunxin" and inp.dtype in _DEVICE_REF_UNSUPPORTED:
        return utils.to_reference(inp.cpu(), inp.dtype in utils.COMPLEX_DTYPES)
    return utils.to_reference(inp, inp.dtype in utils.COMPLEX_DTYPES)


def _assert_sgn_equal(result, reference, dtype):
    if flag_gems.vendor_name == "kunlunxin" and reference.device.type == "cpu":
        result = result.cpu()
    if dtype in utils.COMPLEX_DTYPES:
        utils.gems_assert_close(result, reference, dtype, equal_nan=True)
    else:
        utils.gems_assert_equal(result, reference, equal_nan=True)


def _assert_matches_torch(inp, out=None):
    ref_inp = _to_reference(inp)
    if out is None:
        ref_out = torch.sgn(ref_inp)
        result = flag_gems.sgn(inp)
    else:
        ref_out = torch.empty_like(ref_inp)
        torch.sgn(ref_inp, out=ref_out)
        result = flag_gems.sgn_out(inp, out=out)
        assert result is out

    _assert_sgn_equal(result, ref_out, inp.dtype)


@pytest.mark.sgn
@pytest.mark.parametrize("dtype,shape", SGN_CASES)
def test_sgn(dtype, shape):
    if flag_gems.vendor_name == "enflame" and not utils.TO_CPU:
        pytest.skip(
            "enflame GCU device-side torch.sgn reference is unusable "
            "(wrong values for floats, abort for integers); the FlagGems "
            "kernel is correct under the CPU reference"
        )
    inp = _make_input(shape, dtype)
    _assert_matches_torch(inp)


@pytest.mark.sgn_out
@pytest.mark.parametrize("dtype,shape", SGN_CASES)
def test_sgn_out(dtype, shape):
    if flag_gems.vendor_name == "enflame" and not utils.TO_CPU:
        pytest.skip(
            "enflame GCU device-side torch.sgn reference is unusable "
            "(wrong values for floats, abort for integers); the FlagGems "
            "kernel is correct under the CPU reference"
        )
    inp = _make_input(shape, dtype)
    out = torch.empty_like(inp)
    _assert_matches_torch(inp, out)


@pytest.mark.sgn_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_sgn_(shape, dtype):
    if flag_gems.vendor_name == "enflame" and not utils.TO_CPU:
        pytest.skip(
            "enflame GCU device-side Tensor.sgn_ reference is unusable "
            "(wrong values for floats, abort for integers); the FlagGems "
            "kernel is correct under the CPU reference"
        )
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp.clone())

    ref_out = ref_inp.sgn_()
    res_out = flag_gems.sgn_(inp)
    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.sgn_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES)
def test_sgn__low_precision(shape, dtype):
    # Native sgn_ is implemented for int8/uint8; sgn of an integer is the
    # same as its sign. uint8 inputs stay non-negative.
    if flag_gems.vendor_name == "enflame" and not utils.TO_CPU:
        pytest.skip(
            "enflame GCU device-side Tensor.sgn_ reference aborts on int8/uint8; "
            "the FlagGems kernel is correct under the CPU reference"
        )
    if dtype == torch.uint8:
        inp = torch.randint(0, 100, shape, dtype=dtype, device=flag_gems.device)
    else:
        inp = torch.randint(-100, 100, shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp.clone())

    ref_out = ref_inp.sgn_()
    res_out = flag_gems.sgn_(inp)
    utils.gems_assert_equal(res_out, ref_out)
    assert res_out is inp


@pytest.mark.sgn_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FP8_DTYPES)
def test_sgn__fp8(shape, dtype):
    # Native CUDA sgn_ is not implemented for fp8 (sign_cuda rejects it);
    # FlagGems keeps the in-place fp8 path working, so the reference runs
    # through float32 and quantizes to the self dtype.
    if flag_gems.vendor_name == "enflame" and not utils.TO_CPU:
        pytest.skip(
            "enflame GCU device-side Tensor.sgn_ reference returns wrong values "
            "on the float32 relay; the FlagGems kernel is correct under the CPU "
            "reference"
        )
    inp = (
        torch.randn(shape, dtype=torch.float32, device=flag_gems.device)
        .clamp(-3, 3)
        .to(dtype)
    )
    ref_inp = utils.to_reference(inp.float()).clone()
    ref_out = ref_inp.sgn_().to(dtype)

    res_out = flag_gems.sgn_(inp)

    assert res_out.dtype == dtype
    assert res_out is inp
    utils.gems_assert_equal(res_out.float(), ref_out.float())


@pytest.mark.sgn
def test_sgn_special_values():
    if flag_gems.vendor_name == "enflame" and not utils.TO_CPU:
        pytest.skip(
            "enflame GCU device-side torch.sgn reference is unusable "
            "(wrong values for floats, abort for integers); the FlagGems "
            "kernel is correct under the CPU reference"
        )
    inp = torch.tensor(
        [float("-inf"), -1.0, -0.0, 0.0, 1.0, float("inf"), float("nan")],
        dtype=torch.float32,
        device=flag_gems.device,
    )
    _assert_matches_torch(inp)


@pytest.mark.sgn
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FP8_DTYPES)
def test_sgn_fp8(shape, dtype):
    # Native CUDA sgn is not implemented for fp8 (sign_cuda rejects it);
    # FlagGems computes the sign in float32 and stores back to fp8, so the
    # reference runs through float32 and quantizes to the fp8 dtype.
    if flag_gems.vendor_name == "enflame" and not utils.TO_CPU:
        pytest.skip(
            "enflame GCU device-side torch.sgn reference returns wrong values on "
            "the float32 relay; the FlagGems kernel is correct under the CPU "
            "reference"
        )
    inp = (
        torch.randn(shape, dtype=torch.float32, device=flag_gems.device)
        .clamp(-3, 3)
        .to(dtype)
    )
    ref_out = torch.sgn(utils.to_reference(inp.float())).to(dtype)
    res_out = flag_gems.sgn(inp)

    assert res_out.dtype == dtype
    utils.gems_assert_equal(res_out.float(), ref_out.float())


@pytest.mark.sgn_out
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FP8_DTYPES)
def test_sgn_out_fp8(shape, dtype):
    if flag_gems.vendor_name == "enflame" and not utils.TO_CPU:
        pytest.skip(
            "enflame GCU device-side torch.sgn reference returns wrong values on "
            "the float32 relay; the FlagGems kernel is correct under the CPU "
            "reference"
        )
    inp = (
        torch.randn(shape, dtype=torch.float32, device=flag_gems.device)
        .clamp(-3, 3)
        .to(dtype)
    )
    out = torch.empty_like(inp)
    ref_out = torch.sgn(utils.to_reference(inp.float())).to(dtype)
    flag_gems.sgn_out(inp, out=out)

    assert out.dtype == dtype
    utils.gems_assert_equal(out.float(), ref_out.float())


@pytest.mark.sgn
def test_sgn_complex_extreme_values():
    if flag_gems.vendor_name == "enflame" and not utils.TO_CPU:
        pytest.skip(
            "enflame GCU device-side torch.sgn reference is unusable "
            "(wrong values for floats, abort for integers); the FlagGems "
            "kernel is correct under the CPU reference"
        )
    inp = torch.tensor(
        [0j, 3 + 4j, -5 + 12j, 1e20 + 1e20j, 1e-20 - 1e-20j],
        dtype=torch.complex64,
        device=flag_gems.device,
    )
    _assert_matches_torch(inp)


@pytest.mark.sgn
def test_sgn_complex_nonfinite_values():
    inp = torch.tensor(
        [
            complex(float("nan"), 1.0),
            complex(float("inf"), 1.0),
            complex(1.0, float("inf")),
            complex(float("nan"), float("nan")),
        ],
        dtype=torch.complex64,
        device=flag_gems.device,
    )
    res_out = flag_gems.sgn(inp)

    if flag_gems.vendor_name == "kunlunxin":
        # Kunlunxin has no device-side reference for complex64, so the
        # reference comes from the host; its kernel matches host torch.sgn
        # on non-finite inputs.
        ref_out = torch.sgn(_to_reference(inp))
        res_real = torch.view_as_real(res_out.to(ref_out.device))
        ref_real = torch.view_as_real(ref_out).to(dtype=res_real.dtype)
        assert torch.equal(torch.isnan(res_real), torch.isnan(ref_real))
        torch.testing.assert_close(res_real, ref_real, equal_nan=True)
    else:
        # CPU and accelerator torch disagree on non-finite complex division
        # semantics, e.g. (inf + 1j) -> (nan, 0). Pin the expected values to
        # the accelerator semantics the kernel implements.
        expected = torch.tensor(
            [
                complex(float("nan"), float("nan")),
                complex(float("nan"), 0.0),
                complex(0.0, float("nan")),
                complex(float("nan"), float("nan")),
            ],
            dtype=torch.complex64,
        )
        res_real = torch.view_as_real(res_out.cpu())
        expected_real = torch.view_as_real(expected)
        assert torch.equal(torch.isnan(res_real), torch.isnan(expected_real))


@pytest.mark.sgn
@pytest.mark.parametrize("dtype", [torch.float32, torch.complex64])
def test_sgn_noncontiguous(dtype):
    if flag_gems.vendor_name == "enflame" and not utils.TO_CPU:
        pytest.skip(
            "enflame GCU device-side torch.sgn reference is unusable "
            "(wrong values for floats, abort for integers); the FlagGems "
            "kernel is correct under the CPU reference"
        )
    inp = _make_input((7, 11), dtype).transpose(0, 1)
    _assert_matches_torch(inp)


@pytest.mark.sgn_out
@pytest.mark.parametrize("dtype", [torch.float32, torch.complex64])
def test_sgn_out_noncontiguous(dtype):
    if flag_gems.vendor_name == "enflame" and not utils.TO_CPU:
        pytest.skip(
            "enflame GCU device-side torch.sgn reference is unusable "
            "(wrong values for floats, abort for integers); the FlagGems "
            "kernel is correct under the CPU reference"
        )
    inp = _make_input((11, 7), dtype)
    out = torch.empty((7, 11), dtype=dtype, device=flag_gems.device).transpose(0, 1)
    _assert_matches_torch(inp, out)


@pytest.mark.sgn_out
def test_sgn_out_resizes_empty_tensor():
    if flag_gems.vendor_name == "enflame" and not utils.TO_CPU:
        pytest.skip(
            "enflame GCU device-side torch.sgn reference is unusable "
            "(wrong values for floats, abort for integers); the FlagGems "
            "kernel is correct under the CPU reference"
        )
    inp = _make_input((3, 5), torch.float32)
    out = torch.empty(0, dtype=inp.dtype, device=flag_gems.device)

    _assert_matches_torch(inp, out)
    assert out.shape == inp.shape


@pytest.mark.sgn_out
def test_sgn_out_rejects_mismatched_dtype():
    inp = _make_input((3, 5), torch.float32)
    out = torch.empty_like(inp, dtype=torch.int32)

    with pytest.raises(RuntimeError):
        torch.sgn(utils.to_reference(inp), out=utils.to_reference(out))
    with pytest.raises(RuntimeError):
        flag_gems.sgn_out(inp, out=out)


@pytest.mark.sgn
@pytest.mark.parametrize("dtype", [torch.float32, torch.complex64])
def test_sgn_empty(dtype):
    inp = torch.empty((0, 3), dtype=dtype, device=flag_gems.device)
    _assert_matches_torch(inp)


@pytest.mark.sgn_backward
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_sgn_backward_real(shape, dtype):
    if flag_gems.vendor_name == "enflame" and not utils.TO_CPU:
        pytest.skip(
            "enflame GCU backward reference uses the unusable device-side "
            "torch.sgn forward (wrong values for floats, abort for integers); "
            "the FlagGems kernel is correct under the CPU reference"
        )
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    grad = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp.detach()).requires_grad_()
    res_inp = inp.detach().requires_grad_()

    ref_out = torch.sgn(ref_inp)
    res_out = flag_gems.sgn(res_inp)
    (ref_grad,) = torch.autograd.grad(ref_out, ref_inp, utils.to_reference(grad))
    (res_grad,) = torch.autograd.grad(res_out, res_inp, grad)
    direct_grad = flag_gems.sgn_backward(inp, grad, flag_gems.sgn(inp))

    atol = 1e-3 if dtype == torch.complex32 else 1e-4
    utils.gems_assert_close(res_grad, ref_grad, dtype, atol=atol)
    utils.gems_assert_close(direct_grad, ref_grad, dtype, atol=atol)


@pytest.mark.sgn_backward
@pytest.mark.parametrize("shape", COMPLEX_SHAPES)
@pytest.mark.parametrize("dtype", utils.COMPLEX_DTYPES)
def test_sgn_backward_complex(shape, dtype):
    if flag_gems.vendor_name == "enflame" and not utils.TO_CPU:
        pytest.skip(
            "enflame GCU backward reference uses the unusable device-side "
            "torch.sgn forward (wrong values for floats, abort for integers); "
            "the FlagGems kernel is correct under the CPU reference"
        )
    inp = _make_input(shape, dtype)
    grad = _make_input(shape, dtype)
    ref_inp = _to_reference(inp.detach()).requires_grad_()
    res_inp = inp.detach().requires_grad_()

    ref_out = torch.sgn(ref_inp)
    res_out = flag_gems.sgn(res_inp)
    (ref_grad,) = torch.autograd.grad(ref_out, ref_inp, _to_reference(grad))
    (res_grad,) = torch.autograd.grad(res_out, res_inp, grad)
    direct_grad = flag_gems.sgn_backward(inp, grad, flag_gems.sgn(inp))

    atol = 1e-2 if dtype == torch.complex32 else 1e-4
    utils.gems_assert_close(res_grad, ref_grad, dtype, atol=atol)
    utils.gems_assert_close(direct_grad, ref_grad, dtype, atol=atol)


@pytest.mark.sgn_backward
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES + utils.COMPLEX_DTYPES)
def test_sgn_backward_registered_dispatch(dtype):
    if flag_gems.vendor_name == "enflame" and not utils.TO_CPU:
        pytest.skip(
            "enflame GCU backward reference uses the unusable device-side "
            "torch.sgn forward (wrong values for floats, abort for integers); "
            "the FlagGems kernel is correct under the CPU reference"
        )
    inp = _make_input((7, 11), dtype).requires_grad_()
    grad = _make_input((7, 11), dtype)
    ref_inp = _to_reference(inp.detach()).requires_grad_()
    ref_out = torch.sgn(ref_inp)
    (ref_grad,) = torch.autograd.grad(ref_out, ref_inp, _to_reference(grad))

    lib = torch.library.Library("aten", "IMPL")
    previous_registrar = getattr(flag_gems, "current_work_registrar", None)
    try:
        flag_gems.only_enable(lib=lib, include=["sgn"])
        out = torch.sgn(inp)
        assert "SgnAutogradFunction" in type(out.grad_fn).__name__
        (res_grad,) = torch.autograd.grad(out, inp, grad)
    finally:
        lib._destroy()
        flag_gems.current_work_registrar = previous_registrar

    atol = 1e-2 if dtype == torch.complex32 else 1e-4
    utils.gems_assert_close(res_grad, ref_grad, dtype, atol=atol)


@pytest.mark.sgn_backward
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES + utils.COMPLEX_DTYPES)
def test_sgn_backward_noncontiguous(dtype):
    if flag_gems.vendor_name == "enflame" and not utils.TO_CPU:
        pytest.skip(
            "enflame GCU backward reference uses the unusable device-side "
            "torch.sgn forward (wrong values for floats, abort for integers); "
            "the FlagGems kernel is correct under the CPU reference"
        )
    inp = _make_input((5, 7), dtype).t()
    grad = _make_input((5, 7), dtype).t()
    ref_inp = _to_reference(inp.detach()).requires_grad_()
    res_inp = inp.detach().requires_grad_()

    ref_out = torch.sgn(ref_inp)
    res_out = flag_gems.sgn(res_inp)
    (ref_grad,) = torch.autograd.grad(ref_out, ref_inp, _to_reference(grad))
    (res_grad,) = torch.autograd.grad(res_out, res_inp, grad)

    atol = 1e-2 if dtype == torch.complex32 else 1e-4
    utils.gems_assert_close(res_grad, ref_grad, dtype, atol=atol)


@pytest.mark.sgn_backward
def test_sgn_backward_zero_complex():
    inp = torch.zeros((17,), dtype=torch.complex64, device=flag_gems.device)
    grad = _make_input((17,), torch.complex64)
    result = flag_gems.sgn(inp)
    res_grad = flag_gems.sgn_backward(inp, grad, result)
    expected = torch.zeros_like(utils.to_reference(inp))
    utils.gems_assert_equal(res_grad, expected)


@pytest.mark.sgn_backward
def test_sgn_backward_single_kernel():
    from torch.profiler import ProfilerActivity, profile

    if flag_gems.vendor_name == "enflame":
        pytest.skip(
            "enflame GCU profiler reports topsModuleLaunchKernelEx with zero "
            "device_time_total and no per-kernel rows, so the launch count "
            "cannot be observed"
        )

    inp = _make_input((64, 96), torch.complex64).requires_grad_()
    grad = _make_input((64, 96), torch.complex64)
    out = flag_gems.sgn(inp)

    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        torch.autograd.grad(out, inp, grad)
        flag_gems.runtime.torch_device_fn.synchronize()

    launches = [
        (event.key, event.count)
        for event in prof.key_averages()
        if event.device_time_total > 0
    ]
    kernels = [item for item in launches if "sgn_backward" in item[0].lower()]
    assert len(kernels) == 1 and kernels[0][1] == 1, launches
    assert sum(count for _, count in launches) == 1, launches
