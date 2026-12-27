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
from . import conftest as cfg

if cfg.QUICK_MODE:
    ROUND_DECIMALS_SHAPES = [(2, 3)]
    ROUND_HALF_SHAPES = [(2, 3)]
    ROUND_DECIMALS = [0]
else:
    ROUND_DECIMALS_SHAPES = [(2, 3), (128, 256), (4, 8, 16)]
    ROUND_HALF_SHAPES = [(2, 3), (4, 8)]
    ROUND_DECIMALS = [-2, -1, 0, 1, 2]


@pytest.mark.round
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_round(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)

    ref_out = torch.round(ref_inp)
    res_out = flag_gems.round(inp)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.round_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_round_(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp.clone())

    ref_out = torch.round_(ref_inp)
    res_out = flag_gems.round_(inp)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.round_out
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_round_out(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    out = torch.empty_like(inp)
    ref_inp = utils.to_reference(inp)
    ref_out = torch.empty_like(ref_inp)

    torch.round(ref_inp, out=ref_out)
    flag_gems.round_out(inp, out=out)

    utils.gems_assert_equal(out, ref_out)


@pytest.mark.round
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES)
def test_round_low_precision(shape, dtype):
    # round is a no-op on integers (array-api convention, matching ATen);
    # the kernel short-circuits integer inputs to a copy.
    if dtype == torch.uint8:
        inp = torch.randint(0, 250, shape, dtype=dtype, device=flag_gems.device)
    else:
        inp = torch.randint(-125, 125, shape, dtype=dtype, device=flag_gems.device)
    # Native aclnnRound rejects byte inputs in Ascend CI (161002). Run only
    # the reference on CPU; the FlagGems round still runs on the NPU.
    ref_inp = (
        inp.cpu() if flag_gems.vendor_name == "ascend" else utils.to_reference(inp)
    )

    ref_out = torch.round(ref_inp)
    res_out = flag_gems.round(inp)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.round_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES)
def test_round__low_precision(shape, dtype):
    if dtype == torch.uint8:
        inp = torch.randint(0, 250, shape, dtype=dtype, device=flag_gems.device)
    else:
        inp = torch.randint(-125, 125, shape, dtype=dtype, device=flag_gems.device)
    # Native aclnnInplaceRound also fails on byte inputs (161002). The CPU
    # copy keeps the in-place reference separate from the NPU input.
    ref_inp = (
        inp.cpu()
        if flag_gems.vendor_name == "ascend"
        else utils.to_reference(inp.clone())
    )

    ref_out = torch.round_(ref_inp)
    res_out = flag_gems.round_(inp)

    utils.gems_assert_equal(res_out, ref_out)
    utils.gems_assert_equal(inp, ref_inp)


@pytest.mark.round_out
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES)
def test_round_out_low_precision(shape, dtype):
    if dtype == torch.uint8:
        inp = torch.randint(0, 250, shape, dtype=dtype, device=flag_gems.device)
    else:
        inp = torch.randint(-125, 125, shape, dtype=dtype, device=flag_gems.device)
    out = torch.empty_like(inp)
    # The native out variant hits the same aclnnRound error (161002). Keep
    # the reference input and output on CPU, and the candidate on the NPU.
    ref_inp = (
        inp.cpu() if flag_gems.vendor_name == "ascend" else utils.to_reference(inp)
    )
    ref_out = torch.empty_like(ref_inp)

    torch.round(ref_inp, out=ref_out)
    flag_gems.round_out(inp, out=out)

    utils.gems_assert_equal(out, ref_out)


@pytest.mark.round
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FP8_DTYPES)
def test_round_fp8(shape, dtype):
    # Native CUDA round is not implemented for fp8; FlagGems rounds in
    # float32 (half to even) and stores back to fp8, so the reference runs
    # through float32 and is quantized back to the fp8 dtype. Values are
    # clamped to the fp8-representable range; half-way values like 0.5 round
    # to even exactly on both sides.
    inp = (
        torch.randn(shape, dtype=torch.float32, device=flag_gems.device)
        .clamp(-3, 3)
        .to(dtype)
    )
    ref_out = torch.round(utils.to_reference(inp.float())).to(dtype)
    res_out = flag_gems.round(inp)

    assert res_out.dtype == dtype
    utils.gems_assert_equal(res_out.float(), ref_out.float())


@pytest.mark.round_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FP8_DTYPES)
def test_round__fp8(shape, dtype):
    inp = (
        torch.randn(shape, dtype=torch.float32, device=flag_gems.device)
        .clamp(-3, 3)
        .to(dtype)
    )
    ref_inp = utils.to_reference(inp.float()).clone()
    ref_out = torch.round_(ref_inp).to(dtype)
    res_out = flag_gems.round_(inp)

    assert res_out.dtype == dtype
    assert res_out is inp
    utils.gems_assert_equal(res_out.float(), ref_out.float())


@pytest.mark.round_out
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FP8_DTYPES)
def test_round_out_fp8(shape, dtype):
    inp = (
        torch.randn(shape, dtype=torch.float32, device=flag_gems.device)
        .clamp(-3, 3)
        .to(dtype)
    )
    out = torch.empty_like(inp)
    ref_out = torch.round(utils.to_reference(inp.float())).to(dtype)
    flag_gems.round_out(inp, out=out)

    assert out.dtype == dtype
    utils.gems_assert_equal(out.float(), ref_out.float())


@pytest.mark.round
@pytest.mark.parametrize("shape", ROUND_DECIMALS_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("decimals", ROUND_DECIMALS)
def test_round_decimals(shape, dtype, decimals):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device) * 100

    # Compare against the device's native round. Allow one decimal step or
    # one result ULP for differences in intermediate precision across backends.
    ref_out = torch.round(inp, decimals=decimals)
    ref_out = ref_out.to("cpu")

    if decimals != 0:
        ulp = float(torch.finfo(dtype).eps * inp.abs().max().float().clamp(min=1.0))
        atol = max(10.0 ** (-decimals), ulp)
    else:
        atol = 0

    res_out = flag_gems.round(inp, decimals=decimals).to("cpu")

    if atol:
        utils.gems_assert_close(
            res_out.float(), ref_out.float(), torch.float32, atol=atol
        )
    else:
        utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.round
@pytest.mark.skipif(flag_gems.vendor_name != "nvidia", reason="ATen CUDA semantics")
def test_round_decimals_half_scaled_tie():
    # In FP16, scaling 94.0625 by 10 rounds 940.625 to the even-rounding tie 940.5.
    inp = torch.tensor(
        [94.0625, -94.0625], dtype=torch.float16, device=flag_gems.device
    )
    ref_out = utils.to_reference(torch.round(inp, decimals=1))
    res_out = flag_gems.round(inp, decimals=1)
    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.round
@pytest.mark.parametrize("shape", ROUND_HALF_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_round_half_to_even(shape, dtype):
    # Test round half to even: 2.5->2, 3.5->4, -2.5->-2, -3.5->-4
    inp = torch.tensor(
        [0.5, 1.5, 2.5, 3.5, -0.5, -1.5, -2.5, -3.5],
        dtype=dtype,
        device=flag_gems.device,
    )
    ref_inp = utils.to_reference(inp)

    ref_out = torch.round(ref_inp)
    res_out = flag_gems.round(inp)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.round_backward
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("decimals", [0, 2])
def test_round_backward(shape, dtype, decimals):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    grad = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp.detach()).requires_grad_()
    res_inp = inp.detach().requires_grad_()

    ref_out = torch.round(ref_inp, decimals=decimals)
    res_out = flag_gems.round(res_inp, decimals=decimals)
    (ref_grad,) = torch.autograd.grad(ref_out, ref_inp, utils.to_reference(grad))
    (res_grad,) = torch.autograd.grad(res_out, res_inp, grad)
    direct_grad = flag_gems.round_backward(grad)

    utils.gems_assert_equal(res_grad, ref_grad)
    utils.gems_assert_equal(direct_grad, ref_grad)


@pytest.mark.round_backward
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_round_backward_registered_dispatch(dtype):
    inp = torch.randn((7, 11), dtype=dtype, device=flag_gems.device, requires_grad=True)
    grad = torch.randn((7, 11), dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp.detach()).requires_grad_()
    (ref_grad,) = torch.autograd.grad(
        torch.round(ref_inp), ref_inp, utils.to_reference(grad)
    )

    lib = torch.library.Library("aten", "IMPL")
    previous_registrar = getattr(flag_gems, "current_work_registrar", None)
    try:
        flag_gems.only_enable(lib=lib, include=["round"])
        out = torch.round(inp)
        assert "RoundAutogradFunction" in type(out.grad_fn).__name__
        (res_grad,) = torch.autograd.grad(out, inp, grad)
    finally:
        lib._destroy()
        flag_gems.current_work_registrar = previous_registrar

    utils.gems_assert_equal(res_grad, ref_grad)


@pytest.mark.round_backward
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_round_backward_noncontiguous(dtype):
    grad = torch.randn((5, 7), dtype=dtype, device=flag_gems.device).t()
    result = flag_gems.round_backward(grad)
    expected = torch.zeros_like(utils.to_reference(grad))
    utils.gems_assert_equal(result, expected)


@pytest.mark.round_backward
@pytest.mark.skipif(
    flag_gems.vendor_name in ("enflame", "ascend", "kunlunxin"),
    reason=(
        "torch.profiler does not populate device_time_total on enflame/ascend/kunlunxin, "
        "so kernel launch counts cannot be observed on this backend"
    ),
)
@utils._SKIP_CUDA_PROFILER_ON_NPU
def test_round_backward_single_kernel():
    from torch.profiler import ProfilerActivity, profile

    inp = torch.randn(
        (64, 96), dtype=torch.float32, device=flag_gems.device, requires_grad=True
    )
    grad = torch.randn((64, 96), dtype=torch.float32, device=flag_gems.device)
    out = flag_gems.round(inp)

    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        torch.autograd.grad(out, inp, grad)
        flag_gems.runtime.torch_device_fn.synchronize()

    launches = [
        (event.key, event.count)
        for event in prof.key_averages()
        if event.device_time_total > 0
    ]
    kernels = [item for item in launches if "round_backward" in item[0].lower()]
    assert len(kernels) == 1 and kernels[0][1] == 1, launches
    assert sum(count for _, count in launches) == 1, launches


@pytest.mark.round
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("decimals", [5, 8, 20])
@pytest.mark.skipif(
    flag_gems.vendor_name != "kunlunxin",
    reason="Kunlunxin-specific aten::round.decimals override (Issue #8305)",
)
def test_round_decimals_aten_overload(dtype, decimals):
    inp = torch.tensor(
        [1.23456789, -12345.6789, 0.1, 123.456], dtype=dtype, device=flag_gems.device
    )
    ref = torch.round(inp.cpu(), decimals=decimals)

    lib = torch.library.Library("aten", "IMPL")
    previous_registrar = getattr(flag_gems, "current_work_registrar", None)
    try:
        flag_gems.only_enable(lib=lib, include=["round", "round_out", "round_"])
        res = torch.round(inp, decimals=decimals)
        res_out = torch.empty_like(inp)
        torch.round(inp, decimals=decimals, out=res_out)
        res_inplace = inp.clone().round_(decimals=decimals)
    finally:
        lib._destroy()
        flag_gems.current_work_registrar = previous_registrar

    utils.gems_assert_equal(res, ref)
    utils.gems_assert_equal(res_out, ref)
    utils.gems_assert_equal(res_inplace, ref)


@pytest.mark.round
@pytest.mark.skipif(
    not utils.fp64_is_supported, reason="float64 not supported on this device"
)
@pytest.mark.parametrize("decimals", [-320, -2, -1, 0, 1, 2, 320])
def test_round_fp64(decimals):
    edge = torch.tensor(
        [
            -25.0,
            -5.0,
            -2.7,
            -1.5,
            -0.5,
            -0.0,
            0.0,
            0.5,
            1.24,
            1.25,
            1.26,
            1.5,
            2.0,
            2.5,
            2.7,
            24.0,
            25.0,
            26.0,
            float(2**51) + 0.5,
            float(2**52) - 0.5,
            1e20,
            -1e20,
            float("nan"),
            float("inf"),
            float("-inf"),
        ],
        dtype=torch.float64,
        device=flag_gems.device,
    )
    rand = torch.randn((128,), dtype=torch.float64, device=flag_gems.device) * 100.0
    inp = torch.cat([edge, rand])

    ref_out = torch.round(inp, decimals=decimals).to("cpu")
    res_out = flag_gems.round(inp, decimals=decimals).to("cpu")

    assert res_out.dtype == torch.float64
    assert torch.equal(torch.isnan(res_out), torch.isnan(ref_out))
    non_nan = ~torch.isnan(ref_out)
    assert torch.equal(
        res_out[non_nan].view(torch.int64), ref_out[non_nan].view(torch.int64)
    )


@pytest.mark.round_
@pytest.mark.skipif(
    not utils.fp64_is_supported, reason="float64 not supported on this device"
)
@pytest.mark.parametrize("decimals", [-1, 0, 1])
def test_round_fp64_inplace(decimals):
    inp = torch.tensor(
        [-2.7, -1.5, -0.5, 0.5, 1.25, 1.5, 2.7, 25.0],
        dtype=torch.float64,
        device=flag_gems.device,
    )
    ref_out = torch.round(inp.clone(), decimals=decimals).to("cpu")
    res_out = flag_gems.round_(inp, decimals=decimals)

    assert res_out is inp
    assert torch.equal(res_out.to("cpu").view(torch.int64), ref_out.view(torch.int64))


@pytest.mark.round_out
@pytest.mark.skipif(
    not utils.fp64_is_supported, reason="float64 not supported on this device"
)
@pytest.mark.parametrize("decimals", [-1, 0, 1])
def test_round_fp64_out(decimals):
    inp = torch.tensor(
        [-2.7, -1.5, -0.5, 0.5, 1.25, 1.5, 2.7, 25.0],
        dtype=torch.float64,
        device=flag_gems.device,
    )
    out = torch.empty_like(inp)
    ref_out = torch.round(inp, decimals=decimals).to("cpu")
    res_out = flag_gems.round_out(inp, decimals=decimals, out=out)

    assert res_out is out
    assert torch.equal(out.to("cpu").view(torch.int64), ref_out.view(torch.int64))


@pytest.mark.round_backward
@pytest.mark.skipif(
    not utils.fp64_is_supported, reason="float64 not supported on this device"
)
@pytest.mark.parametrize("decimals", [0, 2])
def test_round_fp64_backward(decimals):
    inp = torch.randn((4, 8), dtype=torch.float64, device=flag_gems.device)
    grad = torch.randn((4, 8), dtype=torch.float64, device=flag_gems.device)
    ref_inp = utils.to_reference(inp.detach()).requires_grad_()
    res_inp = inp.detach().requires_grad_()

    ref_out = torch.round(ref_inp, decimals=decimals)
    res_out = flag_gems.round(res_inp, decimals=decimals)
    (ref_grad,) = torch.autograd.grad(ref_out, ref_inp, utils.to_reference(grad))
    (res_grad,) = torch.autograd.grad(res_out, res_inp, grad)

    utils.gems_assert_equal(res_grad, ref_grad)


@pytest.mark.round
def test_round_unsupported_dtype_raises():
    inp = torch.tensor([True, False], dtype=torch.bool, device=flag_gems.device)
    with pytest.raises(NotImplementedError):
        flag_gems.round(inp)
    with pytest.raises(NotImplementedError):
        flag_gems.round_(inp)
    out = torch.empty_like(inp)
    with pytest.raises(NotImplementedError):
        flag_gems.round_out(inp, out=out)
