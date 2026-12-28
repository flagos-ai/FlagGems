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


def _pow_reference(base, exponent, *, inplace=False):
    """Exact pow reference at the widest precision available.

    Ascend has no fp64 datapath, so ``to_reference(upcast=True)`` falls back to
    fp32 and the native NPU pow deviates up to ~2.5e-6 from the exact result,
    already past the fp32 tolerance (1.3e-6).  Evaluate the reference in fp64
    on CPU there, matching the ``--ref cpu`` lane and fp64-capable backends.
    """
    if flag_gems.vendor_name == "ascend":
        base = base.cpu().to(torch.float64) if isinstance(base, torch.Tensor) else base
        exponent = (
            exponent.cpu().to(torch.float64)
            if isinstance(exponent, torch.Tensor)
            else exponent
        )
        return torch.pow(base, exponent)
    if inplace:
        base = base.clone()
    ref_base = (
        utils.to_reference(base, True) if isinstance(base, torch.Tensor) else base
    )
    ref_exp = (
        utils.to_reference(exponent, True)
        if isinstance(exponent, torch.Tensor)
        else exponent
    )
    if inplace:
        return ref_base.pow_(ref_exp)
    return torch.pow(ref_base, ref_exp)


@pytest.mark.pow
@pytest.mark.pow_tensor_tensor
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_pow_tensor_tensor(shape, dtype):
    if flag_gems.vendor_name == "tsingmicro" and dtype == torch.float32:
        pytest.skip("Issue #3008: Skiping fp32 pow test on tsingmicro platform")

    if flag_gems.vendor_name == "sunrise" and dtype == torch.float32:
        pytest.skip("Issues #3838: Skipping fp32 pow test on sunrise platform")
    inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp2 = torch.randn(shape, dtype=dtype, device=flag_gems.device)

    # Issue #2841
    # Issue #2842
    if flag_gems.vendor_name == "kunlunxin":
        inp1 = inp1.uniform_(-1, 1)
        inp2 = inp2.uniform_(-1, 1)

    ref_out = _pow_reference(inp1, inp2)
    res_out = flag_gems.pow_tensor_tensor(inp1, inp2)

    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


@pytest.mark.pow_
@pytest.mark.pow_tensor_tensor_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_pow_tensor_tensor_(shape, dtype):
    if flag_gems.vendor_name == "tsingmicro" and dtype == torch.float32:
        pytest.skip("Issue #3008: Skiping fp32 pow test on tsingmicro platform")
    if flag_gems.vendor_name == "sunrise" and dtype == torch.float32:
        pytest.skip("Issues #3838: Skipping fp32 pow test on sunrise platform")

    inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp2 = torch.randn(shape, dtype=dtype, device=flag_gems.device)

    if flag_gems.vendor_name == "kunlunxin":
        inp1 = inp1.uniform_(-1, 1)
        inp2 = inp2.uniform_(-1, 1)

    ref_out = _pow_reference(inp1, inp2, inplace=True)
    res_out = flag_gems.pow_tensor_tensor_(inp1, inp2)

    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


@pytest.mark.pow_tensor_scalar
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize(
    "scalar",
    utils.SCALARS
    + ([1, 2, 3, 4, 5, 8] if flag_gems.vendor_name == "cambricon" else []),
)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_pow_tensor_scalar(scalar, shape, dtype):
    if flag_gems.vendor_name == "tsingmicro" and dtype == torch.float32:
        pytest.skip("Issue #3008: Skiping fp32 pow test on tsingmicro platform")
    if flag_gems.vendor_name == "sunrise" and dtype == torch.float32:
        pytest.skip("Issues #3838: Skipping fp32 pow test on sunrise platform")

    if flag_gems.vendor_name == "kunlunxin":
        torch.manual_seed(1)
        torch.cuda.manual_seed_all(1)

    inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp2 = scalar

    if flag_gems.vendor_name == "kunlunxin":
        if scalar == -0.999:
            inp1 = inp1.uniform_(-1, 1)
        elif scalar == -111.999 and dtype == torch.float16:
            inp1 = inp1.uniform_(-1, 1)
        else:
            inp1 = inp1.uniform_(-0.1, 0.1)

    ref_out = _pow_reference(inp1, inp2)
    res_out = flag_gems.pow_tensor_scalar(inp1, inp2)

    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


@pytest.mark.pow_tensor_scalar_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("scalar", utils.SCALARS)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_pow_tensor_scalar_(scalar, shape, dtype):
    if flag_gems.vendor_name == "tsingmicro" and dtype == torch.float32:
        pytest.skip("Issue #3008: Skiping fp32 pow test on tsingmicro platform")
    if flag_gems.vendor_name == "sunrise" and dtype == torch.float32:
        pytest.skip("Issues #3838: Skipping fp32 pow test on sunrise platform")

    if flag_gems.vendor_name == "kunlunxin":
        torch.manual_seed(1)
        torch.cuda.manual_seed_all(1)

    inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp2 = scalar

    if flag_gems.vendor_name == "kunlunxin":
        if scalar == -0.999:
            inp1 = inp1.uniform_(-1, 1)
        elif scalar == -111.999 and dtype == torch.float16:
            inp1 = inp1.uniform_(-1, 1)
        else:
            inp1 = inp1.uniform_(-0.1, 0.1)

    ref_out = _pow_reference(inp1, inp2, inplace=True)
    res_out = flag_gems.pow_tensor_scalar_(inp1, inp2)

    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


@pytest.mark.pow_scalar
@pytest.mark.parametrize("scalar", utils.SCALARS)
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_pow_scalar(scalar, shape, dtype):
    if flag_gems.vendor_name == "tsingmicro" and dtype == torch.float32:
        pytest.skip("Issue #3008: Skiping fp32 pow test on tsingmicro platform")
    if flag_gems.vendor_name == "sunrise" and dtype == torch.float32:
        pytest.skip("Issues #3838: Skipping fp32 pow test on sunrise platform")

    inp1 = scalar
    inp2 = torch.randn(shape, dtype=dtype, device=flag_gems.device)

    if flag_gems.vendor_name == "kunlunxin":
        inp2 = inp2.uniform_(-1, 1)

    ref_out = _pow_reference(inp1, inp2)
    res_out = flag_gems.pow_scalar(inp1, inp2)

    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


def _pow_entry_points():
    # The ARM backend overrides pow with its own entry points (including a
    # numpy fast path for small tensors); test those where they are active.
    if flag_gems.vendor_name == "arm":
        from flag_gems.runtime.backend._arm import ops as arm_ops

        return arm_ops
    return flag_gems


@pytest.mark.pow_tensor_scalar
@pytest.mark.parametrize(
    "dtype, scalar",
    [
        (torch.bfloat16, 2),
        (torch.bfloat16, 3.0),
        (torch.bfloat16, 0.5),
        (torch.float16, 2.5),
        (torch.float32, 2.0),
        (torch.int64, 2.0),
        (torch.int64, 0.5),
        (torch.int64, 2),
    ],
)
def test_pow_tensor_scalar_small_tensor_dtype(dtype, scalar):
    # Small tensors take the ARM numpy fast path; the result dtype and values
    # must still follow torch's type promotion (numpy has no bfloat16 and
    # promotes integer inputs differently).
    shape = (4, 6)
    if dtype.is_floating_point:
        inp = torch.rand(shape, dtype=dtype, device=flag_gems.device) + 0.5
    else:
        inp = torch.randint(1, 5, shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)

    ref_out = torch.pow(ref_inp, scalar)
    res_out = _pow_entry_points().pow_tensor_scalar(inp, scalar)

    assert res_out.dtype == ref_out.dtype
    if ref_out.dtype.is_floating_point:
        utils.gems_assert_close(res_out, ref_out, ref_out.dtype, equal_nan=True)
    else:
        utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.pow_tensor_tensor
@pytest.mark.parametrize(
    "dtype, exp_dtype, exp_shape",
    [
        (torch.bfloat16, torch.bfloat16, (4, 6)),
        # A float64 exponent needs FP64 support on the device (e.g. Ascend
        # cannot compile the float64 -> float32 truncation).
        pytest.param(torch.float32, torch.float64, (), marks=utils._SKIP_FP64),
        (torch.float16, torch.float32, ()),
    ],
)
def test_pow_tensor_tensor_small_tensor_dtype(dtype, exp_dtype, exp_shape):
    shape = (4, 6)
    inp = torch.rand(shape, dtype=dtype, device=flag_gems.device) + 0.5
    exponent = torch.rand(exp_shape, dtype=exp_dtype, device=flag_gems.device) + 0.5
    ref_inp = utils.to_reference(inp)
    ref_exp = utils.to_reference(exponent)

    ref_out = torch.pow(ref_inp, ref_exp)
    res_out = _pow_entry_points().pow_tensor_tensor(inp, exponent)

    assert res_out.dtype == ref_out.dtype
    utils.gems_assert_close(res_out, ref_out, ref_out.dtype, equal_nan=True)
