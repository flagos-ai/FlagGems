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

import random

import numpy as np
import pytest
import torch

import flag_gems

from . import accuracy_utils as utils
from . import conftest as cfg

IS_KUNLUNXIN = flag_gems.vendor_name == "kunlunxin"

device = flag_gems.device

pytestmark = pytest.mark.skipif(
    flag_gems.vendor_name == "ascend",
    reason=(
        "Ascend floor_divide tests are tracked in the Ascend daily blacklist: "
        "BiShengIR MLIRCompilationError and NPU FloorDiv AICPU failures"
    ),
)


def replace_zeros(inp):
    return torch.where(inp == 0, 1, inp)


@pytest.mark.floor_divide_scalar
@pytest.mark.parametrize(
    "dtype1,dtype2",
    [
        (torch.float32, torch.int32),
        (torch.float32, torch.float32),
        (torch.int32, torch.int32),
    ],
)
def test_floor_divide_mixed(dtype1, dtype2):
    if dtype1.is_floating_point:
        x = torch.randn(128, device=device, dtype=dtype1)
    else:
        x = torch.randint(-10, 10, (128,), device=device, dtype=dtype1)

    if dtype2.is_floating_point:
        y = torch.randn(128, device=device, dtype=dtype2) + 0.1
    else:
        y = torch.randint(1, 10, (128,), device=device, dtype=dtype2)

    # reference
    ref = torch.div(x, y, rounding_mode="floor")

    out = flag_gems.floor_divide(x, y)

    torch.testing.assert_close(out, ref)


@pytest.mark.floor_divide_scalar
@pytest.mark.parametrize(
    "x_dtype,y_dtype",
    [
        (torch.int32, torch.int32),
        (torch.int32, torch.float32),
        (torch.float32, torch.int32),
        (torch.float32, torch.float32),
    ],
)
def test_floor_divide_scalar_tensor(x_dtype, y_dtype):
    def make_tensor(shape, dtype):
        if dtype.is_floating_point:
            return torch.randn(shape, device=device, dtype=dtype)
        else:
            return torch.randint(1, 10, (shape,), device=device, dtype=dtype)

    y = make_tensor(128, y_dtype)

    if x_dtype.is_floating_point:
        x = torch.randn(1, device=device, dtype=x_dtype).squeeze(0)
    else:
        x = torch.randint(1, 10, (), device=device, dtype=x_dtype).item()

    ref = torch.div(x, y, rounding_mode="floor")

    # flaggems
    out = flag_gems.floor_divide(x, y)

    torch.testing.assert_close(out, ref)


# TODO: failed at large size, eg. (65536 * 2048,)
@pytest.mark.floor_divide
@pytest.mark.floor_divide_tensor
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", [torch.float32])
def test_floor_divide_float(shape, dtype):
    if flag_gems.vendor_name == "tsingmicro" and dtype == torch.float32:
        pytest.skip("Issue #3796: not working")
    if flag_gems.vendor_name == "enflame" and not utils.TO_CPU:
        pytest.skip(
            "enflame device-side ATen div with rounding_mode='floor' is off by "
            "one at fp32 integer-boundary lanes; the FlagGems kernel matches "
            "the CPU ATen reference exactly (--ref cpu passes)"
        )
    inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp2 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp1 = utils.to_reference(inp1, False)
    ref_inp2 = utils.to_reference(inp2, False)

    ref_out = torch.div(ref_inp1, ref_inp2, rounding_mode="floor")
    res_out = flag_gems.floor_divide(inp1, inp2)

    utils.gems_assert_equal(res_out, ref_out, equal_nan=True)


# TODO: failed at large size, eg. (65536 * 2048,)
@pytest.mark.floor_divide_
@pytest.mark.floor_divide_tensor_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", [torch.float32])
def test_floor_divide_float_(shape, dtype):
    if flag_gems.vendor_name == "tsingmicro" and dtype == torch.float32:
        pytest.skip("Issue #3796: not working")
    if flag_gems.vendor_name == "enflame" and not utils.TO_CPU:
        pytest.skip(
            "enflame device-side ATen div_ with rounding_mode='floor' is off by "
            "one at fp32 integer-boundary lanes; the FlagGems kernel matches "
            "the CPU ATen reference exactly (--ref cpu passes)"
        )
    inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp2 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp1 = utils.to_reference(inp1.clone(), False)
    ref_inp2 = utils.to_reference(inp2, False)

    ref_out = ref_inp1.div_(ref_inp2, rounding_mode="floor")
    res_out = flag_gems.floor_divide_(inp1, inp2)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.floor_divide_tensor
@pytest.mark.skipif(flag_gems.vendor_name == "aipu", reason="Issue #3025")
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.INT_DTYPES)
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
def test_floor_divide_int(shape, dtype):
    inp1 = torch.randint(
        torch.iinfo(dtype).min,
        torch.iinfo(dtype).max,
        shape,
        dtype=dtype,
        device="cpu",
    ).to(flag_gems.device)
    inp2 = torch.randint(
        torch.iinfo(dtype).min,
        torch.iinfo(dtype).max,
        shape,
        dtype=dtype,
        device="cpu",
    ).to(flag_gems.device)

    if cfg.TO_CPU or flag_gems.vendor_name in ("tsingmicro", "mthreads"):
        inp1 = replace_zeros(inp1)
        inp2 = replace_zeros(inp2)
    if IS_KUNLUNXIN and not inp1.is_floating_point():
        inp1 = replace_zeros(inp1)
        inp2 = replace_zeros(inp2)

    ref_inp1 = utils.to_reference(inp1, False)
    ref_inp2 = utils.to_reference(inp2, False)
    if IS_KUNLUNXIN and not inp1.is_floating_point():
        ref_inp1 = ref_inp1.cpu()
        ref_inp2 = ref_inp2.cpu()

    ref_out = ref_inp1 // ref_inp2
    res_out = flag_gems.floor_divide(inp1, inp2)

    utils.gems_assert_equal(res_out, ref_out)

    for d in inp2.flatten()[:2]:
        d = d.item()
        ref_out = ref_inp1 // d
        res_out = flag_gems.floor_divide(inp1, d)
        utils.gems_assert_equal(res_out, ref_out)

        ref_out = d // ref_inp1
        res_out = flag_gems.floor_divide(d, inp1)
        utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.floor_divide_tensor_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.INT_DTYPES)
def test_floor_divide_int_(shape, dtype):
    if flag_gems.vendor_name == "cambricon":
        torch.manual_seed(42)
        torch.mlu.manual_seed_all(42)

    inp1 = torch.randint(
        torch.iinfo(dtype).min, torch.iinfo(dtype).max, shape, dtype=dtype, device="cpu"
    ).to(
        flag_gems.device,
    )
    inp2 = torch.randint(
        torch.iinfo(dtype).min, torch.iinfo(dtype).max, shape, dtype=dtype, device="cpu"
    ).to(
        flag_gems.device,
    )

    if cfg.TO_CPU or flag_gems.vendor_name in ("tsingmicro", "mthreads"):
        inp1 = replace_zeros(inp1)
        inp2 = replace_zeros(inp2)
    if IS_KUNLUNXIN and not inp1.is_floating_point():
        inp1 = replace_zeros(inp1)
        inp2 = replace_zeros(inp2)

    ref_inp1 = utils.to_reference(inp1.clone(), False)
    ref_inp2 = utils.to_reference(inp2, False)
    if IS_KUNLUNXIN and not inp1.is_floating_point():
        ref_inp1 = ref_inp1.cpu()
        ref_inp2 = ref_inp2.cpu()

    ref_out = ref_inp1.floor_divide_(ref_inp2)
    res_out = flag_gems.floor_divide_(inp1, inp2)

    utils.gems_assert_equal(res_out, ref_out)

    ref_inp1 = utils.to_reference(inp1.clone(), False)
    if IS_KUNLUNXIN and not inp1.is_floating_point():
        ref_inp1 = ref_inp1.cpu()
    for d in inp2.flatten()[:2]:
        d = d.item()
        ref_out = ref_inp1.floor_divide_(d)
        res_out = flag_gems.floor_divide_(inp1, d)
        utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.floor_divide_tensor
@pytest.mark.parametrize("dtype", [torch.int8, torch.uint8, torch.int16, torch.int32])
def test_floor_divide_int_zero_divisor(dtype):
    """Regression: integer floor_divide must not poison lanes with y == 0."""
    if flag_gems.vendor_name != "iluvatar":
        pytest.skip("int zero-divisor floor_divide semantics verified on Iluvatar")
    if dtype == torch.uint8:
        x_list = [0, 1, 2, 255]
        y_list = [0, 0, 3, 0]
    else:
        x_list = [1, 0, -5, -1, 7, -7]
        y_list = [0, 0, 0, 0, 2, -2]
    x_cpu = torch.tensor(x_list, dtype=dtype)
    y_cpu = torch.tensor(y_list, dtype=dtype)
    safe_y = torch.where(y_cpu == 0, torch.ones_like(y_cpu), y_cpu)
    expected = torch.div(x_cpu, safe_y, rounding_mode="floor")
    if dtype == torch.uint8:
        zero_result = torch.where(
            x_cpu == 0, torch.zeros_like(x_cpu), torch.full_like(x_cpu, 255)
        )
    elif dtype == torch.int8:
        zero_result = torch.where(
            x_cpu == 0, torch.zeros_like(x_cpu), torch.full_like(x_cpu, -1)
        )
    else:
        zero_result = torch.where(
            x_cpu < 0, torch.full_like(x_cpu, -2), torch.full_like(x_cpu, -1)
        )
    expected = torch.where(y_cpu == 0, zero_result, expected)

    inp1 = x_cpu.to(flag_gems.device)
    inp2 = y_cpu.to(flag_gems.device)
    res_out = flag_gems.floor_divide(inp1, inp2)
    utils.gems_assert_equal(res_out, expected)

    inp1_copy = inp1.clone()
    res_out_ = flag_gems.floor_divide_(inp1_copy, inp2)
    utils.gems_assert_equal(res_out_, expected)


@pytest.mark.floor_divide_scalar
@pytest.mark.parametrize("dtype", [torch.float32, torch.int64])
def test_floor_divide_scalar_scalar(dtype):
    if dtype == torch.float32:
        inp1 = float(np.float32(random.random() + 0.01))
        inp2 = float(np.float32(random.random() + 0.01))
    else:
        inp1 = random.randint(1, 100)
        inp2 = random.randint(1, 100)

    ref_out = torch.floor_divide(inp1, inp2)
    res_out = flag_gems.floor_divide(inp1, inp2)

    if dtype == torch.int64:
        utils.gems_assert_equal(res_out, ref_out)
    else:
        utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.floor_divide_scalar_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_floor_divide_scalar_inplace_float(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    scalar = 2.5
    ref_inp = utils.to_reference(inp.clone(), False)

    ref_out = ref_inp.floor_divide_(scalar)
    res_out = flag_gems.floor_divide_(inp, scalar)

    utils.gems_assert_equal(res_out, ref_out, equal_nan=True)


@pytest.mark.floor_divide_scalar_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.INT_DTYPES)
def test_floor_divide_scalar_inplace_int(shape, dtype):
    inp = torch.randint(
        torch.iinfo(dtype).min, torch.iinfo(dtype).max, shape, dtype=dtype, device="cpu"
    ).to(flag_gems.device)
    scalar = 3
    ref_inp = utils.to_reference(inp.clone(), False)

    ref_out = ref_inp.floor_divide_(scalar)
    res_out = flag_gems.floor_divide_(inp, scalar)

    utils.gems_assert_equal(res_out, ref_out)


@utils._SKIP_FP64
@pytest.mark.floor_divide_scalar
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("number", utils.FLOAT64_NUMBERS)
def test_floor_divide_float64_number(shape, number):
    """A Python number next to a float64 tensor is divided as the double it is."""
    # Large enough that the digits float32 keeps do not reach the integer of the quotient.
    inp = torch.randn(shape, dtype=torch.float64, device=flag_gems.device) * 1e6
    reference = inp.cpu()

    res_out = flag_gems.floor_divide(inp, number)
    utils.gems_assert_double(
        res_out, torch.div(reference, number, rounding_mode="floor")
    )
    res_out = flag_gems.floor_divide(number, inp)
    utils.gems_assert_double(
        res_out, torch.div(number, reference, rounding_mode="floor")
    )

    res_out = flag_gems.floor_divide_(inp, number)
    assert res_out is inp
    utils.gems_assert_double(res_out, reference.div(number, rounding_mode="floor"))


@utils._SKIP_FP64
@pytest.mark.floor_divide_tensor
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
def test_floor_divide_float64(shape):
    """Two float64 tensors are divided in double: float32 overflows on the dividend."""
    inp1 = torch.randn(shape, dtype=torch.float64, device=flag_gems.device) * 1e300
    inp2 = torch.rand(shape, dtype=torch.float64, device=flag_gems.device) + 0.5
    ref1, ref2 = inp1.cpu(), inp2.cpu()

    res_out = flag_gems.floor_divide(inp1, inp2)
    utils.gems_assert_double(res_out, torch.div(ref1, ref2, rounding_mode="floor"))

    inp = inp2.clone()
    res_out = flag_gems.floor_divide_(inp, inp1)
    assert res_out is inp
    utils.gems_assert_double(res_out, torch.div(ref2, ref1, rounding_mode="floor"))
