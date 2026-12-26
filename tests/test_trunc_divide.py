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

import logging
import random

import numpy as np
import pytest
import torch

import flag_gems

from . import accuracy_utils as utils
from . import conftest as cfg

IS_KUNLUNXIN = flag_gems.vendor_name == "kunlunxin"


# Note: tl.math.div_rz only support float32, cast will cause diff
# with torch, so we only do float32 test for now.
@pytest.mark.skipif(
    flag_gems.vendor_name == "sunrise",
    reason="Issues #3839: trunc_divide's behavior is different.",
)
@pytest.mark.trunc_divide
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", [torch.float32])
def test_trunc_div(shape, dtype):
    if flag_gems.vendor_name == "kunlunxin":
        torch.manual_seed(0)
        torch.cuda.manual_seed_all(0)

    if flag_gems.vendor_name == "tsingmicro" and dtype == torch.float32:
        pytest.skip("Issue #3796: not working")

    inp1 = torch.randn(shape, dtype=dtype, device="cpu").to(flag_gems.device)
    inp2 = torch.randn(shape, dtype=dtype, device="cpu").to(flag_gems.device)

    # The reference stays in the operator's dtype: an fp64 reference disagrees
    # with fp32 trunc semantics when the exact quotient sits just below an
    # integer boundary (fp32 rounds it up to the boundary, then trunc drops it).
    ref_inp1 = utils.to_reference(inp1)
    ref_inp2 = utils.to_reference(inp2)
    if flag_gems.vendor_name == "mthreads":
        # MUSA fp32 division is not correctly rounded (same in device aten);
        # pin the trunc reference to CPU.
        ref_inp1 = ref_inp1.cpu()
        ref_inp2 = ref_inp2.cpu()
    if flag_gems.vendor_name == "enflame":
        # gcu400 device aten fp32 division is not correctly rounded at the trunc boundary.
        ref_inp1 = ref_inp1.cpu()
        ref_inp2 = ref_inp2.cpu()

    ref_out = torch.div(ref_inp1, ref_inp2, rounding_mode="trunc")
    res_out = flag_gems.div_mode(inp1, inp2, rounding_mode="trunc")

    if not cfg.TO_CPU:
        logging.debug(
            f"The maximum difference between torch and triton is "
            f"{torch.max(torch.abs(ref_out - res_out.to(ref_out.device)))}"
        )
    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


@pytest.mark.skipif(
    "runtime.backend" in flag_gems.div_mode.__module__,
    reason="this backend replaces the generic div_mode implementation",
)
@pytest.mark.trunc_divide
@pytest.mark.parametrize(
    "dtype", [torch.float16] + ([torch.bfloat16] if utils.bf16_is_supported else [])
)
@pytest.mark.parametrize("reverse", [False, True])
def test_trunc_divide_mixed_tensor_precision(dtype, reverse):
    # Rounding the quotient early turns 6 / 0.3 into 20. Rounding the
    # integer operand early turns 4096 / 4097 into 1.
    integers = torch.tensor([[6], [-6], [4097]], dtype=torch.int32)
    floats = torch.tensor([0.3, 4096], dtype=dtype)
    lhs, rhs = (floats, integers) if reverse else (integers, floats)
    expected = utils.ref_div_rounding(lhs, rhs, "trunc")
    actual = flag_gems.div_mode(
        lhs.to(flag_gems.device), rhs.to(flag_gems.device), rounding_mode="trunc"
    )
    utils.gems_assert_equal(actual, expected)


# Note : tl.math.div_rz only support float32, cast will cause diff
# with torch, so we only do float32 test for now.
@pytest.mark.skipif(
    flag_gems.vendor_name == "sunrise",
    reason="Issues #3839: trunc_divide's behavior is different.",
)
@pytest.mark.trunc_divide_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", [torch.float32])
def test_trunc_divide_(shape, dtype):
    if flag_gems.vendor_name == "kunlunxin":
        torch.manual_seed(0)
        torch.cuda.manual_seed_all(0)

    if flag_gems.vendor_name == "tsingmicro" and dtype == torch.float32:
        pytest.skip("Issue #3796: not working")

    inp1 = torch.randn(shape, dtype=dtype, device="cpu").to(flag_gems.device)
    inp2 = torch.randn(shape, dtype=dtype, device="cpu").to(flag_gems.device)
    # The reference stays in the operator's dtype: an fp64 reference disagrees
    # with fp32 trunc semantics when the exact quotient sits just below an
    # integer boundary (fp32 rounds it up to the boundary, then trunc drops it).
    ref_inp1 = utils.to_reference(inp1)
    ref_inp2 = utils.to_reference(inp2)
    if flag_gems.vendor_name == "mthreads":
        # MUSA fp32 division is not correctly rounded (same in device aten);
        # pin the trunc reference to CPU.
        ref_inp1 = ref_inp1.cpu()
        ref_inp2 = ref_inp2.cpu()
    if flag_gems.vendor_name == "enflame":
        # gcu400 device aten fp32 division is not correctly rounded at the trunc boundary.
        ref_inp1 = ref_inp1.cpu()
        ref_inp2 = ref_inp2.cpu()
    # The reference stays in the operator's dtype: an fp64 reference disagrees
    # with fp32 trunc semantics when the exact quotient sits just below an
    # integer boundary (fp32 rounds it up to the boundary, then trunc drops it).
    ref_out = ref_inp1.div_(ref_inp2, rounding_mode="trunc")
    res_out = flag_gems.div_mode_(inp1, inp2, rounding_mode="trunc")

    if not cfg.TO_CPU:
        logging.debug(
            f"The maximum difference between torch and triton is "
            f"{torch.max(torch.abs(ref_out - res_out.to(ref_out.device)))}"
        )

    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


@pytest.mark.trunc_divide
@pytest.mark.parametrize("dtype", [torch.float32, torch.int64])
def test_trunc_divide_scalar_scalar(dtype):
    if dtype == torch.float32:
        inp1 = float(np.float32(random.random() + 0.01))
        inp2 = float(np.float32(random.random() + 0.01))
    else:
        inp1 = random.randint(1, 100)
        inp2 = random.randint(1, 100)

    ref_out = torch.div(inp1, inp2, rounding_mode="trunc")
    res_out = flag_gems.div_mode(inp1, inp2, rounding_mode="trunc")

    if dtype == torch.int64:
        utils.gems_assert_equal(res_out, ref_out)
    else:
        utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.trunc_divide
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.INT_DTYPES + [torch.int64])
def test_trunc_divide_tensor_int(shape, dtype):
    # Regression test: integer types must be dispatched at Python layer to avoid
    # passing int tensors to div_rz which only supports floating point.
    if flag_gems.vendor_name == "cambricon":
        # Cambricon torch.randint currently does not support int8/int16 generation.
        inp1 = torch.randint(1, 100, shape, dtype=dtype, device="cpu").to(
            flag_gems.device
        )
        inp2 = torch.randint(1, 100, shape, dtype=dtype, device="cpu").to(
            flag_gems.device
        )
    else:
        inp1 = torch.randint(1, 100, shape, dtype=dtype, device=flag_gems.device)
        inp2 = torch.randint(1, 100, shape, dtype=dtype, device=flag_gems.device)

    ref_inp1 = utils.to_reference(inp1, False)
    ref_inp2 = utils.to_reference(inp2, False)
    if IS_KUNLUNXIN and not inp1.is_floating_point():
        ref_inp1 = ref_inp1.cpu()
        ref_inp2 = ref_inp2.cpu()

    ref_out = torch.div(ref_inp1, ref_inp2, rounding_mode="trunc")
    res_out = flag_gems.div_mode(inp1, inp2, rounding_mode="trunc")

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.trunc_divide
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.INT_DTYPES + [torch.int64])
def test_trunc_divide_tensor_scalar_int(shape, dtype):
    # Regression test: integer types must be dispatched at Python layer to avoid
    # passing int tensors to div_rz which only supports floating point.
    if flag_gems.vendor_name == "cambricon":
        # Cambricon torch.randint currently does not support int8/int16 generation.
        inp1 = torch.randint(1, 100, shape, dtype=dtype, device="cpu").to(
            flag_gems.device
        )
    else:
        inp1 = torch.randint(1, 100, shape, dtype=dtype, device=flag_gems.device)
    scalar = random.randint(1, 10)
    ref_inp1 = utils.to_reference(inp1, False)
    if IS_KUNLUNXIN and not inp1.is_floating_point():
        ref_inp1 = ref_inp1.cpu()

    ref_out = torch.div(ref_inp1, scalar, rounding_mode="trunc")
    res_out = flag_gems.div_mode(inp1, scalar, rounding_mode="trunc")

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.trunc_divide
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.INT_DTYPES + [torch.int64])
def test_trunc_div_scalar_tensor_int(shape, dtype):
    # Regression test: integer types must be dispatched at Python layer to avoid
    # passing int tensors to div_rz which only supports floating point.
    if flag_gems.vendor_name == "cambricon":
        # Cambricon torch.randint currently does not support int8/int16 generation.
        inp2 = torch.randint(1, 100, shape, dtype=dtype, device="cpu").to(
            flag_gems.device
        )
    else:
        inp2 = torch.randint(1, 100, shape, dtype=dtype, device=flag_gems.device)
    scalar = random.randint(1, 100)
    ref_inp2 = utils.to_reference(inp2, False)
    if IS_KUNLUNXIN and not inp2.is_floating_point() and ref_inp2.device.type != "cpu":
        ref_inp2 = ref_inp2.cpu()

    ref_out = torch.div(scalar, ref_inp2, rounding_mode="trunc")
    res_out = flag_gems.div_mode(scalar, inp2, rounding_mode="trunc")

    utils.gems_assert_equal(res_out, ref_out)
