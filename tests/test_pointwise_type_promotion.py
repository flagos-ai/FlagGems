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

import pytest
import torch

import flag_gems

from .accuracy_utils import (
    FLOAT_DTYPES,
    POINTWISE_SHAPES,
    SCALARS,
    gems_assert_close,
    gems_assert_equal,
    to_reference,
)

if flag_gems.vendor_name == "kunlunxin":
    pytestmark = pytest.mark.skip("Issue #2838: Not working")


@pytest.mark.parametrize("shape", POINTWISE_SHAPES)
@pytest.mark.parametrize("alpha", SCALARS)
@pytest.mark.parametrize("float_type", FLOAT_DTYPES)
def test_type_promotion_default(shape, alpha, float_type):
    inp1 = torch.randint(10, shape, device=flag_gems.device)
    inp2 = torch.randn(shape, dtype=float_type, device=flag_gems.device)
    ref_inp1 = to_reference(inp1, True)
    ref_inp2 = to_reference(inp2, True)
    # arg0:int  arg1:float
    ref_out = torch.add(ref_inp1, ref_inp2, alpha=alpha)
    res_out = flag_gems.add(inp1, inp2, alpha=alpha)
    gems_assert_close(res_out, ref_out, float_type)
    # arg0:float  arg1:int
    ref_out = torch.add(ref_inp2, ref_inp1, alpha=alpha)
    res_out = flag_gems.add(inp2, inp1, alpha=alpha)
    gems_assert_close(res_out, ref_out, float_type)


@pytest.mark.parametrize("shape", POINTWISE_SHAPES)
@pytest.mark.parametrize("float_type", FLOAT_DTYPES)
def test_type_promotion_no_opmath(shape, float_type):
    inp1 = torch.randint(10, shape, device=flag_gems.device)
    inp2 = torch.randn(shape, dtype=float_type, device=flag_gems.device)
    ref_inp1 = to_reference(inp1)
    ref_inp2 = to_reference(inp2)
    # arg0:bool  arg1:int  arg2:float
    ref_out = torch.where(ref_inp1 > 0, ref_inp1, ref_inp2)
    res_out = flag_gems.where_self(inp1 > 0, inp1, inp2)
    gems_assert_equal(res_out, ref_out)

    # arg0:bool  arg1:float  arg2:int
    ref_out = torch.where(ref_inp1 > 0, ref_inp2, ref_inp1)
    res_out = flag_gems.where_self(inp1 > 0, inp2, inp1)
    gems_assert_equal(res_out, ref_out)


@pytest.mark.parametrize("shape", POINTWISE_SHAPES)
@pytest.mark.parametrize("float_type", FLOAT_DTYPES)
def test_type_promotion_int_to_float(shape, float_type):
    # arg0:float
    inp_float = torch.randn(shape, dtype=float_type, device=flag_gems.device)
    ref_inp = to_reference(inp_float, True)
    ref_out = torch.sin(ref_inp)
    res_out = flag_gems.sin(inp_float)
    gems_assert_close(res_out, ref_out, float_type)

    # arg0:int
    inp_int = torch.randint(10, shape, device=flag_gems.device)
    ref_inp_int = to_reference(inp_int, True)
    ref_out = torch.sin(ref_inp_int)
    res_out = flag_gems.sin(inp_int)
    gems_assert_close(res_out, ref_out, torch.float32)


@pytest.mark.parametrize("shape", POINTWISE_SHAPES)
def test_type_promotion_always_bool(shape):
    ref_inp = torch.randint(0, 10, shape)
    inp = ref_inp.to(flag_gems.device)
    for offset in (0, 1):
        other = ref_inp + offset
        ref_out = torch.eq(ref_inp, other)
        res_out = flag_gems.eq(inp, other.to(flag_gems.device))
        gems_assert_equal(res_out, ref_out)


@pytest.mark.parametrize("shape", POINTWISE_SHAPES)
@pytest.mark.parametrize("float_type", FLOAT_DTYPES)
def test_type_promotion_complex_to_long(shape, float_type):
    # arg0:float
    inp = torch.randn(shape, dtype=float_type, device=flag_gems.device)
    ref_inp = to_reference(inp)
    ref_out = torch.abs(ref_inp)
    res_out = flag_gems.abs(inp)
    gems_assert_equal(res_out, ref_out)

    # arg0:int
    inp1 = torch.randint(0, 10, shape, device=flag_gems.device)
    ref_inp1 = to_reference(inp1)
    ref_out1 = torch.abs(ref_inp1)
    res_out1 = flag_gems.abs(inp1)
    gems_assert_equal(res_out1, ref_out1)


@pytest.mark.parametrize("shape", POINTWISE_SHAPES)
@pytest.mark.parametrize("float_dtype", FLOAT_DTYPES)
def test_type_promotion_bool_to_long(shape, float_dtype):
    if flag_gems.vendor_name == "sunrise" and float_dtype == torch.float32:
        pytest.skip("Issues #3838: Skipping fp32 pow test on sunrise platform")
    inp1 = torch.randn(shape, dtype=float_dtype, device=flag_gems.device)
    inp2 = torch.randint(0, 10, shape, device=flag_gems.device)
    ref_inp1 = to_reference(inp1)
    ref_inp2 = to_reference(inp2)
    # arg0: float  arg1: int
    ref_out = torch.pow(ref_inp1, ref_inp2)
    res_out = flag_gems.pow_tensor_tensor(inp1, inp2)
    logging.debug(ref_out.dtype)
    logging.debug(res_out.dtype)
    gems_assert_close(res_out, ref_out, float_dtype, equal_nan=True)

    # arg0: int  arg1: float
    ref_out = torch.pow(ref_inp2, ref_inp1)
    res_out = flag_gems.pow_tensor_tensor(inp2, inp1)
    logging.debug(ref_out.dtype)
    logging.debug(res_out.dtype)
    gems_assert_close(res_out, ref_out, float_dtype, equal_nan=True)


@pytest.mark.pow
@pytest.mark.pow_tensor_tensor
@pytest.mark.skipif(flag_gems.vendor_name != "hygon", reason="Hygon pow regression")
def test_pow_int64_bool_exponent():
    base = torch.tensor([-3, 3, 2**53 + 1, 0], device=flag_gems.device)
    exponent = torch.tensor([True, True, True, False], device=flag_gems.device)
    actual = flag_gems.pow_tensor_tensor(base, exponent)
    torch.testing.assert_close(actual, torch.pow(base, exponent), rtol=0, atol=0)
