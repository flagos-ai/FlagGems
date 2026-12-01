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

IS_KUNLUNXIN = flag_gems.vendor_name == "kunlunxin"


@pytest.mark.asin
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES + utils.SMALL_INT_DTYPES)
def test_asin(shape, dtype):
    # asin promotes integer inputs to float32, matching ATen. Integers only hit
    # {-1, 0, 1} of the valid domain, so -2/2 are kept to cover the out-of-domain
    # NaN edges as well.
    if dtype in utils.SMALL_INT_DTYPES:
        res_inp = utils.randint_in_range(shape, dtype, low=-2, high=3).to(
            flag_gems.device
        )
    else:
        res_inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(res_inp, True)

    ref_out = torch.asin(ref_inp)
    res_out = flag_gems.asin(res_inp)
    out_dtype = utils.promoted_float_dtype(dtype, "asin")
    ref_out = ref_out.to(out_dtype)

    utils.gems_assert_close(res_out, ref_out, out_dtype, equal_nan=True)


@pytest.mark.asin_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_asin_(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp.clone(), True)

    ref_out = torch.asin_(ref_inp)
    res_out = flag_gems.asin_(inp)

    ref_out = ref_out.to(res_out.dtype)
    ref_inp = ref_inp.to(inp.dtype)
    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)
    utils.gems_assert_close(inp, ref_inp, dtype, equal_nan=True)


@pytest.mark.asin_
@pytest.mark.skipif(not IS_KUNLUNXIN, reason="Kunlunxin-specific in-place dtype guard")
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.SMALL_INT_DTYPES + utils.BOOL_TYPES)
def test_asin__integer_rejects(shape, dtype):
    # ATen raises for in-place asin on integer/bool inputs; FlagGems mirrors
    # that instead of silently truncating the float result in the store.
    inp = utils.make_reduction_input(shape, dtype)
    with pytest.raises(RuntimeError):
        flag_gems.asin_(inp)


@pytest.mark.asin_out
@pytest.mark.skipif(not IS_KUNLUNXIN, reason="Kunlunxin-specific out= dtype guard")
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.SMALL_INT_DTYPES + utils.BOOL_TYPES)
def test_asin_out_non_float_rejects(shape, dtype):
    # The out= buffer must be floating-point (ATen raises otherwise).
    inp = utils.make_reduction_input(shape, dtype)
    out = torch.empty_like(inp)
    with pytest.raises(RuntimeError):
        flag_gems.asin(inp, out=out)


@pytest.mark.asin_out
@pytest.mark.skipif(
    not IS_KUNLUNXIN, reason="Kunlunxin-specific out= resize/device behaviour"
)
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_asin_out_resizes(shape, dtype):
    # A wrongly-shaped out buffer is resized in place to the input shape.
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    out = torch.empty(1, dtype=dtype, device=flag_gems.device)
    ref_out = torch.asin(utils.to_reference(inp))

    res_out = flag_gems.asin(inp, out=out)

    assert res_out.shape == inp.shape
    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


@pytest.mark.asin_out
@pytest.mark.skipif(not IS_KUNLUNXIN, reason="Kunlunxin-specific out= device guard")
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_asin_out_rejects_device_mismatch(dtype):
    if torch.device(flag_gems.device).type == "cpu":
        pytest.skip("device mismatch requires a non-CPU backend")
    inp = torch.randn(8, dtype=dtype, device=flag_gems.device)
    out = torch.empty(8, dtype=dtype, device="cpu")
    with pytest.raises(RuntimeError):
        flag_gems.asin(inp, out=out)
