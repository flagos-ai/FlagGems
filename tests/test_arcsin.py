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
# Integer/bool promotion is exercised on Kunlunxin, where the backend override
# owns the promotion path; other vendors keep their existing float-only checks.
ARCSIN_DTYPES = utils.FLOAT_DTYPES + (
    utils.SMALL_INT_DTYPES + utils.BOOL_TYPES if IS_KUNLUNXIN else []
)


@pytest.mark.arcsin
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", ARCSIN_DTYPES)
def test_arcsin(shape, dtype):
    # arcsin promotes integer/bool inputs to the default float dtype, matching
    # ATen. -2/2 are included so the out-of-domain NaN edges are covered too.
    if dtype in utils.SMALL_INT_DTYPES:
        inp = utils.randint_in_range(shape, dtype, low=-2, high=3).to(flag_gems.device)
    elif dtype in utils.BOOL_TYPES:
        inp = torch.randint(0, 2, shape, dtype=dtype, device="cpu").to(flag_gems.device)
    else:
        inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp, True)

    # arcsin is an alias of asin, so they share the ATen promotion rule; reuse
    # the "asin" probe already registered in the test utilities.
    out_dtype = utils.promoted_float_dtype(dtype, "asin")
    ref_out = torch.arcsin(ref_inp).to(out_dtype)
    res_out = flag_gems.arcsin(inp)

    utils.gems_assert_close(res_out, ref_out, out_dtype, equal_nan=True)


@pytest.mark.arcsin_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_arcsin_(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)

    ref_out = torch.arcsin(ref_inp)
    res_out = flag_gems.arcsin_(inp)

    utils.gems_assert_close(res_out, ref_out, dtype, True)
    utils.gems_assert_close(inp, ref_out, dtype, True)


@pytest.mark.arcsin_out
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_arcsin_out(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)

    ref_out = torch.empty_like(ref_inp)
    torch.arcsin(ref_inp, out=ref_out)
    res_out = torch.empty_like(inp)
    flag_gems.arcsin(inp, out=res_out)

    utils.gems_assert_close(res_out, ref_out, dtype, True)


@pytest.mark.arcsin_out
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.SMALL_INT_DTYPES + utils.BOOL_TYPES)
def test_arcsin_out_integer_rejects(shape, dtype):
    # ATen raises for an integer/bool out buffer (the float result cannot be
    # cast into it); FlagGems mirrors that instead of silently truncating.
    inp = torch.randint(0, 2, shape, dtype=dtype, device="cpu").to(flag_gems.device)
    with pytest.raises(RuntimeError):
        flag_gems.arcsin_out(inp, out=torch.empty_like(inp))


@pytest.mark.arcsin
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_arcsin_boundaries_and_out_of_domain(dtype):
    values = torch.tensor(
        [-1.0, -0.5, 0.0, 0.5, 1.0, -1.5, 1.5],
        dtype=dtype,
        device=flag_gems.device,
    )
    ref_values = utils.to_reference(values)

    ref_out = torch.arcsin(ref_values)
    res_out = flag_gems.arcsin(values)

    utils.gems_assert_close(res_out, ref_out, dtype, True)
    assert torch.isnan(res_out[-2:]).all()


@pytest.mark.arcsin
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_arcsin_empty_and_scalar(dtype):
    empty = torch.empty((0,), dtype=dtype, device=flag_gems.device)
    scalar = torch.tensor(0.5, dtype=dtype, device=flag_gems.device)

    ref_empty = utils.to_reference(empty)
    ref_scalar = utils.to_reference(scalar)

    res_empty = flag_gems.arcsin(empty)
    res_scalar = flag_gems.arcsin(scalar)

    utils.gems_assert_close(res_empty, torch.arcsin(ref_empty), dtype, True)
    utils.gems_assert_close(res_scalar, torch.arcsin(ref_scalar), dtype, True)


@pytest.mark.arcsin_
@pytest.mark.skipif(not IS_KUNLUNXIN, reason="Kunlunxin-specific in-place dtype guard")
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.SMALL_INT_DTYPES + utils.BOOL_TYPES)
def test_arcsin__integer_rejects(shape, dtype):
    # ATen raises for in-place arcsin on integer/bool inputs; FlagGems mirrors
    # that instead of silently truncating the float result in the store.
    inp = utils.make_reduction_input(shape, dtype)
    with pytest.raises(RuntimeError):
        flag_gems.arcsin_(inp)


@pytest.mark.arcsin_out
@pytest.mark.skipif(not IS_KUNLUNXIN, reason="Kunlunxin-specific out= resize behaviour")
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_arcsin_out_resizes(shape, dtype):
    # A wrongly-shaped out buffer is resized in place to the input shape.
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    out = torch.empty(1, dtype=dtype, device=flag_gems.device)
    ref_out = torch.arcsin(utils.to_reference(inp))

    res_out = flag_gems.arcsin_out(inp, out=out)

    assert res_out.shape == inp.shape
    utils.gems_assert_close(res_out, ref_out, dtype, True)


@pytest.mark.arcsin_out
@pytest.mark.skipif(not IS_KUNLUNXIN, reason="Kunlunxin-specific out= device guard")
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_arcsin_out_rejects_device_mismatch(dtype):
    if torch.device(flag_gems.device).type == "cpu":
        pytest.skip("device mismatch requires a non-CPU backend")
    inp = torch.randn(8, dtype=dtype, device=flag_gems.device)
    out = torch.empty(8, dtype=dtype, device="cpu")
    with pytest.raises(RuntimeError):
        flag_gems.arcsin_out(inp, out=out)
