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


@pytest.mark.multiply
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_multiply(shape, dtype):
    inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp2 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp1 = utils.to_reference(inp1, True)
    ref_inp2 = utils.to_reference(inp2, True)

    ref_out = torch.multiply(ref_inp1, ref_inp2)
    res_out = flag_gems.multiply(inp1, inp2)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.multiply
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FP8_DTYPES)
def test_multiply_low_precision_fp8(shape, dtype):
    # Native CUDA has no fp8 mul kernel; the FlagGems kernel computes in
    # float32 and casts back, matching the native CPU fp8 multiply
    # bit-for-bit.
    if shape == () or shape == (1,):
        # Native CPU fp8 multiply has no kernel for 0-dim or 1-element
        # tensors either; skip the shapes the native reference rejects.
        pytest.skip("native CPU fp8 mul has no kernel for this shape")
    inp1 = (torch.randn(shape, dtype=torch.float32, device="cpu") * 0.3).to(
        dtype=dtype, device=flag_gems.device
    )
    inp2 = (torch.randn(shape, dtype=torch.float32, device="cpu") * 0.3).to(
        dtype=dtype, device=flag_gems.device
    )

    ref_out = (inp1.cpu().float() * inp2.cpu().float()).to(inp1.dtype)
    res_out = flag_gems.multiply(inp1, inp2)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.multiply_scalar
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("scalar", utils.SCALARS)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_multiply_scalar(shape, scalar, dtype):
    inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp2 = scalar
    ref_inp1 = utils.to_reference(inp1, True)

    ref_out = torch.multiply(ref_inp1, inp2)
    res_out = flag_gems.multiply(inp1, inp2)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.multiply
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES)
def test_multiply_low_precision(shape, dtype):
    # Native multiply accepts int8/uint8 with wrap-around results (uint8
    # 200*200 -> 64); the Triton kernel matches the native reference.
    inp1 = torch.randint(0, 100, shape, dtype=torch.int32, device="cpu").to(
        dtype=dtype, device=flag_gems.device
    )
    inp2 = torch.randint(0, 100, shape, dtype=torch.int32, device="cpu").to(
        dtype=dtype, device=flag_gems.device
    )
    ref_inp1 = utils.to_reference(inp1)
    ref_inp2 = utils.to_reference(inp2)

    ref_out = torch.multiply(ref_inp1, ref_inp2)
    res_out = flag_gems.multiply(inp1, inp2)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.multiply_scalar
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES)
def test_multiply_scalar_low_precision(shape, dtype):
    # Native mul.Scalar on an int8/uint8 tensor with an int scalar wraps in
    # the input dtype; the Triton kernel matches the native reference.
    inp1 = torch.randint(0, 100, shape, dtype=torch.int32, device="cpu").to(
        dtype=dtype, device=flag_gems.device
    )
    ref_inp1 = utils.to_reference(inp1)

    ref_out = torch.multiply(ref_inp1, 2)
    res_out = flag_gems.multiply(inp1, 2)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.multiply
@pytest.mark.multiply_scalar
@pytest.mark.parametrize("scalar", [2, 0.5])
def test_multiply_scalar_dtype_and_values(scalar):
    data = torch.tensor([128, 200, 255], dtype=torch.uint8)
    expected = torch.multiply(data, scalar)
    actual = flag_gems.multiply(data.to(flag_gems.device), scalar)
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
