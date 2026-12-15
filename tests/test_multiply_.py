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


@pytest.mark.multiply_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES + utils.BYTE_DTYPES)
def test_multiply_(shape, dtype):
    if dtype in utils.BYTE_DTYPES:
        inp1 = torch.randint(0, 100, shape, dtype=torch.int32, device="cpu").to(
            dtype=dtype, device=flag_gems.device
        )
        inp2 = torch.randint(0, 100, shape, dtype=torch.int32, device="cpu").to(
            dtype=dtype, device=flag_gems.device
        )
    else:
        inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
        inp2 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp1 = utils.to_reference(inp1.clone(), True)
    ref_inp2 = utils.to_reference(inp2, True)

    ref_out = ref_inp1.multiply_(ref_inp2)
    res_out = flag_gems.multiply_(inp1, inp2)

    utils.gems_assert_close(res_out, ref_out, res_out.dtype)


@pytest.mark.multiply_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FP8_DTYPES)
def test_multiply__low_precision_fp8(shape, dtype):
    # In-place fp8 multiply: the kernel computes in float32 and stores back
    # into the fp8 self tensor, matching the native CPU reference bitwise.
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
    res_out = flag_gems.multiply_(inp1, inp2)

    assert res_out.dtype == ref_out.dtype == dtype
    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.multiply_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("scalar", utils.SCALARS)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_multiply_tensor_scalar_(shape, scalar, dtype):
    inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp2 = scalar
    ref_inp1 = utils.to_reference(inp1.clone(), True)

    ref_out = ref_inp1.multiply_(inp2)
    res_out = flag_gems.multiply_(inp1, inp2)

    utils.gems_assert_close(res_out, ref_out, dtype)
