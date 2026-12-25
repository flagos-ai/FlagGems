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


@pytest.mark.not_equal_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_accuracy_not_equal_(shape, dtype):
    inp1 = torch.randint(0, 10, shape, dtype=dtype, device=flag_gems.device)
    inp2 = torch.randint(0, 10, shape, dtype=dtype, device=flag_gems.device)

    ref_inp1 = utils.to_reference(inp1.clone(), True)
    ref_inp2 = utils.to_reference(inp2, True)
    ref_out = ref_inp1.not_equal_(ref_inp2)

    res_out = flag_gems.not_equal_(inp1, inp2)

    utils.gems_assert_close(res_out, ref_out, dtype)
    utils.gems_assert_close(inp1, ref_inp1, dtype)
    assert res_out is inp1


@pytest.mark.not_equal_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES + utils.FP8_DTYPES)
def test_accuracy_not_equal__low_precision(shape, dtype):
    if (
        flag_gems.vendor_name == "enflame"
        and dtype in utils.FP8_DTYPES
        and not utils.TO_CPU
    ):
        pytest.skip(
            "enflame GCU device-side aten::ne_.Tensor returns TOPSATEN_STATUS_NOT_SUPPORT for fp8"
        )
    # In-place not_equal keeps the self tensor's dtype; the 0/1 result is
    # stored back through a float32 relay for fp8 self tensors, so compare
    # after casting the reference back to the self dtype.
    if dtype == torch.uint8:
        inp1 = torch.randint(0, 10, shape, dtype=dtype, device=flag_gems.device)
        inp2 = torch.randint(0, 10, shape, dtype=dtype, device=flag_gems.device)
    else:
        inp1 = torch.randint(0, 10, shape, dtype=torch.int32, device="cpu").to(
            dtype=dtype, device=flag_gems.device
        )
        inp2 = torch.randint(0, 10, shape, dtype=torch.int32, device="cpu").to(
            dtype=dtype, device=flag_gems.device
        )

    ref_inp1 = utils.to_reference(inp1.clone())
    ref_inp2 = utils.to_reference(inp2)
    ref_out = ref_inp1.not_equal_(ref_inp2).to(dtype)

    res_out = flag_gems.not_equal_(inp1, inp2)

    utils.gems_assert_equal(res_out.to(ref_out.dtype), ref_out)
    utils.gems_assert_equal(inp1.to(ref_out.dtype), ref_out)
    assert res_out is inp1


@pytest.mark.not_equal_scalar_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_accuracy_not_equal_scalar_(shape, dtype):
    inp = torch.randint(0, 10, shape, dtype=dtype, device=flag_gems.device)
    scalar = 0

    ref_inp = utils.to_reference(inp.clone(), True)
    ref_out = ref_inp.not_equal_(scalar)

    res_out = flag_gems.not_equal_scalar_(inp, scalar)

    utils.gems_assert_close(res_out, ref_out, dtype)
    utils.gems_assert_close(inp, ref_inp, dtype)
    assert res_out is inp


@pytest.mark.not_equal_scalar_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES + utils.FP8_DTYPES)
def test_accuracy_not_equal_scalar__low_precision(shape, dtype):
    if (
        flag_gems.vendor_name == "enflame"
        and dtype in utils.FP8_DTYPES
        and not utils.TO_CPU
    ):
        pytest.skip(
            "enflame GCU device-side aten::ne_.Scalar returns TOPSATEN_STATUS_NOT_SUPPORT for fp8"
        )
    if dtype == torch.uint8:
        inp = torch.randint(1, 10, shape, dtype=dtype, device=flag_gems.device)
    else:
        inp = torch.randint(1, 10, shape, dtype=torch.int32, device="cpu").to(
            dtype=dtype, device=flag_gems.device
        )

    ref_inp = utils.to_reference(inp.clone())
    ref_out = ref_inp.not_equal_(0).to(dtype)

    res_out = flag_gems.not_equal_scalar_(inp, 0)

    utils.gems_assert_equal(res_out.to(ref_out.dtype), ref_out)
    utils.gems_assert_equal(inp.to(ref_out.dtype), ref_out)
    assert res_out is inp
