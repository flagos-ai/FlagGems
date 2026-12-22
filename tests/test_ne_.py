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


@pytest.mark.ne_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_ne_(shape, dtype):
    inp1 = torch.randint(0, 10, shape, dtype=dtype, device=flag_gems.device)
    inp2 = torch.randint(0, 10, shape, dtype=dtype, device=flag_gems.device)

    ref_inp1 = utils.to_reference(inp1.clone(), True)
    ref_inp2 = utils.to_reference(inp2, True)
    ref_out = ref_inp1.ne_(ref_inp2)

    res_out = flag_gems.ne_(inp1, inp2)

    utils.gems_assert_close(res_out, ref_out, dtype)
    utils.gems_assert_close(inp1, ref_inp1, dtype)
    assert res_out is inp1


@pytest.mark.ne_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES + utils.FP8_DTYPES)
def test_ne__low_precision(shape, dtype):
    # In-place ne keeps the self tensor's dtype. For fp8 self tensors the
    # kernel stores the boolean result back through a float32 relay, so the
    # reference runs the comparison on the exact fp8 values and the 0/1
    # result is compared after casting back to the self dtype.
    if (
        flag_gems.vendor_name == "enflame"
        and dtype in utils.FP8_DTYPES
        and not utils.TO_CPU
    ):
        pytest.skip(
            "enflame device-side aten::ne_.Tensor aborts on float8 tensors; "
            "the CPU reference covers this case"
        )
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
    ref_out = ref_inp1.ne_(ref_inp2).to(dtype)

    res_out = flag_gems.ne_(inp1, inp2)

    utils.gems_assert_equal(res_out.to(ref_out.dtype), ref_out)
    utils.gems_assert_equal(inp1.to(ref_out.dtype), ref_out)
    assert res_out is inp1


@pytest.mark.ne_scalar_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_ne_scalar_(shape, dtype):
    inp = torch.randint(0, 10, shape, dtype=dtype, device=flag_gems.device)
    scalar = 0

    ref_inp = utils.to_reference(inp.clone(), True)
    ref_out = ref_inp.ne_(scalar)

    res_out = flag_gems.ne_scalar_(inp, scalar)

    utils.gems_assert_close(res_out, ref_out, dtype)
    utils.gems_assert_close(inp, ref_inp, dtype)
    assert res_out is inp


@pytest.mark.ne_scalar_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES + utils.FP8_DTYPES)
def test_ne_scalar__low_precision(shape, dtype):
    if (
        flag_gems.vendor_name == "enflame"
        and dtype in utils.FP8_DTYPES
        and not utils.TO_CPU
    ):
        pytest.skip(
            "enflame device-side aten::ne_.Scalar aborts on float8 tensors; "
            "the CPU reference covers this case"
        )
    if dtype == torch.uint8:
        inp = torch.randint(1, 10, shape, dtype=dtype, device=flag_gems.device)
    else:
        inp = torch.randint(1, 10, shape, dtype=torch.int32, device="cpu").to(
            dtype=dtype, device=flag_gems.device
        )

    ref_inp = utils.to_reference(inp.clone())
    ref_out = ref_inp.ne_(0).to(dtype)

    res_out = flag_gems.ne_scalar_(inp, 0)

    utils.gems_assert_equal(res_out.to(ref_out.dtype), ref_out)
    utils.gems_assert_equal(inp.to(ref_out.dtype), ref_out)
    assert res_out is inp
