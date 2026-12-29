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
from . import unary_gradient as cases


@pytest.mark.negative_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_negative_(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)

    ref_inp = utils.to_reference(inp.clone())
    ref_out = ref_inp.negative_()

    res_out = flag_gems.negative_(inp)

    utils.gems_assert_equal(res_out, ref_out)
    utils.gems_assert_equal(inp, ref_inp)
    assert res_out is inp


@pytest.mark.negative_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES)
def test_negative__low_precision(shape, dtype):
    # uint8 negation wraps around modulo 256 (two's complement), matching
    # the native uint8 semantics.
    if flag_gems.vendor_name == "enflame" and dtype == torch.uint8 and not utils.TO_CPU:
        pytest.skip(
            "enflame device-side aten negative_ aborts (SIGABRT) on uint8; "
            "the reference succeeds under --ref cpu"
        )
    if dtype == torch.uint8:
        inp = torch.randint(0, 200, shape, dtype=dtype, device=flag_gems.device)
    else:
        inp = torch.randint(-100, 100, shape, dtype=dtype, device=flag_gems.device)

    ref_inp = utils.to_reference(inp.clone())
    if flag_gems.vendor_name == "ascend" and dtype == torch.uint8:
        # aclnnNeg does not accept unsigned byte inputs.
        ref_inp = ref_inp.cpu()
    ref_out = ref_inp.negative_()

    res_out = flag_gems.negative_(inp)

    utils.gems_assert_equal(res_out, ref_out)
    utils.gems_assert_equal(inp, ref_inp)
    assert res_out is inp


@pytest.mark.negative_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FP8_DTYPES)
def test_negative__fp8(shape, dtype):
    # Native CUDA negative_ is not implemented for fp8; FlagGems keeps the
    # in-place fp8 path working (negation in float32, stored back to fp8),
    # so the reference runs through float32 and quantizes to the self dtype.
    inp = (
        torch.randn(shape, dtype=torch.float32, device=flag_gems.device)
        .clamp(-3, 3)
        .to(dtype)
    )
    ref_inp = utils.to_reference(inp.float()).clone()
    ref_out = torch.negative_(ref_inp).to(dtype)

    res_out = flag_gems.negative_(inp)

    assert res_out.dtype == dtype
    assert res_out is inp
    utils.gems_assert_close(res_out.float(), ref_out.float(), torch.float32)


@pytest.mark.negative_
@pytest.mark.parametrize("shape", cases.GRADIENT_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_negative__input_gradient(shape, dtype):
    cases.inplace_input_gradient(
        flag_gems.negative_, torch.negative_, "negative_", dtype, shape
    )


@pytest.mark.negative_
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_negative__input_gradient_strided_upstream(dtype):
    # The upstream gradient may have other strides than the output.
    cases.inplace_input_gradient(
        flag_gems.negative_,
        torch.negative_,
        "negative_",
        dtype,
        (19, 37),
        strided_grad=True,
    )


@pytest.mark.negative_
def test_negative__input_gradient_rules():
    cases.inplace_rules(flag_gems.negative_, "negative_", torch.negative_)


@pytest.mark.negative_
def test_negative__cpu_input_gradient():
    # The registration is for this backend: on the CPU the node of ATen stays.
    cases.cpu_inplace_input_gradient(torch.negative_, "negative_")


@pytest.mark.negative_
@cases.generic_entry_point(flag_gems.negative_, "negative_")
def test_negative__keyword_argument():
    # The entry point takes the tensor under the keyword of its kernel.
    cases.inplace_keyword_argument(flag_gems.negative_, torch.negative_, "A")


@pytest.mark.negative_
def test_negative__then_inplace():
    # The derivative reads no tensor: a later in-place operator on the tensor is allowed.
    cases.inplace_then_inplace(flag_gems.negative_, torch.negative_)
