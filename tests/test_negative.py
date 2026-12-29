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
from flag_gems.testing.reference import get_candidate

from . import accuracy_utils as utils
from . import unary_gradient as cases


@pytest.mark.negative
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_negative(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)

    ref_out = torch.negative(ref_inp)
    candidate = get_candidate("negative", reference=torch.negative)
    res_out = candidate(inp)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.negative
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES)
def test_negative_low_precision(shape, dtype):
    # Native negative is implemented for int8/uint8; uint8 negation wraps
    # around modulo 256, which the kernel reproduces through the same
    # two's-complement semantics.
    if flag_gems.vendor_name == "enflame" and dtype == torch.uint8 and not utils.TO_CPU:
        pytest.skip(
            "enflame device aten::negative does not support uint8 "
            "(TOPSATEN_STATUS_NOT_SUPPORT abort); the FlagGems kernel passes "
            "with the CPU reference"
        )
    if dtype == torch.uint8:
        inp = torch.randint(0, 200, shape, dtype=dtype, device=flag_gems.device)
    else:
        inp = torch.randint(-100, 100, shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)
    if flag_gems.vendor_name == "ascend" and dtype == torch.uint8:
        # aclnnNeg does not accept unsigned byte inputs.
        ref_inp = ref_inp.cpu()

    ref_out = torch.negative(ref_inp)
    candidate = get_candidate("negative", reference=torch.negative)
    res_out = candidate(inp)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.negative
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FP8_DTYPES)
def test_negative_fp8(shape, dtype):
    # Native CUDA negative is not implemented for fp8; FlagGems supports it
    # (negation in float32 with an fp8 store), so the reference runs through
    # float32 and is quantized back to the fp8 result dtype.
    inp = (
        torch.randn(shape, dtype=torch.float32, device=flag_gems.device)
        .clamp(-3, 3)
        .to(dtype)
    )
    ref_out = torch.negative(utils.to_reference(inp.float())).to(dtype)
    candidate = get_candidate("negative", reference=torch.negative)
    res_out = candidate(inp)

    assert res_out.dtype == dtype
    utils.gems_assert_close(res_out.float(), ref_out.float(), torch.float32)


@pytest.mark.negative
@pytest.mark.parametrize("shape", cases.GRADIENT_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_negative_input_gradient(shape, dtype):
    cases.input_gradient(flag_gems.negative, torch.negative, "negative", dtype, shape)


@pytest.mark.negative
def test_negative_cpu_input_gradient():
    # The registration is for this backend: on the CPU the node of ATen stays.
    cases.cpu_input_gradient(torch.negative, "negative")


@pytest.mark.negative
@cases.generic_entry_point(flag_gems.negative, "negative")
def test_negative_keyword_argument():
    # The entry point takes the tensor under the keyword of its kernel.
    cases.keyword_argument(flag_gems.negative, torch.negative, "x")


@pytest.mark.negative
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_negative_strided_view(dtype):
    # ATen takes a tensor of any strides.
    inp = torch.randn((37, 19), dtype=dtype, device=flag_gems.device).t()
    ref_out = torch.negative(utils.to_reference(inp))
    candidate = get_candidate("negative", reference=torch.negative)
    res_out = candidate(inp)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.negative
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_negative_input_gradient_strided_upstream(dtype):
    # The upstream gradient may have other strides than the output.
    cases.input_gradient(
        flag_gems.negative,
        torch.negative,
        "negative",
        dtype,
        (19, 37),
        strided_grad=True,
    )
