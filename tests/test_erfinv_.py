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


@pytest.mark.erfinv
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_erfinv(shape, dtype):
    # erfinv input must be in range (-1, 1)
    inp = torch.empty(shape, dtype=dtype, device=flag_gems.device).uniform_(-0.99, 0.99)
    ref_inp = utils.to_reference(inp)

    ref_out = torch.erfinv(ref_inp)
    res_out = flag_gems.erfinv(inp)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.erfinv_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_erfinv_(shape, dtype):
    # erfinv_ input must be in range (-1, 1)
    torch.manual_seed(0)
    inp = torch.empty(shape, dtype=dtype, device=flag_gems.device).uniform_(-0.99, 0.99)
    ref_inp = utils.to_reference(inp.clone())

    ref_out = ref_inp.erfinv_()
    res_out = flag_gems.erfinv_(inp)

    utils.gems_assert_close(res_out, ref_out, dtype)
    utils.gems_assert_close(inp, ref_inp, dtype)


@pytest.mark.erfinv
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES + utils.FP8_DTYPES)
def test_erfinv_low_precision(shape, dtype):
    # Native erfinv promotes integer inputs to float32; fp8 is not implemented
    # natively on CUDA ("erfinv_cuda"), so the reference runs through float32
    # there. The input range stays inside (-1, 1).
    if dtype in utils.BYTE_DTYPES:
        if dtype == torch.uint8:
            inp = (
                torch.randint(0, 100, shape, dtype=dtype, device=flag_gems.device) / 100
            )
        else:
            inp = (
                torch.randint(-99, 100, shape, dtype=dtype, device=flag_gems.device)
                / 100
            )
    else:
        # Keep |x| <= 0.9: fp8 rounding of values near 0.99 can land exactly on
        # +/-1.0, where erfinv is +/-inf and the fp8 cast is NaN.
        inp = (
            torch.empty(shape, dtype=torch.float32, device=flag_gems.device)
            .uniform_(-0.9, 0.9)
            .to(dtype)
        )

    ref_inp = utils.to_reference(inp.float())
    ref_out = torch.erfinv(ref_inp)
    res_out = flag_gems.erfinv(inp)

    # Gems keeps the input dtype for fp8 (integer inputs are promoted to
    # float32 by the INT_TO_FLOAT promotion). Quantize the float32 reference
    # to the same fp8 dtype so both sides carry identical output rounding.
    if dtype in utils.BYTE_DTYPES:
        assert res_out.dtype == torch.float32
        utils.gems_assert_close(res_out, ref_out, torch.float32)
    else:
        assert res_out.dtype == dtype
        utils.gems_assert_close(
            res_out.float(), ref_out.to(dtype).float(), torch.float32
        )


@pytest.mark.erfinv_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FP8_DTYPES)
def test_erfinv__fp8(shape, dtype):
    # In-place erfinv keeps the self tensor's dtype. Native erfinv_ is not
    # implemented for fp8 on CUDA; FlagGems supports it, so the reference runs
    # through float32 and casts back.
    torch.manual_seed(0)
    # |x| <= 0.9 so fp8 rounding cannot land on +/-1.0 (erfinv is inf there).
    inp = (
        torch.empty(shape, dtype=torch.float32, device=flag_gems.device)
        .uniform_(-0.9, 0.9)
        .to(dtype)
    )

    ref_inp = utils.to_reference(inp.float())
    ref_out = torch.erfinv(ref_inp).to(dtype)
    res_out = flag_gems.erfinv_(inp)

    assert res_out.dtype == dtype
    utils.gems_assert_close(res_out.float(), ref_out.float(), torch.float32)
