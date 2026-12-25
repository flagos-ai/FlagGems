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


@pytest.mark.less_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_less_(shape, dtype):
    inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp2 = torch.randn(shape, dtype=dtype, device=flag_gems.device)

    ref_inp1 = utils.to_reference(inp1.clone(), True)
    ref_inp2 = utils.to_reference(inp2, True)
    ref_out = ref_inp1.less_(ref_inp2)

    res_out = flag_gems.less_(inp1, inp2)

    utils.gems_assert_close(res_out, ref_out, dtype)
    utils.gems_assert_close(inp1, ref_inp1, dtype)
    assert res_out is inp1


@pytest.mark.less_scalar_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_less_scalar_(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    scalar = 0

    ref_inp = utils.to_reference(inp.clone(), True)
    ref_out = ref_inp.less_(scalar)

    res_out = flag_gems.less_scalar_(inp, scalar)

    utils.gems_assert_close(res_out, ref_out, dtype)
    utils.gems_assert_close(inp, ref_inp, dtype)
    assert res_out is inp


@pytest.mark.less_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES)
def test_less__low_precision(shape, dtype):
    inp1 = torch.randint(1, 8, shape, dtype=dtype, device=flag_gems.device)
    inp2 = torch.randint(1, 8, shape, dtype=dtype, device=flag_gems.device)
    ref_inp1 = utils.to_reference(inp1.clone())
    ref_inp2 = utils.to_reference(inp2)

    ref_out = ref_inp1.less_(ref_inp2)
    res_out = flag_gems.less_(inp1, inp2)

    assert res_out.dtype == ref_out.dtype
    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.less_scalar_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES)
def test_less_scalar__low_precision(shape, dtype):
    inp = torch.randint(1, 8, shape, dtype=dtype, device=flag_gems.device)
    scalar = 4
    ref_inp = utils.to_reference(inp.clone())

    ref_out = ref_inp.less_(scalar)
    res_out = flag_gems.less_scalar_(inp, scalar)

    assert res_out.dtype == ref_out.dtype
    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.less_
@pytest.mark.parametrize("dtype", utils.FP8_DTYPES)
def test_less__fp8_rejected(dtype):
    # Native lt_/le_ has no fp8 CUDA kernel; the in-place op must reject fp8
    # cleanly instead of failing inside the Triton compiler (the store path
    # cannot cast the bool result back to a float8 element type).
    inp = torch.randn(4, dtype=torch.float32, device=flag_gems.device).to(dtype)
    with pytest.raises(NotImplementedError):
        flag_gems.less_(inp, inp.clone())
    with pytest.raises(NotImplementedError):
        flag_gems.less_scalar_(inp, 0)
