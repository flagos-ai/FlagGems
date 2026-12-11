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


@pytest.mark.absolute
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_absolute(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)
    ref_out = torch.absolute(ref_inp)
    res_out = flag_gems.absolute(inp)
    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.absolute_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_absolute_(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp.clone())

    ref_out = ref_inp.absolute_()
    res_out = flag_gems.absolute_(inp)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.absolute_
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_absolute__non_contiguous(dtype):
    inp = torch.randn((64, 64), dtype=dtype, device=flag_gems.device)[::2, ::2]
    ref_inp = utils.to_reference(inp.clone())

    ref_out = ref_inp.absolute_()
    res_out = flag_gems.absolute_(inp)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.absolute
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES)
def test_absolute_byte(shape, dtype):
    # Native absolute accepts int8/uint8 and keeps the input dtype.
    inp = utils.randint_in_range(shape, dtype).to(flag_gems.device)
    ref_inp = utils.to_reference(inp)
    ref_out = torch.absolute(ref_inp)
    res_out = flag_gems.absolute(inp)
    assert res_out.dtype == inp.dtype
    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.absolute_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES)
def test_absolute__byte(shape, dtype):
    # In-place absolute on integer inputs mirrors ATen: values mutate in place.
    inp = utils.randint_in_range(shape, dtype).to(flag_gems.device)
    ref_inp = utils.to_reference(inp.clone())
    ref_out = ref_inp.absolute_()
    res_out = flag_gems.absolute_(inp)
    utils.gems_assert_equal(res_out, ref_out)
    utils.gems_assert_equal(inp, ref_inp)
