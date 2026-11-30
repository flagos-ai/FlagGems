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


@pytest.mark.arccos
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_arccos(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)

    ref_out = torch.arccos(ref_inp)
    res_out = flag_gems.arccos(inp)

    utils.gems_assert_close(res_out, ref_out, dtype, True)


@pytest.mark.arccos_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_arccos_(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp.clone())

    ref_out = ref_inp.arccos_()
    res_out = flag_gems.arccos_(inp)

    utils.gems_assert_close(res_out, ref_out, dtype, True)
    utils.gems_assert_close(inp, ref_inp, dtype, True)


@pytest.mark.arccos
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES)
def test_arccos_byte_promote(shape, dtype):
    # Integer inputs are promoted to float32 by ATen; the domain is [-1, 1],
    # so map byte values into it before the reference call.
    inp = utils.randint_in_range(shape, dtype).to(flag_gems.device).float()
    inp = (inp / inp.abs().max().clamp(min=1.0)).to(dtype)
    ref_inp = utils.to_reference(inp, True)

    ref_out = torch.arccos(ref_inp)
    res_out = flag_gems.arccos(inp)

    assert res_out.dtype == torch.float32
    utils.gems_assert_close(res_out, ref_out, torch.float32, True)


@pytest.mark.arccos_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES)
def test_arccos__integer_rejects(shape, dtype):
    # ATen raises for in-place arccos on integer inputs (the float result
    # cannot be cast back into the buffer); FlagGems mirrors that.
    inp = utils.randint_in_range(shape, dtype).to(flag_gems.device)
    with pytest.raises(RuntimeError):
        flag_gems.arccos_(inp)
