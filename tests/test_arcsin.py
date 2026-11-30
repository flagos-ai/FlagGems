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


@pytest.mark.arcsin
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_arcsin(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)

    ref_out = torch.arcsin(ref_inp)
    res_out = flag_gems.arcsin(inp)

    utils.gems_assert_close(res_out, ref_out, dtype, True)


@pytest.mark.arcsin_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_arcsin_(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)

    ref_out = torch.arcsin(ref_inp)
    res_out = flag_gems.arcsin_(inp)

    utils.gems_assert_close(res_out, ref_out, dtype, True)
    utils.gems_assert_close(inp, ref_out, dtype, True)


@pytest.mark.arcsin_out
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_arcsin_out(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)

    ref_out = torch.empty_like(ref_inp)
    torch.arcsin(ref_inp, out=ref_out)
    res_out = torch.empty_like(inp)
    flag_gems.arcsin(inp, out=res_out)

    utils.gems_assert_close(res_out, ref_out, dtype, True)


@pytest.mark.arcsin_out
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.SMALL_INT_DTYPES + utils.BOOL_TYPES)
def test_arcsin_out_integer_rejects(shape, dtype):
    # ATen raises for an integer/bool out buffer (the float result cannot be
    # cast into it); FlagGems mirrors that instead of silently truncating.
    inp = torch.randint(0, 2, shape, dtype=dtype, device="cpu").to(flag_gems.device)
    with pytest.raises(RuntimeError):
        flag_gems.arcsin_out(inp, out=torch.empty_like(inp))


@pytest.mark.arcsin
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_arcsin_boundaries_and_out_of_domain(dtype):
    values = torch.tensor(
        [-1.0, -0.5, 0.0, 0.5, 1.0, -1.5, 1.5],
        dtype=dtype,
        device=flag_gems.device,
    )
    ref_values = utils.to_reference(values)

    ref_out = torch.arcsin(ref_values)
    res_out = flag_gems.arcsin(values)

    utils.gems_assert_close(res_out, ref_out, dtype, True)
    assert torch.isnan(res_out[-2:]).all()


@pytest.mark.arcsin
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_arcsin_empty_and_scalar(dtype):
    empty = torch.empty((0,), dtype=dtype, device=flag_gems.device)
    scalar = torch.tensor(0.5, dtype=dtype, device=flag_gems.device)

    ref_empty = utils.to_reference(empty)
    ref_scalar = utils.to_reference(scalar)

    res_empty = flag_gems.arcsin(empty)
    res_scalar = flag_gems.arcsin(scalar)

    utils.gems_assert_close(res_empty, torch.arcsin(ref_empty), dtype, True)
    utils.gems_assert_close(res_scalar, torch.arcsin(ref_scalar), dtype, True)


@pytest.mark.arcsin
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES)
def test_arcsin_byte_promote(shape, dtype):
    # Integer inputs are promoted to float32 by ATen; the domain is [-1, 1],
    # so map byte values into it before the reference call.
    inp = utils.randint_in_range(shape, dtype).to(flag_gems.device).float()
    inp = (inp / inp.abs().max().clamp(min=1.0)).to(dtype)
    ref_inp = utils.to_reference(inp, True)

    ref_out = torch.arcsin(ref_inp)
    res_out = flag_gems.arcsin(inp)

    assert res_out.dtype == torch.float32
    utils.gems_assert_close(res_out, ref_out, torch.float32, True)
