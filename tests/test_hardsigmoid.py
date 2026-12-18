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


@pytest.mark.hardsigmoid_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_hardsigmoid_(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp.clone())

    ref_out = torch.ops.aten.hardsigmoid_(ref_inp)
    res_out = flag_gems.hardsigmoid_(inp)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.hardsigmoid_
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_hardsigmoid__non_contiguous(dtype):
    # Exercise the non-contiguous branch that runs on a contiguous copy and
    # writes the result back into the original tensor.
    inp = torch.randn((32, 32), dtype=dtype, device=flag_gems.device).t()
    assert not inp.is_contiguous()
    ref_inp = utils.to_reference(inp.clone())

    ref_out = torch.ops.aten.hardsigmoid_(ref_inp)
    res_out = flag_gems.hardsigmoid_(inp)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.hardsigmoid_
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_hardsigmoid__special_values(dtype):
    # Cover boundary values: +/-inf, +/-0, nan and the piecewise knots at +/-3.
    # Compare against PyTorch so whatever aten produces for these is matched exactly.
    values = [
        float("nan"),
        float("inf"),
        float("-inf"),
        0.0,
        -0.0,
        -3.0,
        3.0,
        -6.0,
        6.0,
    ]
    inp = torch.tensor(values, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp.clone())

    ref_out = torch.ops.aten.hardsigmoid_(ref_inp)
    res_out = flag_gems.hardsigmoid_(inp)

    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


@pytest.mark.hardsigmoid
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_hardsigmoid(shape, dtype):
    res_inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(res_inp, True)

    ref_out = torch.nn.functional.hardsigmoid(ref_inp)
    res_out = flag_gems.hardsigmoid(res_inp)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.hardsigmoid_out
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_hardsigmoid_out(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp, True)

    ref_out = torch.empty_like(ref_inp)
    torch.ops.aten.hardsigmoid.out(ref_inp, out=ref_out)

    out = torch.empty_like(inp)
    res_out = flag_gems.hardsigmoid_out(inp, out=out)

    assert res_out is out
    utils.gems_assert_close(out, ref_out, dtype)


@pytest.mark.hardsigmoid
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_hardsigmoid_strided_input(dtype):
    buf = torch.randn((8, 16), dtype=dtype, device=flag_gems.device)
    inp = buf[:, ::2]
    assert not inp.is_contiguous()
    ref_inp = utils.to_reference(inp, True)
    ref_out = torch.nn.functional.hardsigmoid(ref_inp)

    res_out = flag_gems.hardsigmoid(inp)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.hardsigmoid_out
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_hardsigmoid_out_strided(dtype):
    inp = torch.randn((8, 8), dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp, True)
    ref_values = torch.nn.functional.hardsigmoid(ref_inp)

    out_buf = torch.full((8, 16), -7.0, dtype=dtype, device=flag_gems.device)
    out_view = out_buf[:, ::2]
    res_out = flag_gems.hardsigmoid_out(inp, out=out_view)

    assert res_out is out_view
    utils.gems_assert_close(out_view, ref_values, dtype)
    utils.gems_assert_equal(
        out_buf[:, 1::2],
        torch.full_like(out_buf[:, 1::2], -7.0),
    )
