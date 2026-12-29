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


@pytest.mark.alias_copy
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_alias_copy(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)
    ref_out = torch.ops.aten.alias_copy(ref_inp)
    res_out = flag_gems.alias_copy(inp)
    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.alias_copy_out
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_alias_copy_out(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)
    ref_out = torch.empty_like(ref_inp)
    out = torch.empty_like(inp)

    torch.ops.aten.alias_copy.out(ref_inp, out=ref_out)
    res_out = flag_gems.alias_copy_out(inp, out=out)

    assert res_out is out
    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.alias_copy_out
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_alias_copy_out_non_contiguous(dtype):
    # Non-contiguous input views must be copied correctly into the out tensor
    # (issue #4897 regression coverage).
    base = torch.randn(6, 8, dtype=dtype, device=flag_gems.device)
    inp = base.t()  # [8, 6] transposed view, not contiguous
    ref_inp = utils.to_reference(inp)
    ref_out = torch.empty_like(ref_inp)
    # The gems alias_copy_out entry point requires a contiguous destination, so
    # only the input view carries the non-contiguity under test here.
    out = torch.empty_like(inp, memory_format=torch.contiguous_format)

    torch.ops.aten.alias_copy(ref_inp, out=ref_out)
    res_out = flag_gems.alias_copy_out(inp, out=out)

    assert res_out is out
    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.alias_copy_out
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_alias_copy_out_empty(dtype):
    # Empty inputs must be handled without launching the kernel.
    inp = torch.empty(0, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)
    ref_out = torch.empty_like(ref_inp)
    out = torch.empty_like(inp)

    torch.ops.aten.alias_copy(ref_inp, out=ref_out)
    res_out = flag_gems.alias_copy_out(inp, out=out)

    assert res_out is out
    utils.gems_assert_equal(res_out, ref_out)


def _make_low_precision_input(shape, dtype):
    """fp8/integer inputs have no direct GPU random init; sample in fp32 and cast."""
    if dtype in utils.BYTE_DTYPES:
        return utils.randint_in_range(shape, dtype).to(flag_gems.device)
    # FP8_DTYPES is arch-gated in accuracy_utils.py; native alias_copy accepts
    # fp8 on CUDA, so the copy path is expected to as well.
    return torch.randn(shape, dtype=torch.float32, device=flag_gems.device).to(dtype)


LOW_PRECISION_DTYPES = utils.BYTE_DTYPES + utils.FP8_DTYPES


@pytest.mark.alias_copy
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", LOW_PRECISION_DTYPES)
def test_alias_copy_low_precision(shape, dtype):
    # Native alias_copy accepts int8/uint8/fp8; reuse the float case with
    # low-precision inputs.
    inp = _make_low_precision_input(shape, dtype)
    ref_inp = utils.to_reference(inp)
    ref_out = torch.ops.aten.alias_copy(ref_inp)
    res_out = flag_gems.alias_copy(inp)
    utils.gems_assert_equal(res_out, ref_out)
