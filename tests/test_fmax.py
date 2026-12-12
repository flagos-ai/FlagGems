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

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils

FMAX_DTYPES = utils.FLOAT_DTYPES + utils.BYTE_DTYPES + utils.FP8_DTYPES


def _make_fmax_input(shape, dtype):
    # randn only supports float dtypes, so build in fp32 and cast down.
    x = torch.randn(shape, dtype=torch.float32, device=flag_gems.device)
    return x.to(dtype)


@pytest.mark.fmax
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", FMAX_DTYPES)
def test_fmax(shape, dtype):
    inp1 = _make_fmax_input(shape, dtype)
    inp2 = _make_fmax_input(shape, dtype)
    # ATen fmax is not implemented for fp8; the reference computed after an
    # upcast is exactly equivalent (fmax is an elementwise selection).
    ref_dtype = torch.float32 if dtype in utils.FP8_DTYPES else dtype
    ref_inp1 = utils.to_reference(inp1).to(ref_dtype)
    ref_inp2 = utils.to_reference(inp2).to(ref_dtype)

    ref_out = torch.fmax(ref_inp1, ref_inp2)
    res_out = flag_gems.fmax(inp1, inp2)

    utils.gems_assert_equal(res_out.to(ref_dtype), ref_out)


@pytest.mark.fmax
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", FMAX_DTYPES)
def test_fmax_with_nan(shape, dtype):
    inp1 = _make_fmax_input(shape, dtype)
    inp2 = _make_fmax_input(shape, dtype)
    # Inject NaN values into both inputs at different positions. NaN injection
    # happens on an fp32 view so it also covers fp8 inputs.
    nan_mask1 = torch.rand(shape, device=flag_gems.device) < 0.2
    nan_mask2 = torch.rand(shape, device=flag_gems.device) < 0.2
    inp1 = torch.where(nan_mask1, float("nan"), inp1.float()).to(dtype)
    inp2 = torch.where(nan_mask2, float("nan"), inp2.float()).to(dtype)
    ref_dtype = torch.float32 if dtype in utils.FP8_DTYPES else dtype
    ref_inp1 = utils.to_reference(inp1).to(ref_dtype)
    ref_inp2 = utils.to_reference(inp2).to(ref_dtype)

    ref_out = torch.fmax(ref_inp1, ref_inp2)
    res_out = flag_gems.fmax(inp1, inp2)

    utils.gems_assert_equal(res_out.to(ref_dtype), ref_out, equal_nan=True)


@pytest.mark.fmax_out
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", FMAX_DTYPES)
def test_fmax_out(shape, dtype):
    inp1 = _make_fmax_input(shape, dtype)
    inp2 = _make_fmax_input(shape, dtype)
    ref_dtype = torch.float32 if dtype in utils.FP8_DTYPES else dtype
    ref_inp1 = utils.to_reference(inp1).to(ref_dtype)
    ref_inp2 = utils.to_reference(inp2).to(ref_dtype)

    ref_out = torch.empty_like(ref_inp1)
    torch.fmax(ref_inp1, ref_inp2, out=ref_out)
    res_out = torch.empty_like(inp1)
    flag_gems.fmax_out(inp1, inp2, out=res_out)

    utils.gems_assert_equal(res_out.to(ref_dtype), ref_out)
