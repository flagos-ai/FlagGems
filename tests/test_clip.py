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
from .accuracy_utils import (
    FLOAT_DTYPES,
    POINTWISE_SHAPES,
    SCALARS,
    gems_assert_equal,
    to_reference,
)


@pytest.mark.clip
@pytest.mark.parametrize("shape", POINTWISE_SHAPES)
@pytest.mark.parametrize("maxi", SCALARS)
@pytest.mark.parametrize("mini", SCALARS)
@pytest.mark.parametrize("isnone", [None, "max", "min"])
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_accuracy_clip(shape, maxi, mini, isnone, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    if isnone == "min":
        mini = None
    elif isnone == "max":
        maxi = None
    ref_inp = to_reference(inp)

    ref_out = torch.clip(ref_inp, min=mini, max=maxi)
    res_out = flag_gems.clip(inp, mini=mini, maxi=maxi)

    gems_assert_equal(res_out, ref_out)


@pytest.mark.clip_
@pytest.mark.parametrize("shape", POINTWISE_SHAPES)
@pytest.mark.parametrize("maxi", SCALARS)
@pytest.mark.parametrize("mini", SCALARS)
@pytest.mark.parametrize("isnone", [None, "max", "min"])
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_accuracy_clip_(shape, maxi, mini, isnone, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    if isnone == "min":
        mini = None
    elif isnone == "max":
        maxi = None
    ref_inp = to_reference(inp.clone())

    ref_out = torch.clip_(ref_inp, min=mini, max=maxi)
    res_out = flag_gems.clip_(inp, mini=mini, maxi=maxi)

    gems_assert_equal(res_out, ref_out)


@pytest.mark.clip
@pytest.mark.parametrize("shape", POINTWISE_SHAPES)
@pytest.mark.parametrize("maxi", SCALARS)
@pytest.mark.parametrize("mini", SCALARS)
@pytest.mark.parametrize("isnone", [None, "max", "min"])
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES)
def test_accuracy_clip_low_precision(shape, maxi, mini, isnone, dtype):
    # Native clip_ rejects floating-point scalars on integer tensors
    # ("result type Float can't be cast to ..."), so integer scalars are used;
    # they must stay inside the dtype's range to avoid wrap-around divergence.
    info = torch.iinfo(dtype)
    # Keep the scalars well inside the dtype range: values outside it raise
    # "value cannot be converted to type ... without overflow" on the
    # reference side.
    lo, hi = int(info.min) // 2, int(info.max) // 2
    inp = torch.randint(lo, hi, shape, dtype=dtype, device=flag_gems.device)

    if isnone == "min":
        mini = None
    elif isnone == "max":
        maxi = None
    if mini is not None:
        mini = max(min(int(mini * 100), hi), lo)
    if maxi is not None:
        maxi = min(max(int(maxi * 100), lo), hi)

    ref_inp = to_reference(inp.clone())
    ref_out = torch.clip(ref_inp, min=mini, max=maxi)
    res_out = flag_gems.clip(inp, mini=mini, maxi=maxi)

    gems_assert_equal(res_out, ref_out)


@pytest.mark.clip_
@pytest.mark.parametrize("shape", POINTWISE_SHAPES)
@pytest.mark.parametrize("maxi", SCALARS)
@pytest.mark.parametrize("mini", SCALARS)
@pytest.mark.parametrize("isnone", [None, "max", "min"])
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES)
def test_accuracy_clip__low_precision(shape, maxi, mini, isnone, dtype):
    info = torch.iinfo(dtype)
    # Keep the scalars well inside the dtype range: values outside it raise
    # "value cannot be converted to type ... without overflow" on the
    # reference side.
    lo, hi = int(info.min) // 2, int(info.max) // 2
    inp = torch.randint(lo, hi, shape, dtype=dtype, device=flag_gems.device)

    if isnone == "min":
        mini = None
    elif isnone == "max":
        maxi = None
    if mini is not None:
        mini = max(min(int(mini * 100), hi), lo)
    if maxi is not None:
        maxi = min(max(int(maxi * 100), lo), hi)

    ref_inp = to_reference(inp.clone())
    ref_out = torch.clip_(ref_inp, min=mini, max=maxi)
    res_out = flag_gems.clip_(inp, mini=mini, maxi=maxi)

    gems_assert_equal(res_out, ref_out)


@pytest.mark.clip
@pytest.mark.parametrize("shape", POINTWISE_SHAPES)
@pytest.mark.parametrize("maxi", SCALARS)
@pytest.mark.parametrize("mini", SCALARS)
@pytest.mark.parametrize("isnone", [None, "max", "min"])
@pytest.mark.parametrize("dtype", utils.FP8_DTYPES)
def test_accuracy_clip_fp8(shape, maxi, mini, isnone, dtype):
    # Native CUDA clip (clamp_scalar) is not implemented for fp8; FlagGems
    # supports it, so the reference runs through float32.
    inp = (
        torch.randn(shape, dtype=torch.float32, device=flag_gems.device)
        .clamp(-2, 2)
        .to(dtype)
    )
    if isnone == "min":
        mini = None
    elif isnone == "max":
        maxi = None

    ref_inp = to_reference(inp.float())
    ref_out = torch.clip(ref_inp, min=mini, max=maxi).to(dtype)
    res_out = flag_gems.clip(inp, mini=mini, maxi=maxi)

    gems_assert_equal(res_out, ref_out)


@pytest.mark.clip_
@pytest.mark.parametrize("shape", POINTWISE_SHAPES)
@pytest.mark.parametrize("maxi", SCALARS)
@pytest.mark.parametrize("mini", SCALARS)
@pytest.mark.parametrize("isnone", [None, "max", "min"])
@pytest.mark.parametrize("dtype", utils.FP8_DTYPES)
def test_accuracy_clip__fp8(shape, maxi, mini, isnone, dtype):
    inp = (
        torch.randn(shape, dtype=torch.float32, device=flag_gems.device)
        .clamp(-2, 2)
        .to(dtype)
    )
    if isnone == "min":
        mini = None
    elif isnone == "max":
        maxi = None

    ref_inp = to_reference(inp.float())
    ref_out = torch.clip_(ref_inp.clone(), min=mini, max=maxi).to(dtype)
    res_out = flag_gems.clip_(inp.clone(), mini=mini, maxi=maxi)

    gems_assert_equal(res_out, ref_out)
