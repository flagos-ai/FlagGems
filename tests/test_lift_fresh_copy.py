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
from ._op_spec_utils import (
    SPEC_SHAPES,
    SPEC_VALUE_RANGES,
    spec_float_input,
    spec_int_input,
)

# lift_fresh_copy is a dtype-agnostic byte copy: every supported dtype must
# round-trip bit-exactly through a fresh contiguous output.
COPY_DTYPES = [
    torch.float16,
    torch.bfloat16,
    torch.float32,
    torch.int8,
    torch.uint8,
    torch.int32,
    torch.int64,
]

if utils.FP8_DTYPES:
    LOW_PRECISION_DTYPES = [torch.int8, torch.uint8] + list(utils.FP8_DTYPES)
else:
    LOW_PRECISION_DTYPES = [torch.int8, torch.uint8]


def _make_input(dtype, shape):
    if dtype in (torch.int8, torch.uint8, torch.int32, torch.int64):
        return spec_int_input(dtype, shape, -100, 100)
    if dtype in utils.FP8_DTYPES:
        return (torch.randn(shape, dtype=torch.float32, device="cpu") * 0.3).to(
            dtype=dtype, device=flag_gems.device
        )
    return spec_float_input(dtype, shape, -1.0, 1.0)


@pytest.mark.lift_fresh_copy
@pytest.mark.parametrize("value_range", SPEC_VALUE_RANGES)
@pytest.mark.parametrize("dtype", COPY_DTYPES)
@pytest.mark.parametrize("shape", SPEC_SHAPES)
def test_accuracy_lift_fresh_copy_spec_grid(shape, dtype, value_range):
    # Type-1 x Type-2 x Type-3 grid: five value ranges across 0-5 dim shapes
    # for every dtype; a byte copy must round-trip exactly.
    _, low, high = value_range
    if dtype.is_floating_point and dtype not in utils.FP8_DTYPES:
        inp = spec_float_input(dtype, shape, low, high)
    else:
        info = (
            torch.iinfo(dtype)
            if not dtype.is_floating_point
            else torch.finfo(torch.float32)
        )
        lo = low if low is not None else float(info.min)
        hi = high if high is not None else float(info.max)
        # Sample in fp32 and cast: fp8 has no uniform_, int randn does not exist.
        vals = torch.rand(shape, dtype=torch.float32, device=flag_gems.device)
        inp = (vals * (hi - lo) + lo).to(dtype)
        if dtype in (torch.int8, torch.uint8, torch.int32, torch.int64):
            inp = (inp.view(torch.int32) if False else inp).to(dtype)

    ref_out = torch.ops.aten.lift_fresh_copy(utils.to_reference(inp))
    res_out = flag_gems.lift_fresh_copy(inp)

    assert res_out.dtype == ref_out.dtype == dtype
    assert res_out.is_contiguous()
    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.lift_fresh_copy
@pytest.mark.parametrize("dtype", LOW_PRECISION_DTYPES)
@pytest.mark.parametrize("shape", SPEC_SHAPES)
def test_accuracy_lift_fresh_copy_low_precision_grid(shape, dtype):
    # int8/uint8/fp8 through the same copy kernel: values survive byte-for-byte.
    inp = _make_input(dtype, shape)
    ref_out = torch.ops.aten.lift_fresh_copy(utils.to_reference(inp))
    res_out = flag_gems.lift_fresh_copy(inp)
    assert res_out.dtype == ref_out.dtype == dtype
    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.lift_fresh_copy
@pytest.mark.parametrize("dtype", COPY_DTYPES + list(utils.FP8_DTYPES))
@pytest.mark.parametrize("layout", ["transpose", "slice", "permute"])
def test_accuracy_lift_fresh_copy_noncontiguous(dtype, layout):
    # Non-contiguous inputs are materialized contiguous first; the output must
    # equal ATen's fresh copy of the same view.
    if layout == "transpose":
        base = _make_input(dtype, (32, 64))
        inp = base.t()
    elif layout == "slice":
        base = _make_input(dtype, (64, 4))
        inp = base[::2]
    else:
        base = _make_input(dtype, (8, 4, 16))
        inp = base.permute(2, 0, 1)

    ref_out = torch.ops.aten.lift_fresh_copy(utils.to_reference(inp))
    res_out = flag_gems.lift_fresh_copy(inp)

    assert res_out.shape == ref_out.shape
    assert res_out.is_contiguous()
    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.lift_fresh_copy
@pytest.mark.parametrize("dtype", COPY_DTYPES + list(utils.FP8_DTYPES))
def test_accuracy_lift_fresh_copy_zero_dim(dtype):
    # A 0-dim tensor has one element and no stride; the copy must preserve it.
    if dtype.is_floating_point and dtype not in utils.FP8_DTYPES:
        inp = torch.full((), 0.5, dtype=dtype, device=flag_gems.device)
    else:
        inp = _make_input(dtype, ())
    ref_out = torch.ops.aten.lift_fresh_copy(utils.to_reference(inp))
    res_out = flag_gems.lift_fresh_copy(inp)
    assert res_out.shape == ()
    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.lift_fresh_copy
@pytest.mark.parametrize("shape", [(0,), (3, 0), (2, 0, 4), (16, 0, 57, 32)])
@pytest.mark.parametrize("dtype", COPY_DTYPES)
def test_accuracy_lift_fresh_copy_empty_grid(shape, dtype):
    # numel == 0 must return a fresh empty tensor without launching a zero
    # grid (Ascend aborts on that).
    inp = torch.empty(shape, dtype=dtype, device=flag_gems.device)
    ref_out = torch.ops.aten.lift_fresh_copy(utils.to_reference(inp))
    res_out = flag_gems.lift_fresh_copy(inp)
    assert res_out.shape == ref_out.shape
    assert res_out.numel() == 0


@pytest.mark.lift_fresh_copy
@pytest.mark.parametrize("dtype", COPY_DTYPES + list(utils.FP8_DTYPES))
def test_accuracy_lift_fresh_copy_bit_patterns(dtype):
    # Extreme bit patterns (all-ones, alternating, dtype extremes) survive the
    # copy exactly: catches any accidental value reinterpretation.
    if dtype in (torch.int8, torch.uint8):
        vals = [
            0,
            1,
            127,
            128 if dtype is torch.uint8 else -128,
            255 if dtype is torch.uint8 else -1,
        ]
        inp = (
            torch.tensor(vals, dtype=torch.int32)
            .clamp(torch.iinfo(dtype).min, torch.iinfo(dtype).max)
            .to(dtype)
            .to(flag_gems.device)
        )
    elif dtype in utils.FP8_DTYPES:
        inp = (
            torch.tensor(
                [0.0, 0.3, -0.3, 448.0 if dtype is torch.float8_e4m3fn else 57344.0],
                dtype=torch.float32,
            )
            .to(dtype)
            .to(flag_gems.device)
        )
    else:
        info = torch.iinfo(dtype) if not dtype.is_floating_point else torch.finfo(dtype)
        vals = [0, 1, -1, float(info.max), float(info.min), 2.5, -2.5]
        inp = torch.tensor(vals, dtype=torch.float32).to(dtype).to(flag_gems.device)

    ref_out = torch.ops.aten.lift_fresh_copy(utils.to_reference(inp))
    res_out = flag_gems.lift_fresh_copy(inp)
    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.lift_fresh_copy
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_accuracy_lift_fresh_copy_special_float_values(dtype):
    # NaN / ±inf / ±0.0 / subnormal payloads: a pure byte copy keeps every bit,
    # checked through an int view to make -0.0 vs 0.0 distinguishable.
    bits_dtype = torch.int32 if dtype is torch.float32 else torch.int16
    width = 32 if dtype is torch.float32 else 16
    patterns = (
        [0x7FC00000, 0x7F800000, 0xFF800000, 0x80000000, 0x00000001, 0x7F7FFFFF]
        if dtype is torch.float32
        else [0x7E00, 0x7C00, 0xFC00, 0x8000, 0x0001, 0x7BFF]
    )
    # torch.tensor rejects unsigned bit patterns above the signed max; wrap
    # them into the signed representation first.
    signed = [p - (1 << width) if p >= (1 << (width - 1)) else p for p in patterns]
    inp = torch.tensor(signed, dtype=bits_dtype).view(dtype).to(flag_gems.device)

    ref_out = torch.ops.aten.lift_fresh_copy(utils.to_reference(inp))
    res_out = flag_gems.lift_fresh_copy(inp)
    assert torch.equal(res_out.cpu().view(bits_dtype), ref_out.cpu().view(bits_dtype))
