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


def _reference_input(inp, mini, maxi):
    # MUSA's native clamp applies min last for inverted bounds, so compare
    # against PyTorch's CPU (aten) ordering on MThreads.
    if (
        flag_gems.vendor_name == "mthreads"
        and mini is not None
        and maxi is not None
        and mini > maxi
    ):
        return inp.cpu()
    return to_reference(inp)


def _byte_reference(inp):
    # MUSA's native clamp_scalar rejects 8-bit integer tensors
    # ("ClampScalar Unsupported tensor dtype: Char"); use the CPU reference.
    if flag_gems.vendor_name == "mthreads":
        return inp.cpu()
    return inp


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
    ref_inp = _reference_input(inp, mini, maxi)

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
    ref_inp = _reference_input(inp.clone(), mini, maxi)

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

    ref_inp = _byte_reference(to_reference(inp.clone()))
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

    ref_inp = _byte_reference(to_reference(inp.clone()))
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

    ref_inp = _reference_input(inp.float(), mini, maxi)
    ref_out = torch.clip(ref_inp, min=mini, max=maxi).to(dtype)
    res_out = flag_gems.clip(inp, mini=mini, maxi=maxi)

    if flag_gems.vendor_name == "mthreads":
        # MUSA cannot compare float8 tensors directly (assert_close raises).
        res_out = res_out.float()
        ref_out = ref_out.float()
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

    ref_inp = _reference_input(inp.float(), mini, maxi)
    ref_out = torch.clip_(ref_inp.clone(), min=mini, max=maxi).to(dtype)
    res_out = flag_gems.clip_(inp.clone(), mini=mini, maxi=maxi)

    if flag_gems.vendor_name == "mthreads":
        # MUSA cannot compare float8 tensors directly (assert_close raises).
        res_out = res_out.float()
        ref_out = ref_out.float()
    gems_assert_equal(res_out, ref_out)


# ---------------------------------------------------------------------------
# Extended coverage: value-range grid — the existing tests draw randn
# (~[-3, 3]) and never exercise clamping at the dtype's own extremes.
# ---------------------------------------------------------------------------

CLIP_VALUE_RANGES = [
    ("[-1,1]", -1.0, 1.0),
    ("[0,1]", 0.0, 1.0),
    ("[-1,0]", -1.0, 0.0),
    ("[0,max]", 0.0, None),
    ("[min,0]", None, 0.0),
]


def _make_clip_input(shape, dtype, lo, hi):
    """Build a float tensor in [lo, hi] (None = dtype edge, sub-fp32 capped)."""
    if lo is None or hi is None:
        cap = 1e12 if dtype is torch.float32 else torch.finfo(dtype).max / 4
        lo = -cap if lo is None else lo
        hi = cap if hi is None else hi
    return torch.empty(shape, dtype=dtype, device=flag_gems.device).uniform_(lo, hi)


@pytest.mark.clip
@pytest.mark.parametrize("rng", CLIP_VALUE_RANGES, ids=lambda r: r[0])
@pytest.mark.parametrize("shape", POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_accuracy_clip_value_ranges(shape, rng, dtype):
    # Clamping wide-range data pins min/max propagation at the dtype edges
    # (e.g. clip([0, max], max=1.0) must saturate every lane, not overflow).
    _, lo, hi = rng
    inp = _make_clip_input(shape, dtype, lo, hi)
    ref_inp = to_reference(inp)

    ref_out = torch.clip(ref_inp, min=-0.5, max=0.5)
    res_out = flag_gems.clip(inp, mini=-0.5, maxi=0.5)

    gems_assert_equal(res_out, ref_out)


@pytest.mark.clip_
@pytest.mark.parametrize("rng", CLIP_VALUE_RANGES, ids=lambda r: r[0])
@pytest.mark.parametrize("shape", POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_accuracy_clip__value_ranges(shape, rng, dtype):
    _, lo, hi = rng
    inp = _make_clip_input(shape, dtype, lo, hi)
    ref_inp = to_reference(inp.clone())

    ref_out = torch.clip_(ref_inp, min=-0.5, max=0.5)
    res_out = flag_gems.clip_(inp, mini=-0.5, maxi=0.5)

    gems_assert_equal(res_out, ref_out)


@pytest.mark.clip
@pytest.mark.parametrize("shape", POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES)
def test_accuracy_clip_value_ranges_byte(shape, dtype):
    # Integer inputs at the dtype edges with in-window clamps: the kernels
    # compare in fp32, so bounds inside the dtype's own window behave exactly
    # like ATen's; out-of-window scalar conversion is pinned separately below.
    info = torch.iinfo(dtype)
    lo, hi = int(info.min), int(info.max)
    inp = (
        torch.randint(lo, hi, shape, dtype=torch.int32, device="cpu")
        .to(dtype)
        .to(flag_gems.device)
    )

    clamp_lo, clamp_hi = max(lo, -10), min(hi, 10)
    ref_inp = _byte_reference(to_reference(inp.clone()))
    ref_out = torch.clip(ref_inp, min=clamp_lo, max=clamp_hi)
    res_out = flag_gems.clip(inp, mini=clamp_lo, maxi=clamp_hi)

    gems_assert_equal(res_out, ref_out)


# Scalar-conversion pinning: ATen casts integral scalars to the tensor's dtype
# before the op (negatives wrap modulo 2**bits on unsigned dtypes; out-of-window
# values raise). convert_scalar_to_dtype in the wrappers matches that contract.
CLIP_SCALAR_CONV_CASES = [
    # (dtype, mini, maxi, expectation) — expectation: "match" or "raise"
    (torch.uint8, -10, None, "match"),  # wraps to 246: everything clamps up
    (torch.uint8, -10, 10, "match"),  # min 246 > max 10: ATen yields max
    (torch.uint8, None, -10, "match"),  # wraps to 246: no lane is above it
    (torch.uint8, -255, None, "match"),  # edge of the wrap window
    (torch.uint8, -256, None, "raise"),  # outside the wrap window
    (torch.uint8, 256, None, "raise"),
    (torch.int8, -200, None, "raise"),  # outside int8's window: ATen raises
    (torch.int8, -100, None, "match"),
    (torch.int32, 2**40, None, "raise"),
    (torch.int32, 2**31 - 1, None, "match"),
]


@pytest.mark.clip
@pytest.mark.parametrize("inplace", [False, True], ids=["out", "inplace"])
@pytest.mark.parametrize("dtype, mini, maxi, expectation", CLIP_SCALAR_CONV_CASES)
def test_accuracy_clip_scalar_conversion(dtype, mini, maxi, expectation, inplace):
    info = torch.iinfo(dtype)
    inp = torch.randint(
        int(info.min), int(info.max), (16,), dtype=torch.int32, device="cpu"
    ).to(dtype)
    ref = inp.clone()
    inp = inp.to(flag_gems.device)

    gfn = flag_gems.clip_ if inplace else flag_gems.clip
    afn = torch.clip_ if inplace else torch.clip
    if expectation == "raise":
        with pytest.raises(RuntimeError, match="without overflow"):
            gfn(inp, mini=mini, maxi=maxi)
        with pytest.raises(RuntimeError, match="without overflow"):
            afn(ref.cpu(), min=mini, max=maxi)
    else:
        res = gfn(inp, mini=mini, maxi=maxi)
        ref_out = afn(ref, min=mini, max=maxi)
        assert res.dtype == ref_out.dtype
        gems_assert_equal(res.cpu(), ref_out)


@pytest.mark.clip
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_accuracy_clip_dtype_extremes(dtype):
    # ±inf, nan and dtype-max lanes through a finite clamp window: ATen's
    # clamp propagates nan and saturates the infinities; the kernels use
    # propagate_nan=ALL to match.
    info = torch.finfo(dtype)
    values = [
        info.max,
        -info.max,
        info.tiny,
        -info.tiny,
        float("inf"),
        float("-inf"),
        float("nan"),
        0.0,
    ]
    inp = torch.tensor(values, dtype=dtype, device=flag_gems.device)

    ref_out = torch.clip(to_reference(inp), min=-1.0, max=1.0)
    res_out = flag_gems.clip(inp, mini=-1.0, maxi=1.0)

    gems_assert_equal(res_out, ref_out, equal_nan=True)


@pytest.mark.clip
@pytest.mark.parametrize("path", ["min", "max", "both"])
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_accuracy_clip_nan_propagation(path, dtype):
    # Pin the NaN propagation on all three kernel variants (clip_func,
    # clip_func_min, clip_func_max): a nan input must stay nan no matter
    # which bound is applied, matching ATen's clamp semantics.
    inp = torch.tensor(
        [float("nan"), 2.0, -2.0, 0.0], dtype=dtype, device=flag_gems.device
    )
    kwargs = {"mini": -1.0, "maxi": 1.0}
    ref_kwargs = {"min": -1.0, "max": 1.0}
    if path == "min":
        kwargs["maxi"] = None
        ref_kwargs["max"] = None
    elif path == "max":
        kwargs["mini"] = None
        ref_kwargs["min"] = None

    ref_out = torch.clip(to_reference(inp), **ref_kwargs)
    res_out = flag_gems.clip(inp, **kwargs)

    gems_assert_equal(res_out, ref_out, equal_nan=True)
