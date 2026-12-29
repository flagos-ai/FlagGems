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

import math

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils
from .accuracy_utils import SCALARS


@pytest.mark.subtract
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("alpha", SCALARS)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES + utils.BYTE_DTYPES)
def test_subtract(shape, alpha, dtype):
    # randn has no int8 kernel: build in fp32 and cast down.
    inp1 = torch.randn(shape, dtype=torch.float32, device=flag_gems.device).to(dtype)
    inp2 = torch.randn(shape, dtype=torch.float32, device=flag_gems.device).to(dtype)
    if dtype in utils.BYTE_DTYPES:
        alpha = int(alpha)  # ATen rejects float alpha for integral inputs.
    ref_inp1 = utils.to_reference(inp1, True)
    ref_inp2 = utils.to_reference(inp2, True)

    ref_out = torch.subtract(ref_inp1, ref_inp2, alpha=alpha)
    res_out = flag_gems.subtract(inp1, inp2, alpha=alpha)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.subtract
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES)
@pytest.mark.parametrize("alpha", [0.5, 1.0])
def test_subtract_float_alpha_rejected(dtype, alpha):
    """ATen rejects floating alpha for integral inputs; FlagGems must too."""
    inp1 = torch.randint(-50, 50, (4,), dtype=torch.int32, device=flag_gems.device).to(
        dtype
    )
    inp2 = torch.randint(-50, 50, (4,), dtype=torch.int32, device=flag_gems.device).to(
        dtype
    )
    with pytest.raises(
        RuntimeError,
        match="argument alpha must not be a floating point number",
    ):
        flag_gems.subtract(inp1, inp2, alpha=alpha)


@pytest.mark.subtract_
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES)
@pytest.mark.parametrize("alpha", [0.5, 1.0])
@pytest.mark.parametrize("scalar_other", [False, True])
def test_subtract__float_alpha_rejected(dtype, alpha, scalar_other):
    """The in-place variant rejects floating alpha before modifying its input."""
    inp1 = torch.randint(-50, 50, (4,), dtype=torch.int32, device=flag_gems.device).to(
        dtype
    )
    original = inp1.clone()
    other = 2 if scalar_other else torch.full_like(inp1, 2)
    with pytest.raises(
        RuntimeError,
        match="argument alpha must not be a floating point number",
    ):
        flag_gems.subtract_(inp1, other, alpha=alpha)
    utils.gems_assert_equal(inp1, utils.to_reference(original))


@pytest.mark.subtract_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("alpha", SCALARS)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES + utils.BYTE_DTYPES)
def test_subtract_(shape, alpha, dtype):
    inp1 = torch.randn(shape, dtype=torch.float32, device=flag_gems.device).to(dtype)
    inp2 = torch.randn(shape, dtype=torch.float32, device=flag_gems.device).to(dtype)
    if dtype in utils.BYTE_DTYPES:
        alpha = int(alpha)  # ATen rejects float alpha for integral inputs.
    ref_inp1 = utils.to_reference(inp1.clone(), True)
    ref_inp2 = utils.to_reference(inp2, True)

    ref_out = ref_inp1.subtract_(ref_inp2, alpha=alpha)
    res_out = flag_gems.subtract_(inp1, inp2, alpha=alpha)

    utils.gems_assert_close(res_out, ref_out, dtype)
    utils.gems_assert_close(inp1, ref_inp1, dtype)


# ---------------------------------------------------------------------------
# Extended coverage: value-range grid x shape x dtype, scalar params, broadcast.
# ---------------------------------------------------------------------------

# Five value ranges per the coverage spec, over [-1, 1] plus the dtype edges.
SUBTRACT_VALUE_RANGES = [
    ("[-1,1]", -1.0, 1.0),
    ("[0,1]", 0.0, 1.0),
    ("[-1,0]", -1.0, 0.0),
    ("[0,max]", 0.0, None),
    ("[min,0]", None, 0.0),
]


def _make_subtract_input(shape, dtype, lo, hi):
    """Build a float tensor in [lo, hi] on the active device."""
    if lo is None or hi is None:
        info = torch.finfo(dtype)
        lo = info.min if lo is None else lo
        hi = info.max if hi is None else hi
    return torch.empty(shape, dtype=dtype, device=flag_gems.device).uniform_(lo, hi)


@pytest.mark.subtract
@pytest.mark.parametrize("rng", SUBTRACT_VALUE_RANGES, ids=lambda r: r[0])
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_subtract_value_ranges(shape, rng, dtype):
    _, lo, hi = rng
    inp1 = _make_subtract_input(shape, dtype, lo, hi)
    inp2 = _make_subtract_input(shape, dtype, lo, hi)
    ref_inp1 = utils.to_reference(inp1, True)
    ref_inp2 = utils.to_reference(inp2, True)

    ref_out = torch.subtract(ref_inp1, ref_inp2)
    res_out = flag_gems.subtract(inp1, inp2)
    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


@pytest.mark.subtract_
@pytest.mark.parametrize("rng", SUBTRACT_VALUE_RANGES, ids=lambda r: r[0])
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_subtract__value_ranges(shape, rng, dtype):
    _, lo, hi = rng
    inp1 = _make_subtract_input(shape, dtype, lo, hi)
    inp2 = _make_subtract_input(shape, dtype, lo, hi)
    ref_inp1 = utils.to_reference(inp1.clone(), True)
    ref_inp2 = utils.to_reference(inp2, True)

    ref_out = ref_inp1.subtract_(ref_inp2)
    res_out = flag_gems.subtract_(inp1, inp2)
    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)
    utils.gems_assert_close(inp1, ref_inp1, dtype, equal_nan=True)


# Scalar alpha sweep: bool/int/float boundaries incl. nan/inf.
SUBTRACT_ALPHAS = [
    True,
    False,
    0,
    1,
    -1,
    2**31 - 1,
    -(2**31),
    0.0,
    -0.0,
    1.0,
    -1.0,
    0.5,
    -0.5,
    2.5,
    -2.5,
    float("inf"),
    float("-inf"),
    float("nan"),
]


def _subtract_alpha_reference(inp, alpha):
    # Ascend's native subtract can return a finite result for NaN alpha.
    # CPU ATen preserves the nonfinite alpha contract (including 0 * inf).
    if (
        flag_gems.vendor_name == "ascend"
        and isinstance(alpha, float)
        and not math.isfinite(alpha)
    ):
        return inp.cpu().double()
    return utils.to_reference(inp, True)


@pytest.mark.subtract
@pytest.mark.parametrize("alpha", SUBTRACT_ALPHAS)
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_subtract_alpha_params(shape, alpha, dtype):
    # int64-range scalars overflow at::Half on GPU init, matching ATen's
    # integer-scalar conversion window; skip those combos.
    if (
        dtype is torch.float16
        and isinstance(alpha, int)
        and not isinstance(alpha, bool)
    ):
        if not -(2**15) <= alpha <= 2**15 - 1:
            pytest.skip("int64-range scalar overflows fp16 in ATen")
    inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp2 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp1 = _subtract_alpha_reference(inp1, alpha)
    ref_inp2 = _subtract_alpha_reference(inp2, alpha)

    if isinstance(alpha, bool):
        # ATen rejects a bool alpha unless the result dtype is bool.
        with pytest.raises(RuntimeError):
            flag_gems.subtract(inp1, inp2, alpha=alpha)
        return
    ref_out = torch.subtract(ref_inp1, ref_inp2, alpha=alpha)
    res_out = flag_gems.subtract(inp1, inp2, alpha=alpha)
    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


@pytest.mark.subtract_
@pytest.mark.parametrize("alpha", SUBTRACT_ALPHAS)
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_subtract__alpha_params(shape, alpha, dtype):
    if (
        dtype is torch.float16
        and isinstance(alpha, int)
        and not isinstance(alpha, bool)
    ):
        if not -(2**15) <= alpha <= 2**15 - 1:
            pytest.skip("int64-range scalar overflows fp16 in ATen")
    inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp2 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp1 = _subtract_alpha_reference(inp1.clone(), alpha)
    ref_inp2 = _subtract_alpha_reference(inp2, alpha)

    if isinstance(alpha, bool):
        # ATen rejects a bool alpha unless the result dtype is bool.
        with pytest.raises(RuntimeError):
            flag_gems.subtract_(inp1, inp2, alpha=alpha)
        return
    ref_out = ref_inp1.subtract_(ref_inp2, alpha=alpha)
    res_out = flag_gems.subtract_(inp1, inp2, alpha=alpha)
    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)
    utils.gems_assert_close(inp1, ref_inp1, dtype, equal_nan=True)


# Integer dtype edges: wraparound semantics on int8/uint8, promotion on int32/64.
@pytest.mark.subtract
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES + utils.ALL_INT_DTYPES)
def test_subtract_int_dtype_edges(shape, dtype):
    info = torch.iinfo(dtype)
    if dtype == torch.uint8:
        inp1 = torch.randint(
            0, info.max + 1, shape, dtype=dtype, device=flag_gems.device
        )
        inp2 = torch.randint(
            0, info.max + 1, shape, dtype=dtype, device=flag_gems.device
        )
    else:
        inp1 = torch.randint(
            info.min, info.max, shape, dtype=dtype, device=flag_gems.device
        )
        inp2 = torch.randint(
            info.min, info.max, shape, dtype=dtype, device=flag_gems.device
        )
    # No upcast: int64 values lose precision in fp64 (>2^53), so the reference
    # must compute in the native dtype where torch.subtract wraps identically.
    ref_inp1 = utils.to_reference(inp1)
    ref_inp2 = utils.to_reference(inp2)

    ref_out = torch.subtract(ref_inp1, ref_inp2)
    res_out = flag_gems.subtract(inp1, inp2)
    utils.gems_assert_close(res_out, ref_out.cpu(), dtype)


@pytest.mark.subtract
@pytest.mark.subtract_
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES + utils.ALL_INT_DTYPES)
@pytest.mark.parametrize("alpha", [-3, 1, 3])
@pytest.mark.parametrize("strided", [False, True])
def test_ascend_subtract_integer_wrap(dtype, alpha, strided):
    if flag_gems.vendor_name != "ascend":
        pytest.skip("Ascend integer provider regression")
    info = torch.iinfo(dtype)
    a = torch.tensor([info.max, info.min, 0, 1], dtype=dtype).view(2, 2)
    b = torch.tensor([1, info.max, info.max, info.min], dtype=dtype)
    b = b.view(2, 2)
    if strided:
        a, b = a.t(), b.t()
    expected = torch.subtract(a, b, alpha=alpha)
    x, y = a.to(flag_gems.device), b.to(flag_gems.device)
    utils.gems_assert_equal(flag_gems.subtract(x, y, alpha=alpha), expected)
    utils.gems_assert_equal(x, a)
    ptr, strides = x.data_ptr(), x.stride()
    out = flag_gems.subtract_(x, y, alpha=alpha)
    assert out is x and out.data_ptr() == ptr and out.stride() == strides
    utils.gems_assert_equal(out, expected)


@pytest.mark.subtract
@pytest.mark.subtract_
@pytest.mark.parametrize(
    "left_dtype,right_dtype", [(torch.int32, torch.int8), (torch.int8, torch.int32)]
)
def test_ascend_subtract_mixed_integer_wrap(left_dtype, right_dtype):
    if flag_gems.vendor_name != "ascend":
        pytest.skip("Ascend integer provider regression")
    a_info, b_info = torch.iinfo(left_dtype), torch.iinfo(right_dtype)
    a = torch.tensor([a_info.min, a_info.max, 0, 1], dtype=left_dtype)
    b = torch.tensor(
        [b_info.max, b_info.min, b_info.max, b_info.min], dtype=right_dtype
    )
    expected = torch.subtract(a, b, alpha=3)
    expected_inplace = a.clone().subtract_(b, alpha=3)
    x, y = a.to(flag_gems.device), b.to(flag_gems.device)
    utils.gems_assert_equal(flag_gems.subtract(x, y, alpha=3), expected)
    original = x.data_ptr()
    result = flag_gems.subtract_(x, y, alpha=3)
    assert result is x and result.data_ptr() == original
    utils.gems_assert_equal(result, expected_inplace)


# Broadcast shapes: 1-D and multi-D other against the wider base.
SUBTRACT_BROADCAST_CASES = [
    ((16, 128, 64, 60), (60,)),
    ((16, 128, 64, 60), (1, 60)),
    ((16, 128, 64, 60), (1, 1, 64, 60)),
    ((16, 128, 64, 60), (16, 1, 1, 1)),
    ((20, 320, 15), (15,)),
    ((1024, 1024), (1,)),
]


@pytest.mark.subtract
@pytest.mark.parametrize("shapes", SUBTRACT_BROADCAST_CASES, ids=lambda c: str(c))
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_subtract_broadcast(shapes, dtype):
    shape, other_shape = shapes
    inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp2 = torch.randn(other_shape, dtype=dtype, device=flag_gems.device).expand(shape)
    ref_inp1 = utils.to_reference(inp1, True)
    ref_inp2 = utils.to_reference(inp2, True)

    ref_out = torch.subtract(ref_inp1, ref_inp2)
    res_out = flag_gems.subtract(inp1, inp2)
    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.subtract_
@pytest.mark.parametrize("shapes", SUBTRACT_BROADCAST_CASES, ids=lambda c: str(c))
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_subtract__broadcast(shapes, dtype):
    shape, other_shape = shapes
    inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp2 = torch.randn(other_shape, dtype=dtype, device=flag_gems.device).expand(shape)
    ref_inp1 = utils.to_reference(inp1.clone(), True)
    ref_inp2 = utils.to_reference(inp2, True)

    ref_out = ref_inp1.subtract_(ref_inp2)
    res_out = flag_gems.subtract_(inp1, inp2)
    utils.gems_assert_close(res_out, ref_out, dtype)
    utils.gems_assert_close(inp1, ref_inp1, dtype)
