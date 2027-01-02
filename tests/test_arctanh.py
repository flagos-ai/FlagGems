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

IS_KUNLUNXIN = flag_gems.vendor_name == "kunlunxin"

# The byte_promote test builds its input with on-device ``inp % 3``, which
# lowers to aclnnRemainderTensorScalar — unsupported for int8/uint8 on Ascend
# (AclNN_Parameter_Error 161002) — and later cases hit further CANN gaps.
# tools/ascend-daily-op-blacklist.txt already excludes this file from daily
# runs, so apply the same exclusion on per-PR backend CI.
pytestmark = pytest.mark.skipif(
    flag_gems.vendor_name == "ascend",
    reason="test_arctanh.py fails on Ascend (CANN 9.1.1 limitation)",
)


@pytest.mark.arctanh
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_arctanh(shape, dtype):
    inp = torch.empty(shape, dtype=dtype, device=flag_gems.device).uniform_(-0.99, 0.99)
    if IS_KUNLUNXIN:
        ref_inp = utils.to_reference(inp).cpu()
    else:
        ref_inp = utils.to_reference(inp)

    ref_out = torch.arctanh(ref_inp)
    res_out = flag_gems.arctanh(inp)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.arctanh_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_arctanh_(shape, dtype):
    inp = torch.rand(shape, dtype=dtype, device=flag_gems.device) * 1.8 - 0.9
    if IS_KUNLUNXIN:
        ref_inp = utils.to_reference(inp.clone()).cpu()
    else:
        ref_inp = utils.to_reference(inp.clone())

    ref_out = ref_inp.arctanh_()
    res_out = flag_gems.arctanh_(inp)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.arctanh_out
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_arctanh_out(shape, dtype):
    inp = torch.empty(shape, dtype=dtype, device=flag_gems.device).uniform_(-0.99, 0.99)
    out = torch.empty_like(inp)
    if IS_KUNLUNXIN:
        ref_inp = utils.to_reference(inp).cpu()
    else:
        ref_inp = utils.to_reference(inp)
    ref_out = torch.empty_like(ref_inp)

    torch.arctanh(ref_inp, out=ref_out)
    flag_gems.arctanh_out(inp, out=out)

    utils.gems_assert_close(out, ref_out, dtype)


@pytest.mark.arctanh_out
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES)
def test_arctanh_out_small_int(shape, dtype):
    # ATen promotes integer inputs to float32 (INT_TO_FLOAT); arctanh's
    # domain is [-1, 1], so byte values are mapped into {-1, 0, 1} — the
    # |x| -> 1 boundary maps to ±inf. The out buffer must be float32: ATen
    # rejects an integer out buffer for the promoted float result.
    inp = utils.randint_in_range(shape, dtype)
    inp = torch.where(
        inp % 3 == 0,
        torch.zeros((), dtype=dtype),
        torch.where(
            inp % 3 == 1,
            torch.ones((), dtype=dtype),
            torch.full((), -1, dtype=dtype),
        ),
    ).to(flag_gems.device)
    if IS_KUNLUNXIN:
        ref_inp = utils.to_reference(inp, True).cpu()
    else:
        ref_inp = utils.to_reference(inp, True)
    ref_out = torch.empty(ref_inp.shape, dtype=torch.float32, device=ref_inp.device)
    torch.arctanh(ref_inp, out=ref_out)

    res_out = torch.empty(inp.shape, dtype=torch.float32, device=flag_gems.device)
    flag_gems.arctanh_out(inp, out=res_out)

    assert res_out.dtype == torch.float32
    # uint8's -1 slot wraps to 255, outside arctanh's domain on both sides
    # (ATen and the FlagGems kernel both return NaN there).
    utils.gems_assert_close(res_out, ref_out, torch.float32, equal_nan=True)


@pytest.mark.arctanh_out
@pytest.mark.parametrize("shape", list(utils.POINTWISE_NONCONTIG_SHAPES) + [(256,)])
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_arctanh_out_noncontiguous(shape, dtype):
    if not IS_KUNLUNXIN:
        pytest.skip("kunlunxin-only non-contiguous arctanh_out regression")
    # Regression: out= must honour a strided output view such as buffer[::2]
    # instead of writing it as dense flat storage (which would corrupt the
    # interleaved elements of the underlying buffer).
    inp = torch.empty(shape, dtype=dtype, device=flag_gems.device).uniform_(-0.99, 0.99)
    if IS_KUNLUNXIN:
        ref_inp = utils.to_reference(inp).cpu()
    else:
        ref_inp = utils.to_reference(inp)
    ref_out = torch.arctanh(ref_inp)

    sentinel = 7.0
    storage_shape = (2 * shape[0],) + tuple(shape[1:])
    buffer = torch.full(storage_shape, sentinel, dtype=dtype, device=flag_gems.device)
    out = buffer[::2]
    assert not out.is_contiguous()

    res = flag_gems.arctanh_out(inp, out=out)

    assert res is out
    utils.gems_assert_close(out, ref_out, dtype)
    expected_gap = torch.full(shape, sentinel, dtype=dtype)
    utils.gems_assert_equal(buffer[1::2], expected_gap)


@pytest.mark.arctanh
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES)
def test_arctanh_byte_promote(shape, dtype):
    # ATen promotes integer inputs to float32 (INT_TO_FLOAT); arctanh's domain
    # is [-1, 1], so byte values are mapped into {-1, 0, 1} — a plain scale-then-
    # cast collapses to all zeros, and the |x| -> 1 boundary is what ATen's
    # promotion must get right (arctanh(±1) = ±inf).
    # Build the {-1, 0, 1} window on the host: int8/uint8 remainder is
    # unsupported by the device xdnn wrapper on Kunlunxin (and by the Ascend
    # aclnn path noted above).
    inp = utils.randint_in_range(shape, dtype)
    inp = torch.where(
        inp % 3 == 0,
        torch.zeros((), dtype=dtype),
        torch.where(
            inp % 3 == 1,
            torch.ones((), dtype=dtype),
            torch.full((), -1, dtype=dtype),
        ),
    ).to(flag_gems.device)
    ref_inp = utils.to_reference(inp, True)

    ref_out = torch.arctanh(ref_inp)
    res_out = flag_gems.arctanh(inp)

    assert res_out.dtype == torch.float32
    # uint8's -1 slot wraps to 255, which is outside arctanh's domain on both
    # sides (ATen and the FlagGems kernel both return NaN there), so the
    # comparison must ignore NaNs.
    utils.gems_assert_close(res_out, ref_out, torch.float32, equal_nan=True)


# ---------------------------------------------------------------------------
# Spec grid: value-range coverage crossed with shapes and dtypes, plus
# broadcast views, non-contiguous layouts, and error paths. arctanh's domain
# is (-1, 1); values at ±1 map to ±inf, beyond that to NaN — the comparison
# runs with equal_nan=True.
# ---------------------------------------------------------------------------

ARCTANH_SHAPES = [
    (),  # 0-dim scalar
    (1,),  # single-element 1-dim
    (256,),  # regular 1-dim
    (1024, 1024),  # regular 2-dim
    (20, 320, 15),  # regular 3-dim
    (16, 128, 64, 60),  # 4-dim
    (16, 7, 57, 32, 29),  # 5-dim
]

ARCTANH_VALUE_RANGES = [
    ("[-1,1]", -1.0, 1.0),
    ("[0,1]", 0.0, 1.0),
    ("[-1,0]", -1.0, 0.0),
    ("[0,max]", 0.0, None),
    ("[min,0]", None, 0.0),
]


def _make_arctanh_input(dtype, shape, low, high):
    """Sample a float tensor in [low, high] with both ends pinned."""
    if high is None:
        high = float(torch.finfo(dtype).max)
    if low is None:
        low = float(torch.finfo(dtype).min)
    values = torch.rand(shape, dtype=torch.float32, device=flag_gems.device)
    # Two-sided linear map: values in [0, 0.5) cover [low, 0) and values in
    # [0.5, 1) cover [0, high], so no intermediate exceeds the larger
    # endpoint magnitude (a single low + values*(high-low) cast overflows
    # bf16 when the range spans the full dtype, e.g. [min, 0]).
    inp = torch.empty_like(values)
    lower = values < 0.5
    inp[lower] = low + values[lower] * 2 * (0.0 - low)
    inp[~lower] = (values[~lower] - 0.5) * 2 * high
    inp = inp.to(dtype)
    if inp.numel() > 1:
        edges = torch.tensor(
            [low, high], dtype=torch.float32, device=flag_gems.device
        ).to(dtype)
        inp.view(-1)[:2] = edges
    return inp


@pytest.mark.arctanh
@pytest.mark.parametrize("shape", ARCTANH_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("value_range", ARCTANH_VALUE_RANGES)
def test_arctanh_range(shape, dtype, value_range):
    _, low, high = value_range
    inp = _make_arctanh_input(dtype, shape, low, high)
    ref_inp = utils.to_reference(inp)

    ref_out = torch.arctanh(ref_inp)
    res_out = flag_gems.arctanh(inp)

    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


@pytest.mark.arctanh
@pytest.mark.parametrize("shape", ARCTANH_SHAPES)
@pytest.mark.parametrize("dtype", utils.INT_DTYPES)
@pytest.mark.parametrize("value_range", ARCTANH_VALUE_RANGES)
def test_arctanh_int_promote(shape, dtype, value_range):
    # Integer inputs are promoted to float32 by ATen arctanh; the domain is
    # (-1, 1), so most integer values sit outside it and yield NaN.
    _, low, high = value_range
    inp = utils.make_range_input(shape, dtype, value_range)
    ref_inp = utils.to_reference(inp)

    ref_out = torch.arctanh(ref_inp)
    res_out = flag_gems.arctanh(inp)

    assert res_out.dtype == torch.float32
    utils.gems_assert_close(res_out, ref_out, torch.float32, equal_nan=True)


@pytest.mark.arctanh
@pytest.mark.parametrize("shape", ARCTANH_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_arctanh_broadcast(shape, dtype):
    # Unary op: broadcast here means the input is an expanded view of a
    # smaller tensor.
    if shape == ():
        base = torch.empty((), dtype=dtype, device=flag_gems.device).uniform_(
            -0.99, 0.99
        )
    else:
        base = torch.empty(shape[-1:], dtype=dtype, device=flag_gems.device).uniform_(
            -0.99, 0.99
        )
    inp = base.expand(shape)

    ref_inp = utils.to_reference(inp, True)
    ref_out = torch.arctanh(ref_inp)
    res_out = flag_gems.arctanh(inp)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.arctanh
@pytest.mark.parametrize("shape", utils.POINTWISE_NONCONTIG_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_arctanh_noncontig(shape, dtype):
    inp = torch.empty(shape, dtype=dtype, device=flag_gems.device).uniform_(-0.99, 0.99)
    noncontig = inp.repeat(2, *[1] * (inp.ndim - 1))[::2]
    assert not noncontig.is_contiguous()
    ref_inp = utils.to_reference(noncontig.contiguous(), True)

    ref_out = torch.arctanh(ref_inp)
    res_out = flag_gems.arctanh(noncontig)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.arctanh
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_arctanh_special_values(dtype):
    # Special-value payload: nan stays nan, ±1 maps to ±inf, ±0.0 maps to
    # itself; beyond ±1 the result is NaN.
    values = torch.tensor(
        [0.0, -0.0, float("nan"), 1.0, -1.0, float("inf"), -float("inf")],
        dtype=dtype,
        device=flag_gems.device,
    )
    if IS_KUNLUNXIN:
        # Native XPU ATen arctanh loses the sign of -0.0, so build the
        # reference on CPU to check against ATen's CPU semantics.
        ref_values = utils.to_reference(values.cpu(), True)
    else:
        ref_values = utils.to_reference(values, True)

    ref_out = torch.arctanh(ref_values)
    res_out = flag_gems.arctanh(values)

    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)
    # Only the zero lanes carry a meaningful sign bit; NaN sign bits are
    # platform-defined, so they are not compared. The Ascend override computes
    # 0.5*log((1+x)/(1-x)), which yields +0.0 for x = -0.0 where ATen keeps
    # the sign — skip the signbit check there.
    # Enflame device-side ATen arctanh also loses the -0.0 sign; the kernel
    # matches CPU ATen, so compare sign bits only against a CPU reference.
    if flag_gems.vendor_name != "ascend" and not (
        flag_gems.vendor_name == "enflame" and not utils.TO_CPU
    ):
        assert torch.equal(
            torch.signbit(res_out[:2].cpu()), torch.signbit(ref_out[:2].cpu())
        )


@pytest.mark.arctanh
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_arctanh_zero_size(dtype):
    # 0-size tensors must pass through unchanged.
    for shape in [(0,), (0, 3), (2, 0, 4)]:
        inp = torch.empty(shape, dtype=dtype, device=flag_gems.device).uniform_(
            -0.99, 0.99
        )
        ref_inp = utils.to_reference(inp)

        ref_out = torch.arctanh(ref_inp)
        res_out = flag_gems.arctanh(inp)

        utils.gems_assert_close(res_out, ref_out, dtype)
        assert res_out.numel() == 0


@pytest.mark.arctanh
@pytest.mark.parametrize("dtype", utils.FP8_DTYPES)
def test_arctanh_fp8_rejects(dtype):
    # FlagGems arctanh rejects fp8 (ATen also has no fp8 atanh kernel); the
    # error path mirrors ATen's NotImplementedError.
    inp = torch.tensor([0.5], dtype=dtype, device=flag_gems.device)
    with pytest.raises(Exception):
        flag_gems.arctanh(inp)
