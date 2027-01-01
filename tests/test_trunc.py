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

# Values that sit exactly on a truncation boundary or are not finite.
SPECIAL_VALUES = [
    -float("inf"),
    -2.5,
    -1.5,
    -1.0,
    -0.5,
    -0.0,
    0.0,
    0.5,
    1.0,
    1.5,
    2.5,
    float("inf"),
    float("nan"),
]


@pytest.mark.trunc
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_trunc(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)

    ref_out = torch.trunc(utils.to_reference(inp))
    res_out = flag_gems.trunc(inp)

    utils.gems_assert_equal(res_out, ref_out)
    assert res_out.shape == ref_out.shape
    assert res_out.dtype == inp.dtype


@pytest.mark.trunc_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_trunc_(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp.clone())

    ref_out = ref_inp.trunc_()
    res_out = flag_gems.trunc_(inp)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.trunc_
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend override coverage"
)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("strided", [False, True])
def test_trunc_inplace_ascend(dtype, strided, caplog):
    max_finite = torch.finfo(dtype).max
    host = torch.tensor(
        SPECIAL_VALUES + [max_finite, -max_finite, min(max_finite, 2.0**23)],
        dtype=dtype,
    ).repeat(4, 1)
    target = host.to(flag_gems.device)
    if strided:
        ref_inp = host[1:, 1::2].T
        inp = target[1:, 1::2].T
    else:
        ref_inp = host[1:, :]
        inp = target[1:, :]
    ref_inp.trunc_()
    pointer, stride, offset = inp.data_ptr(), inp.stride(), inp.storage_offset()

    version = inp._version
    with caplog.at_level("DEBUG", logger=utils.gems_log_logger(flag_gems.trunc_)):
        result = flag_gems.trunc_(inp)

    assert f"{utils.gems_log_prefix(flag_gems.trunc_)} TRUNC_" in caplog.text
    assert result is inp
    assert inp._version == version + 1
    assert (result.data_ptr(), result.stride(), result.storage_offset()) == (
        pointer,
        stride,
        offset,
    )
    utils.gems_assert_equal(target, host, equal_nan=True)
    utils.gems_assert_equal(
        target.cpu().signbit()[host == 0], host.signbit()[host == 0]
    )


@pytest.mark.trunc_
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend override coverage"
)
def test_trunc_inplace_integer_ascend():
    host = torch.tensor([-(2**63), -16777217, 16777217, 2**63 - 1], dtype=torch.int64)
    inp = host.to(flag_gems.device)
    assert flag_gems.trunc_(inp) is inp
    utils.gems_assert_equal(inp, host)


@pytest.mark.trunc_
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend override coverage"
)
@pytest.mark.parametrize("kind", ["leaf", "view", "split", "chunk", "no_grad"])
def test_trunc_inplace_rejects_before_write(kind):
    leaf = torch.tensor(
        [1.25, -2.5, 0.5, -0.25], device=flag_gems.device, requires_grad=True
    )
    root = leaf if kind in ("leaf", "view") else leaf.clone()
    if kind == "no_grad":
        with torch.no_grad():
            x = root[:2]
    elif kind == "chunk":
        x = root.chunk(2)[0]
    elif kind == "split":
        x = root.split(2)[0]
    else:
        x = root if kind == "leaf" else root[:2]
    before = root.detach().cpu()
    version = root._version
    with pytest.raises(RuntimeError):
        flag_gems.trunc_(x)
    assert root._version == version
    utils.gems_assert_equal(root.detach().cpu(), before)


@pytest.mark.trunc_
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend override coverage"
)
def test_trunc_inplace_gradient_ascend():
    leaf = torch.tensor(
        [1.5, -0.75, 0.5, -1.25], device=flag_gems.device, requires_grad=True
    )
    value = leaf.clone()
    view = value[::2]
    assert flag_gems.trunc_(view) is view
    (grad,) = torch.autograd.grad(value.sum(), leaf)
    utils.gems_assert_equal(grad.cpu(), torch.tensor([0.0, 1.0, 0.0, 1.0]))


@pytest.mark.trunc
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend override coverage"
)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("transpose", [False, True])
def test_trunc_separate_storage_ascend(dtype, transpose):
    host = torch.tensor(SPECIAL_VALUES, dtype=dtype).repeat(3, 1)
    x = host.to(flag_gems.device)
    if transpose:
        host, x = host.T, x.T
    version = x._version
    out = flag_gems.trunc(x)
    assert out.data_ptr() != x.data_ptr()
    assert x._version == version
    utils.gems_assert_equal(x.cpu(), host, equal_nan=True)
    expected = host.trunc()
    utils.gems_assert_equal(out.cpu(), expected, equal_nan=True)
    utils.gems_assert_equal(
        out.cpu().signbit()[expected == 0], expected.signbit()[expected == 0]
    )


@pytest.mark.trunc
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_trunc_special_values(dtype):
    """Boundary and non-finite inputs must pass through untouched."""
    inp = torch.tensor(SPECIAL_VALUES, dtype=dtype, device=flag_gems.device)

    ref_out = torch.trunc(utils.to_reference(inp))
    res_out = flag_gems.trunc(inp)

    utils.gems_assert_equal(res_out, ref_out, equal_nan=True)


@pytest.mark.trunc
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_trunc_always_rounds_towards_zero(dtype):
    """The sign of a truncated value never flips, and -0.0 stays negative."""
    inp = torch.tensor([-0.5, -0.0, 0.0, 0.5], dtype=dtype, device=flag_gems.device)

    res_out = flag_gems.trunc(inp)

    assert (res_out == 0).all()
    if flag_gems.vendor_name == "ascend":
        # NPU signbit can report False for a stored negative zero.
        res_out = res_out.cpu()
    # -0.5 -> -0.0, not +0.0: truncation is towards zero, never across it.
    assert torch.signbit(res_out[0]).item()
    assert torch.signbit(res_out[1]).item()
    assert not torch.signbit(res_out[3]).item()


def _integer_trunc_outputs(inp):
    # Ascend aclnnTrunc accepts only floating-point tensors. Keep the
    # integer reference exact, including values outside the FP32 range.
    ascend = flag_gems.vendor_name == "ascend"
    ref_inp = inp.cpu() if ascend else utils.to_reference(inp)
    ref_out = torch.trunc(ref_inp)
    res_out = flag_gems.trunc(inp)
    if ascend:
        assert res_out.device == inp.device
        assert res_out.data_ptr() != inp.data_ptr()
        utils.gems_assert_equal(inp.cpu(), ref_inp)
    return ref_out, res_out


@pytest.mark.trunc
@pytest.mark.parametrize("dtype", utils.ALL_INT_DTYPES)
def test_trunc_integer_input(dtype):
    """Integer inputs are already integral, so they come back unchanged."""
    inp = torch.randint(-100, 100, (32, 17), dtype=dtype, device=flag_gems.device)

    ref_out, res_out = _integer_trunc_outputs(inp)

    assert res_out.dtype == dtype
    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.trunc
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES)
def test_trunc_small_int_input(dtype):
    """int8/uint8 are already integral; the kernel must round-trip them."""
    inp = torch.randint(
        -100, 100, (32, 17), dtype=torch.int32, device=flag_gems.device
    ).to(dtype)

    ref_out, res_out = _integer_trunc_outputs(inp)

    assert res_out.dtype == dtype
    utils.gems_assert_equal(res_out, ref_out)


# float64 values that float32 rounds (just below a whole number, and above 2**24)
# or cannot hold (above its range).
FLOAT64_TRUNC_INPUTS = [
    -1 + 2.0**-30,
    -0.5,
    16777217.0,
    -(2.0**53 + 2.0),
    1e300,
    -1e300,
]


@pytest.mark.trunc
@pytest.mark.skipif(not utils.fp64_is_supported, reason="FP64 is unavailable")
def test_trunc_float64_in_float64():
    """float64 is truncated in its own type, not through float32."""
    inp = torch.tensor(
        FLOAT64_TRUNC_INPUTS, dtype=torch.float64, device=flag_gems.device
    )

    ref_out = torch.trunc(utils.to_reference(inp))
    res_out = flag_gems.trunc(inp)

    assert res_out.dtype == inp.dtype
    utils.gems_assert_equal(res_out, ref_out)
    # -0.5 -> -0.0, not +0.0.
    assert torch.signbit(res_out.cpu()[1]).item()


@pytest.mark.trunc_
@pytest.mark.skipif(not utils.fp64_is_supported, reason="FP64 is unavailable")
def test_trunc__float64_in_float64():
    host = torch.tensor(FLOAT64_TRUNC_INPUTS, dtype=torch.float64)
    inp = host.to(flag_gems.device)

    ref_out = host.trunc_()
    res_out = flag_gems.trunc_(inp)

    assert res_out is inp
    utils.gems_assert_equal(inp, ref_out)
    # -0.5 -> -0.0, not +0.0.
    assert torch.signbit(inp.cpu()[1]).item()


# int64 values clipped to the range of a dtype: its extremes and the first
# integers that float32 does not hold.
INT64_TRUNC_INPUTS = [-(2**63), -(2**24) - 1, -1, 0, 1, 2**24 + 1, 2**63 - 1]


def _integers_outside_float32(dtype):
    info = torch.iinfo(dtype)
    host = torch.tensor(INT64_TRUNC_INPUTS, dtype=torch.int64)
    return host.clamp(info.min, info.max).to(dtype)


@pytest.mark.trunc
@pytest.mark.parametrize("dtype", utils.ALL_INT_DTYPES + utils.BYTE_DTYPES)
def test_trunc_integer_input_outside_float32(dtype):
    """An integer does not pass through float32, which rounds above 2**24."""
    inp = _integers_outside_float32(dtype).to(flag_gems.device)

    ref_out, res_out = _integer_trunc_outputs(inp)

    assert res_out.dtype == dtype
    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.trunc_
@pytest.mark.parametrize("dtype", utils.ALL_INT_DTYPES + utils.BYTE_DTYPES)
def test_trunc__integer_input(dtype):
    host = _integers_outside_float32(dtype)
    inp = host.to(flag_gems.device)

    res_out = flag_gems.trunc_(inp)

    assert res_out is inp
    utils.gems_assert_equal(inp, host)


@pytest.mark.trunc
@pytest.mark.skipif(
    flag_gems.device != "cuda" or not utils.FP8_DTYPES,
    reason="float8 accuracy coverage requires CUDA and PyTorch float8 support",
)
@pytest.mark.parametrize("dtype", utils.FP8_DTYPES)
def test_trunc_float8_byte_path(dtype):
    """ATen trunc is not implemented for float8; verify the uint8 byte pattern."""
    # Seed so the bitwise byte-pattern comparison is deterministic; the fp8
    # cast of the fp32 reference can land on a rounding boundary for a
    # handful of values when drawn at random.
    utils.init_seed(7)
    inp = torch.randn(32, 17, dtype=torch.float32, device=flag_gems.device).to(dtype)

    res_out = flag_gems.trunc(inp)

    assert res_out.dtype == dtype
    # Reference: truncate the dequantized fp32 value, then re-encode as fp8.
    ref_out = torch.trunc(inp.cpu().float()).to(dtype)
    utils.gems_assert_equal(res_out.view(torch.uint8), ref_out.view(torch.uint8))


@pytest.mark.trunc
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_trunc_non_contiguous(dtype):
    """The pointwise kernel has to read strided input correctly."""
    inp = torch.randn(16, 32, dtype=dtype, device=flag_gems.device).transpose(0, 1)
    assert not inp.is_contiguous()

    ref_out = torch.trunc(utils.to_reference(inp))
    res_out = flag_gems.trunc(inp)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.trunc
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_trunc_empty(dtype):
    inp = torch.empty(0, dtype=dtype, device=flag_gems.device)

    ref_out = torch.trunc(utils.to_reference(inp))
    res_out = flag_gems.trunc(inp)

    assert res_out.shape == (0,)
    assert res_out.dtype == dtype
    utils.gems_assert_equal(res_out, ref_out)


# ---------------------------------------------------------------------------
# Extended coverage: value-range grid x shape x dtype, scalar params, broadcast.
# ---------------------------------------------------------------------------

# Five value ranges per the coverage spec, over [-1, 1] plus the dtype edges.
TRUNC_VALUE_RANGES = [
    ("[-1,1]", -1.0, 1.0),
    ("[0,1]", 0.0, 1.0),
    ("[-1,0]", -1.0, 0.0),
    ("[0,max]", 0.0, None),
    ("[min,0]", None, 0.0),
]


def _make_trunc_input(shape, dtype, lo, hi):
    """Build a float tensor in [lo, hi] on the active device (None = dtype edge)."""
    if lo is None or hi is None:
        info = torch.finfo(dtype)
        lo = info.min if lo is None else lo
        hi = info.max if hi is None else hi
    return torch.empty(shape, dtype=dtype, device=flag_gems.device).uniform_(lo, hi)


@pytest.mark.trunc
@pytest.mark.parametrize("rng", TRUNC_VALUE_RANGES, ids=lambda r: r[0])
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_trunc_value_ranges(shape, rng, dtype):
    _, lo, hi = rng
    inp = _make_trunc_input(shape, dtype, lo, hi)

    ref_out = torch.trunc(utils.to_reference(inp))
    res_out = flag_gems.trunc(inp)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.trunc_
@pytest.mark.parametrize("rng", TRUNC_VALUE_RANGES, ids=lambda r: r[0])
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_trunc__value_ranges(shape, rng, dtype):
    _, lo, hi = rng
    inp = _make_trunc_input(shape, dtype, lo, hi)
    ref_inp = utils.to_reference(inp.clone())

    ref_out = ref_inp.trunc_()
    res_out = flag_gems.trunc_(inp)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.trunc
@pytest.mark.parametrize("rng", TRUNC_VALUE_RANGES, ids=lambda r: r[0])
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES)
def test_trunc_value_ranges_byte(shape, rng, dtype):
    # Integer trunc is the identity, but the kernel's fp32 round-trip must not
    # perturb values at the int8/uint8 edges; the grid spans each dtype's own
    # representable range (the float ranges above don't map onto uint8).
    info = torch.iinfo(dtype)
    lo = int(info.min) if rng[1] is None else int(rng[1] * info.max)
    hi = int(info.max) if rng[2] is None else int(rng[2] * info.max)
    lo, hi = max(lo, int(info.min)), min(hi, int(info.max))
    if lo >= hi:
        lo, hi = int(info.min), int(info.max)
    inp = (
        torch.randint(lo, hi + 1, shape, dtype=torch.int32, device="cpu")
        .to(dtype)
        .to(flag_gems.device)
    )

    ref_out, res_out = _integer_trunc_outputs(inp)

    assert res_out.dtype == dtype
    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.trunc
@pytest.mark.parametrize("rng", TRUNC_VALUE_RANGES, ids=lambda r: r[0])
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FP8_DTYPES)
def test_trunc_value_ranges_fp8(shape, rng, dtype):
    # ATen trunc is not implemented for float8; the reference runs through fp32.
    info = torch.finfo(dtype)
    lo = -1.0 if rng[1] is None else rng[1]
    hi = info.max if rng[2] is None else rng[2]
    hi = min(hi, 4.0)  # keep the fp32->fp8 cast lossless
    if lo >= hi:
        lo, hi = -1.0, 1.0
    inp = torch.empty(shape, dtype=torch.float32, device=flag_gems.device).uniform_(
        lo, hi
    )
    if flag_gems.vendor_name == "ascend":
        # The 910B copy kernel cannot cast FP32 to FP8. Keep the random draw
        # and transfer its quantized bytes without converting on the device.
        encoded = inp.cpu().to(dtype).view(torch.uint8)
        inp = encoded.to(inp.device).view(dtype)
        utils.gems_assert_equal(inp.cpu().view(torch.uint8), encoded)
    else:
        inp = inp.to(dtype)

    ref_out = torch.trunc(inp.cpu().float()).to(dtype)
    res_out = flag_gems.trunc(inp)

    utils.gems_assert_equal(res_out.view(torch.uint8), ref_out.view(torch.uint8))


@pytest.mark.trunc
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend", reason="Ascend override coverage"
)
@pytest.mark.parametrize("format_name", ["float8_e4m3fn", "float8_e5m2"])
@pytest.mark.parametrize("step", [1, 2])
def test_trunc_ascend_fp8_encodings(format_name, step):
    # Ascend disables generic FP8 tests, but trunc operates on the raw bytes.
    # Cover every encoding, including negative zero and nonfinite values.
    dtype = getattr(torch, format_name)
    codes = torch.arange(256, dtype=torch.int32).to(torch.uint8)
    host = torch.full((256, step), 0x55, dtype=torch.uint8)
    host[:, 0] = codes
    storage = host.to(flag_gems.device)
    inp = storage[:, 0].view(dtype)
    version = inp._version
    assert inp.device.type == flag_gems.device and inp.stride() == (step,)
    utils.gems_assert_equal(storage.cpu(), host)

    out = flag_gems.trunc(inp)

    assert out.device == inp.device and out.dtype == dtype
    assert out.data_ptr() != inp.data_ptr() and inp._version == version
    utils.gems_assert_equal(storage.cpu(), host)
    expected = torch.trunc(codes.view(dtype).float()).to(dtype).view(torch.uint8)
    utils.gems_assert_equal(out.view(torch.uint8).cpu(), expected)


# Scalar-param sweep: values that exercise the truncation boundary per dtype.
TRUNC_PARAMS = [
    True,
    False,
    0,
    1,
    -1,
    255,
    -255,
    2**15 - 1,
    -(2**15),
    0.0,
    -0.0,
    0.5,
    -0.5,
    1.0,
    -1.0,
    1.5,
    -1.5,
    float("inf"),
    float("-inf"),
    float("nan"),
]


@pytest.mark.trunc
@pytest.mark.parametrize("val", TRUNC_PARAMS)
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_trunc_params(shape, val, dtype):
    inp = torch.full(shape, float(val), dtype=dtype, device=flag_gems.device)

    ref_out = torch.trunc(utils.to_reference(inp))
    res_out = flag_gems.trunc(inp)

    utils.gems_assert_equal(res_out, ref_out, equal_nan=True)


@pytest.mark.trunc
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_trunc_dtype_extremes(dtype):
    """The dtype's own min/max/tiny values must survive the fp32 round-trip."""
    info = torch.finfo(dtype)
    values = [info.min, info.max, info.tiny, -info.tiny, info.smallest_normal]
    inp = torch.tensor(values, dtype=dtype, device=flag_gems.device)

    ref_out = torch.trunc(utils.to_reference(inp))
    res_out = flag_gems.trunc(inp)

    utils.gems_assert_equal(res_out, ref_out)


# Broadcast shapes: stride-0 expanded views against the 4D base.
TRUNC_BROADCAST_CASES = [
    ((16, 128, 64, 60), (60,)),
    ((16, 128, 64, 60), (1, 60)),
    ((16, 128, 64, 60), (1, 1, 64, 60)),
    ((16, 128, 64, 60), (16, 1, 1, 1)),
]


@pytest.mark.trunc
@pytest.mark.parametrize("shapes", TRUNC_BROADCAST_CASES, ids=lambda c: str(c))
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_trunc_broadcast(shapes, dtype):
    # Unary op, so "broadcast" means feeding a stride-0 expanded view.
    shape, other_shape = shapes
    inp = torch.randn(other_shape, dtype=dtype, device=flag_gems.device)
    expanded = inp.expand(shape)

    ref_out = torch.trunc(utils.to_reference(expanded))
    res_out = flag_gems.trunc(expanded)

    utils.gems_assert_equal(res_out, ref_out)
