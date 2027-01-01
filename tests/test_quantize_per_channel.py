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

# quantize_per_channel expects a Float (float32) input -- float16/bfloat16 are
# rejected by PyTorch, so we parametrize over the *quantized* output dtypes
# (quint8 / qint8 / qint32) rather than utils.FLOAT_DTYPES and keep the input
# dtype fixed at float32, plus over the channel `axis`.
QUANT_DTYPES = [torch.quint8, torch.qint8, torch.qint32]

# The float-zero-point scheme keeps its zero-points in float32. Native PyTorch
# only accepts a float zero-point *inside the integer range of the target
# dtype*, so quint8 requires [0, 255) and qint8 [-128, 127).
FLOAT_QPARAM_DTYPES = [torch.quint8, torch.qint8]

# Shapes spanning 2D / 3D / 4D / 5D with a couple of large reduction-like dims.
QUANT_SHAPES = (
    [(2, 19, 7)]
    if utils.QUICK_MODE
    else [
        (8, 16),
        (2, 3, 4),
        (64, 128),
        (1024, 1024),
        (16, 128, 64),
        (16, 7, 57, 32),
    ]
)


def _pow2_scales(n_channels, device=flag_gems.device):
    """Per-channel scales that are exact powers of two.

    Power-of-two scales give an exact FP32 reciprocal. This isolates rounding
    and zero-point ordering from reciprocal approximation errors.
    """
    exponents = torch.randint(-3, 4, (n_channels,), device=device)
    # quantize_per_channel takes double scales; build them through the host so
    # the conversion is exact even where a device fp64 cast is unavailable.
    return torch.pow(2.0, exponents.cpu().to(torch.float64)).to(device)


def _make_inputs(shape, axis, device=flag_gems.device, pow2_scales=False):
    """Build float32 input plus matching per-channel scales/zero_points."""
    inp = torch.randn(shape, dtype=torch.float32, device=device) * 10.0
    n_channels = shape[axis]
    if pow2_scales:
        scales = _pow2_scales(n_channels, device)
    else:
        scales = (
            (torch.rand(n_channels, device="cpu") * 0.5 + 0.01)
            .to(torch.float64)
            .to(device)
        )
    # Keep zero_points within the valid range of every quantized dtype so the
    # same parametrization covers quint8 / qint8 / qint32. quantize_per_channel
    # takes int64 zero points.
    zero_points = torch.randint(0, 50, (n_channels,), device=device, dtype=torch.int64)
    return inp, scales, zero_points


def _make_float_zero_points(n_channels, dtype, device=flag_gems.device):
    """Float zero-points inside ``dtype``'s integer range.

    ``per_channel_affine_float_qparams`` still requires the zero-point to lie
    within the quantized dtype's range (ATen checks it in the kernel), so
    quint8 needs a non-negative value and qint8 a signed one.
    """
    if dtype == torch.quint8:
        return torch.rand(n_channels, device=device)
    return (torch.rand(n_channels, device=device) - 0.5) * 200.0


def _assert_quantized_identical(res, ref):
    """Compare two per-channel quantized tensors exactly.

    The scale/zero_point/axis are exact parameters and ``int_repr`` is the
    stored integer payload, so both are compared bit-for-bit:

    * ``float32`` rounding of qint32 payloads is lossy -- 16777217.0f is
      16777216.0f -- and ``atol=1`` would also hide a genuine one-bin
      quantization difference at large magnitudes. Comparing the integer
      tensors directly avoids both problems.
    * ``q_per_channel_zero_points`` is compared including its dtype, which is
      how ``per_channel_affine`` (int64) and
      ``per_channel_affine_float_qparams`` (float32) are told apart.
    """
    assert res.dtype == ref.dtype, f"dtype mismatch: {res.dtype} vs {ref.dtype}"
    assert (
        res.qscheme() == ref.qscheme()
    ), f"qscheme mismatch: {res.qscheme()} vs {ref.qscheme()}"
    assert res.q_per_channel_axis() == ref.q_per_channel_axis(), "axis mismatch"
    utils.gems_assert_equal(res.q_per_channel_scales(), ref.q_per_channel_scales())
    res_zp = res.q_per_channel_zero_points()
    ref_zp = ref.q_per_channel_zero_points()
    assert (
        res_zp.dtype == ref_zp.dtype
    ), f"zero_point dtype mismatch: {res_zp.dtype} vs {ref_zp.dtype}"
    utils.gems_assert_equal(res_zp, ref_zp)
    # int_repr is uint8/int8/int32; compare the integers themselves.
    utils.gems_assert_equal(res.int_repr(), ref.int_repr())


def _reference(inp, scales, zero_points, axis, dtype):
    """Reference quantized tensor, on the device selected by ``--ref``."""
    if (
        utils.TO_CPU
        and flag_gems.vendor_name == "nvidia"
        and not zero_points.is_floating_point()
    ):
        # PyTorch 2.13 CPU adds the integer zero point before rounding.
        # Model CUDA's round-to-even first, including odd offsets at ties.
        shape = [1] * inp.ndim
        shape[axis] = -1
        scales = scales.cpu().double()
        zero_points = zero_points.cpu().long()
        scaled = inp.cpu() * scales.float().reciprocal().reshape(shape)
        shifted = scaled.round().double() + zero_points.reshape(shape)
        storage = {
            torch.qint8: torch.int8,
            torch.quint8: torch.uint8,
            torch.qint32: torch.int32,
        }[dtype]
        info = torch.iinfo(storage)
        payload = shifted.clamp(info.min, info.max).to(storage)
        return torch._make_per_channel_quantized_tensor(
            payload, scales, zero_points, axis
        )
    if flag_gems.vendor_name == "iluvatar":
        # The device per-channel quantizer returns zero qparams (and therefore
        # saturated payloads) for both fp32 and fp64 scale vectors on this
        # build; the CPU implementation is correct, so use it as the oracle.
        return torch.quantize_per_channel(
            inp.cpu(), scales.cpu(), zero_points.cpu(), axis, dtype
        )
    return torch.quantize_per_channel(
        utils.to_reference(inp),
        utils.to_reference(scales),
        utils.to_reference(zero_points),
        axis,
        dtype,
    )


@pytest.mark.skipif(
    flag_gems.vendor_name == "enflame",
    reason="quantized tensor creation not supported on this device",
)
@pytest.mark.quantize_per_channel
@pytest.mark.parametrize("shape", QUANT_SHAPES)
@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("dtype", QUANT_DTYPES)
def test_quantize_per_channel(shape, axis, dtype):
    if axis >= len(shape):
        pytest.skip(f"axis {axis} out of range for {len(shape)}-d shape")
    # Power-of-two scales keep the comparison exact even under --ref=cpu.
    inp, scales, zero_points = _make_inputs(shape, axis, pow2_scales=True)

    ref_out = _reference(inp, scales, zero_points, axis, dtype)
    res_out = flag_gems.quantize_per_channel(inp, scales, zero_points, axis, dtype)

    _assert_quantized_identical(res_out, ref_out)


@pytest.mark.skipif(
    flag_gems.vendor_name == "enflame",
    reason="quantized tensor creation not supported on this device",
)
@pytest.mark.quantize_per_channel
@pytest.mark.parametrize("shape", QUANT_SHAPES)
@pytest.mark.parametrize("dtype", QUANT_DTYPES)
def test_quantize_per_channel_last_axis(shape, dtype):
    """Exercise the last (innermost) channel axis specifically."""
    axis = len(shape) - 1
    inp, scales, zero_points = _make_inputs(shape, axis, pow2_scales=True)

    ref_out = _reference(inp, scales, zero_points, axis, dtype)
    res_out = flag_gems.quantize_per_channel(inp, scales, zero_points, axis, dtype)

    _assert_quantized_identical(res_out, ref_out)


@pytest.mark.skipif(
    flag_gems.vendor_name == "enflame",
    reason="quantized tensor creation not supported on this device",
)
@pytest.mark.quantize_per_channel
@pytest.mark.parametrize("dtype", QUANT_DTYPES)
def test_quantize_per_channel_extremes(dtype):
    """Inputs that exercise clamping: very large, very small, zeros, and inf."""
    # 4 channels x 32 spatial elements per channel
    shape = (4, 32)
    axis = 1
    n_channels = shape[axis]
    scales = torch.full((n_channels,), 0.1, device=flag_gems.device)
    zero_points = torch.zeros(n_channels, device=flag_gems.device, dtype=torch.int32)

    base = torch.randn(shape, dtype=torch.float32, device=flag_gems.device)
    cases = {
        "zeros": torch.zeros(shape, dtype=torch.float32, device=flag_gems.device),
        "large": torch.full(shape, 1e4, dtype=torch.float32, device=flag_gems.device),
        "neg_large": torch.full(
            shape, -1e4, dtype=torch.float32, device=flag_gems.device
        ),
        "with_inf": torch.where(base > 0, base, torch.full_like(base, float("inf"))),
    }

    for name, inp in cases.items():
        ref_out = _reference(inp, scales, zero_points, axis, dtype)
        res_out = flag_gems.quantize_per_channel(inp, scales, zero_points, axis, dtype)
        _assert_quantized_identical(res_out, ref_out)


@pytest.mark.skipif(
    flag_gems.vendor_name == "enflame",
    reason="quantized tensor creation not supported on this device",
)
@pytest.mark.quantize_per_channel
@pytest.mark.parametrize("dtype", QUANT_DTYPES)
@pytest.mark.parametrize(
    "zero_point", [0, 9] if flag_gems.vendor_name == "nvidia" else [0]
)
def test_quantize_per_channel_tie_cases(dtype, zero_point):
    """Explicit +/- half-way values must round half-to-even, like PyTorch.

    With a unit scale the input *is* the pre-rounding value, so each listed
    input lands exactly on a ``.5`` boundary and the expected integer is the
    even neighbour (``nearbyint`` semantics): 0.5 -> 0, 1.5 -> 2, 2.5 -> 2,
    -0.5 -> 0, -1.5 -> -2, -2.5 -> -2.
    """
    values = [-7.5, -4.5, -3.5, -2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 3.5, 6.5, 7.5]
    inp = torch.tensor(values, dtype=torch.float32, device=flag_gems.device).reshape(
        1, len(values)
    )
    n_channels = len(values)
    scales = torch.ones(n_channels, dtype=torch.float64).to(flag_gems.device)
    zero_points = torch.full(
        (n_channels,), zero_point, device=flag_gems.device, dtype=torch.int64
    )

    ref_out = _reference(inp, scales, zero_points, 1, dtype)
    res_out = flag_gems.quantize_per_channel(inp, scales, zero_points, 1, dtype)

    _assert_quantized_identical(res_out, ref_out)

    # The expected half-to-even payload, independent of the reference.
    expected = [round(v) + zero_point for v in values]
    observed = res_out.int_repr().flatten().tolist()
    for value, want, got in zip(values, expected, observed):
        if dtype == torch.quint8 and want < 0:
            # Clamped into quint8's [0, 255] range.
            want = 0
        assert got == want, f"{value} rounded to {got}, expected {want} (half-to-even)"


@pytest.mark.skipif(
    flag_gems.vendor_name == "enflame",
    reason="quantized tensor creation not supported on this device",
)
@pytest.mark.quantize_per_channel
@pytest.mark.parametrize("shape", QUANT_SHAPES)
@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("dtype", QUANT_DTYPES)
def test_quantize_per_channel_round_trip(shape, axis, dtype):
    """dequantize(quantize(x)) should match torch for the round-trip values."""
    if axis >= len(shape):
        pytest.skip(f"axis {axis} out of range for {len(shape)}-d shape")
    inp, scales, zero_points = _make_inputs(shape, axis, pow2_scales=True)

    res_q = flag_gems.quantize_per_channel(inp, scales, zero_points, axis, dtype)
    ref_q = _reference(inp, scales, zero_points, axis, dtype)

    # `dequantize()` outside the GEMS call so it goes through torch's native
    # per-channel dequantize (the GEMS dequantize op only supports per-tensor).
    if flag_gems.vendor_name == "iluvatar":
        # The device per-channel dequantizer reads its fp64 scales as zero on
        # this build, so dequantize both sides on the host from the (matching)
        # integer payloads and qparams.
        def _dequantize_host(q):
            ints = q.int_repr().cpu().float()
            scales = q.q_per_channel_scales().cpu().float()
            zps = q.q_per_channel_zero_points().cpu().float()
            shape = [1] * ints.dim()
            shape[q.q_per_channel_axis()] = q.q_per_channel_scales().numel()
            return (ints - zps.reshape(shape)) * scales.reshape(shape)

        res_out = _dequantize_host(res_q)
        ref_out = _dequantize_host(ref_q)
        # One element in a large random draw can land exactly on a .5 boundary,
        # where this build's fp32 device quotient and the CPU reference's fp64
        # quotient legitimately pick adjacent levels (the same one-level
        # allowance the int_repr comparison documents). Size the absolute
        # tolerance to exactly one quantization level.
        round_trip_atol = float(res_q.q_per_channel_scales().cpu().float().max())
    else:
        res_out = res_q.dequantize()
        ref_out = ref_q.dequantize()
        round_trip_atol = 1e-4

    utils.gems_assert_close(res_out, ref_out, dtype=torch.float32, atol=round_trip_atol)


# ---------------------------------------------------------------------------
# per_channel_affine_float_qparams
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    flag_gems.vendor_name == "enflame",
    reason="quantized tensor creation not supported on this device",
)
@pytest.mark.quantize_per_channel
@pytest.mark.parametrize("shape", QUANT_SHAPES)
@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("dtype", FLOAT_QPARAM_DTYPES)
def test_quantize_per_channel_float_zero_points(shape, axis, dtype):
    """A floating-point zero_points must select the float-qparams scheme.

    That scheme stores both scales and zero-points as float32, reports
    ``torch.per_channel_affine_float_qparams``, and rounds
    ``x * (1/scale) + zero_point`` before clamping -- a different formula from
    the integer scheme, which rounds ``x / scale`` and then adds the
    zero-point.
    """
    if axis >= len(shape):
        pytest.skip(f"axis {axis} out of range for {len(shape)}-d shape")
    inp, scales, _ = _make_inputs(shape, axis, pow2_scales=True)
    zero_points = _make_float_zero_points(shape[axis], dtype)

    ref_out = _reference(inp, scales, zero_points, axis, dtype)
    res_out = flag_gems.quantize_per_channel(inp, scales, zero_points, axis, dtype)

    assert (
        res_out.qscheme() == torch.per_channel_affine_float_qparams
    ), f"expected float qparams, got {res_out.qscheme()}"
    _assert_quantized_identical(res_out, ref_out)


@pytest.mark.skipif(
    flag_gems.vendor_name == "enflame",
    reason="quantized tensor creation not supported on this device",
)
@pytest.mark.quantize_per_channel
@pytest.mark.parametrize("dtype", FLOAT_QPARAM_DTYPES)
def test_quantize_per_channel_float_zero_points_tie_cases(dtype):
    """Ties in the float-qparams formula round half-to-even.

    The native kernel adds the zero-point *before* rounding, so a zero-point
    that itself sits on a ``.5`` boundary -- and an ``x / scale`` landing on one
    -- must both fall to the even neighbour. Unit scale keeps ``x / scale``
    exact, so the pre-rounding value is ``x + zero_point``.
    """
    values = [-3.5, -2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 3.5]
    inp = torch.tensor(values, dtype=torch.float32, device=flag_gems.device).reshape(
        1, len(values)
    )
    n_channels = len(values)
    scales = torch.ones(n_channels, device=flag_gems.device)
    zero_points = torch.full((n_channels,), 0.5, device=flag_gems.device)

    ref_out = _reference(inp, scales, zero_points, 1, dtype)
    res_out = flag_gems.quantize_per_channel(inp, scales, zero_points, 1, dtype)

    _assert_quantized_identical(res_out, ref_out)


@pytest.mark.quantize_per_channel
@pytest.mark.parametrize("dtype", FLOAT_QPARAM_DTYPES)
def test_quantize_per_channel_float_zero_points_qscheme_differs(dtype):
    """The same scales with integer vs float zero-points give different results.

    Guards against the float path being silently collapsed into the integer
    one (the two schemes round different expressions).
    """
    shape = (4, 64)
    axis = 1
    inp = torch.randn(shape, dtype=torch.float32, device=flag_gems.device) * 10.0
    scales = torch.full((shape[axis],), 0.1, device=flag_gems.device)

    float_zp = torch.full((shape[axis],), 0.9, device=flag_gems.device)
    int_zp = torch.full((shape[axis],), 1, device=flag_gems.device, dtype=torch.int32)

    float_out = flag_gems.quantize_per_channel(inp, scales, float_zp, axis, dtype)
    int_out = flag_gems.quantize_per_channel(inp, scales, int_zp, axis, dtype)

    assert float_out.qscheme() == torch.per_channel_affine_float_qparams
    assert int_out.qscheme() == torch.per_channel_affine
    assert not torch.equal(float_out.int_repr(), int_out.int_repr())


# ---------------------------------------------------------------------------
# out= overload
# ---------------------------------------------------------------------------


def _empty_per_channel_quantized(shape, scales, zero_points, axis, dtype):
    """Allocate an uninitialised per-channel quantized tensor."""
    return torch.ops.aten._empty_per_channel_affine_quantized(
        list(shape),
        scales=scales.clone(),
        zero_points=zero_points.clone(),
        axis=axis,
        dtype=dtype,
        device=scales.device,
    )


@pytest.mark.quantize_per_channel_out
@pytest.mark.parametrize("shape", QUANT_SHAPES)
@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("dtype", QUANT_DTYPES)
def test_quantize_per_channel_out(shape, axis, dtype):
    if axis >= len(shape):
        pytest.skip(f"axis {axis} out of range for {len(shape)}-d shape")
    inp, scales, zero_points = _make_inputs(shape, axis, pow2_scales=True)

    ref_out = _reference(inp, scales, zero_points, axis, dtype)

    # Freshly allocated ``out`` with deliberately wrong qparams: the native out=
    # overwrites the destination's integer storage *and* adopts the new
    # scale/zero_point/axis, so the stale values must not survive.
    stale_scales = scales.double() * 7.0
    stale_zps = torch.full((shape[axis],), 3, device=inp.device, dtype=torch.int64)
    out_tensor = _empty_per_channel_quantized(
        shape, stale_scales, stale_zps, axis, dtype
    )
    res_r = flag_gems.quantize_per_channel_out(
        inp, scales, zero_points, axis, dtype, out=out_tensor
    )

    assert res_r is out_tensor, "out= must return the same object"
    _assert_quantized_identical(res_r, ref_out)


@pytest.mark.quantize_per_channel_out
@pytest.mark.parametrize("dtype", QUANT_DTYPES)
def test_quantize_per_channel_out_matches_aten_out(dtype):
    """The out= overload must agree with ``torch.ops.aten.quantize_per_channel.out``.

    Runs both overloads on identically-initialised out tensors and compares the
    payload, the returned object identity, and the adopted qparams.
    """
    shape = (8, 32)
    axis = 0
    inp, scales, zero_points = _make_inputs(shape, axis, pow2_scales=True)

    gems_out = _empty_per_channel_quantized(
        shape, scales.double(), zero_points.long(), axis, dtype
    )
    res_r = flag_gems.quantize_per_channel_out(
        inp, scales, zero_points, axis, dtype, out=gems_out
    )
    if flag_gems.vendor_name == "iluvatar":
        # Iluvatar's aten::quantize_per_channel.out produces zero scales and
        # saturated payloads; evaluate the ATen out= overload on the CPU and
        # compare the payloads/qparams on the host.
        cpu_scales = scales.cpu()
        cpu_zps = zero_points.cpu()
        aten_out_cpu = _empty_per_channel_quantized(
            shape, cpu_scales.double(), cpu_zps.long(), axis, dtype
        )
        ref_r = torch.ops.aten.quantize_per_channel.out(
            inp.cpu(), cpu_scales, cpu_zps, axis, dtype, out=aten_out_cpu
        )
        assert res_r is gems_out
        assert ref_r is aten_out_cpu
        utils.gems_assert_equal(res_r.int_repr(), ref_r.int_repr())
        utils.gems_assert_equal(
            res_r.q_per_channel_scales(), ref_r.q_per_channel_scales()
        )
        utils.gems_assert_equal(
            res_r.q_per_channel_zero_points(), ref_r.q_per_channel_zero_points()
        )
        assert res_r.q_per_channel_axis() == ref_r.q_per_channel_axis()
        assert res_r.qscheme() == ref_r.qscheme()
        return

    aten_out = _empty_per_channel_quantized(
        shape, scales.double(), zero_points.long(), axis, dtype
    )
    ref_r = torch.ops.aten.quantize_per_channel.out(
        inp, scales, zero_points, axis, dtype, out=aten_out
    )

    assert res_r is gems_out
    assert ref_r is aten_out
    assert torch.equal(res_r.int_repr(), ref_r.int_repr())
    assert torch.equal(res_r.q_per_channel_scales(), ref_r.q_per_channel_scales())
    assert torch.equal(
        res_r.q_per_channel_zero_points(), ref_r.q_per_channel_zero_points()
    )
    assert res_r.q_per_channel_axis() == ref_r.q_per_channel_axis()
    assert res_r.qscheme() == ref_r.qscheme()


@pytest.mark.quantize_per_channel_out
def test_quantize_per_channel_out_rejects_wrong_dtype():
    """An ``out`` of the wrong quantized dtype fails like native ``out=``."""
    shape = (4, 8)
    axis = 0
    inp, scales, zero_points = _make_inputs(shape, axis)
    out_tensor = _empty_per_channel_quantized(
        shape, scales.double(), zero_points.long(), axis, torch.qint8
    )

    with pytest.raises(RuntimeError, match="Expected out tensor to have dtype"):
        flag_gems.quantize_per_channel_out(
            inp, scales, zero_points, axis, torch.quint8, out=out_tensor
        )


@pytest.mark.quantize_per_channel_out
def test_quantize_per_channel_out_noncontiguous():
    """A strided ``out`` view is written through its own layout."""
    shape = (4, 12)
    axis = 0
    inp, scales, zero_points = _make_inputs(shape, axis, pow2_scales=True)

    big = _empty_per_channel_quantized(
        (4, 24), scales.double(), zero_points.long(), axis, torch.quint8
    )
    view = big[:, ::2]
    assert not view.is_contiguous()

    ref_out = _reference(inp, scales, zero_points, axis, torch.quint8)
    res_r = flag_gems.quantize_per_channel_out(
        inp, scales, zero_points, axis, torch.quint8, out=view
    )
    assert res_r is view
    utils.gems_assert_equal(res_r.int_repr(), ref_out.int_repr())


# ---------------------------------------------------------------------------
# input-contract validation
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    flag_gems.vendor_name == "enflame",
    reason="GCU400: Quantizedgcu backend unavailable; fp64 device tensors unsupported",
)
@pytest.mark.quantize_per_channel
def test_quantize_per_channel_rejects_non_float_input():
    """Native per-channel quantization only accepts float32."""
    inp = torch.randn(4, 8, dtype=torch.float16, device=flag_gems.device)
    scales = torch.rand(4, dtype=torch.float64, device=flag_gems.device) + 0.1
    zero_points = torch.zeros(4, dtype=torch.int64, device=flag_gems.device)

    with pytest.raises(RuntimeError, match="expects a Float Tensor, got Half"):
        flag_gems.quantize_per_channel(inp, scales, zero_points, 0, torch.quint8)


@pytest.mark.skipif(
    flag_gems.vendor_name == "enflame",
    reason="GCU400: Quantizedgcu backend unavailable; fp64 device tensors unsupported",
)
@pytest.mark.quantize_per_channel
def test_quantize_per_channel_rejects_float_zero_point_non_float_input():
    """The float-qparams quantizer phrases its dtype check differently."""
    inp = torch.randn(4, 8, dtype=torch.float16, device=flag_gems.device)
    scales = torch.rand(4, dtype=torch.float64, device=flag_gems.device) + 0.1
    zero_points = torch.rand(4, device=flag_gems.device)

    with pytest.raises(RuntimeError, match="Quantize only works on Float Tensor"):
        flag_gems.quantize_per_channel(inp, scales, zero_points, 0, torch.quint8)


@pytest.mark.skipif(
    flag_gems.vendor_name == "enflame",
    reason="GCU400: Quantizedgcu backend unavailable; fp64 device tensors unsupported",
)
@pytest.mark.quantize_per_channel
@pytest.mark.parametrize("axis", [-1, 2, 5])
def test_quantize_per_channel_rejects_bad_axis(axis):
    """Out-of-range (including negative) axes are rejected, as ATen does."""
    inp = torch.randn(4, 8, device=flag_gems.device)
    scales = torch.rand(4, dtype=torch.float64, device=flag_gems.device) + 0.1
    zero_points = torch.zeros(4, dtype=torch.int64, device=flag_gems.device)

    with pytest.raises(RuntimeError, match="Channel axis out of range"):
        flag_gems.quantize_per_channel(inp, scales, zero_points, axis, torch.quint8)


@pytest.mark.skipif(
    flag_gems.vendor_name == "enflame",
    reason="GCU400: Quantizedgcu backend unavailable; fp64 device tensors unsupported",
)
@pytest.mark.quantize_per_channel
@pytest.mark.parametrize("param", ["scales", "zero_points"])
def test_quantize_per_channel_rejects_cpu_qparams(param):
    """A CPU qparam tensor raises instead of being silently transferred.

    Native's argument checker rejects the mismatch before any semantic
    validation, so a CPU scales tensor must win over other input errors too
    (here: over a bad axis), exactly as it does on native.
    """
    inp = torch.randn(4, 8, device=flag_gems.device)
    scales = torch.rand(4, dtype=torch.float64, device=flag_gems.device) + 0.1
    zero_points = torch.zeros(4, dtype=torch.int64, device=flag_gems.device)
    params = {"scales": scales, "zero_points": zero_points}
    params[param] = params[param].to("cpu")

    with pytest.raises(RuntimeError, match=f"but got {param} is on cpu"):
        flag_gems.quantize_per_channel(inp, **params, axis=0, dtype=torch.quint8)

    # Device mismatch also takes precedence over a bad length, as on native;
    # with both qparams misplaced, scales (the first argument) is reported.
    short_cpu = torch.rand(3, dtype=torch.float64, device="cpu") + 0.1
    bad = short_cpu if param == "scales" else scales.to("cpu")
    other = zero_points if param == "scales" else short_cpu.to(torch.int64)
    with pytest.raises(RuntimeError, match="is on cpu"):
        flag_gems.quantize_per_channel(inp, bad, other, 0, torch.quint8)


@pytest.mark.skipif(
    flag_gems.vendor_name == "enflame",
    reason="GCU400: Quantizedgcu backend unavailable; fp64 device tensors unsupported",
)
@pytest.mark.quantize_per_channel
def test_quantize_per_channel_rejects_multi_dim_qparams():
    """scales/zero_points must be 1-D vectors."""
    inp = torch.randn(4, 8, device=flag_gems.device)
    scales_2d = torch.rand(1, 4, dtype=torch.float64, device=flag_gems.device) + 0.1
    zero_points = torch.zeros(4, dtype=torch.int64, device=flag_gems.device)

    with pytest.raises(RuntimeError, match="scale tensor must have dimension 1"):
        flag_gems.quantize_per_channel(inp, scales_2d, zero_points, 0, torch.quint8)

    scales = torch.rand(4, dtype=torch.float64, device=flag_gems.device) + 0.1
    zero_points_2d = torch.zeros(1, 4, dtype=torch.int64, device=flag_gems.device)
    with pytest.raises(RuntimeError, match="zero_points tensor must have dimension 1"):
        flag_gems.quantize_per_channel(inp, scales, zero_points_2d, 0, torch.quint8)


@pytest.mark.skipif(
    flag_gems.vendor_name == "enflame",
    reason="GCU400: Quantizedgcu backend unavailable; fp64 device tensors unsupported",
)
@pytest.mark.quantize_per_channel
def test_quantize_per_channel_rejects_short_qparams():
    """Short qparam vectors are rejected before the kernel reads past the end.

    The kernel indexes ``scales``/``zero_points`` by channel, so a vector
    shorter than ``input.size(axis)`` used to load out of bounds.
    """
    inp = torch.randn(4, 8, device=flag_gems.device)
    scales = torch.rand(4, dtype=torch.float64, device=flag_gems.device) + 0.1
    zero_points = torch.zeros(4, dtype=torch.int64, device=flag_gems.device)

    # A zero_points vector of a *different* length is caught by the
    # parameter-dimension check first, which is the order ATen applies them in
    # (``checkPerChannelParamDims`` runs before per-channel sizing).
    with pytest.raises(
        RuntimeError, match="number of elements in scales and zero_points must match"
    ):
        flag_gems.quantize_per_channel(
            inp,
            scales,
            torch.zeros(2, dtype=torch.int64, device=flag_gems.device),
            0,
            torch.quint8,
        )

    # Equal-length vectors that are both too short trip the per-channel length
    # check, and are the case that used to read past the end of the qparams.
    with pytest.raises(RuntimeError, match="length of scales must equal to channel"):
        flag_gems.quantize_per_channel(
            inp, scales[:3], zero_points[:3], 0, torch.quint8
        )


@pytest.mark.quantize_per_channel
def test_quantize_per_channel_rejects_integer_scales():
    """Scales must be floating point."""
    inp = torch.randn(4, 8, device=flag_gems.device)
    scales = torch.full((4,), 1, device=flag_gems.device, dtype=torch.int64)
    zero_points = torch.zeros(4, dtype=torch.int64, device=flag_gems.device)

    with pytest.raises(RuntimeError, match="scale tensor must be floating point"):
        flag_gems.quantize_per_channel(inp, scales, zero_points, 0, torch.quint8)


@pytest.mark.skipif(
    flag_gems.vendor_name == "enflame",
    reason="GCU400: Quantizedgcu backend unavailable; fp64 device tensors unsupported",
)
@pytest.mark.quantize_per_channel
def test_quantize_per_channel_rejects_unsupported_dtype():
    """Only quint8/qint8/qint32 have a per-channel implementation."""
    inp = torch.randn(4, 8, device=flag_gems.device)
    scales = torch.rand(4, dtype=torch.float64, device=flag_gems.device) + 0.1
    zero_points = torch.zeros(4, dtype=torch.int64, device=flag_gems.device)

    with pytest.raises(NotImplementedError, match="not implemented for"):
        flag_gems.quantize_per_channel(inp, scales, zero_points, 0, torch.quint4x2)


@pytest.mark.skipif(
    flag_gems.vendor_name == "enflame",
    reason="GCU400: Quantizedgcu backend unavailable; fp64 device tensors unsupported",
)
@pytest.mark.quantize_per_channel
@pytest.mark.parametrize(
    "qtype,zp,dtype",
    [
        ("quint8", "300", "torch.int64"),
        ("qint8", "-129", "torch.int64"),
        ("quint8", "-0.5", "torch.float32"),
        ("qint8", "300.0", "torch.float32"),
        ("quint8", "-1", "torch.int64"),  # below lower bound
        ("qint8", "128", "torch.int64"),
    ],
)
def test_quantize_per_channel_rejects_out_of_range_zero_point(qtype, zp, dtype):
    """Zero-points outside the target dtype's range raise a catchable RuntimeError.

    Mirroring ATen's ``check_zero_points_cuda``, the range check happens on the
    host with a synchronising read, so the failure is a synchronous exception
    (the CUDA context survives) rather than an asynchronous device fault.
    """
    input = torch.randn(4, 8, device=flag_gems.device)
    scales = torch.full((4,), 0.1, dtype=torch.float64, device=flag_gems.device)
    zero_points = torch.full(
        (4,),
        float(zp) if "." in zp else int(zp),
        device=flag_gems.device,
        dtype=eval(dtype),
    )
    with pytest.raises(RuntimeError, match="zero_point is (above|below)"):
        flag_gems.quantize_per_channel(
            input, scales, zero_points, 0, getattr(torch, qtype)
        )


@pytest.mark.skipif(
    flag_gems.vendor_name == "enflame",
    reason="quantized tensor creation not supported on this device",
)
@pytest.mark.quantize_per_channel
def test_quantize_per_channel_zero_point_error_matches_native():
    """The host check reproduces ATen's message and below-before-above order."""
    input = torch.randn(4, 8, device=flag_gems.device)
    scales = torch.full((4,), 0.1, dtype=torch.float64, device=flag_gems.device)

    # both bounds violated at once: ATen reports "below lower bound"
    both = torch.tensor([-300, 300, 2, 3], dtype=torch.int64, device=flag_gems.device)
    ref_err = None
    try:
        torch.quantize_per_channel(input, scales, both, 0, torch.quint8)
    except RuntimeError as e:
        ref_err = str(e)
    with pytest.raises(RuntimeError) as exc_info:
        flag_gems.quantize_per_channel(input, scales, both, 0, torch.quint8)
    assert "zero_point is below lower bound." in str(exc_info.value)
    if ref_err is not None:
        assert str(exc_info.value) == ref_err

    # float scheme uses the float_qparams kernel name
    fp = torch.tensor(
        [0.0, 300.0, 2.0, 3.0], dtype=torch.float32, device=flag_gems.device
    )
    with pytest.raises(RuntimeError, match=f"float_qparams_{flag_gems.device}"):
        flag_gems.quantize_per_channel(input, scales, fp, 0, torch.quint8)

    # a try/except around the call recovers, like native
    try:
        flag_gems.quantize_per_channel(input, scales, fp, 0, torch.quint8)
    except RuntimeError:
        pass
    flag_gems.runtime.torch_device_fn.synchronize()  # context intact


@pytest.mark.skipif(
    flag_gems.vendor_name == "enflame",
    reason="GCU400: Quantizedgcu backend unavailable; fp64 device tensors unsupported",
)
@pytest.mark.quantize_per_channel
def test_quantize_per_channel_accepts_valid_zero_points():
    """The in-range zero-points used elsewhere pass the host range check."""
    input = torch.randn(4, 8, device=flag_gems.device)
    scales = torch.full((4,), 0.1, dtype=torch.float64, device=flag_gems.device)
    for zp, dtype, qtype in [
        (0, torch.int64, torch.quint8),
        (255, torch.int64, torch.quint8),
        (-128, torch.int64, torch.qint8),
        (127, torch.int64, torch.qint8),
        (0.0, torch.float32, torch.quint8),
        (254.5, torch.float32, torch.quint8),
        (-127.5, torch.float32, torch.qint8),
    ]:
        zero_points = torch.full((4,), zp, device=flag_gems.device, dtype=dtype)
        flag_gems.quantize_per_channel(input, scales, zero_points, 0, qtype)
