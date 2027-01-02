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


def _to_reference(inp, upcast=False):
    ref = utils.to_reference(inp, upcast)
    if flag_gems.vendor_name == "ascend":
        # torch_npu's native divide aborts on some scalar divisors; use the
        # CPU reference on Ascend.
        ref = ref.cpu()
    return ref


@pytest.mark.divide
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_divide(shape, dtype, caplog, request):
    inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp2 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp1 = _to_reference(inp1, False)
    ref_inp2 = _to_reference(inp2, False)

    ref_out = torch.ops.aten.divide.Tensor(ref_inp1, ref_inp2)
    original = [
        (x.device, x.dtype, tuple(x.shape), x.stride(), x.data_ptr())
        for x in (inp1, inp2)
    ]
    saved = [x.clone() for x in (inp1, inp2)]
    with caplog.at_level("DEBUG", logger=utils.gems_log_logger(flag_gems.divide)):
        res_out = flag_gems.divide(inp1, inp2)

    registry = getattr(request.config, "_override_registry", None)
    if registry is None or registry.get_override("divide") is None:
        assert f"{utils.gems_log_prefix(flag_gems.divide)} DIVIDE" in caplog.text
    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)

    for value, snapshot, metadata in zip((inp1, inp2), saved, original):
        assert (
            value.device,
            value.dtype,
            tuple(value.shape),
            value.stride(),
            value.data_ptr(),
        ) == metadata
        utils.gems_assert_equal(
            value.detach().cpu().reshape(-1).view(torch.uint8),
            snapshot.detach().cpu().reshape(-1).view(torch.uint8),
        )


@pytest.mark.divide
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES + utils.FP8_DTYPES)
def test_divide_low_precision(shape, dtype):
    # Native divide promotes int8/uint8 operands to float32; fp8 division is
    # not implemented natively on CUDA ("div_true_cuda"), so the reference
    # runs through float32 there.
    if dtype in utils.BYTE_DTYPES:
        if dtype == torch.uint8:
            inp1 = torch.randint(1, 100, shape, dtype=dtype, device=flag_gems.device)
            inp2 = torch.randint(1, 100, shape, dtype=dtype, device=flag_gems.device)
        else:
            inp1 = torch.randint(-100, 100, shape, dtype=dtype, device=flag_gems.device)
            inp2 = torch.randint(-100, 100, shape, dtype=dtype, device=flag_gems.device)
            inp2 = torch.where(inp2 == 0, 1, inp2)
        ref_inp1 = _to_reference(inp1, False)
        ref_inp2 = _to_reference(inp2, False)

        ref_out = torch.ops.aten.divide.Tensor(ref_inp1, ref_inp2)
        res_out = flag_gems.divide(inp1, inp2)

        assert res_out.dtype == torch.float32
        utils.gems_assert_close(res_out, ref_out, torch.float32)
    else:
        if flag_gems.vendor_name == "enflame" and dtype in utils.FP8_DTYPES:
            # gcu400 aborts on float8 aten::eq/aten::where; build on host.
            dev = flag_gems.device
            inp1 = (
                torch.randn(shape, dtype=torch.float32, device="cpu")
                .clamp(-4, 4)
                .to(dtype)
                .to(dev)
            )
            inp2 = (
                torch.randn(shape, dtype=torch.float32, device="cpu")
                .clamp(-4, 4)
                .to(dtype)
            )
            inp2 = torch.where(inp2 == 0, 1, inp2).to(dev)
        else:
            inp1 = (
                torch.randn(shape, dtype=torch.float32, device=flag_gems.device)
                .clamp(-4, 4)
                .to(dtype)
            )
            inp2 = (
                torch.randn(shape, dtype=torch.float32, device=flag_gems.device)
                .clamp(-4, 4)
                .to(dtype)
            )
            inp2 = torch.where(inp2 == 0, 1, inp2)

        ref_out = torch.div(_to_reference(inp1.float()), _to_reference(inp2.float()))
        res_out = flag_gems.divide(inp1, inp2)

        assert res_out.dtype == torch.float32
        utils.gems_assert_close(res_out, ref_out, torch.float32)


# ---------------------------------------------------------------------------
# Extended coverage: value-range grid x shape x dtype, scalar params,
# broadcast divisor, sentinel divisors.
# ---------------------------------------------------------------------------

# Five value ranges per the coverage spec, over [-1, 1] plus the dtype edges.
# The divisor keeps away from 0 so the quotient stays finite; the sign of the
# range already covers negative/positive division on both sides.
DIVIDE_VALUE_RANGES = [
    ("[-1,1]", -1.0, 1.0),
    ("[0,1]", 0.0, 1.0),
    ("[-1,0]", -1.0, 0.0),
    ("[0,max]", 0.0, None),
    ("[min,0]", None, 0.0),
]


def _make_divide_input(shape, dtype, lo, hi, nonzero=False):
    """Build a float tensor in [lo, hi] (None = dtype edge, capped for fp32)."""
    if lo is None or hi is None:
        # Full fp32 range would overflow the reference division; cap to a
        # magnitude whose quotients stay representable in every float dtype.
        # Sub-fp32 dtypes get the cap in their own magnitude so uniform_ stays
        # inside the dtype's representable window ("from is out of bounds").
        cap = 1e12 if dtype is torch.float32 else torch.finfo(dtype).max / 4
        lo = -cap if lo is None else lo
        hi = cap if hi is None else hi
    inp = torch.empty(shape, dtype=dtype, device=flag_gems.device).uniform_(lo, hi)
    if nonzero:
        inp = torch.where(inp == 0, torch.ones_like(inp), inp)
    return inp


@pytest.mark.divide
@pytest.mark.parametrize("rng", DIVIDE_VALUE_RANGES, ids=lambda r: r[0])
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_divide_value_ranges(shape, rng, dtype):
    _, lo, hi = rng
    inp1 = _make_divide_input(shape, dtype, lo, hi)
    # Divisor spans the same range but never zero: widen by a hair, or the
    # [0,1] ranges would degenerate (0/0) for the numerators at exactly 0.
    inp2 = _make_divide_input(shape, dtype, lo, hi, nonzero=True)

    ref_out = torch.ops.aten.divide.Tensor(
        _to_reference(inp1, False), _to_reference(inp2, False)
    )
    res_out = flag_gems.divide(inp1, inp2)

    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


@pytest.mark.divide
@pytest.mark.parametrize("rng", DIVIDE_VALUE_RANGES, ids=lambda r: r[0])
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES + utils.FP8_DTYPES)
def test_divide_low_precision_value_ranges(shape, rng, dtype):
    # int8/uint8/fp8 over the value-range grid; both promote to fp32.
    if dtype in utils.BYTE_DTYPES:
        info = torch.iinfo(dtype)
        lo = int(info.min) if rng[1] is None else int(rng[1] * 100)
        hi = int(info.max) if rng[2] is None else int(rng[2] * 100)
        lo, hi = max(lo, int(info.min)), min(hi, int(info.max))
        if lo >= hi:
            lo, hi = int(info.min), int(info.max)
        inp1 = (
            torch.randint(lo, hi + 1, shape, dtype=torch.int32, device="cpu")
            .to(dtype)
            .to(flag_gems.device)
        )
        inp2 = (
            torch.randint(lo, hi + 1, shape, dtype=torch.int32, device="cpu")
            .to(dtype)
            .to(flag_gems.device)
        )
        inp2 = torch.where(inp2 == 0, torch.ones_like(inp2), inp2)
    else:
        info = torch.finfo(dtype)
        lo = -1.0 if rng[1] is None else rng[1]
        hi = info.max if rng[2] is None else rng[2]
        hi = min(hi, 4.0)  # keep the fp32->fp8 cast lossless
        if lo >= hi:
            lo, hi = -1.0, 1.0
        if flag_gems.vendor_name == "enflame" and dtype in utils.FP8_DTYPES:
            # gcu400 aborts on float8 aten::eq/aten::where; build on host.
            dev = flag_gems.device
            inp1 = (
                torch.empty(shape, dtype=torch.float32, device="cpu")
                .uniform_(lo, hi)
                .to(dtype)
                .to(dev)
            )
            inp2 = (
                torch.empty(shape, dtype=torch.float32, device="cpu")
                .uniform_(lo, hi)
                .to(dtype)
            )
            inp2 = torch.where(inp2 == 0, torch.ones_like(inp2), inp2).to(dev)
        else:
            inp1 = (
                torch.empty(shape, dtype=torch.float32, device=flag_gems.device)
                .uniform_(lo, hi)
                .to(dtype)
            )
            inp2 = (
                torch.empty(shape, dtype=torch.float32, device=flag_gems.device)
                .uniform_(lo, hi)
                .to(dtype)
            )
            inp2 = torch.where(inp2 == 0, torch.ones_like(inp2), inp2)

    ref_out = torch.div(_to_reference(inp1.float()), _to_reference(inp2.float()))
    res_out = flag_gems.divide(inp1, inp2)

    assert res_out.dtype == torch.float32
    utils.gems_assert_close(res_out, ref_out, torch.float32, equal_nan=True)


# Broadcast divisors against the 4-D numerator.
DIVIDE_BROADCAST_CASES = [
    ((16, 128, 64, 60), (60,)),
    ((16, 128, 64, 60), (1, 60)),
    ((16, 128, 64, 60), (1, 1, 64, 60)),
    ((16, 128, 64, 60), (16, 1, 1, 1)),
]


@pytest.mark.divide
@pytest.mark.parametrize("shapes", DIVIDE_BROADCAST_CASES, ids=str)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_divide_broadcast(shapes, dtype):
    shape, other_shape = shapes
    inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp2 = torch.randn(other_shape, dtype=dtype, device=flag_gems.device)
    inp2 = torch.where(inp2 == 0, torch.ones_like(inp2), inp2)

    ref_out = torch.ops.aten.divide.Tensor(
        _to_reference(inp1, False), _to_reference(inp2, False)
    )
    res_out = flag_gems.divide(inp1, inp2)

    assert res_out.shape == shape
    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


# Sentinel divisors: zeros, infinities, nan and denormals; the numerator is a
# plain randn so each element pairs a normal value with a boundary divisor.
DIVIDE_SENTINEL_DIVISORS = [
    0.0,
    -0.0,
    float("inf"),
    float("-inf"),
    float("nan"),
    1.0,
    -1.0,
    torch.finfo(torch.float32).tiny,
]


@pytest.mark.divide
@pytest.mark.parametrize("divisor", DIVIDE_SENTINEL_DIVISORS)
@pytest.mark.parametrize("shape", [(256,), (20, 320, 15)])
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_divide_sentinel_divisors(shape, divisor, dtype):
    # The kernel must reproduce ATen's sign/limit arithmetic (x/0 = ±inf,
    # 0/0 = nan, x/inf = ±0) elementwise; equal_nan makes the nan lanes pass.
    inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)

    ref_out = torch.ops.aten.divide.Tensor(
        _to_reference(inp1, False),
        torch.tensor(divisor, dtype=_to_reference(inp1, False).dtype),
    )
    res_out = flag_gems.divide(
        inp1, torch.tensor(divisor, dtype=dtype, device=flag_gems.device)
    )

    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


# Scalar divisors across bool/int/float boundaries (divide.Scalar path).
DIVIDE_SCALAR_PARAMS = [
    True,
    False,
    0,
    1,
    -1,
    2,
    -3,
    255,
    -255,
    2**31 - 1,
    -(2**31),
    0.5,
    -0.5,
    1.0,
    -1.0,
    0.001,
    -0.001,
    float("inf"),
    float("-inf"),
    float("nan"),
]


@pytest.mark.divide
@pytest.mark.parametrize("scalar", DIVIDE_SCALAR_PARAMS)
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_divide_scalar_params(shape, scalar, dtype):
    # Scalar zero divisors produce inf/nan lanes that must match ATen exactly.
    inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)

    ref_out = torch.ops.aten.divide.Scalar(_to_reference(inp1, False), scalar)
    res_out = flag_gems.divide(inp1, scalar)

    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


@pytest.mark.divide
@pytest.mark.parametrize("scalar", DIVIDE_SCALAR_PARAMS)
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES + utils.FP8_DTYPES)
def test_divide_scalar_params_low_precision(shape, scalar, dtype):
    # Integer/fp8 numerators promote to float32 under divide.Scalar; the fp8
    # numerators are clamped so the fp32->fp8 reference cast stays lossless.
    if dtype in utils.BYTE_DTYPES:
        if dtype == torch.uint8:
            inp1 = torch.randint(1, 100, shape, dtype=dtype, device=flag_gems.device)
        else:
            inp1 = torch.randint(-100, 100, shape, dtype=dtype, device=flag_gems.device)
    else:
        inp1 = (
            torch.randn(shape, dtype=torch.float32, device=flag_gems.device)
            .clamp(-4, 4)
            .to(dtype)
        )

    ref_out = torch.div(_to_reference(inp1.float()), torch.tensor(float(scalar)))
    res_out = flag_gems.divide(inp1, scalar)

    assert res_out.dtype == torch.float32
    utils.gems_assert_close(res_out, ref_out, torch.float32, equal_nan=True)
