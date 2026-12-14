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
import triton
import triton.language as tl

import flag_gems
from flag_gems.runtime import torch_device_fn
from flag_gems.utils.triton_lang_helper import _fallback_lgamma, _patch_missing_symbols

from . import accuracy_utils as utils

# ---------------------------------------------------------------------------
# lgamma / lgamma_ spec grid
#
# Value ranges follow the operator-test spec: [-1,1], [0,1], [-1,0], [0,max],
# [min,0], adapted to lgamma's domain: the positive ranges sample (0, high]
# (lgamma is defined for x > 0 and has poles at 0 and the negative integers),
# while the [-1,0] range sits in the (-1,0) well where lgamma is smooth, and
# [min,0] pins the extremes with 0.0 at the edge. All negative-integer poles
# yield inf on both sides; the comparison runs with equal_nan=True.
#
# lgamma is float-only: integral inputs promote to float32 in ATen, so the
# in-place variant rejects them (pinned by the pre-existing
# test_lgamma_byte_). The reference is computed on CPU in the input dtype
# (Sunrise has no aten::lgamma), matching the pre-existing tests.
# ---------------------------------------------------------------------------

LGAMMA_SHAPES = [
    (),  # 0-dim scalar
    (1,),  # single-element 1-dim
    (256,),  # regular 1-dim
    (1024, 1024),  # regular 2-dim
    (20, 320, 15),  # regular 3-dim
    (16, 128, 64, 60),  # 4-dim
    (16, 7, 57, 32, 29),  # 5-dim
]

LGAMMA_FLOAT_DTYPES = [
    torch.float16,
    torch.bfloat16,
    torch.float32,
]

# Spec's five value ranges, adapted to lgamma's domain (defined for x > 0 and
# on the (-1, 0) well; poles at 0 and every negative integer). "pos" ranges
# sample (0.1, high], the "neg" ranges sample the (-1.1, -0.1) well, and the
# range edges stay pinned so dtype extremes travel through the kernel.
LGAMMA_VALUE_RANGES = [
    ("pos_[0,1]", 0.1, 1.0),
    ("pos_[1,max]", 1.0, None),
    ("pos_[0,max]", 0.1, None),
    ("well_[-1,0]", -1.0, -0.1),
    ("pole_pin", 0.0, 1.0),
]


def _make_lgamma_range_input(dtype, shape, low, high):
    """Sample lgamma-domain input in [low, high] with both ends pinned.

    ``high=None`` resolves to the dtype max; samples are drawn in float32 and
    cast, keeping fp16/bf16 within their representable window.
    """
    if high is None:
        high = float(torch.finfo(dtype).max)
    values = torch.rand(shape, dtype=torch.float32, device=flag_gems.device)
    inp = (values * (high - low) + low).to(dtype)
    if inp.numel() > 1:
        edges = torch.tensor(
            [low, high], dtype=torch.float32, device=flag_gems.device
        ).to(dtype)
        inp.view(-1)[:2] = edges
    return inp


@pytest.mark.lgamma
@pytest.mark.parametrize("shape", LGAMMA_SHAPES)
@pytest.mark.parametrize("dtype", LGAMMA_FLOAT_DTYPES)
@pytest.mark.parametrize("value_range", LGAMMA_VALUE_RANGES)
def test_lgamma_value_ranges(shape, dtype, value_range):
    _, low, high = value_range
    inp = _make_lgamma_range_input(dtype, shape, low, high)
    ref_out = torch.lgamma(inp.cpu().double()).to(dtype)
    res_out = flag_gems.lgamma(inp)
    utils.gems_assert_close(res_out.cpu(), ref_out, dtype, equal_nan=True)


@pytest.mark.lgamma_
@pytest.mark.parametrize("shape", LGAMMA_SHAPES)
@pytest.mark.parametrize("dtype", LGAMMA_FLOAT_DTYPES)
@pytest.mark.parametrize("value_range", LGAMMA_VALUE_RANGES)
def test_lgamma__value_ranges(shape, dtype, value_range):
    _, low, high = value_range
    inp = _make_lgamma_range_input(dtype, shape, low, high)
    ref_out = torch.lgamma(inp.cpu().double()).to(dtype)
    res_out = flag_gems.lgamma_(inp)
    utils.gems_assert_close(res_out.cpu(), ref_out, dtype, equal_nan=True)
    utils.gems_assert_close(inp.cpu(), ref_out.to(dtype), dtype)


def _lgamma_cpu_reference(shape, dtype):
    """Build the lgamma input and its CPU reference in one place.

    Sunrise does not provide aten::lgamma, so the reference tensor is built on
    CPU. Positive samples are drawn from (0.1, 1.1) (the smooth well around 1)
    and negative samples from (-1.1, -0.1) (the (-1,0) well), plus 0.0 pinned
    so the pole is exercised.
    """
    positive = torch.rand(shape, dtype=torch.float32) * 1.0 + 0.1
    negative = -(torch.rand(shape, dtype=torch.float32) * 1.0 + 0.1)
    flip = torch.rand(shape, dtype=torch.float32) < 0.5
    inp = torch.where(flip, negative, positive).to(dtype)
    if inp.numel() > 1:
        inp.view(-1)[:1] = 0.0
    ref_out = torch.lgamma(inp.double()).to(dtype)
    return inp, ref_out


@pytest.mark.lgamma
@pytest.mark.parametrize("shape", LGAMMA_SHAPES)
@pytest.mark.parametrize("dtype", LGAMMA_FLOAT_DTYPES)
def test_lgamma_well_ranges(shape, dtype):
    # Alternating (0.1,1.1) / (-1.1,-0.1) samples with a pinned 0.0 pole.
    inp, ref_out = _lgamma_cpu_reference(shape, dtype)
    inp = inp.to(flag_gems.device)
    res_out = flag_gems.lgamma(inp)
    utils.gems_assert_close(res_out.cpu(), ref_out, dtype, equal_nan=True)


@pytest.mark.lgamma_
@pytest.mark.parametrize("shape", LGAMMA_SHAPES)
@pytest.mark.parametrize("dtype", LGAMMA_FLOAT_DTYPES)
def test_lgamma__well_ranges(shape, dtype):
    inp, ref_out = _lgamma_cpu_reference(shape, dtype)
    inp = inp.clone().to(flag_gems.device)
    ref_out_inplace = ref_out.clone()
    res_out = flag_gems.lgamma_(inp)
    utils.gems_assert_close(res_out.cpu(), ref_out_inplace, dtype, equal_nan=True)
    utils.gems_assert_close(inp.cpu(), ref_out, dtype)


@pytest.mark.lgamma
@pytest.mark.parametrize("shape", LGAMMA_SHAPES)
@pytest.mark.parametrize("dtype", LGAMMA_FLOAT_DTYPES)
def test_lgamma_large_positive(shape, dtype):
    # Large positive arguments up to (and pinned at) the dtype max: lgamma
    # grows slowly, so even dtype-max inputs stay finite on both sides.
    high = float(torch.finfo(dtype).max)
    values = torch.rand(shape, dtype=torch.float32, device=flag_gems.device) * high
    inp = values.to(dtype)
    if inp.numel() > 1:
        inp.view(-1)[:1] = high
        inp.view(-1)[1:2] = 1024.0
    ref_out = torch.lgamma(inp.cpu().double()).to(dtype)
    res_out = flag_gems.lgamma(inp)
    utils.gems_assert_close(res_out.cpu(), ref_out, dtype, equal_nan=True)


@pytest.mark.lgamma_
@pytest.mark.parametrize("shape", LGAMMA_SHAPES)
@pytest.mark.parametrize("dtype", LGAMMA_FLOAT_DTYPES)
def test_lgamma__large_positive(shape, dtype):
    high = float(torch.finfo(dtype).max)
    values = torch.rand(shape, dtype=torch.float32, device=flag_gems.device) * high
    inp = values.to(dtype)
    if inp.numel() > 1:
        inp.view(-1)[:1] = high
        inp.view(-1)[1:2] = 1024.0
    ref_out = torch.lgamma(inp.cpu().double()).to(dtype)
    res_out = flag_gems.lgamma_(inp)
    utils.gems_assert_close(res_out.cpu(), ref_out, dtype, equal_nan=True)
    utils.gems_assert_close(inp.cpu(), ref_out.to(dtype), dtype)


@pytest.mark.lgamma
@pytest.mark.parametrize("shape", LGAMMA_SHAPES)
@pytest.mark.parametrize("dtype", LGAMMA_FLOAT_DTYPES)
def test_lgamma_negative_poles(shape, dtype):
    # Negative-integer poles and their neighborhoods: lgamma(x) is +inf at
    # x in {0, -1, -2, ...} and finite between poles. The pinned payloads
    # interleave poles and well points so both paths run in one kernel.
    n = 1
    for s in shape:
        n *= s
    base = [-2.0, -1.5, -1.0, -0.5, -0.0, 0.0, 0.5, 1.0, 1.5, 2.5]
    repeats = (n // len(base)) + 1
    payload = (base * repeats)[: max(n, 1)]
    inp = torch.tensor(payload, dtype=dtype, device=flag_gems.device).reshape(shape)
    ref_out = torch.lgamma(inp.cpu().double()).to(dtype)
    res_out = flag_gems.lgamma(inp)
    utils.gems_assert_close(res_out.cpu(), ref_out, dtype, equal_nan=True)


@pytest.mark.lgamma
@pytest.mark.parametrize("dtype", LGAMMA_FLOAT_DTYPES)
@pytest.mark.parametrize(
    "scenario,payload",
    [
        ("zeros", [0.0, -0.0, 0.5, -0.5, 1.0]),
        ("inf", [float("inf"), float("-inf"), 1.0, 2.0, 0.5]),
        ("mixed", [float("nan"), float("inf"), float("-inf"), -1.0, 0.0]),
        ("subnormal", [1e-40, -1e-40, 1e-30, 0.5, 1.0]),
    ],
)
def test_lgamma_special_values(dtype, scenario, payload):
    # Special float values: 0/-0 pole to +inf, inf stays inf, nan propagates.
    # 1e-40 stays subnormal in fp32/bf16 and exercises the kernel's tiny branch
    # (libdevice's lgamma flushes it to zero and poles to +inf, while ATen
    # returns the finite ~92.10 log magnitude from the lgamma(x) ~ -log|x| -
    # gamma*x expansion); in fp16 it rounds to 0.0 where both sides agree on
    # the pole. 1e-30 is a normal fp32 and sanity-checks the branch boundary.
    # Computed at native resolution.
    inp = torch.tensor(payload, dtype=dtype, device=flag_gems.device)
    ref_out = torch.lgamma(inp.cpu().double()).to(dtype)
    res_out = flag_gems.lgamma(inp)
    utils.gems_assert_close(res_out.cpu(), ref_out, dtype, equal_nan=True)


@pytest.mark.lgamma_
@pytest.mark.parametrize("dtype", LGAMMA_FLOAT_DTYPES)
@pytest.mark.parametrize(
    "scenario,payload",
    [
        ("zeros", [0.0, -0.0, 0.5, -0.5, 1.0]),
        ("inf", [float("inf"), float("-inf"), 1.0, 2.0, 0.5]),
        ("mixed", [float("nan"), float("inf"), float("-inf"), -1.0, 0.0]),
    ],
)
def test_lgamma__special_values(dtype, scenario, payload):
    inp = torch.tensor(payload, dtype=dtype, device=flag_gems.device)
    ref_out = torch.lgamma(inp.cpu().double()).to(dtype)
    res_out = flag_gems.lgamma_(inp.clone())
    utils.gems_assert_close(res_out.cpu(), ref_out, dtype, equal_nan=True)


@triton.jit
def fallback_lgamma_kernel(x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    offsets = tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    tl.store(out_ptr + offsets, _fallback_lgamma(x), mask=mask)


def _assert_lgamma_contract(actual, device, dtype, shape):
    assert isinstance(actual, torch.Tensor)
    assert actual.device == device
    assert actual.dtype == dtype
    assert actual.shape == shape


def _has_lgamma_override(request):
    return request.config._override_registry.get_override("lgamma") is not None


@pytest.mark.lgamma
def test_missing_lgamma_uses_fallback(request):
    class EmptyLibdevice:
        pass

    libdevice = _patch_missing_symbols(EmptyLibdevice(), ("lgamma",))
    assert libdevice.lgamma is _fallback_lgamma
    if _has_lgamma_override(request):
        inp = torch.tensor(
            [-0.5, 0.5, 1.0, 2.0, 4.0],
            dtype=torch.float32,
            device=flag_gems.device,
        )
        device, dtype, shape = inp.device, inp.dtype, inp.shape
        expected = torch.lgamma(inp.cpu())
        actual = flag_gems.lgamma(inp)
        _assert_lgamma_contract(actual, device, dtype, shape)
        utils.gems_assert_close(actual.cpu(), expected, dtype)


@pytest.mark.lgamma
def test_fallback_lgamma(request):
    inp = torch.tensor(
        [
            -float("inf"),
            -100.0001,
            -99.9999,
            -4.0,
            -9.000000953674316,
            -8.999999046325684,
            -9.0001,
            -8.9999,
            -3.75,
            -2.5,
            -1.25,
            -0.5,
            -1e-6,
            -1e-7,
            -1e-8,
            -0.0,
            0.0,
            0.1,
            0.5,
            1.0,
            1.5,
            3.0,
            8.0,
            32.0,
            float("inf"),
            float("nan"),
        ],
        dtype=torch.float32,
        device=flag_gems.device,
    )
    # Sunrise does not provide an ATen lgamma reference, so evaluate the
    # high-precision reference explicitly on CPU.
    expected = torch.lgamma(inp.cpu().double()).float()
    device, dtype, shape = inp.device, inp.dtype, inp.shape
    if _has_lgamma_override(request):
        actual = flag_gems.lgamma(inp)
    else:
        actual = torch.empty_like(inp)
        block_size = triton.next_power_of_2(inp.numel())
        with torch_device_fn.device(inp.device):
            fallback_lgamma_kernel[(1,)](
                inp, actual, inp.numel(), BLOCK_SIZE=block_size
            )
    _assert_lgamma_contract(actual, device, dtype, shape)
    utils.gems_assert_close(
        actual.cpu(), expected, torch.float32, atol=2e-5, equal_nan=True
    )


@pytest.mark.lgamma
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_lgamma(shape, dtype):
    torch.manual_seed(0)
    # Build the reference on CPU because Sunrise does not provide aten::lgamma.
    ref_inp = torch.rand(shape, dtype=dtype) + 0.1
    inp = ref_inp.to(flag_gems.device)
    ref_out = ref_inp.lgamma()
    device, output_dtype, output_shape = inp.device, inp.dtype, inp.shape
    res_out = flag_gems.lgamma(inp)
    _assert_lgamma_contract(res_out, device, output_dtype, output_shape)
    utils.gems_assert_close(res_out.cpu(), ref_out, dtype)


@pytest.mark.lgamma_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_lgamma_(shape, dtype):
    torch.manual_seed(0)
    # Keep input generation and the unavailable native reference off the PTPU.
    ref_inp = torch.rand(shape, dtype=dtype) + 0.1
    inp = ref_inp.clone().to(flag_gems.device)
    ref_out = ref_inp.lgamma_()
    res_out = flag_gems.lgamma_(inp)
    utils.gems_assert_close(res_out.cpu(), ref_out, dtype)
    utils.gems_assert_close(inp.cpu(), ref_inp, dtype)


@pytest.mark.lgamma_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES)
def test_lgamma_byte_(shape, dtype):
    # torch promotes integral lgamma inputs to float32, so the in-place
    # variant rejects them -- matching native "result type Float can't
    # be cast to the desired output type Int".
    inp = torch.randint(1, 8, shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)

    with pytest.raises(RuntimeError):
        ref_inp.lgamma_()
    with pytest.raises(RuntimeError):
        flag_gems.lgamma_(inp)
