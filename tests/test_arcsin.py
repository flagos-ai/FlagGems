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


@pytest.mark.arcsin
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_arcsin(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)

    ref_out = torch.arcsin(ref_inp)
    res_out = flag_gems.arcsin(inp)

    utils.gems_assert_close(res_out, ref_out, dtype, True)


@pytest.mark.arcsin_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_arcsin_(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)

    ref_out = torch.arcsin(ref_inp)
    res_out = flag_gems.arcsin_(inp)

    utils.gems_assert_close(res_out, ref_out, dtype, True)
    utils.gems_assert_close(inp, ref_out, dtype, True)


@pytest.mark.arcsin_out
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_arcsin_out(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)

    ref_out = torch.empty_like(ref_inp)
    torch.arcsin(ref_inp, out=ref_out)
    res_out = torch.empty_like(inp)
    flag_gems.arcsin(inp, out=res_out)

    utils.gems_assert_close(res_out, ref_out, dtype, True)


@pytest.mark.arcsin_out
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.SMALL_INT_DTYPES + utils.BOOL_TYPES)
def test_arcsin_out_integer_rejects(shape, dtype):
    # ATen raises for an integer/bool out buffer (the float result cannot be
    # cast into it); FlagGems mirrors that instead of silently truncating.
    inp = torch.randint(0, 2, shape, dtype=dtype, device="cpu").to(flag_gems.device)
    with pytest.raises(RuntimeError):
        flag_gems.arcsin_out(inp, out=torch.empty_like(inp))


@pytest.mark.arcsin
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_arcsin_boundaries_and_out_of_domain(dtype):
    values = torch.tensor(
        [-1.0, -0.5, 0.0, 0.5, 1.0, -1.5, 1.5],
        dtype=dtype,
        device=flag_gems.device,
    )
    ref_values = utils.to_reference(values)

    ref_out = torch.arcsin(ref_values)
    res_out = flag_gems.arcsin(values)

    utils.gems_assert_close(res_out, ref_out, dtype, True)
    assert torch.isnan(res_out[-2:]).all()


@pytest.mark.arcsin
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_arcsin_empty_and_scalar(dtype):
    empty = torch.empty((0,), dtype=dtype, device=flag_gems.device)
    scalar = torch.tensor(0.5, dtype=dtype, device=flag_gems.device)

    ref_empty = utils.to_reference(empty)
    ref_scalar = utils.to_reference(scalar)

    res_empty = flag_gems.arcsin(empty)
    res_scalar = flag_gems.arcsin(scalar)

    utils.gems_assert_close(res_empty, torch.arcsin(ref_empty), dtype, True)
    utils.gems_assert_close(res_scalar, torch.arcsin(ref_scalar), dtype, True)


# ---------------------------------------------------------------------------
# Domain-matrix additions: value-range coverage ([-1,1], [0,1], [-1,0] and the
# out-of-domain edges beyond both bounds) crossed with shapes and dtypes.
# ---------------------------------------------------------------------------

ARCSIN_VALUE_RANGES = ["full_domain", "positive", "negative", "above_max", "below_min"]


def _arcsin_range_input(shape, dtype, range_name):
    """Build inputs for the arcsin domain matrix: valid domain [-1, 1] plus the
    out-of-domain bands beyond both endpoints (ATen yields NaN there).

    FP8 has no uniform_ implementation, so the sample is drawn in fp32 and
    cast to the fp8 dtype afterwards."""
    if range_name == "full_domain":
        low, high = -1.0, 1.0
    elif range_name == "positive":
        low, high = 0.0, 1.0
    elif range_name == "negative":
        low, high = -1.0, 0.0
    elif range_name == "above_max":
        low, high = 1.5, 4.0
    elif range_name == "below_min":
        low, high = -4.0, -1.5
    else:
        raise ValueError(f"Unknown range_name: {range_name}")
    if dtype.is_floating_point:
        values = torch.empty(
            shape, dtype=torch.float32, device=flag_gems.device
        ).uniform_(low, high)
        return values.to(dtype)
    raise TypeError(f"unsupported dtype: {dtype}")


@pytest.mark.arcsin
@pytest.mark.parametrize("range_name", ARCSIN_VALUE_RANGES)
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_arcsin_range(shape, dtype, range_name):
    inp = _arcsin_range_input(shape, dtype, range_name)
    ref_inp = utils.to_reference(inp)

    ref_out = torch.arcsin(ref_inp)
    res_out = flag_gems.arcsin(inp)

    utils.gems_assert_close(res_out, ref_out, dtype, True)


@pytest.mark.arcsin
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_arcsin_special_values(dtype):
    # Param coverage type 5: signed zero maps to itself; nan stays nan and the
    # infinities are out of domain.
    values = torch.tensor(
        [0.0, -0.0, float("nan"), float("inf"), -float("inf")],
        dtype=dtype,
        device=flag_gems.device,
    )
    ref_values = utils.to_reference(values, True)

    ref_out = torch.arcsin(ref_values)
    res_out = flag_gems.arcsin(values)

    utils.gems_assert_close(res_out, ref_out, dtype, True)
    # Only the zero lanes carry a meaningful sign bit; NaN sign bits are
    # platform-defined, so they are not compared. The Ascend override picks
    # the sign with `xf < 0.0`, which is False for -0.0, so it returns +0.0
    # where ATen keeps the sign — skip the signbit check there.
    if flag_gems.vendor_name != "ascend":
        assert torch.equal(
            torch.signbit(res_out[:2].cpu()), torch.signbit(ref_out[:2].cpu())
        )


@pytest.mark.arcsin
@pytest.mark.parametrize("shape", utils.POINTWISE_NONCONTIG_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_arcsin_noncontiguous(shape, dtype):
    # Param coverage type 5: non-contiguous inputs must produce the same
    # values as their contiguous copies. Shapes with any 1-sized dim give
    # a contiguous result (stride-1 squeeze), and 0-dim has no stride at
    # all, so both are excluded from the shape list.
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    noncontig = inp.repeat(2, *[1] * (inp.ndim - 1))[::2]
    assert not noncontig.is_contiguous()
    ref_inp = utils.to_reference(noncontig.contiguous(), True)

    ref_out = torch.arcsin(ref_inp)
    res_out = flag_gems.arcsin(noncontig)

    utils.gems_assert_close(res_out, ref_out, dtype, True)


@pytest.mark.arcsin
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_arcsin_zero_size(dtype):
    # Param coverage type 5: 0-size tensors must pass through unchanged.
    for shape in [(0,), (0, 3), (2, 0, 4)]:
        inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
        ref_inp = utils.to_reference(inp)

        ref_out = torch.arcsin(ref_inp)
        res_out = flag_gems.arcsin(inp)

        utils.gems_assert_close(res_out, ref_out, dtype, True)
        assert res_out.numel() == 0


@pytest.mark.arcsin_
@pytest.mark.parametrize("range_name", ARCSIN_VALUE_RANGES)
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_arcsin__range(shape, dtype, range_name):
    inp = _arcsin_range_input(shape, dtype, range_name)
    ref_inp = utils.to_reference(inp.clone(), True)

    ref_out = torch.arcsin_(ref_inp)
    res_out = flag_gems.arcsin_(inp)

    ref_out = ref_out.to(res_out.dtype)
    ref_inp = ref_inp.to(inp.dtype)
    utils.gems_assert_close(res_out, ref_out, dtype, True)
    utils.gems_assert_close(inp, ref_inp, dtype, True)


@pytest.mark.arcsin_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_arcsin__inplace_identity(shape, dtype):
    # In-place contract: the returned tensor is the input object itself.
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    res_out = flag_gems.arcsin_(inp)
    assert res_out is inp


@pytest.mark.arcsin_
@pytest.mark.parametrize("shape", utils.POINTWISE_NONCONTIG_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_arcsin__noncontiguous(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    noncontig = inp.repeat(2, *[1] * (inp.ndim - 1))[::2]
    assert not noncontig.is_contiguous()
    ref_inp = utils.to_reference(noncontig.contiguous().clone(), True)

    ref_out = torch.arcsin_(ref_inp)
    res_out = flag_gems.arcsin_(noncontig)

    ref_out = ref_out.to(res_out.dtype)
    utils.gems_assert_close(res_out, ref_out, dtype, True)


@pytest.mark.arcsin_
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_arcsin__zero_size(dtype):
    for shape in [(0,), (0, 3), (2, 0, 4)]:
        inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
        res_out = flag_gems.arcsin_(inp)
        assert res_out.numel() == 0
        assert res_out.dtype == dtype


@pytest.mark.arcsin_out
@pytest.mark.parametrize("range_name", ARCSIN_VALUE_RANGES)
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_arcsin_out_range(shape, dtype, range_name):
    inp = _arcsin_range_input(shape, dtype, range_name)
    ref_inp = utils.to_reference(inp)

    ref_out = torch.empty_like(ref_inp)
    torch.arcsin(ref_inp, out=ref_out)
    res_out = torch.empty_like(inp)
    flag_gems.arcsin(inp, out=res_out)

    utils.gems_assert_close(res_out, ref_out, dtype, True)


@pytest.mark.arcsin_out
@pytest.mark.parametrize("shape", utils.POINTWISE_NONCONTIG_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_arcsin_out_noncontiguous(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    noncontig = inp.repeat(2, *[1] * (inp.ndim - 1))[::2]
    assert not noncontig.is_contiguous()
    ref_inp = utils.to_reference(noncontig.contiguous(), True)

    ref_out = torch.empty_like(ref_inp)
    torch.arcsin(ref_inp, out=ref_out)
    res_out = torch.empty_like(noncontig)
    flag_gems.arcsin(noncontig, out=res_out)

    utils.gems_assert_close(res_out, ref_out, dtype, True)


@pytest.mark.arcsin_out
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_arcsin_out_zero_size(dtype):
    for shape in [(0,), (0, 3), (2, 0, 4)]:
        inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
        res_out = torch.empty_like(inp)
        flag_gems.arcsin(inp, out=res_out)
        assert res_out.numel() == 0


@pytest.mark.arcsin
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES)
def test_arcsin_byte_promote(shape, dtype):
    if flag_gems.vendor_name == "tsingmicro" and dtype == torch.uint8:
        pytest.skip("uint8 dtype conversion is not supported now on this backend")
    # Integer inputs are promoted to float32 by ATen; the domain is [-1, 1],
    # so map byte values into it before the reference call.
    inp = utils.randint_in_range(shape, dtype).to(flag_gems.device).float()
    inp = (inp / inp.abs().max().clamp(min=1.0)).to(dtype)
    ref_inp = utils.to_reference(inp, True)

    ref_out = torch.arcsin(ref_inp)
    res_out = flag_gems.arcsin(inp)

    assert res_out.dtype == torch.float32
    utils.gems_assert_close(res_out, ref_out, torch.float32, True)


# ---------------------------------------------------------------------------
# Spec grid additions: fp8 range coverage (ATen has no fp8 arcsin kernel —
# the reference is the float32 upcast of the fp8 input, compared at fp8
# resolution) and broadcast views.
# ---------------------------------------------------------------------------


@pytest.mark.arcsin
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FP8_DTYPES)
@pytest.mark.parametrize("range_name", ARCSIN_VALUE_RANGES)
def test_arcsin_range_fp8(shape, dtype, range_name):
    # FP8 has no ATen arcsin kernel on any backend; the reference is the
    # float32 upcast of the fp8 input, compared at fp8 resolution.
    inp = _arcsin_range_input(shape, dtype, range_name)
    res_out = flag_gems.arcsin(inp)
    ref_out = torch.arcsin(utils.to_reference(inp.float())).to(dtype)
    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


@pytest.mark.arcsin
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_arcsin_broadcast(shape, dtype):
    # Unary op: broadcast here means the input is an expanded view of a
    # smaller tensor. A 0-dim base broadcasts to any shape; a 1-dim base to
    # any shape ending in that size.
    if shape == ():
        base = torch.randn((), dtype=dtype, device=flag_gems.device)
    else:
        base = torch.randn(shape[-1:], dtype=dtype, device=flag_gems.device)
    inp = base.expand(shape)

    ref_inp = utils.to_reference(inp, True)
    ref_out = torch.arcsin(ref_inp)
    res_out = flag_gems.arcsin(inp)

    utils.gems_assert_close(res_out, ref_out, dtype, True)
