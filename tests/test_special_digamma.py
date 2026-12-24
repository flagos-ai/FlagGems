import pytest
import torch

import flag_gems

from . import accuracy_utils as utils


@pytest.mark.special_digamma
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_special_digamma_large(shape, dtype):
    """Test x >= 1.0 (direct asymptotic path)."""
    inp = torch.rand(shape, dtype=dtype, device=flag_gems.device) + 1.0
    ref_inp = utils.to_reference(inp)

    ref_out = torch.special.digamma(ref_inp)
    res_out = flag_gems.special_digamma(inp)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.special_digamma
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_special_digamma_small_positive(shape, dtype):
    """Test x in (0.05, 0.45) (reflection formula path)."""
    inp = torch.rand(shape, dtype=dtype, device=flag_gems.device) * 0.4 + 0.05
    ref_inp = utils.to_reference(inp)

    ref_out = torch.special.digamma(ref_inp)
    res_out = flag_gems.special_digamma(inp)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.special_digamma
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_special_digamma_negative(shape, dtype):
    """Test negative values (reflection formula + cot path).

    Digamma has poles at non-positive integers. Near these poles, both the
    reference and kernel suffer from float32 catastrophic cancellation in
    pi*cot(pi*x). We restrict inputs to fractional parts in [0.1, 0.9] to
    avoid pole neighborhoods while still exercising the reflection path.
    """
    # Generate values in (-4.9, -0.1) with fractional part in [0.1, 0.9]
    # This avoids the neighborhood of poles at -1, -2, -3, -4
    base = torch.randint(0, 4, shape, device=flag_gems.device).float()
    frac = torch.rand(shape, dtype=dtype, device=flag_gems.device) * 0.8 + 0.1
    inp = -(base + frac.float()).to(dtype)
    ref_inp = utils.to_reference(inp)

    ref_out = torch.special.digamma(ref_inp)
    res_out = flag_gems.special_digamma(inp)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.special_digamma
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_special_digamma_mid(shape, dtype):
    """Test x in [0.5, 1.0) (recurrence path)."""
    inp = torch.rand(shape, dtype=dtype, device=flag_gems.device) * 0.5 + 0.5
    ref_inp = utils.to_reference(inp)

    ref_out = torch.special.digamma(ref_inp)
    res_out = flag_gems.special_digamma(inp)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.special_digamma
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES)
def test_special_digamma_small_int(shape, dtype):
    """int8/uint8 inputs promote to float32 (ATen INT_TO_FLOAT promotion)."""
    utils.init_seed(0)
    inp = torch.randint(1, 8, shape, dtype=torch.int32, device=flag_gems.device).to(
        dtype
    )
    ref_inp = utils.to_reference(inp)

    ref_out = torch.special.digamma(ref_inp.float()).to(torch.float32)
    res_out = flag_gems.special_digamma(inp)

    assert res_out.dtype == torch.float32
    utils.gems_assert_close(res_out, ref_out, torch.float32)


@pytest.mark.special_digamma
@pytest.mark.skipif(
    flag_gems.device != "cuda" or not utils.FP8_DTYPES,
    reason="float8 accuracy coverage requires CUDA and PyTorch float8 support",
)
@pytest.mark.parametrize("dtype", utils.FP8_DTYPES)
def test_special_digamma_float8(dtype):
    """ATen digamma is not implemented for float8; verify the uint8 byte pattern.

    Inputs stay in (1, 8]: x=0 maps to -inf whose fp8 cast differs between the
    kernel (saturates to the fp8 max) and the reference round-trip (NaN for
    e4m3), so the pole is excluded.
    """
    utils.init_seed(0)
    inp = (
        torch.empty(32, 17, dtype=torch.float32, device=flag_gems.device)
        .uniform_(1.0, 8.0)
        .to(dtype)
    )

    res_out = flag_gems.special_digamma(inp)

    assert res_out.dtype == dtype
    ref_inp = utils.to_reference(inp)
    ref_out = torch.special.digamma(ref_inp.float()).to(dtype)
    utils.gems_assert_equal(res_out.view(torch.uint8), ref_out.view(torch.uint8))
