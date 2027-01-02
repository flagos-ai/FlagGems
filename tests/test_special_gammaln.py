import pytest
import torch

import flag_gems

from . import accuracy_utils as utils


@pytest.mark.special_gammaln
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_special_gammaln(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)

    ref_out = torch.special.gammaln(ref_inp)
    res_out = flag_gems.special_gammaln(inp)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.special_gammaln_out
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_special_gammaln_out(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)
    out = torch.empty_like(inp)
    ref_out = torch.empty_like(ref_inp)

    torch.special.gammaln(ref_inp, out=ref_out)
    flag_gems.special_gammaln_out(inp, out=out)

    utils.gems_assert_close(out, ref_out, dtype)


@pytest.mark.special_gammaln
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_special_gammaln_edge_cases(dtype):
    # Known values:
    #   gammaln(1) = ln(Γ(1)) = ln(1) = 0
    #   gammaln(2) = ln(Γ(2)) = ln(1) = 0
    # Poles (should return inf):
    #   gammaln(0) = inf,  gammaln(-1) = inf,  gammaln(-2) = inf
    vals = [0.0, -1.0, -2.0, 1.0, 2.0]
    inp = torch.tensor(vals, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp, True)
    ref_out = torch.special.gammaln(ref_inp)
    res_out = flag_gems.special_gammaln(inp)
    # For pole positions res and ref should both be inf; known values should be zero or near-zero.
    # Use equal_nan can't handle inf — rely on the default error formula.
    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.special_gammaln
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES)
def test_special_gammaln_small_int(shape, dtype):
    """int8/uint8 inputs promote to float32 (ATen INT_TO_FLOAT promotion).

    Without the promotion the lgamma result would be truncated back into the
    integer dtype (e.g. gammaln(uint8 127) would wrap to 230 instead of 486.7).
    """
    utils.init_seed(0)
    inp = torch.randint(1, 8, shape, dtype=torch.int32, device=flag_gems.device).to(
        dtype
    )
    ref_inp = utils.to_reference(inp)

    ref_out = torch.special.gammaln(ref_inp.float()).to(torch.float32)
    res_out = flag_gems.special_gammaln(inp)

    assert res_out.dtype == torch.float32
    utils.gems_assert_close(res_out, ref_out, torch.float32)


@pytest.mark.special_gammaln_out
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES)
def test_special_gammaln_out_small_int(shape, dtype):
    """int8/uint8 out-variant: the out buffer holds the promoted float32 result."""
    utils.init_seed(0)
    inp = torch.randint(1, 8, shape, dtype=torch.int32, device=flag_gems.device).to(
        dtype
    )
    ref_inp = utils.to_reference(inp)

    out_ref = torch.empty(shape, dtype=torch.float32, device=ref_inp.device)
    torch.special.gammaln(ref_inp.float(), out=out_ref)
    out_act = torch.empty(shape, dtype=torch.float32, device=flag_gems.device)
    flag_gems.special_gammaln_out(inp, out=out_act)

    assert out_act.dtype == torch.float32
    utils.gems_assert_close(out_act, out_ref, torch.float32)


@pytest.mark.special_gammaln
@pytest.mark.skipif(
    flag_gems.device != "cuda" or not utils.FP8_DTYPES,
    reason="float8 accuracy coverage requires CUDA and PyTorch float8 support",
)
@pytest.mark.parametrize("dtype", utils.FP8_DTYPES)
def test_special_gammaln_float8(dtype):
    """ATen gammaln is not implemented for float8; verify the uint8 byte pattern.

    Inputs stay in (1.5, 9]: positive and away from the poles at non-positive
    integers AND away from lgamma(1)=lgamma(2)=0, where the kernel's shifted
    Stirling series returns ~-2.4e-7 that rounds to -0.0 in fp8 vs +0.0 in the
    reference cast (bitwise mismatch, equal_nan cannot cover it).
    """
    utils.init_seed(0)
    inp = (
        torch.empty(32, 17, dtype=torch.float32, device=flag_gems.device)
        .uniform_(1.5, 9.0)
        .to(dtype)
    )

    res_out = flag_gems.special_gammaln(inp)

    assert res_out.dtype == dtype
    ref_inp = utils.to_reference(inp)
    ref_out = torch.special.gammaln(ref_inp.float()).to(dtype)
    utils.gems_assert_equal(res_out.view(torch.uint8), ref_out.view(torch.uint8))
