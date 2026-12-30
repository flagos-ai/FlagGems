import pytest
import torch

import flag_gems

from . import accuracy_utils as utils

# Ascend's aclnn special ops reject int8 input, so the reference call in the
# small-int tests below would raise there (see tools/ascend-daily-op-blacklist.txt).
_SKIP_ON_ASCEND = pytest.mark.skipif(
    flag_gems.vendor_name == "ascend",
    reason="aclnn special ops don't accept int8 input on Ascend",
)


@pytest.mark.special_logit
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_special_logit(shape, dtype):
    torch.manual_seed(0)
    base = torch.empty(shape, device=flag_gems.device, dtype=torch.float32).uniform_(
        -4.0, 4.0
    )
    inp = torch.sigmoid(base).to(dtype=dtype)
    ref_inp = utils.to_reference(inp, True)
    ref_out = torch.special.logit(ref_inp, eps=1e-6)
    res_out = flag_gems.special_logit(inp, eps=1e-6)
    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.special_logit_out
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_special_logit_out(shape, dtype):
    torch.manual_seed(0)
    base = torch.empty(shape, device=flag_gems.device, dtype=torch.float32).uniform_(
        -4.0, 4.0
    )
    inp = torch.sigmoid(base).to(dtype=dtype)
    ref_inp = utils.to_reference(inp, True)
    ref_out = torch.special.logit(ref_inp, eps=1e-6)
    out = torch.empty_like(inp)
    flag_gems.special_logit_out(inp, eps=1e-6, out=out)
    utils.gems_assert_close(out, ref_out, dtype)


# --- Boundary tests for special_logit ---


@pytest.mark.special_logit
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_special_logit_eps_none(dtype):
    """Test special_logit with eps=None (no clamping)."""
    inp = torch.tensor([0.001, 0.5, 0.999], device=flag_gems.device, dtype=dtype)
    ref_inp = utils.to_reference(inp, True)
    ref_out = torch.special.logit(ref_inp, eps=None)
    res_out = flag_gems.special_logit(inp, eps=None)
    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.special_logit
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_special_logit_extreme_values(dtype):
    """Test special_logit with very large positive and negative logit values."""
    base = torch.tensor(
        [-10.0, -4.0, -1.0, 0.0, 1.0, 4.0, 10.0],
        device=flag_gems.device,
        dtype=torch.float32,
    )
    inp = torch.sigmoid(base).to(dtype=dtype)
    ref_inp = utils.to_reference(inp, True)
    ref_out = torch.special.logit(ref_inp, eps=1e-6)
    res_out = flag_gems.special_logit(inp, eps=1e-6)
    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.special_logit
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_special_logit_nan_input(dtype):
    """Test special_logit with NaN input: expect NaN output."""
    inp = torch.tensor(
        [0.0, float("nan"), 0.5, float("nan"), 1.0],
        device=flag_gems.device,
        dtype=dtype,
    )
    ref_inp = utils.to_reference(inp, True)
    ref_out = torch.special.logit(ref_inp, eps=1e-6)
    res_out = flag_gems.special_logit(inp, eps=1e-6)
    # NaN in → NaN out; compare NaN positions
    ref_nan_mask = torch.isnan(ref_out)
    res_nan_mask = torch.isnan(res_out)
    assert torch.equal(
        ref_nan_mask.cpu(), res_nan_mask.cpu()
    ), f"NaN mask mismatch: ref_nan at {ref_nan_mask}, res_nan at {res_nan_mask}"


@pytest.mark.special_logit
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_special_logit_inf_input(dtype):
    """Test special_logit with Inf input: inf is clamped to [eps, 1-eps] when eps is not None."""
    inp = torch.tensor(
        [0.5, float("inf"), float("-inf")], device=flag_gems.device, dtype=dtype
    )
    ref_inp = utils.to_reference(inp, True)
    ref_out = torch.special.logit(ref_inp, eps=1e-6)
    res_out = flag_gems.special_logit(inp, eps=1e-6)
    # NaN mask should match for both outputs
    ref_nan_mask = torch.isnan(ref_out)
    res_nan_mask = torch.isnan(res_out)
    assert torch.equal(
        ref_nan_mask.cpu(), res_nan_mask.cpu()
    ), f"NaN mask mismatch: ref_nan at {ref_nan_mask}, res_nan at {res_nan_mask}"


@pytest.mark.special_logit
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_special_logit_out_of_range(dtype):
    """Test special_logit with out-of-range values (x < 0 or x > 1)."""
    inp = torch.tensor([-0.5, 0.0, 0.5, 1.0, 1.5], device=flag_gems.device, dtype=dtype)
    ref_inp = utils.to_reference(inp, True)
    ref_out = torch.special.logit(ref_inp, eps=1e-6)
    res_out = flag_gems.special_logit(inp, eps=1e-6)
    # Use higher tolerance since float32 precision is inherently limited
    # at the singularities x≈0 and x≈1 where logit(x) diverges.
    utils.gems_assert_close(res_out, ref_out, dtype, atol=3e-2)


# --- Boundary tests for special_logit_out (out= path) ---


@pytest.mark.special_logit_out
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_special_logit_out_eps_none(dtype):
    """Test special_logit_out with eps=None (no clamping) via the out= path."""
    inp = torch.tensor([0.001, 0.5, 0.999], device=flag_gems.device, dtype=dtype)
    ref_inp = utils.to_reference(inp, True)
    ref_out = torch.special.logit(ref_inp, eps=None)
    out = torch.empty_like(inp)
    flag_gems.special_logit_out(inp, eps=None, out=out)
    utils.gems_assert_close(out, ref_out, dtype)


@pytest.mark.special_logit_out
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_special_logit_out_out_of_range(dtype):
    """Test special_logit_out with out-of-range values (x < 0 or x > 1) via the out= path."""
    inp = torch.tensor([-0.5, 0.0, 0.5, 1.0, 1.5], device=flag_gems.device, dtype=dtype)
    ref_inp = utils.to_reference(inp, True)
    ref_out = torch.special.logit(ref_inp, eps=1e-6)
    out = torch.empty_like(inp)
    flag_gems.special_logit_out(inp, eps=1e-6, out=out)
    # Use higher tolerance since float32 precision is inherently limited
    # at the singularities x≈0 and x≈1 where logit(x) diverges.
    utils.gems_assert_close(out, ref_out, dtype, atol=3e-2)


@pytest.mark.special_logit_out
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_special_logit_out_extreme_values(dtype):
    """Test special_logit_out with very large positive and negative logit values via the out= path."""
    base = torch.tensor(
        [-10.0, -4.0, -1.0, 0.0, 1.0, 4.0, 10.0],
        device=flag_gems.device,
        dtype=torch.float32,
    )
    inp = torch.sigmoid(base).to(dtype=dtype)
    ref_inp = utils.to_reference(inp, True)
    ref_out = torch.special.logit(ref_inp, eps=1e-6)
    out = torch.empty_like(inp)
    flag_gems.special_logit_out(inp, eps=1e-6, out=out)
    utils.gems_assert_close(out, ref_out, dtype)


@pytest.mark.special_logit_out
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_special_logit_out_nan_input(dtype):
    """Test special_logit_out with NaN input: expect NaN output via the out= path."""
    inp = torch.tensor(
        [0.0, float("nan"), 0.5, float("nan"), 1.0],
        device=flag_gems.device,
        dtype=dtype,
    )
    ref_inp = utils.to_reference(inp, True)
    ref_out = torch.special.logit(ref_inp, eps=1e-6)
    out = torch.empty_like(inp)
    flag_gems.special_logit_out(inp, eps=1e-6, out=out)
    # NaN in → NaN out; compare NaN positions
    ref_nan_mask = torch.isnan(ref_out)
    res_nan_mask = torch.isnan(out)
    assert torch.equal(
        ref_nan_mask.cpu(), res_nan_mask.cpu()
    ), f"NaN mask mismatch: ref_nan at {ref_nan_mask}, res_nan at {res_nan_mask}"


@pytest.mark.special_logit_out
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_special_logit_out_inf_input(dtype):
    """Test special_logit_out with Inf input: inf is clamped to [eps, 1-eps] when eps is not None, via the out= path."""
    inp = torch.tensor(
        [0.5, float("inf"), float("-inf")], device=flag_gems.device, dtype=dtype
    )
    ref_inp = utils.to_reference(inp, True)
    ref_out = torch.special.logit(ref_inp, eps=1e-6)
    out = torch.empty_like(inp)
    flag_gems.special_logit_out(inp, eps=1e-6, out=out)
    # NaN mask should match for both outputs
    ref_nan_mask = torch.isnan(ref_out)
    res_nan_mask = torch.isnan(out)
    assert torch.equal(
        ref_nan_mask.cpu(), res_nan_mask.cpu()
    ), f"NaN mask mismatch: ref_nan at {ref_nan_mask}, res_nan at {res_nan_mask}"


# ATen promotes int8/uint8 inputs to float32 (INT_TO_FLOAT promotion) and
# returns float32, so the reference runs through the native int path directly.
# logit maps 0 -> -inf, 1 -> +inf and values outside [0, 1] -> NaN; the full
# int grids cover all three regions, so the comparison uses NaN-mask equality.
@pytest.mark.special_logit
@_SKIP_ON_ASCEND
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES)
def test_special_logit_small_int(shape, dtype):
    if dtype is torch.uint8:
        inp = torch.randint(
            0, 256, shape, dtype=torch.int32, device=flag_gems.device
        ).to(dtype)
    else:
        inp = torch.randint(
            -128, 128, shape, dtype=torch.int32, device=flag_gems.device
        ).to(dtype)
    ref_inp = utils.to_reference(inp)
    ref_out = torch.special.logit(ref_inp)
    act_out = flag_gems.special_logit(inp)
    assert act_out.dtype == torch.float32
    ref_nan_mask = torch.isnan(ref_out)
    act_nan_mask = torch.isnan(act_out)
    utils.gems_assert_equal(ref_nan_mask.cpu(), act_nan_mask.cpu())
    utils.gems_assert_close(act_out, ref_out, torch.float32, equal_nan=True)


@pytest.mark.special_logit_out
@_SKIP_ON_ASCEND
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES)
def test_special_logit_out_small_int(shape, dtype):
    if dtype is torch.uint8:
        inp = torch.randint(
            0, 256, shape, dtype=torch.int32, device=flag_gems.device
        ).to(dtype)
    else:
        inp = torch.randint(
            -128, 128, shape, dtype=torch.int32, device=flag_gems.device
        ).to(dtype)
    ref_inp = utils.to_reference(inp)
    ref_out = torch.special.logit(ref_inp)
    out = torch.empty(inp.shape, dtype=torch.float32, device=flag_gems.device)
    act_out = flag_gems.special_logit_out(inp, out=out)
    assert out.dtype == torch.float32
    assert act_out.data_ptr() == out.data_ptr()
    utils.gems_assert_close(act_out, ref_out, torch.float32, equal_nan=True)


# ATen has no logit CUDA kernel for float8; the FlagGems kernel computes in
# fp32 and rounds back to the fp8 storage dtype, so the result is compared
# byte-for-byte against the fp32 reference round-tripped through the same cast.
# The value range is kept inside [0, 0.9): logit is only defined on [0, 1], and
# fp8 values that round up to exactly 1.0 would send the result through the
# +-inf -> fp8 cast, where Triton saturates to the finite fp8 max while the
# reference cast yields NaN (e4m3) — a cast-semantics gap, not a kernel error,
# so the random draw avoids that boundary.
@pytest.mark.special_logit
@pytest.mark.skipif(
    flag_gems.device != "cuda" or not utils.FP8_DTYPES,
    reason="float8 accuracy coverage requires CUDA and PyTorch float8 support",
)
@pytest.mark.parametrize("dtype", utils.FP8_DTYPES)
def test_special_logit_float8(dtype):
    """ATen logit is not implemented for float8; verify the uint8 byte pattern."""
    utils.init_seed(0)
    inp = (
        torch.rand(32, 17, dtype=torch.float32, device=flag_gems.device)
        .mul_(0.9)
        .to(dtype)
    )

    res_out = flag_gems.special_logit(inp)

    assert res_out.dtype == dtype
    ref_inp = utils.to_reference(inp)
    ref_out = torch.special.logit(ref_inp.float()).to(dtype)
    utils.gems_assert_equal(res_out.view(torch.uint8), ref_out.view(torch.uint8))


@pytest.mark.special_logit
@pytest.mark.skipif(
    flag_gems.device != "cuda" or not utils.FP8_DTYPES,
    reason="float8 accuracy coverage requires CUDA and PyTorch float8 support",
)
@pytest.mark.parametrize("dtype", utils.FP8_DTYPES)
def test_special_logit_float8_boundary(dtype):
    """logit at the fp8-representable 0/1 endpoints saturates instead of +-inf.

    logit(0) = -inf and logit(1) = +inf in fp32. The Triton fp8 store cast
    saturates +-inf to the finite fp8 max (e4m3: 448, e5m2: 57344), while the
    reference fp32->fp8 cast maps +-inf to NaN (e4m3, no inf) or +-inf (e5m2).
    This asserts the documented saturation behaviour of the kernel's store.
    """
    endpoints = torch.tensor(
        [0.0, 0.0625, 0.25, 0.5, 0.75, 1.0],
        dtype=torch.float32,
        device=flag_gems.device,
    ).to(dtype)

    res_out = flag_gems.special_logit(endpoints)

    # Saturation contract: +-inf results land on the finite fp8 max.
    info = torch.finfo(dtype)
    sat = res_out.float()
    if dtype is torch.float8_e4m3fn:
        assert torch.all(
            torch.isfinite(sat)
        ), "e4m3 saturation must yield finite values"
    else:
        neg, pos = sat <= 0, sat > 0
        assert torch.all(sat[neg] >= info.min) and torch.all(sat[pos] <= info.max)
    assert torch.isneginf(sat).sum() == 0 and torch.isposinf(sat).sum() == 0
    # Interior points match the reference cast byte-for-byte. 0.9375 is only
    # used for e4m3: in e5m2 it rounds to exactly 1.0 and would saturate.
    interior = endpoints[[1, 2, 3, 4]]
    res_int = flag_gems.special_logit(interior)
    ref_int = torch.special.logit(interior.cpu().float()).to(dtype)
    utils.gems_assert_equal(res_int.view(torch.uint8), ref_int.view(torch.uint8).cpu())
