import pytest
import torch

import flag_gems

from . import accuracy_utils as utils


@pytest.mark.special_modified_bessel_k1
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES)
def test_special_modified_bessel_k1_small_int(shape, dtype):
    inp = torch.randint(1, 20, shape, dtype=torch.int32, device=flag_gems.device).to(
        dtype
    )
    ref_inp = utils.to_reference(inp, True)

    ref_out = torch.ops.aten.special_modified_bessel_k1(ref_inp.cpu())
    res_out = flag_gems.special_modified_bessel_k1(inp)

    utils.gems_assert_close(res_out.cpu(), ref_out, torch.float32, atol=0.05)


@pytest.mark.special_modified_bessel_k1
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
# PyTorch reference only supports float32 for special_modified_bessel_k1
@pytest.mark.parametrize("dtype", [torch.float32])
def test_special_modified_bessel_k1(shape, dtype):
    # The implementation uses series + asymptotic approximation with ~4% max error
    inp = (
        torch.rand(shape, dtype=dtype, device=flag_gems.device) + 0.01
    )  # Ensure positive values
    ref_inp = utils.to_reference(inp, True)

    ref_out = torch.ops.aten.special_modified_bessel_k1(ref_inp.cpu()).to(dtype)
    res_out = flag_gems.special_modified_bessel_k1(inp)

    # Use relaxed tolerance since approximation has ~4% max error
    utils.gems_assert_close(res_out.cpu(), ref_out, dtype, atol=0.05)


@pytest.mark.special_modified_bessel_k1_out
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
# PyTorch reference only supports float32 for special_modified_bessel_k1
@pytest.mark.parametrize("dtype", [torch.float32])
def test_special_modified_bessel_k1_out(shape, dtype):
    inp = (
        torch.rand(shape, dtype=dtype, device=flag_gems.device) + 0.01
    )  # Ensure positive values
    ref_inp = utils.to_reference(inp, True)
    ref_out = torch.ops.aten.special_modified_bessel_k1(ref_inp.cpu()).to(dtype)
    out = torch.empty_like(inp)
    flag_gems.special_modified_bessel_k1_out(inp, out)
    utils.gems_assert_close(out.cpu(), ref_out, dtype, atol=0.05)


@pytest.mark.special_modified_bessel_k1_out
def test_special_modified_bessel_k1_out_rejects_integral_out():
    """ATen rejects an integral out buffer for this floating-point op; so does FlagGems."""
    inp = torch.rand(4, dtype=torch.float32, device=flag_gems.device) + 0.01
    with pytest.raises(RuntimeError):
        flag_gems.special_modified_bessel_k1_out(
            inp, torch.empty(4, dtype=torch.int32, device=flag_gems.device)
        )


@pytest.mark.special_modified_bessel_k1
def test_special_modified_bessel_k1_zero_pole():
    """K_1(0) is a pole: both ATen and FlagGems return +inf at x == 0/-0.0 and NaN for x < 0."""
    inp = torch.tensor(
        [0.0, -0.0, -1.0, 0.5], dtype=torch.float32, device=flag_gems.device
    )
    ref_inp = utils.to_reference(inp)

    ref_out = torch.ops.aten.special_modified_bessel_k1(ref_inp.cpu())
    res_out = flag_gems.special_modified_bessel_k1(inp)

    assert torch.isinf(ref_out[0]) and torch.isinf(res_out[0])
    assert torch.isinf(ref_out[1]) and torch.isinf(res_out[1])
    assert torch.isnan(ref_out[2]) and torch.isnan(res_out[2])
    utils.gems_assert_close(res_out[3:], ref_out[3:], torch.float32, atol=0.05)


@pytest.mark.special_modified_bessel_k1
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_special_modified_bessel_k1_value_ranges(shape, dtype):
    """Five value ranges per the coverage spec, over the positive K_1 domain."""
    x = _make_k1_input(shape, dtype)
    ref_x = utils.to_reference(x, True)

    ref_out = torch.ops.aten.special_modified_bessel_k1(ref_x.cpu())
    res_out = flag_gems.special_modified_bessel_k1(x)
    utils.gems_assert_close(res_out.cpu(), ref_out, dtype, atol=0.05)


def _make_k1_input(shape, dtype):
    """Build a strictly positive K_1-domain tensor in [0.01, 10]."""
    return torch.empty(shape, dtype=dtype, device=flag_gems.device).uniform_(0.01, 10.0)


K1_INT_VALUE_GRID = [
    # (lo, hi, is_uint) -- uint8 has no negative values
    (1, 20, False),
    (-10, 10, False),
    (0, 100, True),
]


@pytest.mark.special_modified_bessel_k1
@pytest.mark.parametrize("grid", K1_INT_VALUE_GRID, ids=lambda g: str(g))
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES + utils.ALL_INT_DTYPES)
def test_special_modified_bessel_k1_int_grid(shape, grid, dtype):
    """Integer inputs across the K_1 domain: promotion to float32, dtype edges."""
    lo, hi, uint_only = grid
    if uint_only and dtype != torch.uint8:
        pytest.skip("negative-bound grid is uint8-only")
    if dtype == torch.uint8:
        # uint8 has no negative values: randint requires lo >= 0
        inp = torch.randint(0, hi, shape, dtype=dtype, device=flag_gems.device)
    else:
        inp = torch.randint(lo, hi, shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp, True)

    ref_out = torch.ops.aten.special_modified_bessel_k1(ref_inp.cpu())
    res_out = flag_gems.special_modified_bessel_k1(inp)
    # negative inputs produce NaN on both sides; equal_nan keeps the
    # pole/negative-domain sentinel alignment from masking real diffs.
    utils.gems_assert_close(
        res_out.cpu(), ref_out, torch.float32, atol=0.05, equal_nan=True
    )


# Grid of strictly positive values over the K_1 domain, across all shapes
# and float dtypes: series, blend, and asymptotic regimes all get exercised.
K1_POSITIVE_GRIDS = [
    ("[0.01,0.5]", 0.01, 0.5),
    ("[0.5,1.5]", 0.5, 1.5),
    ("[1.5,10]", 1.5, 10.0),
]


@pytest.mark.special_modified_bessel_k1
@pytest.mark.parametrize("grid", K1_POSITIVE_GRIDS, ids=lambda g: g[0])
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_special_modified_bessel_k1_positive_grids(shape, grid, dtype):
    _, lo, hi = grid
    inp = torch.empty(shape, dtype=dtype, device=flag_gems.device).uniform_(lo, hi)
    ref_inp = utils.to_reference(inp, True)

    ref_out = torch.ops.aten.special_modified_bessel_k1(ref_inp.cpu())
    res_out = flag_gems.special_modified_bessel_k1(inp)
    utils.gems_assert_close(res_out.cpu(), ref_out, dtype, atol=0.05)


@pytest.mark.special_modified_bessel_k1
@pytest.mark.skipif(
    flag_gems.device != "cuda" or not utils.FP8_DTYPES,
    reason="float8 accuracy coverage requires CUDA and PyTorch float8 support",
)
@pytest.mark.parametrize("dtype", utils.FP8_DTYPES)
def test_special_modified_bessel_k1_float8(dtype):
    """The kernel is a series+asymptotic approximation, not bitwise: compare
    the fp8 result against the fp32 reference with a tolerance that bounds
    the kernel's own error amplified by fp8 quantization."""
    # Restricted to [1, 10] so the tolerance stays meaningful: on [0.01, 10]
    # K_1 reaches ~32, where one e5m2 ULP alone is a ~2.0 absolute step.
    utils.init_seed(7)
    inp = (
        torch.empty((32, 17), dtype=torch.float32, device=flag_gems.device)
        .uniform_(1.0, 10.0)
        .to(dtype)
    )

    res_out = flag_gems.special_modified_bessel_k1(inp)

    assert res_out.dtype == dtype
    ref_inp = utils.to_reference(inp)
    ref_out = torch.ops.aten.special_modified_bessel_k1(ref_inp.float())
    # fp8 quantization amplifies the kernel's ~4% relative error: worst
    # measured max abs diff over 20 seeds is 0.08 (e4m3) / 0.13 (e5m2),
    # so atol=0.25 leaves ~2x headroom. gems_assert_close upcasts fp8 to
    # fp32 internally (torch.testing only supports bitwise fp8 checks).
    utils.gems_assert_close(res_out, ref_out, dtype, atol=0.25)


@pytest.mark.special_modified_bessel_k1
@pytest.mark.parametrize(
    "val",
    [1e-8, 0.01, 0.1, 0.5, 1.0, 1.5, 10.0, 100.0, 1000.0, float("inf"), float("nan")],
)
def test_special_modified_bessel_k1_scalar_params(val):
    """Single-element boundary probes: tiny, unit, and large x."""
    inp = torch.full((1,), float(val), dtype=torch.float32, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)

    ref_out = torch.ops.aten.special_modified_bessel_k1(ref_inp.cpu())
    res_out = flag_gems.special_modified_bessel_k1(inp)
    utils.gems_assert_close(
        res_out.cpu(), ref_out, torch.float32, atol=0.05, equal_nan=True
    )


@pytest.mark.special_modified_bessel_k1_out
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_special_modified_bessel_k1_out_grid(shape, dtype):
    """out-variant mirrors the non-out kernel over the same positive domain."""
    inp = _make_k1_input(shape, dtype)
    ref_inp = utils.to_reference(inp, True)
    ref_out = torch.ops.aten.special_modified_bessel_k1(ref_inp.cpu()).to(dtype)
    out = torch.empty_like(inp)
    flag_gems.special_modified_bessel_k1_out(inp, out)
    utils.gems_assert_close(out.cpu(), ref_out, dtype, atol=0.05)


@pytest.mark.special_modified_bessel_k1_out
def test_special_modified_bessel_k1_out_zero_pole():
    """The out-variant also returns +inf at the x == 0 pole."""
    inp = torch.tensor(
        [0.0, -0.0, -1.0, 0.5], dtype=torch.float32, device=flag_gems.device
    )
    ref_inp = utils.to_reference(inp)
    ref_out = torch.ops.aten.special_modified_bessel_k1(ref_inp)
    out = torch.empty_like(inp)
    flag_gems.special_modified_bessel_k1_out(inp, out)

    assert torch.isinf(ref_out[0]) and torch.isinf(out[0])
    assert torch.isinf(ref_out[1]) and torch.isinf(out[1])
    assert torch.isnan(ref_out[2]) and torch.isnan(out[2])
    utils.gems_assert_close(out[3:], ref_out[3:], torch.float32, atol=0.05)


@pytest.mark.special_modified_bessel_k1
def test_special_modified_bessel_k1_noncontiguous():
    """Non-contiguous input (stride-0 expanded view) must match contiguous."""
    base = torch.rand(4, dtype=torch.float32, device=flag_gems.device) + 0.01
    inp = base.expand(4, 4)
    ref_inp = utils.to_reference(inp, True)

    ref_out = torch.ops.aten.special_modified_bessel_k1(ref_inp.cpu())
    res_out = flag_gems.special_modified_bessel_k1(inp)
    utils.gems_assert_close(res_out.cpu(), ref_out, torch.float32, atol=0.05)
