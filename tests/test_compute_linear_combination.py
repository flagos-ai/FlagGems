import pytest
import torch

import flag_gems

from . import accuracy_utils as utils

FLOAT_DTYPES = utils.FLOAT_DTYPES


# Extra shapes probing higher-rank inputs (input has more dims than 2).
HIGHER_RANK_SHAPES = [
    (3, 4, 12),  # input shape (4, 2, 6) -> flattened k = 12
    (2, 8, 64),  # input shape (8, 8, 8) -> flattened k = 64
]


# (m, n, k): coefficients is (m, n), input is (n, k)
MNK_SHAPES = [
    (1, 1, 1),
    (3, 4, 5),
    (8, 16, 32),
    (2, 64, 128),
    (32, 64, 128),
    (5, 17, 3),  # non-power-of-two remainder
]


# Ascend Triton (BiShengHIR) miscompiles the scalar kernel's coefficient row
# addressing for M > 1: every output row collapses to row 0, so the byte
# cases disagree with ATen. The whole file is already quarantined in the
# Ascend daily blacklist; gate the int8/uint8 cases here so per-PR runs skip
# them too.
_SKIP_BYTE_ON_ASCEND = pytest.mark.skipif(
    flag_gems.vendor_name == "ascend",
    reason=(
        "Ascend Triton miscompiles the scalar kernel's coefficient row "
        "addressing for M>1 (all output rows collapse to row 0); this file "
        "is quarantined in the Ascend daily blacklist"
    ),
)


@pytest.mark.compute_linear_combination
@pytest.mark.parametrize("m, n, k", MNK_SHAPES)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_compute_linear_combination(m, n, k, dtype):
    inp = torch.randn((n, k), dtype=dtype, device=flag_gems.device)
    coeffs = torch.randn((m, n), dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp, True)
    ref_coeffs = utils.to_reference(coeffs, True)

    ref_out = torch._compute_linear_combination(ref_inp, ref_coeffs)
    res_out = flag_gems._compute_linear_combination(inp, coeffs)

    utils.gems_assert_close(res_out, ref_out, dtype, reduce_dim=n)


@pytest.mark.compute_linear_combination
@pytest.mark.parametrize("m, n, k", HIGHER_RANK_SHAPES)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_compute_linear_combination_higher_rank(m, n, k, dtype):
    # input of shape (n, a, b) so the flattened remainder is k = a*b
    a, b = 2, k // 2
    inp = torch.randn((n, a, b), dtype=dtype, device=flag_gems.device)
    coeffs = torch.randn((m, n), dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp, True)
    ref_coeffs = utils.to_reference(coeffs, True)

    ref_out = torch._compute_linear_combination(ref_inp, ref_coeffs)
    res_out = flag_gems._compute_linear_combination(inp, coeffs)

    utils.gems_assert_close(res_out, ref_out, dtype, reduce_dim=n)


@pytest.mark.compute_linear_combination
@pytest.mark.parametrize("m, n, k", [(2, 8, 64), (4, 16, 32)])
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_compute_linear_combination_extreme(m, n, k, dtype):
    # All-zero input: result must be zero.
    inp = torch.zeros((n, k), dtype=dtype, device=flag_gems.device)
    coeffs = torch.zeros((m, n), dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)
    ref_coeffs = utils.to_reference(coeffs)

    ref_out = torch._compute_linear_combination(ref_inp, ref_coeffs)
    res_out = flag_gems._compute_linear_combination(inp, coeffs)

    utils.gems_assert_close(res_out, ref_out, dtype, reduce_dim=n)


@pytest.mark.compute_linear_combination_out
@pytest.mark.parametrize("m, n, k", MNK_SHAPES)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_compute_linear_combination_out(m, n, k, dtype):
    inp = torch.randn((n, k), dtype=dtype, device=flag_gems.device)
    coeffs = torch.randn((m, n), dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp, True)
    ref_coeffs = utils.to_reference(coeffs, True)

    # ``aten::_compute_linear_combination.out`` accumulates into ``out`` rather
    # than overwriting it, so the reference buffer must be zero-initialised;
    # ``torch.empty`` would leak stale values into the result.
    ref_out = torch.zeros((m, k), dtype=ref_inp.dtype, device=ref_inp.device)
    torch.ops.aten._compute_linear_combination.out(ref_inp, ref_coeffs, out=ref_out)
    out = torch.zeros((m, k), dtype=dtype, device=flag_gems.device)
    res_out = flag_gems._compute_linear_combination_out(inp, coeffs, out=out)

    assert res_out is out
    utils.gems_assert_close(out, ref_out, dtype, reduce_dim=n)


@pytest.mark.compute_linear_combination_out
@_SKIP_BYTE_ON_ASCEND
@pytest.mark.parametrize("m, n, k", MNK_SHAPES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES)
def test_compute_linear_combination_out_byte(m, n, k, dtype):
    # Native _compute_linear_combination accepts int8/uint8 and keeps the
    # integer output dtype (sums wrap mod 2**bits on both sides); the .out
    # variant accumulates into the integer out buffer.
    if dtype == torch.uint8:
        inp = torch.randint(0, 8, (n, k), dtype=dtype, device=flag_gems.device)
        coeffs = torch.randint(0, 8, (m, n), dtype=dtype, device=flag_gems.device)
    else:
        inp = torch.randint(-8, 8, (n, k), dtype=dtype, device=flag_gems.device)
        coeffs = torch.randint(-8, 8, (m, n), dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)
    ref_coeffs = utils.to_reference(coeffs)

    ref_out = torch.zeros((m, k), dtype=ref_inp.dtype, device=ref_inp.device)
    torch.ops.aten._compute_linear_combination.out(ref_inp, ref_coeffs, out=ref_out)
    out = torch.zeros((m, k), dtype=dtype, device=flag_gems.device)
    res_out = flag_gems._compute_linear_combination_out(inp, coeffs, out=out)

    assert res_out is out
    utils.gems_assert_close(out, ref_out, dtype, reduce_dim=n)


@pytest.mark.compute_linear_combination_out
@pytest.mark.parametrize("m, n, k", [(2, 8, 64), (4, 16, 32)])
@pytest.mark.parametrize("dtype", utils.FP8_DTYPES)
def test_compute_linear_combination_out_fp8(m, n, k, dtype):
    # Native CUDA _compute_linear_combination is not implemented for fp8;
    # FlagGems supports it, so the reference runs through float32. The .out
    # variant accumulates into the fp8 out buffer, which loses more
    # precision than the fp32 reference, so compare with a loose absolute
    # tolerance scaled by the fp8 quantum (same as the non-out fp8 test).
    inp = (
        torch.randn((n, k), dtype=torch.float32, device=flag_gems.device)
        .clamp(-2, 2)
        .to(dtype)
    )
    coeffs = (
        torch.randn((m, n), dtype=torch.float32, device=flag_gems.device)
        .clamp(-2, 2)
        .to(dtype)
    )

    ref_inp = utils.to_reference(inp.float())
    ref_coeffs = utils.to_reference(coeffs.float())
    ref_out = torch.zeros((m, k), dtype=torch.float32, device=ref_inp.device)
    torch.ops.aten._compute_linear_combination.out(ref_inp, ref_coeffs, out=ref_out)
    out = torch.zeros((m, k), dtype=dtype, device=flag_gems.device)
    res_out = flag_gems._compute_linear_combination_out(inp, coeffs, out=out)

    assert res_out is out
    assert out.dtype == dtype
    utils.gems_assert_close(
        out.float(),
        ref_out.to(torch.float32),
        torch.float32,
        reduce_dim=n,
        atol=0.5,
    )


@pytest.mark.compute_linear_combination
@_SKIP_BYTE_ON_ASCEND
@pytest.mark.parametrize("m, n, k", MNK_SHAPES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES)
def test_compute_linear_combination_byte(m, n, k, dtype):
    # Native _compute_linear_combination accepts int8/uint8 and keeps the
    # integer output dtype (sums wrap mod 2**bits on both sides).
    if dtype == torch.uint8:
        inp = torch.randint(0, 8, (n, k), dtype=dtype, device=flag_gems.device)
        coeffs = torch.randint(0, 8, (m, n), dtype=dtype, device=flag_gems.device)
    else:
        inp = torch.randint(-8, 8, (n, k), dtype=dtype, device=flag_gems.device)
        coeffs = torch.randint(-8, 8, (m, n), dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)
    ref_coeffs = utils.to_reference(coeffs)

    ref_out = torch._compute_linear_combination(ref_inp, ref_coeffs)
    res_out = flag_gems._compute_linear_combination(inp, coeffs)

    utils.gems_assert_close(res_out, ref_out, dtype, reduce_dim=n)


@pytest.mark.compute_linear_combination
@pytest.mark.parametrize("m, n, k", [(2, 8, 64), (4, 16, 32)])
@pytest.mark.parametrize("dtype", utils.FP8_DTYPES)
def test_compute_linear_combination_fp8(m, n, k, dtype):
    # Native CUDA _compute_linear_combination is not implemented for fp8;
    # FlagGems supports it, so the reference runs through float32.
    inp = (
        torch.randn((n, k), dtype=torch.float32, device=flag_gems.device)
        .clamp(-2, 2)
        .to(dtype)
    )
    coeffs = (
        torch.randn((m, n), dtype=torch.float32, device=flag_gems.device)
        .clamp(-2, 2)
        .to(dtype)
    )

    ref_inp = utils.to_reference(inp.float())
    ref_coeffs = utils.to_reference(coeffs.float())
    ref_out = torch._compute_linear_combination(ref_inp, ref_coeffs)
    res_out = flag_gems._compute_linear_combination(inp, coeffs)

    assert res_out.dtype == dtype
    # Accumulating in fp8 (the gems kernel keeps fp8 storage between adds) loses
    # more precision than the fp32 reference, so compare with a loose absolute
    # tolerance scaled by the fp8 quantum.
    utils.gems_assert_close(
        res_out.float(),
        ref_out.to(torch.float32),
        torch.float32,
        reduce_dim=n,
        atol=0.5,
    )


# ---------------------------------------------------------------------------
# Extended coverage: (m, n, k) grid, value-range grid, higher-rank, _out.
# ---------------------------------------------------------------------------

# Coefficients must have exactly as many columns as input.shape[0] (ATen
# rejects anything else), so these probes sweep contraction/edge sizes with
# m and n varied independently: m=1/n=1 rows, m>n, non-square, and both
# operands wider than the tile sizes used by the kernel.
CLC_MNK_GRID = [
    (1, 1, 1),
    (1, 8, 16),
    (8, 1, 16),
    (4, 16, 4),
    (16, 4, 4),
    (3, 5, 7),  # all non-power-of-two
    (7, 33, 65),  # odd sizes past typical tile widths
    (2, 64, 1024),  # long flattened remainder
    (64, 2, 128),  # many output rows
    (5, 320, 64),  # 2D model-like contraction
]


@pytest.mark.compute_linear_combination
@pytest.mark.parametrize(
    "m, n, k", CLC_MNK_GRID, ids=[f"m{c[0]}-n{c[1]}-k{c[2]}" for c in CLC_MNK_GRID]
)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_compute_linear_combination_mnk_grid(m, n, k, dtype):
    inp = torch.randn((n, k), dtype=dtype, device=flag_gems.device)
    coeffs = torch.randn((m, n), dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp, True)
    ref_coeffs = utils.to_reference(coeffs, True)

    ref_out = torch._compute_linear_combination(ref_inp, ref_coeffs)
    res_out = flag_gems._compute_linear_combination(inp, coeffs)

    assert res_out.shape == (m, k)
    utils.gems_assert_close(res_out, ref_out, dtype, reduce_dim=n)


@pytest.mark.compute_linear_combination
@_SKIP_BYTE_ON_ASCEND
@pytest.mark.parametrize(
    "m, n, k", CLC_MNK_GRID, ids=[f"m{c[0]}-n{c[1]}-k{c[2]}" for c in CLC_MNK_GRID]
)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES)
def test_compute_linear_combination_byte_mnk_grid(m, n, k, dtype):
    # int8/uint8 keep the integer output dtype (sums wrap mod 2**bits on both
    # sides); small draw ranges keep the wrap behaviour comparable to ATen's.
    if dtype == torch.uint8:
        inp = torch.randint(0, 8, (n, k), dtype=dtype, device=flag_gems.device)
        coeffs = torch.randint(0, 8, (m, n), dtype=dtype, device=flag_gems.device)
    else:
        inp = torch.randint(-8, 8, (n, k), dtype=dtype, device=flag_gems.device)
        coeffs = torch.randint(-8, 8, (m, n), dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)
    ref_coeffs = utils.to_reference(coeffs)

    ref_out = torch._compute_linear_combination(ref_inp, ref_coeffs)
    res_out = flag_gems._compute_linear_combination(inp, coeffs)

    utils.gems_assert_close(res_out, ref_out, dtype, reduce_dim=n)


CLC_VALUE_RANGES = [
    ("[-1,1]", -1.0, 1.0),
    ("[0,1]", 0.0, 1.0),
    ("[-1,0]", -1.0, 0.0),
    ("[0,max]", 0.0, None),
    ("[min,0]", None, 0.0),
]


def _make_clc_input(shape, dtype, lo, hi):
    """Build a float tensor in [lo, hi] (None = dtype edge, capped for fp32 mul)."""
    if dtype is torch.float32 and (lo is None or hi is None):
        # Full fp32 range overflows the accumulation against CPU; cap to a
        # large-but-safe magnitude that still exercises wide dynamic range.
        lo = -1e12 if lo is None else lo
        hi = 1e12 if hi is None else hi
    elif lo is None or hi is None:
        info = torch.finfo(dtype)
        lo = info.min if lo is None else lo
        hi = info.max if hi is None else hi
    return torch.empty(shape, dtype=dtype, device=flag_gems.device).uniform_(lo, hi)


@pytest.mark.compute_linear_combination
@pytest.mark.parametrize("rng", CLC_VALUE_RANGES, ids=lambda r: r[0])
@pytest.mark.parametrize("m, n, k", [(3, 8, 64), (2, 16, 1024)])
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_compute_linear_combination_value_ranges(m, n, k, rng, dtype):
    # inp and coeffs each span the same range; the contraction accumulates
    # over n, so wide ranges stress the reduction far more than randn does.
    _, lo, hi = rng
    inp = _make_clc_input((n, k), dtype, lo, hi)
    coeffs = _make_clc_input((m, n), dtype, lo, hi)
    ref_inp = utils.to_reference(inp, True)
    ref_coeffs = utils.to_reference(coeffs, True)

    ref_out = torch._compute_linear_combination(ref_inp, ref_coeffs)
    res_out = flag_gems._compute_linear_combination(inp, coeffs)

    utils.gems_assert_close(res_out, ref_out, dtype, reduce_dim=n)


@pytest.mark.compute_linear_combination_out
@pytest.mark.parametrize("rng", CLC_VALUE_RANGES, ids=lambda r: r[0])
@pytest.mark.parametrize("m, n, k", [(3, 8, 64), (2, 16, 1024)])
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_compute_linear_combination_out_value_ranges(m, n, k, rng, dtype):
    # ``_out`` accumulates into the caller's buffer; sweeping the value ranges
    # over that accumulate path checks the add-into-out branch, not just the
    # fresh-allocation one covered by the existing tests.
    _, lo, hi = rng
    inp = _make_clc_input((n, k), dtype, lo, hi)
    coeffs = _make_clc_input((m, n), dtype, lo, hi)
    ref_inp = utils.to_reference(inp, True)
    ref_coeffs = utils.to_reference(coeffs, True)

    ref_out = torch.zeros((m, k), dtype=ref_inp.dtype, device=ref_inp.device)
    torch.ops.aten._compute_linear_combination.out(ref_inp, ref_coeffs, out=ref_out)
    out = torch.zeros((m, k), dtype=dtype, device=flag_gems.device)
    res_out = flag_gems._compute_linear_combination_out(inp, coeffs, out=out)

    assert res_out is out
    utils.gems_assert_close(out, ref_out, dtype, reduce_dim=n)


# Input ranks 3..5 flatten dims 1..N-1 into the P axis; coefficients stays
# 2D (m, n) — ATen rejects coefficient ranks/shapes whose last dim does not
# match input.shape[0].
CLC_RANK_CASES = [
    (2, 8, (2, 4)),  # (n, 2, 4) -> P = 8
    (2, 8, (4, 4, 4)),  # (n, 4, 4, 4) -> P = 64
    (2, 8, (4, 4, 4, 4)),  # (n, 4, 4, 4, 4) -> P = 256
    (3, 16, (20, 5, 3)),  # (n, 20, 5, 3) -> P = 300
]


@pytest.mark.compute_linear_combination
@pytest.mark.parametrize("m, n, tail", CLC_RANK_CASES, ids=str)
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_compute_linear_combination_rank(m, n, tail, dtype):
    # Input ranks 3..5 flatten dims 1..N-1 into the contraction remainder.
    inp = torch.randn((n, *tail), dtype=dtype, device=flag_gems.device)
    coeffs = torch.randn((m, n), dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp, True)
    ref_coeffs = utils.to_reference(coeffs, True)

    ref_out = torch._compute_linear_combination(ref_inp, ref_coeffs)
    res_out = flag_gems._compute_linear_combination(inp, coeffs)

    assert res_out.shape == ref_out.shape
    utils.gems_assert_close(res_out, ref_out, dtype, reduce_dim=n)


@pytest.mark.compute_linear_combination
@pytest.mark.parametrize("m, n, k", [(2, 8, 64), (4, 16, 32)])
@pytest.mark.parametrize("dtype", FLOAT_DTYPES)
def test_compute_linear_combination_special_values(m, n, k, dtype):
    # ±0.0, ±inf, nan and the dtype max must flow through the accumulation
    # exactly as ATen's propagation rules dictate (nan/inf dominate the sum).
    info = torch.finfo(dtype)
    sentinels = [
        0.0,
        -0.0,
        info.max,
        -info.max,
        float("inf"),
        float("-inf"),
        float("nan"),
    ]
    inp = (
        torch.tensor(sentinels, dtype=dtype, device=flag_gems.device)
        .repeat((n * k // 7) + 1)[: n * k]
        .reshape(n, k)
        .contiguous()
    )
    coeffs = torch.ones((m, n), dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp, True)
    ref_coeffs = utils.to_reference(coeffs, True)

    ref_out = torch._compute_linear_combination(ref_inp, ref_coeffs)
    res_out = flag_gems._compute_linear_combination(inp, coeffs)

    utils.gems_assert_close(res_out, ref_out, dtype, reduce_dim=n, equal_nan=True)
