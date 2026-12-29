import pytest
import torch

import flag_gems

from . import accuracy_utils as utils


@pytest.mark.special_sinc
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_special_sinc(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)

    ref_out = torch.special.sinc(ref_inp)
    res_out = flag_gems.special_sinc(inp)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.special_sinc
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES)
def test_special_sinc_small_int(shape, dtype):
    inp = torch.randint(-10, 10, shape, dtype=torch.int32, device=flag_gems.device).to(
        dtype
    )
    ref_inp = utils.to_reference(inp)

    ref_out = torch.special.sinc(ref_inp)
    res_out = flag_gems.special_sinc(inp)

    utils.gems_assert_close(res_out, ref_out, torch.float32)


@pytest.mark.special_sinc
@pytest.mark.skipif(
    flag_gems.device != "cuda" or not utils.FP8_DTYPES,
    reason="float8 accuracy coverage requires CUDA and PyTorch float8 support",
)
@pytest.mark.parametrize("dtype", utils.FP8_DTYPES)
def test_special_sinc_float8(dtype):
    """ATen sinc is not implemented for float8; verify the uint8 byte pattern."""
    # Seed so the bitwise byte-pattern comparison is deterministic; the fp8
    # cast of the fp32 reference can land on a rounding boundary for a
    # handful of values when drawn at random.
    utils.init_seed(7)
    inp = torch.randn(32, 17, dtype=torch.float32, device=flag_gems.device).to(dtype)

    res_out = flag_gems.special_sinc(inp)

    assert res_out.dtype == dtype
    ref_inp = utils.to_reference(inp)
    ref_out = torch.special.sinc(ref_inp.float()).to(dtype)
    utils.gems_assert_equal(res_out.view(torch.uint8), ref_out.view(torch.uint8))


# ---------------------------------------------------------------------------
# Extended coverage: value-range grid x shape x dtype, scalar params, broadcast.
# ---------------------------------------------------------------------------

# Five value ranges per the coverage spec, over [-1, 1] plus the dtype edges.
SINC_VALUE_RANGES = [
    ("[-1,1]", -1.0, 1.0),
    ("[0,1]", 0.0, 1.0),
    ("[-1,0]", -1.0, 0.0),
    ("[0,max]", 0.0, None),
    ("[min,0]", None, 0.0),
]


def _make_sinc_input(shape, dtype, lo, hi):
    """Build a float tensor in [lo, hi] on the active device."""
    if lo is None or hi is None:
        info = torch.finfo(dtype)
        lo = info.min if lo is None else lo
        hi = info.max if hi is None else hi
    inp = torch.empty(shape, dtype=dtype, device=flag_gems.device).uniform_(lo, hi)
    return inp


@pytest.mark.special_sinc
@pytest.mark.parametrize("rng", SINC_VALUE_RANGES, ids=lambda r: r[0])
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_special_sinc_value_ranges(shape, rng, dtype):
    _, lo, hi = rng
    x = _make_sinc_input(shape, dtype, lo, hi)
    ref_x = utils.to_reference(x)

    ref_out = torch.special.sinc(ref_x)
    res_out = flag_gems.special_sinc(x)
    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


# Integer inputs: promote to float32 like ATen, across the full int domain.
SINC_INT_VALUE_GRID = [
    ("[-10,10]", -10, 10, False),
    ("[0,100]", 0, 100, True),
    ("[0,dtype_max]", 0, None, True),
    ("[dtype_min,dtype_max]", None, None, False),
]


@pytest.mark.special_sinc
@pytest.mark.parametrize("grid", SINC_INT_VALUE_GRID, ids=lambda g: g[0])
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES + utils.ALL_INT_DTYPES)
def test_special_sinc_int_grid(shape, grid, dtype):
    if flag_gems.vendor_name == "enflame" and dtype == torch.int64 and not utils.TO_CPU:
        pytest.skip(
            "enflame device-side aten sinc aborts (SIGABRT) for int64 input; "
            "use --ref cpu for int64 reference"
        )
    _, lo, hi, uint_only = grid
    info = torch.iinfo(dtype)
    lo = int(info.min) if lo is None else lo
    hi = int(info.max) if hi is None else hi
    if dtype == torch.uint8:
        # uint8 has no negative values: randint requires lo >= 0
        inp = torch.randint(max(lo, 0), hi, shape, dtype=dtype, device=flag_gems.device)
    else:
        inp = torch.randint(lo, hi, shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)

    ref_out = torch.special.sinc(ref_inp)
    res_out = flag_gems.special_sinc(inp)
    utils.gems_assert_close(res_out, ref_out, torch.float32, equal_nan=True)


@pytest.mark.special_sinc
@pytest.mark.skipif(
    flag_gems.device != "cuda" or not utils.FP8_DTYPES,
    reason="float8 accuracy coverage requires CUDA and PyTorch float8 support",
)
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FP8_DTYPES)
def test_special_sinc_fp8_grid(shape, dtype):
    """fp8 grid over the required shapes; compare bitwise after fp32 round trip."""
    utils.init_seed(7)
    inp = torch.randn(shape, dtype=torch.float32, device=flag_gems.device).to(dtype)

    res_out = flag_gems.special_sinc(inp)

    assert res_out.dtype == dtype
    ref_inp = utils.to_reference(inp)
    ref_out = torch.special.sinc(ref_inp.float()).to(dtype)
    utils.gems_assert_equal(res_out.view(torch.uint8), ref_out.view(torch.uint8))


@pytest.mark.special_sinc
def test_special_sinc_special_values():
    """sinc at 0, -0, tiny x, inf, and nan: 1.0 / nan per ATen."""
    inp = torch.tensor(
        [0.0, -0.0, 1e-8, float("inf"), float("-inf"), float("nan")],
        dtype=torch.float32,
        device=flag_gems.device,
    )
    ref_inp = utils.to_reference(inp)

    ref_out = torch.special.sinc(ref_inp)
    res_out = flag_gems.special_sinc(inp)
    utils.gems_assert_close(res_out, ref_out, torch.float32, equal_nan=True)


# Scalar params sweep: bool, int boundaries, float boundaries incl. nan/inf.
SINC_PARAMS = [
    True,
    False,
    0,
    1,
    -1,
    255,
    -255,
    2**31 - 1,
    -(2**31),
    2**63 - 1,
    -(2**63),
    0.0,
    -0.0,
    1.0,
    -1.0,
    0.5,
    -0.5,
    2.5,
    -2.5,
    float("inf"),
    float("-inf"),
    float("nan"),
]


@pytest.mark.special_sinc
@pytest.mark.parametrize("val", SINC_PARAMS)
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_special_sinc_params(shape, val, dtype):
    # int64-range scalars overflow at::Half on GPU init, matching ATen's
    # integer-scalar conversion window; skip those combos.
    if dtype is torch.float16 and isinstance(val, int) and not isinstance(val, bool):
        if not -(2**15) <= val <= 2**15 - 1:
            pytest.skip("int64-range scalar overflows fp16 in ATen")
    x = torch.full(shape, float(val), dtype=dtype, device=flag_gems.device)
    ref_x = utils.to_reference(x)

    ref_out = torch.special.sinc(ref_x)
    res_out = flag_gems.special_sinc(x)
    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


# Broadcast shapes: 1-D and multi-D broadcasts against the wider base.
SINC_BROADCAST_CASES = [
    ((16, 128, 64, 60), (60,)),
    ((16, 128, 64, 60), (1, 60)),
    ((16, 128, 64, 60), (1, 1, 64, 60)),
    ((16, 128, 64, 60), (16, 1, 1, 1)),
    ((20, 320, 15), (15,)),
    ((1024, 1024), (1,)),
]


@pytest.mark.special_sinc
@pytest.mark.parametrize("shapes", SINC_BROADCAST_CASES, ids=lambda c: str(c))
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_special_sinc_broadcast(shapes, dtype):
    # Unary op: broadcast means a stride-0 expanded view of the small tensor.
    shape, other_shape = shapes
    x = torch.randn(other_shape, dtype=dtype, device=flag_gems.device)
    expanded = x.expand(shape)
    ref_x = utils.to_reference(expanded)

    ref_out = torch.special.sinc(ref_x)
    res_out = flag_gems.special_sinc(expanded)
    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)
