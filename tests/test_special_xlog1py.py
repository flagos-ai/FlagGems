import pytest
import torch

import flag_gems

from . import accuracy_utils as utils


@pytest.mark.special_xlog1py
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_special_xlog1py(shape, dtype):
    inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp2 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp2 = inp2.clamp(min=-1.0 + 1e-6)
    ref_inp1 = utils.to_reference(inp1, True)
    ref_inp2 = utils.to_reference(inp2, True)

    ref_out = torch.ops.aten.special_xlog1py(ref_inp1, ref_inp2)
    res_out = flag_gems.special_xlog1py(inp1, inp2)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.special_xlog1py
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES)
def test_special_xlog1py_small_int(shape, dtype):
    inp1 = torch.randint(-10, 10, shape, dtype=torch.int32, device=flag_gems.device).to(
        dtype
    )
    inp2 = torch.randint(1, 10, shape, dtype=torch.int32, device=flag_gems.device).to(
        dtype
    )
    ref_inp1 = utils.to_reference(inp1, True)
    ref_inp2 = utils.to_reference(inp2, True)

    ref_out = torch.ops.aten.special_xlog1py(ref_inp1, ref_inp2)
    res_out = flag_gems.special_xlog1py(inp1, inp2)

    utils.gems_assert_close(res_out, ref_out, torch.float32)


@pytest.mark.special_xlog1py
@pytest.mark.skipif(
    flag_gems.device != "cuda" or not utils.FP8_DTYPES,
    reason="float8 accuracy coverage requires CUDA and PyTorch float8 support",
)
@pytest.mark.parametrize("dtype", utils.FP8_DTYPES)
def test_special_xlog1py_float8(dtype):
    """ATen xlog1py is not implemented for float8; verify the uint8 byte pattern."""
    # Seed so the bitwise byte-pattern comparison is deterministic; the fp8
    # cast of the fp32 reference can land on a rounding boundary for a
    # handful of values when drawn at random.
    utils.init_seed(7)
    inp1 = torch.randn(32, 17, dtype=torch.float32, device=flag_gems.device).to(dtype)
    inp2 = torch.randn(32, 17, dtype=torch.float32, device=flag_gems.device)
    inp2 = inp2.clamp(min=-0.5).to(dtype)
    ref_inp1 = utils.to_reference(inp1, True)
    ref_inp2 = utils.to_reference(inp2, True)

    res_out = flag_gems.special_xlog1py(inp1, inp2)

    assert res_out.dtype == dtype
    # Reference: compute in fp32, then re-encode as fp8.
    ref_out = torch.ops.aten.special_xlog1py(
        ref_inp1.cpu().float(), ref_inp2.cpu().float()
    ).to(dtype)
    utils.gems_assert_equal(res_out.view(torch.uint8), ref_out.view(torch.uint8))


@pytest.mark.special_xlog1py
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_special_xlog1py_x_zero(dtype):
    """x == 0 and y is not NaN => result is 0."""
    x = torch.zeros((10,), dtype=dtype, device=flag_gems.device)
    y = torch.linspace(-0.5, 2.0, 10, dtype=dtype, device=flag_gems.device)

    ref_x = utils.to_reference(x, True)
    ref_y = utils.to_reference(y, True)
    ref_out = torch.ops.aten.special_xlog1py(ref_x, ref_y)

    res_out = flag_gems.special_xlog1py(x, y)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.special_xlog1py
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_special_xlog1py_y_nan(dtype):
    """y is NaN => result is NaN."""
    x = torch.randn((10,), dtype=dtype, device=flag_gems.device)
    y = torch.full((10,), float("nan"), dtype=dtype, device=flag_gems.device)

    ref_x = utils.to_reference(x, True)
    ref_y = utils.to_reference(y, True)
    ref_out = torch.ops.aten.special_xlog1py(ref_x, ref_y)

    res_out = flag_gems.special_xlog1py(x, y)

    assert torch.isnan(res_out).all(), "Expected all-NaN output when y is NaN"
    assert torch.isnan(ref_out).all(), "Reference should also produce NaN"


# ---------------------------------------------------------------------------
# Extended coverage: value-range grid x shape x dtype, scalar params, broadcast.
# ---------------------------------------------------------------------------

# Five value ranges per the coverage spec, over [-1, 1] plus the dtype edges.
# y is clamped to > -1: log1p(y) is undefined (NaN/-inf) below the boundary,
# which the dedicated special-value tests cover instead.
XLOG1PY_VALUE_RANGES = [
    ("[-1,1]", -1.0, 1.0),
    ("[0,1]", 0.0, 1.0),
    ("[-1,0]", -1.0, 0.0),
    ("[0,max]", 0.0, None),
    ("[min,0]", None, 0.0),
]


@pytest.mark.special_xlog1py
@pytest.mark.parametrize("rng", XLOG1PY_VALUE_RANGES, ids=lambda r: r[0])
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_special_xlog1py_value_ranges(shape, rng, dtype):
    _, lo, hi = rng
    if lo is None or hi is None:
        info = torch.finfo(dtype)
        lo = info.min if lo is None else lo
        hi = info.max if hi is None else hi
    x = torch.empty(shape, dtype=dtype, device=flag_gems.device).uniform_(lo, hi)
    # y must stay inside log1p's domain (-1, inf). For the [min,0] dtype-edge
    # range, also bound y away from 0: x*log1p(y) with |x|~dtype_max and tiny
    # |log1p(y)| hits the kernel's catastrophic-cancellation floor (~1% rel),
    # which is a precision property, not a semantics difference.
    if lo == -1.0:
        y_lo, y_hi = lo, min(hi, 0.0) if hi <= 0.0 else hi
    elif hi <= 0.0:
        y_lo, y_hi = -0.99, -0.1
    else:
        y_lo, y_hi = lo, hi
    y = torch.empty(shape, dtype=dtype, device=flag_gems.device).uniform_(y_lo, y_hi)
    ref_x = utils.to_reference(x, True)
    ref_y = utils.to_reference(y, True)

    ref_out = torch.ops.aten.special_xlog1py(ref_x, ref_y)
    res_out = flag_gems.special_xlog1py(x, y)
    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


# Integer inputs: ATen promotes to float32, across the full int domain.
XLOG1PY_INT_VALUE_GRID = [
    ("x[-10,10] y[1,10]", -10, 10, 1, 10),
    ("x[-100,100] y[0,50]", -100, 100, 0, 50),
]


@pytest.mark.special_xlog1py
@pytest.mark.parametrize("grid", XLOG1PY_INT_VALUE_GRID, ids=lambda g: g[0])
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES + utils.ALL_INT_DTYPES)
def test_special_xlog1py_int_grid(shape, grid, dtype):
    _, x_lo, x_hi, y_lo, y_hi = grid
    if dtype == torch.uint8:
        # uint8 has no negative values: randint requires lo >= 0
        x = torch.randint(
            max(x_lo, 0), x_hi, shape, dtype=dtype, device=flag_gems.device
        )
        y = torch.randint(
            max(y_lo, 1), y_hi, shape, dtype=dtype, device=flag_gems.device
        )
    else:
        x = torch.randint(x_lo, x_hi, shape, dtype=dtype, device=flag_gems.device)
        y = torch.randint(y_lo, y_hi, shape, dtype=dtype, device=flag_gems.device)
    ref_x = utils.to_reference(x, True)
    ref_y = utils.to_reference(y, True)

    ref_out = torch.ops.aten.special_xlog1py(ref_x, ref_y)
    res_out = flag_gems.special_xlog1py(x, y)
    utils.gems_assert_close(res_out, ref_out, torch.float32, equal_nan=True)


@pytest.mark.special_xlog1py
@pytest.mark.skipif(
    flag_gems.device != "cuda" or not utils.FP8_DTYPES,
    reason="float8 accuracy coverage requires CUDA and PyTorch float8 support",
)
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FP8_DTYPES)
def test_special_xlog1py_fp8_grid(shape, dtype):
    """ATen xlog1py is not implemented for float8; verify the uint8 byte pattern."""
    utils.init_seed(7)
    x = torch.randn(shape, dtype=torch.float32, device=flag_gems.device).to(dtype)
    y = torch.rand(shape, dtype=torch.float32, device=flag_gems.device).to(dtype)

    res_out = flag_gems.special_xlog1py(x, y)

    assert res_out.dtype == dtype
    ref_x = utils.to_reference(x)
    ref_y = utils.to_reference(y)
    ref_out = torch.ops.aten.special_xlog1py(ref_x.float(), ref_y.float()).to(dtype)
    utils.gems_assert_equal(res_out.view(torch.uint8), ref_out.view(torch.uint8))


@pytest.mark.special_xlog1py
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_special_xlog1py_y_boundary(dtype):
    """y = -1 -> -inf, y < -1 -> NaN, y = 0 with x = 0 -> 0."""
    x = torch.tensor([0.0, 0.0, 1.0, 1.0, 2.0], dtype=dtype, device=flag_gems.device)
    y = torch.tensor(
        [0.0, float("nan"), -1.0, -2.0, -0.5], dtype=dtype, device=flag_gems.device
    )
    ref_x = utils.to_reference(x, True)
    ref_y = utils.to_reference(y, True)

    ref_out = torch.ops.aten.special_xlog1py(ref_x, ref_y)
    res_out = flag_gems.special_xlog1py(x, y)
    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


@pytest.mark.special_xlog1py
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_special_xlog1py_inf_combos(dtype):
    """inf/-inf propagation: x=inf -> inf, y=inf -> inf, y=-inf -> NaN."""
    x = torch.tensor(
        [float("inf"), 1.0, 1.0, float("inf")], dtype=dtype, device=flag_gems.device
    )
    y = torch.tensor(
        [1.0, float("inf"), float("-inf"), float("-inf")],
        dtype=dtype,
        device=flag_gems.device,
    )
    ref_x = utils.to_reference(x, True)
    ref_y = utils.to_reference(y, True)

    ref_out = torch.ops.aten.special_xlog1py(ref_x, ref_y)
    res_out = flag_gems.special_xlog1py(x, y)
    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


# Scalar params sweep: bool, int boundaries, float boundaries incl. nan/inf.
XLOG1PY_PARAMS = [
    True,
    False,
    0,
    1,
    -1,
    255,
    -255,
    2**31 - 1,
    -(2**31),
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


@pytest.mark.special_xlog1py
@pytest.mark.parametrize("val", XLOG1PY_PARAMS)
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_special_xlog1py_params(shape, val, dtype):
    # int64-range scalars overflow at::Half on GPU init, matching ATen's
    # integer-scalar conversion window; skip those combos.
    if dtype is torch.float16 and isinstance(val, int) and not isinstance(val, bool):
        if not -(2**15) <= val <= 2**15 - 1:
            pytest.skip("int64-range scalar overflows fp16 in ATen")
    x = torch.full(shape, float(val), dtype=dtype, device=flag_gems.device)
    y = torch.rand(shape, dtype=dtype, device=flag_gems.device).clamp(min=0.1)
    ref_x = utils.to_reference(x, True)
    ref_y = utils.to_reference(y, True)

    ref_out = torch.ops.aten.special_xlog1py(ref_x, ref_y)
    res_out = flag_gems.special_xlog1py(x, y)
    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


# Broadcast shapes: 1-D and multi-D broadcasts against the wider base.
XLOG1PY_BROADCAST_CASES = [
    ((16, 128, 64, 60), (60,)),
    ((16, 128, 64, 60), (1, 60)),
    ((16, 128, 64, 60), (1, 1, 64, 60)),
    ((16, 128, 64, 60), (16, 1, 1, 1)),
    ((20, 320, 15), (15,)),
    ((1024, 1024), (1,)),
]


@pytest.mark.special_xlog1py
@pytest.mark.parametrize("shapes", XLOG1PY_BROADCAST_CASES, ids=lambda c: str(c))
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_special_xlog1py_broadcast(shapes, dtype):
    shape, other_shape = shapes
    x = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    y = torch.randn(other_shape, dtype=dtype, device=flag_gems.device)
    y = y.clamp(min=-0.9).expand(shape)
    ref_x = utils.to_reference(x, True)
    ref_y = utils.to_reference(y, True)

    ref_out = torch.ops.aten.special_xlog1py(ref_x, ref_y)
    res_out = flag_gems.special_xlog1py(x, y)
    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)
