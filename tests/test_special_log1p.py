import pytest
import torch

import flag_gems

from . import accuracy_utils as utils


@pytest.mark.special_log1p
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_special_log1p(shape, dtype):
    utils.init_seed(0)
    inp = torch.rand(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp.clone())
    ref_out = torch.special.log1p(ref_inp)
    res_out = flag_gems.special_log1p(inp)
    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.special_log1p
@pytest.mark.skipif(
    flag_gems.device != "cuda" or not utils.FP8_DTYPES,
    reason="float8 accuracy coverage requires CUDA and PyTorch float8 support",
)
@pytest.mark.parametrize("dtype", utils.FP8_DTYPES)
def test_special_log1p_float8(dtype):
    """ATen log1p is not implemented for float8; verify the uint8 byte pattern."""
    utils.init_seed(0)
    inp = torch.rand(32, 17, dtype=torch.float32, device=flag_gems.device).to(dtype)

    res_out = flag_gems.special_log1p(inp)

    assert res_out.dtype == dtype
    ref_inp = utils.to_reference(inp)
    ref_out = torch.special.log1p(ref_inp.float()).to(dtype)
    utils.gems_assert_equal(res_out.view(torch.uint8), ref_out.view(torch.uint8))


@pytest.mark.special_log1p
@pytest.mark.parametrize("inp", [1.0, 5, -0.5])
def test_special_log1p_non_tensor(inp):
    ref_out = torch.special.log1p(torch.tensor(inp, dtype=torch.float32))
    res_out = flag_gems.special_log1p(inp)
    utils.gems_assert_close(ref_out, res_out, torch.float32)


@pytest.mark.special_log1p_out
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_special_log1p_out(shape, dtype):
    utils.init_seed(0)
    inp = torch.rand(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp.clone())
    ref_out_buf = torch.empty(shape, dtype=ref_inp.dtype, device=ref_inp.device)
    ref_out = torch.ops.aten.special_log1p.out(ref_inp, out=ref_out_buf)
    res_out_buf = torch.empty(shape, dtype=dtype, device=flag_gems.device)
    res_out = flag_gems.special_log1p_out(inp, res_out_buf)
    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.special_log1p
def test_special_log1p_negative():
    """Test special_log1p with negative inputs, including x <= -1."""
    inp = torch.tensor(
        [-0.5, -0.99, -1.0, -2.0], dtype=torch.float32, device=flag_gems.device
    )
    ref_inp = utils.to_reference(inp.clone())
    ref_out = torch.special.log1p(ref_inp)
    res_out = flag_gems.special_log1p(inp)
    utils.gems_assert_close(res_out, ref_out, torch.float32, equal_nan=True)


@pytest.mark.special_log1p
def test_special_log1p_nan_inf():
    """Test special_log1p with NaN and Inf inputs."""
    inp = torch.tensor(
        [float("nan"), float("inf"), float("-inf")],
        dtype=torch.float32,
        device=flag_gems.device,
    )
    ref_inp = utils.to_reference(inp.clone())
    ref_out = torch.special.log1p(ref_inp)
    res_out = flag_gems.special_log1p(inp)
    utils.gems_assert_close(res_out, ref_out, torch.float32, equal_nan=True)


@pytest.mark.skipif(
    not utils.fp64_is_supported,
    reason="device reports no fp64 support (support_fp64=False): an fp64 tensor "
    "silently materializes as fp32, so the fp64 dtype/value contract cannot hold",
)
@pytest.mark.special_log1p
def test_special_log1p_small_values():
    """Test special_log1p precision for very small values."""
    inp = torch.tensor(
        [1e-15, 1e-10, 1e-8, 1e-5, -1e-5, -1e-8],
        dtype=torch.float64,
        device=flag_gems.device,
    )
    ref_inp = utils.to_reference(inp.clone())
    ref_out = torch.special.log1p(ref_inp)
    res_out = flag_gems.special_log1p(inp)
    utils.gems_assert_close(res_out, ref_out, torch.float64)


# ---------------------------------------------------------------------------
# Extended coverage: value-range grid x shape x dtype, scalar params, broadcast.
# ---------------------------------------------------------------------------

# Five value ranges per the coverage spec, over [-1, 1] plus the dtype edges.
LOG1P_OUT_VALUE_RANGES = [
    ("[-1,1]", -1.0, 1.0),
    ("[0,1]", 0.0, 1.0),
    ("[-1,0]", -1.0, 0.0),
    ("[0,max]", 0.0, None),
    ("[min,0]", None, 0.0),
]


@pytest.mark.special_log1p_out
@pytest.mark.parametrize("rng", LOG1P_OUT_VALUE_RANGES, ids=lambda r: r[0])
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_special_log1p_out_value_ranges(shape, rng, dtype):
    _, lo, hi = rng
    if lo is None or hi is None:
        info = torch.finfo(dtype)
        lo = info.min if lo is None else lo
        hi = info.max if hi is None else hi
    inp = torch.empty(shape, dtype=dtype, device=flag_gems.device).uniform_(lo, hi)
    ref_inp = utils.to_reference(inp.clone())
    ref_out_buf = torch.empty(shape, dtype=ref_inp.dtype, device=ref_inp.device)
    ref_out = torch.ops.aten.special_log1p.out(ref_inp, out=ref_out_buf)
    res_out_buf = torch.empty(shape, dtype=dtype, device=flag_gems.device)
    res_out = flag_gems.special_log1p_out(inp, res_out_buf)
    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


@pytest.mark.special_log1p_out
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES)
def test_special_log1p_out_small_int(shape, dtype):
    inp = torch.randint(-10, 10, shape, dtype=torch.int32, device=flag_gems.device).to(
        dtype
    )
    ref_inp = utils.to_reference(inp)
    ref_out = torch.ops.aten.special_log1p(ref_inp)
    res_out_buf = torch.empty(shape, dtype=torch.float32, device=flag_gems.device)
    res_out = flag_gems.special_log1p_out(inp, res_out_buf)
    utils.gems_assert_close(res_out, ref_out, torch.float32, equal_nan=True)


@pytest.mark.special_log1p_out
@pytest.mark.skipif(
    flag_gems.device != "cuda" or not utils.FP8_DTYPES,
    reason="float8 accuracy coverage requires CUDA and PyTorch float8 support",
)
@pytest.mark.parametrize("dtype", utils.FP8_DTYPES)
def test_special_log1p_out_float8(dtype):
    """ATen log1p is not implemented for float8; verify the uint8 byte pattern."""
    utils.init_seed(0)
    inp = torch.rand(32, 17, dtype=torch.float32, device=flag_gems.device).to(dtype)
    out = torch.empty(32, 17, dtype=dtype, device=flag_gems.device)

    flag_gems.special_log1p_out(inp, out)

    assert out.dtype == dtype
    ref_inp = utils.to_reference(inp)
    ref_out = torch.special.log1p(ref_inp.float()).to(dtype)
    utils.gems_assert_equal(out.view(torch.uint8), ref_out.view(torch.uint8))


@pytest.mark.special_log1p_out
@pytest.mark.parametrize(
    "inp_val",
    [0.0, 1e-8, 1.0, 1e10, -0.5, -0.99, -1.0, -2.0],
)
def test_special_log1p_out_special_values(inp_val):
    """log1p out-variant at the -1 boundary: -1 -> -inf, below -> NaN."""
    inp = torch.tensor([inp_val], dtype=torch.float32, device=flag_gems.device)
    ref_inp = utils.to_reference(inp.clone())
    ref_out = torch.special.log1p(ref_inp)
    res_out_buf = torch.empty(1, dtype=torch.float32, device=flag_gems.device)
    res_out = flag_gems.special_log1p_out(inp, res_out_buf)
    utils.gems_assert_close(res_out, ref_out, torch.float32, equal_nan=True)


# Scalar params sweep: bool, int boundaries, float boundaries incl. nan/inf.
LOG1P_OUT_PARAMS = [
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


@pytest.mark.special_log1p_out
@pytest.mark.parametrize("val", LOG1P_OUT_PARAMS)
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_special_log1p_out_params(shape, val, dtype):
    # int64-range scalars overflow at::Half on GPU init, matching ATen's
    # integer-scalar conversion window; skip those combos.
    if dtype is torch.float16 and isinstance(val, int) and not isinstance(val, bool):
        if not -(2**15) <= val <= 2**15 - 1:
            pytest.skip("int64-range scalar overflows fp16 in ATen")
    inp = torch.full(shape, float(val), dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)
    ref_out = torch.special.log1p(ref_inp)
    res_out_buf = torch.empty(shape, dtype=dtype, device=flag_gems.device)
    res_out = flag_gems.special_log1p_out(inp, res_out_buf)
    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


# Broadcast shapes: 1-D and multi-D broadcasts against the wider base.
LOG1P_OUT_BROADCAST_CASES = [
    ((16, 128, 64, 60), (60,)),
    ((16, 128, 64, 60), (1, 60)),
    ((16, 128, 64, 60), (1, 1, 64, 60)),
    ((16, 128, 64, 60), (16, 1, 1, 1)),
    ((20, 320, 15), (15,)),
    ((1024, 1024), (1,)),
]


@pytest.mark.special_log1p_out
@pytest.mark.parametrize("shapes", LOG1P_OUT_BROADCAST_CASES, ids=lambda c: str(c))
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_special_log1p_out_broadcast(shapes, dtype):
    # Unary op: broadcast means a stride-0 expanded view of the small tensor.
    shape, other_shape = shapes
    x = torch.randn(other_shape, dtype=dtype, device=flag_gems.device)
    expanded = x.expand(shape)
    ref_x = utils.to_reference(expanded)

    ref_out = torch.special.log1p(ref_x)
    res_out_buf = torch.empty(shape, dtype=dtype, device=flag_gems.device)
    res_out = flag_gems.special_log1p_out(expanded, res_out_buf)
    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


# Out-of-place int8/uint8 coverage: ATen promotes integer inputs to float32
# (INT_TO_FLOAT promotion) and returns float32. The out-variant small-int test
# above already exercises the promoted path; this covers the functional entry.
# x <= -1 maps to NaN, which the full int8 grid reaches, so the comparison
# uses equal_nan. Ascend's aclnn special ops reject int8 input, so the
# reference call below would raise there (see tools/ascend-daily-op-blacklist.txt).
@pytest.mark.special_log1p
@pytest.mark.skipif(
    flag_gems.vendor_name == "ascend",
    reason="aclnn special ops don't accept int8 input on Ascend",
)
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES)
def test_special_log1p_small_int(shape, dtype):
    if dtype is torch.uint8:
        inp = torch.randint(
            0, 256, shape, dtype=torch.int32, device=flag_gems.device
        ).to(dtype)
    else:
        inp = torch.randint(
            -128, 128, shape, dtype=torch.int32, device=flag_gems.device
        ).to(dtype)
    ref_inp = utils.to_reference(inp)
    ref_out = torch.special.log1p(ref_inp)
    res_out = flag_gems.special_log1p(inp)
    assert res_out.dtype == torch.float32
    utils.gems_assert_close(res_out, ref_out, torch.float32, equal_nan=True)
