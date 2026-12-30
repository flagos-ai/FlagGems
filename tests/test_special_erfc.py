import pytest
import torch

import flag_gems

from . import accuracy_utils as utils


@pytest.mark.special_erfc
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_special_erfc(shape, dtype):
    x = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_x = utils.to_reference(x)
    if dtype in (torch.float16, torch.bfloat16):
        ref_out = torch.ops.aten.special_erfc(ref_x.float()).to(dtype)
    else:
        ref_out = torch.ops.aten.special_erfc(ref_x)
    act_out = flag_gems.special_erfc(x)
    utils.gems_assert_close(act_out, ref_out, dtype, equal_nan=True)


@pytest.mark.special_erfc
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES)
def test_special_erfc_small_int(shape, dtype):
    x = torch.randint(-10, 10, shape, dtype=torch.int32, device=flag_gems.device).to(
        dtype
    )
    # Ascend aclnnErfc does not accept integral inputs; use CPU ATen.
    ref_x = x.cpu() if flag_gems.vendor_name == "ascend" else utils.to_reference(x)
    ref_out = torch.ops.aten.special_erfc(ref_x)
    act_out = flag_gems.special_erfc(x)
    utils.gems_assert_close(act_out, ref_out, torch.float32, equal_nan=True)


@pytest.mark.special_erfc
@pytest.mark.skipif(
    flag_gems.device != "cuda" or not utils.FP8_DTYPES,
    reason="float8 accuracy coverage requires CUDA and PyTorch float8 support",
)
@pytest.mark.parametrize("dtype", utils.FP8_DTYPES)
def test_special_erfc_float8(dtype):
    """ATen erfc is not implemented for float8; verify the uint8 byte pattern."""
    # Seed so the bitwise byte-pattern comparison is deterministic; the fp8
    # cast of the fp32 reference can land on a rounding boundary for a
    # handful of values when drawn at random.
    utils.init_seed(7)
    x = torch.randn(32, 17, dtype=torch.float32, device=flag_gems.device).to(dtype)

    res_out = flag_gems.special_erfc(x)

    assert res_out.dtype == dtype
    # Reference: compute in fp32, then re-encode as fp8.
    ref_out = torch.ops.aten.special_erfc(x.cpu().float()).to(dtype)
    utils.gems_assert_equal(res_out.view(torch.uint8), ref_out.view(torch.uint8))


@pytest.mark.erfc
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_erfc(shape, dtype):
    x = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_x = utils.to_reference(x)
    if dtype in (torch.float16, torch.bfloat16):
        ref_out = torch.ops.aten.erfc(ref_x.float()).to(dtype)
    else:
        ref_out = torch.ops.aten.erfc(ref_x)
    act_out = flag_gems.erfc(x)
    utils.gems_assert_close(act_out, ref_out, dtype, equal_nan=True)


@pytest.mark.erfc_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_erfc_(shape, dtype):
    x = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_x = utils.to_reference(x)
    if dtype in (torch.float16, torch.bfloat16):
        # Compute the reference in fp32 and cast back, mirroring the
        # non-inplace erfc tests. The inplace kernel writes through
        # out0=x and is bitwise-identical to the non-inplace one, so
        # low-precision dtypes are covered here too (issue #4076).
        ref_out = torch.ops.aten.erfc_(ref_x.float()).to(dtype)
    else:
        ref_out = torch.ops.aten.erfc_(ref_x)
    act_out = flag_gems.erfc_(x)
    utils.gems_assert_close(act_out, ref_out, dtype, equal_nan=True)
    utils.gems_assert_close(x, ref_out, dtype, equal_nan=True)


@pytest.mark.erfc
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES)
def test_erfc_byte(shape, dtype):
    # torch promotes integral erfc inputs to float32.
    x = torch.randint(1, 8, shape, dtype=dtype, device=flag_gems.device)
    # Ascend aclnnErfc does not accept integral inputs; use CPU ATen.
    ref_x = x.cpu() if flag_gems.vendor_name == "ascend" else utils.to_reference(x)

    ref_out = torch.ops.aten.erfc(ref_x)
    act_out = flag_gems.erfc(x)
    utils.gems_assert_close(act_out, ref_out, torch.float32, equal_nan=True)


@pytest.mark.erfc_
def test_erfc_int_rejects_inplace():
    # torch.erfc_ rejects integral inputs -- "result type Float can't be
    # cast to the desired output type Int"; so does FlagGems.
    x = torch.tensor([1, 2, 3], dtype=torch.int32, device=flag_gems.device)
    ref_x = x.cpu()
    with pytest.raises(RuntimeError):
        torch.ops.aten.erfc_(ref_x)
    with pytest.raises(RuntimeError):
        flag_gems.erfc_(x)


# ---------------------------------------------------------------------------
# Extended coverage: value-range grid x shape x dtype, scalar params, broadcast.
# ---------------------------------------------------------------------------

# Five value ranges per the coverage spec, over [-1, 1] plus the dtype edges.
ERFC_VALUE_RANGES = [
    ("[-1,1]", -1.0, 1.0),
    ("[0,1]", 0.0, 1.0),
    ("[-1,0]", -1.0, 0.0),
    ("[0,max]", 0.0, None),
    ("[min,0]", None, 0.0),
]


def _make_erfc_input(shape, dtype, lo, hi):
    """Build a float tensor in [lo, hi] on the active device."""
    if lo is None or hi is None:
        info = torch.finfo(dtype)
        lo = info.min if lo is None else lo
        hi = info.max if hi is None else hi
    inp = torch.empty(shape, dtype=dtype, device=flag_gems.device).uniform_(lo, hi)
    return inp


@pytest.mark.erfc
@pytest.mark.parametrize("rng", ERFC_VALUE_RANGES, ids=lambda r: r[0])
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_erfc_value_ranges(shape, rng, dtype):
    _, lo, hi = rng
    x = _make_erfc_input(shape, dtype, lo, hi)
    ref_x = utils.to_reference(x)

    ref_out = torch.special.erfc(ref_x)
    res_out = flag_gems.erfc(x)
    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


# Scalar params sweep: bool, int boundaries, float boundaries incl. nan/inf.
ERFC_PARAMS = [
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


@pytest.mark.erfc
@pytest.mark.parametrize("val", ERFC_PARAMS)
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_erfc_params(shape, val, dtype):
    # int64-range scalars overflow at::Half on GPU init, matching ATen's
    # integer-scalar conversion window; skip those combos.
    if dtype is torch.float16 and isinstance(val, int) and not isinstance(val, bool):
        if not -(2**15) <= val <= 2**15 - 1:
            pytest.skip("int64-range scalar overflows fp16 in ATen")
    x = torch.full(shape, float(val), dtype=dtype, device=flag_gems.device)
    ref_x = utils.to_reference(x)

    ref_out = torch.special.erfc(ref_x)
    res_out = flag_gems.erfc(x)
    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


# Broadcast shapes: 1-D and multi-D broadcasts against the 4D base.
ERFC_BROADCAST_CASES = [
    ((16, 128, 64, 60), (60,)),
    ((16, 128, 64, 60), (1, 60)),
    ((16, 128, 64, 60), (1, 1, 64, 60)),
    ((16, 128, 64, 60), (16, 1, 1, 1)),
    ((20, 320, 15), (15,)),
    ((1024, 1024), (1,)),
]


@pytest.mark.erfc
@pytest.mark.parametrize("shapes", ERFC_BROADCAST_CASES, ids=lambda c: str(c))
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_erfc_broadcast(shapes, dtype):
    # Unary op: broadcast means a stride-0 expanded view of the small tensor.
    shape, other_shape = shapes
    x = torch.randn(other_shape, dtype=dtype, device=flag_gems.device)
    expanded = x.expand(shape)
    ref_x = utils.to_reference(expanded)

    ref_out = torch.special.erfc(ref_x)
    res_out = flag_gems.erfc(expanded)
    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


@pytest.mark.erfc
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES + utils.ALL_INT_DTYPES)
def test_erfc_byte_int_dtype_edges(shape, dtype):
    """Integer inputs at the dtype edges: promotion to float32, extreme values."""
    if flag_gems.vendor_name == "enflame" and dtype == torch.int64 and not utils.TO_CPU:
        pytest.skip(
            "enflame device-side aten.special_erfc aborts (SIGABRT) on int64 "
            "inputs; CPU reference passes"
        )
    info = torch.iinfo(dtype)
    if dtype == torch.uint8:
        inp = torch.randint(
            0, info.max + 1, shape, dtype=dtype, device=flag_gems.device
        )
    else:
        inp = torch.randint(
            max(info.min, -128),
            min(info.max, 127),
            shape,
            dtype=dtype,
            device=flag_gems.device,
        )
    # Ascend aclnnErfc does not accept integral inputs; use CPU ATen.
    ref_x = inp.cpu() if flag_gems.vendor_name == "ascend" else utils.to_reference(inp)

    ref_out = torch.ops.aten.special_erfc(ref_x)
    res_out = flag_gems.special_erfc(inp)
    utils.gems_assert_close(res_out, ref_out, torch.float32, equal_nan=True)


@pytest.mark.erfc
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_erfc_special_values(dtype):
    """erfc at inf/-inf/nan: 0.0 / 2.0 / nan per ATen."""
    x = torch.tensor(
        [float("-inf"), float("inf"), float("nan"), 0.0, -0.0],
        dtype=dtype,
        device=flag_gems.device,
    )
    ref_x = utils.to_reference(x)

    ref_out = torch.ops.aten.special_erfc(ref_x)
    res_out = flag_gems.special_erfc(x)
    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)
