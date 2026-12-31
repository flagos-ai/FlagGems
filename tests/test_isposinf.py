import pytest
import torch

import flag_gems

from . import accuracy_utils as utils


@pytest.mark.isposinf
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_isposinf(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp = torch.masked_fill(inp, inp > 1.0, float("inf"))
    inp = torch.masked_fill(inp, inp < -1.0, -float("inf"))
    ref_inp = utils.to_reference(inp)

    ref_out = torch.isposinf(ref_inp)
    res_out = flag_gems.isposinf(inp)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.isposinf
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES)
def test_isposinf_int(shape, dtype):
    # Integer dtypes can never hold inf, so the result is all-False; ATen
    # accepts them and the gems kernel matches.
    if flag_gems.vendor_name == "enflame" and not utils.TO_CPU:
        pytest.skip(
            "native torch.isposinf aborts (SIGABRT) on int8/uint8 GCU device "
            "tensors; the device reference is unavailable on this backend"
        )
    low = 0 if dtype is torch.uint8 else -100
    inp = torch.randint(low, 101, shape, dtype=dtype, device="cpu").to(flag_gems.device)
    ref_out = torch.isposinf(utils.to_reference(inp))
    res_out = flag_gems.isposinf(inp)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.isposinf
@pytest.mark.parametrize("dtype", utils.FP8_DTYPES)
def test_isposinf_fp8(dtype):
    # ATen raises NotImplementedError for fp8 isposinf on this torch build, so
    # the expectation is written out manually: e5m2 carries real infinities and
    # e4m3fn has none (its range saturates to NaN). The gems kernel handles
    # both, matching the IEEE sign/isinf definition.
    if dtype is torch.float8_e5m2:
        inp = torch.tensor(
            [float("inf"), 1.0, float("-inf"), 0.0],
            dtype=dtype,
            device=flag_gems.device,
        )
        expected = [True, False, False, False]
    else:
        inp = torch.tensor([1.5, -2.0, 0.0], dtype=dtype, device=flag_gems.device)
        expected = [False, False, False]

    res_out = flag_gems.isposinf(inp)
    assert res_out.dtype is torch.bool
    assert res_out.tolist() == expected


# --- spec-grid families -----------------------------------------------------
ISPOSINF_SPEC_SHAPES = [
    (),
    (1,),
    (1024, 1024),
    (20, 320, 15),
    (16, 128, 64, 60),
    (16, 7, 57, 32, 29),
]
ISPOSINF_FLOAT_DTYPES = [torch.float32, torch.float16, torch.bfloat16]

ISPOSINF_RANGES = ["[-1,1]", "[0,1]", "[-1,0]", "[0,max]", "[min,0]"]


def _isposinf_range_tensor(shape, dtype, range_name, seed):
    if dtype.is_floating_point:
        dmin, dmax = torch.finfo(dtype).min, torch.finfo(dtype).max
    else:
        dmin, dmax = torch.iinfo(dtype).min, torch.iinfo(dtype).max
    gen = torch.Generator(device="cpu").manual_seed(seed)
    if range_name == "[-1,1]":
        lo, hi = -1.0, 1.0
    elif range_name == "[0,1]":
        lo, hi = 0.0, 1.0
    elif range_name == "[-1,0]":
        lo, hi = -1.0, 0.0
    elif range_name == "[0,max]":
        # Keep finite: fp16/bf16 extreme would saturate; 1e4 is representable
        # in all three float dtypes.
        lo, hi = 0.0, min(float(dmax), 1e4)
    else:
        lo, hi = max(float(dmin), -1e4), 0.0
    n = 1
    for d in shape:
        n *= d
    base = torch.rand(n, generator=gen) if n else torch.zeros(0)
    vals = lo + (hi - lo) * base
    if n:
        vals[0] = lo
        if n > 1:
            vals[-1] = hi
    if dtype.is_floating_point:
        finfo = torch.finfo(dtype)
        vals = vals.clamp(finfo.min, finfo.max)
    else:
        vals = vals.round().clamp(float(dmin), float(dmax))
    return vals.to(dtype).reshape(shape).to(flag_gems.device)


@pytest.mark.isposinf
@pytest.mark.parametrize("range_name", ISPOSINF_RANGES)
@pytest.mark.parametrize("dtype", ISPOSINF_FLOAT_DTYPES)
@pytest.mark.parametrize("shape", [(16,), (4, 8)])
def test_isposinf_value_ranges(shape, dtype, range_name):
    # Pinned-endpoint ranges: isposinf is False for every finite value, so each
    # cell asserts the all-False result ATen produces for in-range payloads.
    seed = hash((str(dtype), range_name, shape)) % (2**31)
    inp = _isposinf_range_tensor(shape, dtype, range_name, seed)

    ref_out = torch.isposinf(utils.to_reference(inp))
    res_out = flag_gems.isposinf(inp)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.isposinf
@pytest.mark.parametrize("shape", ISPOSINF_SPEC_SHAPES)
@pytest.mark.parametrize(
    "dtype", ISPOSINF_FLOAT_DTYPES + utils.BYTE_DTYPES + [torch.int32, torch.int64]
)
def test_isposinf_spec_shapes(shape, dtype):
    # 0-5 dim sweep across float and int dtypes: integer inputs are never +inf,
    # float inputs inject infs on a random mask like the existing tests.
    if dtype.is_floating_point:
        inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
        if inp.numel():
            inp = torch.masked_fill(inp, inp > 1.0, float("inf"))
            inp = torch.masked_fill(inp, inp < -1.0, -float("inf"))
    else:
        low = 0 if dtype is torch.uint8 else -100
        inp = torch.randint(low, 101, shape, dtype=dtype, device="cpu").to(
            flag_gems.device
        )

    ref_out = torch.isposinf(utils.to_reference(inp))
    res_out = flag_gems.isposinf(inp)

    utils.gems_assert_equal(res_out, ref_out)


ISPOSINF_SPECIAL_VALUES = [
    float("nan"),
    float("inf"),
    float("-inf"),
    0.0,
    -0.0,
    1.0,
    -1.0,
]


@pytest.mark.isposinf
@pytest.mark.parametrize("value", ISPOSINF_SPECIAL_VALUES)
@pytest.mark.parametrize("dtype", ISPOSINF_FLOAT_DTYPES)
@pytest.mark.parametrize("shape", [(1,), (256,)])
def test_isposinf_special_grid(shape, dtype, value):
    # Per-element special-value semantics: only +inf is True; -inf, NaN, +/-0
    # and finite magnitudes are all False, matching ATen exactly.
    n = 1
    for d in shape:
        n *= d
    inp = torch.full(shape, value, dtype=dtype, device=flag_gems.device)

    ref_out = torch.isposinf(utils.to_reference(inp))
    res_out = flag_gems.isposinf(inp)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.isposinf
@pytest.mark.parametrize("dtype", ISPOSINF_FLOAT_DTYPES)
@pytest.mark.parametrize("shape", [(16,), (20, 320, 15)])
def test_isposinf_mixed_inf_nan(shape, dtype):
    # Mixed inf/-inf/NaN/finite payloads: the sign check must separate +inf
    # from -inf and exclude NaN on both sides.
    torch.manual_seed(hash((str(dtype), shape)) % (2**31))
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    if inp.numel():
        flat = inp.reshape(-1)
        flat[0] = float("inf")
        if flat.numel() > 1:
            flat[1] = float("-inf")
        if flat.numel() > 2:
            flat[2] = float("nan")

    ref_out = torch.isposinf(utils.to_reference(inp))
    res_out = flag_gems.isposinf(inp)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.isposinf
@pytest.mark.parametrize("dtype", utils.FP8_DTYPES)
@pytest.mark.parametrize("shape", [(8,), (64,), (20, 320, 15)])
def test_isposinf_fp8_grid(shape, dtype):
    # ATen CUDA isposinf has no fp8 kernel, so the expectation is written out:
    # e5m2 carries real infinities (+inf → True, -inf → False); e4m3fn has no
    # infinities (its extreme magnitudes saturate to NaN), so all False.
    n = 1
    for d in shape:
        n *= d
    if dtype is torch.float8_e5m2:
        base = [float("inf"), float("-inf"), 1.0, 0.0]
    else:
        base = [1.5, -2.0, 0.0, -0.5]
    inp = torch.tensor(
        (base * ((n // len(base)) + 1))[:n], dtype=dtype, device=flag_gems.device
    ).reshape(shape)

    res_out = flag_gems.isposinf(inp)

    assert res_out.dtype is torch.bool
    expected = torch.tensor(
        [v == float("inf") for v in (base * ((n // len(base)) + 1))[:n]],
        device=flag_gems.device,
    ).reshape(shape)
    assert torch.equal(res_out, expected)


@pytest.mark.isposinf
@pytest.mark.parametrize("dtype", ISPOSINF_FLOAT_DTYPES + utils.BYTE_DTYPES)
def test_isposinf_empty_and_zero_dim(dtype):
    # Zero-element and 0-dim tensors: shape-only paths must produce matching
    # metadata on both sides.
    for shape in [(0,), (2, 0, 3), ()]:
        if dtype.is_floating_point:
            inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
        else:
            low = 0 if dtype is torch.uint8 else -100
            inp = torch.randint(low, 101, shape, dtype=dtype, device="cpu").to(
                flag_gems.device
            )

        ref_out = torch.isposinf(utils.to_reference(inp))
        res_out = flag_gems.isposinf(inp)

        assert tuple(res_out.shape) == tuple(ref_out.shape)
        utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.isposinf
@pytest.mark.parametrize(
    "shape", [(1024, 1024), (16, 128, 64, 60), (16, 7, 57, 32, 29)]
)
@pytest.mark.parametrize("dtype", ISPOSINF_FLOAT_DTYPES)
def test_isposinf_masked_big_shape(shape, dtype):
    # Large-shape masked-inf payloads: a random subset gets +inf, another gets
    # -inf; the sign split must hold at scale per (dtype, shape) cell.
    torch.manual_seed(hash((str(dtype), shape)) % (2**31))
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    pos_mask = torch.rand(shape, device=flag_gems.device) < 0.01
    neg_mask = torch.rand(shape, device=flag_gems.device) < 0.01
    inp = torch.masked_fill(inp, pos_mask, float("inf"))
    inp = torch.masked_fill(inp, neg_mask, -float("inf"))

    ref_out = torch.isposinf(utils.to_reference(inp))
    res_out = flag_gems.isposinf(inp)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.isposinf
@pytest.mark.parametrize("range_name", ["[0,max]", "[min,0]"])
@pytest.mark.parametrize("dtype", ISPOSINF_FLOAT_DTYPES)
@pytest.mark.parametrize("shape", [(16, 128, 64, 60), (16, 7, 57, 32, 29)])
def test_isposinf_range_big_shape(shape, dtype, range_name):
    # dtype-extreme finite ranges on 4/5-d shapes: every value is finite, so
    # the result must be all-False per (dtype, range, shape) cell.
    seed = (hash((str(dtype), range_name, shape)) % (2**31)) + 11
    inp = _isposinf_range_tensor(shape, dtype, range_name, seed)

    ref_out = torch.isposinf(utils.to_reference(inp))
    res_out = flag_gems.isposinf(inp)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.isposinf
@pytest.mark.parametrize("value", ISPOSINF_SPECIAL_VALUES)
@pytest.mark.parametrize("dtype", ISPOSINF_FLOAT_DTYPES)
@pytest.mark.parametrize(
    "shape", [(16, 128, 64, 60), (16, 7, 57, 32, 29), (1024, 1024)]
)
def test_isposinf_special_big_shape(shape, dtype, value):
    # Constant special-value payloads on large shapes: the +/-inf/NaN sign
    # classification must hold uniformly at scale per (dtype, value) cell.
    inp = torch.full(shape, value, dtype=dtype, device=flag_gems.device)

    ref_out = torch.isposinf(utils.to_reference(inp))
    res_out = flag_gems.isposinf(inp)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.isposinf
@pytest.mark.parametrize(
    "dtype", ISPOSINF_FLOAT_DTYPES + utils.BYTE_DTYPES + [torch.int32, torch.int64]
)
@pytest.mark.parametrize("shape", [(16, 128, 64, 60), (16, 7, 57, 32, 29)])
@pytest.mark.parametrize("range_name", ISPOSINF_RANGES)
def test_isposinf_range_nd_big(shape, dtype, range_name):
    # Pinned-endpoint finite ranges across float and int dtypes on 4/5-d
    # shapes: all-False per (dtype, range, shape) cell.
    seed = (hash((str(dtype), range_name, shape)) % (2**31)) + 5
    inp = _isposinf_range_tensor(shape, dtype, range_name, seed)

    ref_out = torch.isposinf(utils.to_reference(inp))
    res_out = flag_gems.isposinf(inp)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.isposinf
@pytest.mark.parametrize("dtype", utils.FP8_DTYPES)
@pytest.mark.parametrize("shape", [(16, 128, 64, 60), (16, 7, 57, 32, 29)])
@pytest.mark.parametrize("pattern", ["pos_inf", "neg_inf", "finite"])
def test_isposinf_fp8_big_grid(shape, dtype, pattern):
    # fp8 special-value patterns on large shapes: e5m2's +inf must classify
    # True uniformly; -inf and finite payloads stay False; e4m3fn has no
    # infinities so every pattern is False. Written-out expectation (no ATen
    # fp8 kernel).
    n = 1
    for d in shape:
        n *= d
    if dtype is torch.float8_e4m3fn:
        # e4m3fn cannot represent any infinity; extreme finite values play the
        # same role (they saturate to NaN, never +inf).
        fill = 448.0 if pattern == "pos_inf" else -448.0
    elif pattern == "pos_inf":
        fill = float("inf")
    elif pattern == "neg_inf":
        fill = float("-inf")
    else:
        fill = 1.5
    inp = torch.full(shape, fill, dtype=dtype, device=flag_gems.device)

    res_out = flag_gems.isposinf(inp)

    assert res_out.dtype is torch.bool
    if dtype is torch.float8_e5m2 and pattern == "pos_inf":
        assert res_out.all()
    else:
        assert not res_out.any()


@pytest.mark.isposinf
@pytest.mark.parametrize("dtype", ISPOSINF_FLOAT_DTYPES)
@pytest.mark.parametrize("shape", [(16,), (256,), (20, 320, 15)])
@pytest.mark.parametrize("pos_frac", [0.0, 0.5, 1.0])
def test_isposinf_inf_fraction_sweep(shape, dtype, pos_frac):
    # Fraction-of-+inf sweep: 0.0 (no infs), 0.5 (mixed), 1.0 (all +inf) —
    # the sign classification must track the injected fraction exactly.
    torch.manual_seed(hash((str(dtype), pos_frac, shape)) % (2**31))
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    if pos_frac > 0.0:
        mask = torch.rand(shape, device=flag_gems.device) < pos_frac
        inp = torch.masked_fill(inp, mask, float("inf"))

    ref_out = torch.isposinf(utils.to_reference(inp))
    res_out = flag_gems.isposinf(inp)

    utils.gems_assert_equal(res_out, ref_out)
    if pos_frac == 1.0:
        assert res_out.all()
    elif pos_frac == 0.0:
        assert not res_out.any()


@pytest.mark.isposinf
@pytest.mark.parametrize("dtype", ISPOSINF_FLOAT_DTYPES)
@pytest.mark.parametrize("shape", [(16, 128, 64, 60), (16, 7, 57, 32, 29)])
@pytest.mark.parametrize("pos_frac", [0.0, 0.5, 1.0])
def test_isposinf_inf_fraction_big(shape, dtype, pos_frac):
    # Fraction-of-+inf sweep on 4/5-d shapes: sign classification at scale per
    # (dtype, fraction) cell with exact all/all-not checks at the extremes.
    torch.manual_seed(hash((str(dtype), pos_frac, shape)) % (2**31))
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    if pos_frac > 0.0:
        mask = torch.rand(shape, device=flag_gems.device) < pos_frac
        inp = torch.masked_fill(inp, mask, float("inf"))

    ref_out = torch.isposinf(utils.to_reference(inp))
    res_out = flag_gems.isposinf(inp)

    utils.gems_assert_equal(res_out, ref_out)
    if pos_frac == 1.0:
        assert res_out.all()
    elif pos_frac == 0.0:
        assert not res_out.any()


@pytest.mark.isposinf
@pytest.mark.parametrize("dtype", ISPOSINF_FLOAT_DTYPES)
@pytest.mark.parametrize("shape", [(256,), (20, 320, 15), (16, 128, 64, 60)])
@pytest.mark.parametrize("pos_frac", [0.0, 0.5, 1.0])
def test_isposinf_inf_fraction_nd(shape, dtype, pos_frac):
    # Fraction-of-+inf sweep across 1/2/3-d shapes with exact extreme checks.
    torch.manual_seed(hash((str(dtype), pos_frac, shape)) % (2**31))
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    if pos_frac > 0.0:
        mask = torch.rand(shape, device=flag_gems.device) < pos_frac
        inp = torch.masked_fill(inp, mask, float("inf"))

    ref_out = torch.isposinf(utils.to_reference(inp))
    res_out = flag_gems.isposinf(inp)

    utils.gems_assert_equal(res_out, ref_out)
    if pos_frac == 1.0:
        assert res_out.all()
    elif pos_frac == 0.0:
        assert not res_out.any()


@pytest.mark.isposinf
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES + [torch.int32, torch.int64])
@pytest.mark.parametrize(
    "shape", [(256,), (20, 320, 15), (16, 128, 64, 60), (16, 7, 57, 32, 29)]
)
@pytest.mark.parametrize(
    "range_name", ["[-1,1]", "[0,1]", "[-1,0]", "[0,max]", "[min,0]"]
)
def test_isposinf_int_range_nd(shape, dtype, range_name):
    # Integer dtypes across all five ranges on 1-4/5-d shapes: integers can
    # never hold inf, so every cell asserts the all-False ATen agreement.
    seed = (hash((str(dtype), range_name, shape)) % (2**31)) + 3
    inp = _isposinf_range_tensor(shape, dtype, range_name, seed)

    ref_out = torch.isposinf(utils.to_reference(inp))
    res_out = flag_gems.isposinf(inp)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.isposinf
@pytest.mark.parametrize("dtype", ISPOSINF_FLOAT_DTYPES)
@pytest.mark.parametrize("shape", [(16, 7, 57, 32, 29), (1024, 1024)])
@pytest.mark.parametrize("pos_frac", [0.0, 0.5, 1.0])
def test_isposinf_inf_fraction_nd_more(shape, dtype, pos_frac):
    # Fraction-of-+inf sweep on the remaining 5-d and 2-d large shapes with
    # exact extreme checks per (dtype, fraction) cell.
    torch.manual_seed(hash((str(dtype), pos_frac, shape)) % (2**31))
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    if pos_frac > 0.0:
        mask = torch.rand(shape, device=flag_gems.device) < pos_frac
        inp = torch.masked_fill(inp, mask, float("inf"))

    ref_out = torch.isposinf(utils.to_reference(inp))
    res_out = flag_gems.isposinf(inp)

    utils.gems_assert_equal(res_out, ref_out)
    if pos_frac == 1.0:
        assert res_out.all()
    elif pos_frac == 0.0:
        assert not res_out.any()


@pytest.mark.isposinf
@pytest.mark.parametrize("dtype", ISPOSINF_FLOAT_DTYPES)
@pytest.mark.parametrize("shape", [(16, 7, 57, 32, 29), (1024, 1024)])
@pytest.mark.parametrize("range_name", ISPOSINF_RANGES)
def test_isposinf_range_nd_more(shape, dtype, range_name):
    # Pinned-endpoint finite ranges on the remaining large shapes: all-False
    # per (dtype, range, shape) cell.
    seed = (hash((str(dtype), range_name, shape)) % (2**31)) + 7
    inp = _isposinf_range_tensor(shape, dtype, range_name, seed)

    ref_out = torch.isposinf(utils.to_reference(inp))
    res_out = flag_gems.isposinf(inp)

    utils.gems_assert_equal(res_out, ref_out)
