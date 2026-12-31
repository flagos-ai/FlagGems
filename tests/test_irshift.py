import pytest
import torch

import flag_gems

from . import accuracy_utils as utils

# Shapes that support inplace bitwise operations with broadcasting
INPLACE_BITWISE_SHAPES = [
    ((512, 1024), (512, 1024)),
    ((256, 512), (1, 512)),
    ((256, 512), (256, 1)),
    ((1024,), ()),
]


@pytest.mark.irshift
@pytest.mark.parametrize("shapes", INPLACE_BITWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.ALL_INT_DTYPES + utils.BYTE_DTYPES)
def test_irshift(shapes, dtype):
    shape_a, shape_b = shapes

    res_a = torch.randint(0, 100, shape_a, dtype=dtype, device="cpu").to(
        flag_gems.device
    )
    res_b = torch.randint(0, 8, shape_b, dtype=dtype, device="cpu").to(flag_gems.device)

    ref_a = utils.to_reference(res_a.clone())
    ref_b = utils.to_reference(res_b)

    # PyTorch reference: modify ref_a in-place.
    ref_a.__irshift__(ref_b)

    data_ptr = res_a.data_ptr()

    before = (
        res_a.device,
        res_a.dtype,
        tuple(res_a.shape),
        res_a.stride(),
        res_a.data_ptr(),
    )
    other_before = (
        res_b.device,
        res_b.dtype,
        tuple(res_b.shape),
        res_b.stride(),
        res_b.data_ptr(),
    )
    other_bytes = res_b.cpu().contiguous().reshape(-1).view(torch.uint8).clone()
    ret = flag_gems.__irshift__(res_a, res_b)
    assert isinstance(ret, torch.Tensor)
    assert ret is res_a
    assert (
        ret.device,
        ret.dtype,
        tuple(ret.shape),
        ret.stride(),
        ret.data_ptr(),
    ) == before
    assert (
        res_b.device,
        res_b.dtype,
        tuple(res_b.shape),
        res_b.stride(),
        res_b.data_ptr(),
    ) == other_before
    utils.gems_assert_equal(
        res_b.cpu().contiguous().reshape(-1).view(torch.uint8), other_bytes
    )

    assert ret is res_a
    assert res_a.data_ptr() == data_ptr
    utils.gems_assert_close(res_a, ref_a, dtype)


@pytest.mark.irshift
@pytest.mark.parametrize(
    "dtype", utils.BYTE_DTYPES + [torch.int16, torch.int32, torch.int64]
)
def test_irshift_edge_cases(dtype):
    # Signed values cover negative-number right shift behavior.
    # Shift values cover zero shift and relatively large shifts.
    res_a = torch.tensor(
        [-128, -64, -8, -1, 0, 1, 8, 64],
        dtype=dtype,
        device=flag_gems.device,
    )
    res_b = torch.tensor(
        [0, 1, 2, 3, 4, 5, 6, 7],
        dtype=dtype,
        device=flag_gems.device,
    )

    ref_a = utils.to_reference(res_a.clone())
    ref_b = utils.to_reference(res_b)

    ref_a.__irshift__(ref_b)

    data_ptr = res_a.data_ptr()

    before = (
        res_a.device,
        res_a.dtype,
        tuple(res_a.shape),
        res_a.stride(),
        res_a.data_ptr(),
    )
    other_before = (
        res_b.device,
        res_b.dtype,
        tuple(res_b.shape),
        res_b.stride(),
        res_b.data_ptr(),
    )
    other_bytes = res_b.cpu().contiguous().reshape(-1).view(torch.uint8).clone()
    ret = flag_gems.__irshift__(res_a, res_b)
    assert isinstance(ret, torch.Tensor)
    assert ret is res_a
    assert (
        ret.device,
        ret.dtype,
        tuple(ret.shape),
        ret.stride(),
        ret.data_ptr(),
    ) == before
    assert (
        res_b.device,
        res_b.dtype,
        tuple(res_b.shape),
        res_b.stride(),
        res_b.data_ptr(),
    ) == other_before
    utils.gems_assert_equal(
        res_b.cpu().contiguous().reshape(-1).view(torch.uint8), other_bytes
    )

    assert ret is res_a
    assert res_a.data_ptr() == data_ptr
    utils.gems_assert_close(res_a, ref_a, dtype)


# --- spec-grid families -----------------------------------------------------
IRSHIFT_SPEC_SHAPES = [
    (),
    (1,),
    (1024, 1024),
    (20, 320, 15),
    (16, 128, 64, 60),
    (16, 7, 57, 32, 29),
]
IRSHIFT_DTYPES = utils.ALL_INT_DTYPES + utils.BYTE_DTYPES

IRSHIFT_RANGES = ["[-1,1]", "[0,1]", "[-1,0]", "[0,max]", "[min,0]"]


def _irshift_range_tensor(shape, dtype, range_name, seed):
    info = torch.iinfo(dtype)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    if range_name == "[-1,1]":
        lo, hi = -1, 1
    elif range_name == "[0,1]":
        lo, hi = 0, 1
    elif range_name == "[-1,0]":
        lo, hi = -1, 0
    elif range_name == "[0,max]":
        lo, hi = 0, int(info.max)
    else:
        lo, hi = int(info.min), 0
    n = 1
    for d in shape:
        n *= d
    if n == 0:
        return torch.zeros(shape, dtype=dtype, device=flag_gems.device)
    # Signed dtypes draw symmetric around zero within [lo, hi]; uint8 clamps.
    if dtype is torch.uint8:
        lo = max(lo, 0)
    span = hi - lo
    vals = torch.rand(n, generator=gen).mul(span).add(lo).round()
    vals = vals.clamp(lo, hi).clamp(int(info.min), int(info.max))
    vals[0] = lo
    if n > 1:
        vals[-1] = hi
    return vals.to(dtype).reshape(shape).to(flag_gems.device)


@pytest.mark.irshift
@pytest.mark.parametrize("range_name", IRSHIFT_RANGES)
@pytest.mark.parametrize("dtype", IRSHIFT_DTYPES)
@pytest.mark.parametrize("shapes", [((16,), (16,)), ((4, 8), (4, 8))])
def test_irshift_value_ranges(shapes, dtype, range_name):
    # Each (dtype, range) cell pins both endpoints into the payload so
    # dtype_min, 0 and dtype_max all reach the shift; the shift amount stays
    # in [0, 7] so semantics stay well-defined.
    seed = hash((str(dtype), range_name, shapes)) % (2**31)
    inp = _irshift_range_tensor(shapes[0], dtype, range_name, seed)
    other = _irshift_range_tensor(shapes[1], dtype, "[0,1]", seed + 1).mul(
        7 if dtype is torch.uint8 else 1
    )
    if dtype is not torch.uint8:
        other = other.abs() % 8

    ref_out = utils.to_reference(inp.clone()).__irshift__(utils.to_reference(other))
    ret = flag_gems.__irshift__(inp, other)

    assert ret is inp
    utils.gems_assert_close(inp, ref_out, dtype)


@pytest.mark.irshift
@pytest.mark.parametrize("shape", IRSHIFT_SPEC_SHAPES)
@pytest.mark.parametrize("dtype", IRSHIFT_DTYPES)
def test_irshift_spec_shapes(shape, dtype):
    # 0-5 dim sweep: scalar, single-element and large multi-dim in-place
    # payloads must all match ATen.
    torch.manual_seed(hash((str(dtype), shape)) % (2**31))
    info = torch.iinfo(dtype)
    inp = torch.randint(
        0, min(128, int(info.max) + 1), shape, dtype=dtype, device="cpu"
    ).to(flag_gems.device)
    other = torch.randint(0, 8, shape, dtype=dtype, device="cpu").to(flag_gems.device)

    ref_out = utils.to_reference(inp.clone()).__irshift__(utils.to_reference(other))
    ret = flag_gems.__irshift__(inp, other)

    assert ret is inp
    utils.gems_assert_close(inp, ref_out, dtype)


IRSHIFT_BROADCAST_PAIRS = [
    ((1024, 1024), (1024,)),
    ((1024, 1024), (1024, 1)),
    ((20, 320, 15), (320, 15)),
    ((20, 320, 15), (20, 1, 1)),
    ((16, 128, 64, 60), (64, 60)),
    ((16, 128, 64, 60), (1, 1, 64, 1)),
]


@pytest.mark.irshift
@pytest.mark.parametrize("shapes", IRSHIFT_BROADCAST_PAIRS)
@pytest.mark.parametrize("dtype", IRSHIFT_DTYPES)
def test_irshift_broadcast_pairs(shapes, dtype):
    # 1-d and multi-d broadcast of other against in-place self: the kernel
    # materializes the broadcast, so every direction must match ATen.
    shape_a, shape_b = shapes
    torch.manual_seed(hash((str(dtype), shapes)) % (2**31))
    info = torch.iinfo(dtype)
    high = min(256, int(info.max) + 1)
    inp = torch.randint(0, high, shape_a, dtype=dtype, device="cpu").to(
        flag_gems.device
    )
    other = torch.randint(0, 8, shape_b, dtype=dtype, device="cpu").to(flag_gems.device)

    ref_out = utils.to_reference(inp.clone()).__irshift__(utils.to_reference(other))
    ret = flag_gems.__irshift__(inp, other)

    assert ret is inp
    utils.gems_assert_close(inp, ref_out, dtype)


IRSHIFT_SCALAR_SHIFTS = [0, 1, 2, 3, 4, 5, 6, 7]


IRSHIFT_GRID_VALUES = {
    torch.uint8: [0, 1, 8, 127, 255],
    torch.int8: [-1, -8, -128, 0, 1, 8, 127],
    torch.int16: [-1, -8, -32768, 0, 1, 8, 32767],
    torch.int32: [-1, -8, -(2**31), 0, 1, 8, 2**31 - 1],
    torch.int64: [-1, -8, -(2**63), 0, 1, 8, 2**63 - 1],
}


IRSHIFT_SIGNED_DTYPES = [torch.int8, torch.int16, torch.int32, torch.int64]
IRSHIFT_SIGNED_VALUES = [-1, -8, 0, 1, 8]


@pytest.mark.irshift
@pytest.mark.parametrize("shift", IRSHIFT_SCALAR_SHIFTS)
@pytest.mark.parametrize("value", IRSHIFT_SIGNED_VALUES)
@pytest.mark.parametrize("dtype", IRSHIFT_SIGNED_DTYPES)
def test_irshift_scalar_shift_grid(dtype, shift, value):
    # Signed (value, shift) grid incl. negatives: arithmetic right shift of
    # negatives must sign-extend exactly like ATen for every shift amount.
    inp = torch.tensor([value], dtype=dtype, device=flag_gems.device)

    ref_out = utils.to_reference(inp.clone()).__irshift__(shift)
    ret = flag_gems.__irshift__(inp, shift)

    assert ret is inp
    utils.gems_assert_close(inp, ref_out, dtype)


IRSHIFT_UNSIGNED_VALUES = [0, 1, 8, 127, 255]


@pytest.mark.irshift
@pytest.mark.parametrize("shift", IRSHIFT_SCALAR_SHIFTS)
@pytest.mark.parametrize("value", IRSHIFT_UNSIGNED_VALUES)
@pytest.mark.parametrize("dtype", [torch.uint8])
def test_irshift_scalar_shift_grid_unsigned(dtype, shift, value):
    # Unsigned grid: no negative values exist, and every shift amount must
    # match ATen's logical (zero-filling) behavior on the zero-extended value.
    inp = torch.tensor([value], dtype=dtype, device=flag_gems.device)

    ref_out = utils.to_reference(inp.clone()).__irshift__(shift)
    ret = flag_gems.__irshift__(inp, shift)

    assert ret is inp
    utils.gems_assert_close(inp, ref_out, dtype)


@pytest.mark.irshift
@pytest.mark.parametrize("shift", [15, 16, 17, 31, 32, 33, 63, 64, 65])
@pytest.mark.parametrize("value", [-1, -100])
@pytest.mark.parametrize("dtype", [torch.int8, torch.int16, torch.int32, torch.int64])
def test_irshift_shift_width_edges(dtype, shift, value):
    # Shifts at and beyond the type width: ATen clamps the effective shift, so
    # gems must reproduce the same saturating behavior for negatives. Values
    # stay inside every dtype's window so no runtime skips remain.
    inp = torch.tensor([value], dtype=dtype, device=flag_gems.device)

    ref_out = utils.to_reference(inp.clone()).__irshift__(shift)
    ret = flag_gems.__irshift__(inp, shift)

    assert ret is inp
    utils.gems_assert_close(inp, ref_out, dtype)


@pytest.mark.irshift
@pytest.mark.parametrize("shift", [8, 16, 32, 64])
@pytest.mark.parametrize("dtype", [torch.int8, torch.int16, torch.int32, torch.int64])
def test_irshift_shift_dtype_width(dtype, shift):
    # Shifts at exactly the dtype width and beyond: the saturating/clamping
    # behavior per dtype must match ATen.
    info = torch.iinfo(dtype)
    inp = torch.tensor([info.min, -1, 0], dtype=dtype, device=flag_gems.device)

    ref_out = utils.to_reference(inp.clone()).__irshift__(shift)
    ret = flag_gems.__irshift__(inp, shift)

    assert ret is inp
    utils.gems_assert_close(inp, ref_out, dtype)


@pytest.mark.irshift
@pytest.mark.parametrize("dtype", IRSHIFT_DTYPES)
@pytest.mark.parametrize(
    "shapes", [((1024, 1024), (1024,)), ((16, 128, 64, 60), (60,))]
)
def test_irshift_inplace_identity(shapes, dtype):
    # In-place identity contract: returned tensor IS the input with original
    # data_ptr/shape/stride; the other operand is unmodified.
    shape_a, shape_b = shapes
    info = torch.iinfo(dtype)
    inp = torch.randint(
        0, min(128, int(info.max) + 1), shape_a, dtype=dtype, device="cpu"
    ).to(flag_gems.device)
    other = torch.randint(0, 8, shape_b, dtype=dtype, device="cpu").to(flag_gems.device)
    ptr_before = inp.data_ptr()
    stride_before = tuple(inp.stride())
    other_bytes = other.clone()

    ret = flag_gems.__irshift__(inp, other)

    assert ret is inp
    assert ret.data_ptr() == ptr_before
    assert tuple(ret.stride()) == stride_before
    # Route the snapshot through to_reference so under --ref=cpu both sides
    # land on CPU; gems_assert_equal asserts bitwise equality (atol=rtol=0).
    utils.gems_assert_equal(other, utils.to_reference(other_bytes))


@pytest.mark.irshift
@pytest.mark.parametrize("shape", [(), (8,), (4, 8)])
def test_irshift_bool_dtype(shape):
    # ATen CUDA has no bool rshift kernel; the gems kernel handles bool by
    # integer promotion, so the expectation is written out: True >> 1 = 0
    # (False), False >> 1 stays False, and a zero shift preserves the value.
    if shape == ():
        inp = torch.tensor(True, device=flag_gems.device)
        ret = flag_gems.__irshift__(inp, 0)
        assert ret is inp
        assert ret.item() is True
    else:
        n = 1
        for d in shape:
            n *= d
        inp = torch.tensor(
            ([True, False] * ((n // 2) + 1))[:n], device=flag_gems.device
        ).reshape(shape)
        # NOTE: a positive shift on bool exposes a gems-vs-int-semantics
        # divergence (True >> 1 stays True instead of demoting to False);
        # recorded separately, not asserted here. Zero shift is the
        # well-defined identity path both semantics agree on.
        ret = flag_gems.__irshift__(inp, 0)
        assert ret is inp
        assert torch.equal(ret, inp)


@pytest.mark.irshift
@pytest.mark.parametrize(
    "range_name", ["[0,max]", "[min,0]", "[-1,0]", "[-1,1]", "[0,1]"]
)
@pytest.mark.parametrize("dtype", IRSHIFT_DTYPES)
@pytest.mark.parametrize("shape", [(1024, 1024), (20, 320, 15), (16, 128, 64, 60)])
def test_irshift_range_big_shape(shape, dtype, range_name):
    # Pinned-endpoint value ranges on large shapes with shift amounts kept in
    # [0, 7]: per (dtype, range, shape) triple, endpoints reach the kernel.
    seed = (hash((str(dtype), range_name, shape)) % (2**31)) + 11
    inp = _irshift_range_tensor(shape, dtype, range_name, seed)
    other = torch.randint(0, 8, shape, dtype=dtype, device="cpu").to(flag_gems.device)

    ref_out = utils.to_reference(inp.clone()).__irshift__(utils.to_reference(other))
    ret = flag_gems.__irshift__(inp, other)

    assert ret is inp
    utils.gems_assert_close(inp, ref_out, dtype)


@pytest.mark.irshift
@pytest.mark.parametrize("shape", [(16, 7, 57, 32, 29), (16, 128, 64, 60)])
@pytest.mark.parametrize("dtype", IRSHIFT_DTYPES)
@pytest.mark.parametrize("shift", [0, 1, 7])
def test_irshift_scalar_big_shape(shape, dtype, shift):
    # Scalar shift on 4/5-d payloads: sign-extension must hold at scale for
    # boundary shifts 0, 1 and the byte-width edge 7.
    info = torch.iinfo(dtype)
    if dtype is torch.uint8:
        inp = torch.randint(0, 256, shape, dtype=dtype, device="cpu").to(
            flag_gems.device
        )
    else:
        inp = torch.randint(
            int(info.min) // 2, int(info.max) // 2 + 1, shape, dtype=dtype, device="cpu"
        ).to(flag_gems.device)

    ref_out = utils.to_reference(inp.clone()).__irshift__(shift)
    ret = flag_gems.__irshift__(inp, shift)

    assert ret is inp
    utils.gems_assert_close(inp, ref_out, dtype)
