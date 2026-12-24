import random

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils

# __ixor__ only supports integer and boolean dtypes
INT_DTYPES = utils.BYTE_DTYPES + [torch.int16, torch.int32, torch.int64]
BOOL_TYPES = [torch.bool]


def _ixor_randint(shape, dtype, low=-0x7FFF, high=0x7FFF):
    # Clamp the default 16-bit window to the dtype's own range for byte dtypes.
    if dtype is torch.uint8:
        low, high = max(low, 0), min(high, 0xFF)
    elif dtype is torch.int8:
        low, high = max(low, -0x80), min(high, 0x7F)
    return torch.randint(low, high, size=shape, dtype=dtype, device="cpu").to(
        flag_gems.device
    )


def _candidate_ixor(inp, other):
    expected_device, expected_dtype = inp.device, inp.dtype
    expected_shape = tuple(inp.shape)
    original_pointer = inp.data_ptr()
    candidate = getattr(flag_gems, "ixor", None)
    if candidate is None:
        candidate = getattr(flag_gems, "__ixor__", None)
    if candidate is None:
        candidate = (
            flag_gems.xor_ if isinstance(other, torch.Tensor) else flag_gems.xor_scalar_
        )
    result = candidate(inp, other)
    assert isinstance(result, torch.Tensor)
    assert result is inp
    assert result.data_ptr() == original_pointer
    assert result.device == expected_device
    assert result.dtype == expected_dtype
    assert tuple(result.shape) == expected_shape
    return result


@pytest.mark.ixor
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", INT_DTYPES + BOOL_TYPES)
def test_ixor(shape, dtype):
    if dtype in BOOL_TYPES:
        inp1 = torch.randint(0, 2, size=shape, dtype=dtype, device=flag_gems.device)
        inp2 = torch.randint(0, 2, size=shape, dtype=dtype, device=flag_gems.device)
    else:
        inp1 = _ixor_randint(shape, dtype)
        inp2 = _ixor_randint(shape, dtype)
    ref_inp1 = utils.to_reference(inp1.clone())
    ref_inp2 = utils.to_reference(inp2)

    ref_out = ref_inp1.__ixor__(ref_inp2)
    res_out = _candidate_ixor(inp1, inp2)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.ixor
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", INT_DTYPES + BOOL_TYPES)
def test_ixor_scalar(shape, dtype):
    if dtype in BOOL_TYPES:
        inp1 = torch.randint(0, 2, size=shape, dtype=dtype, device=flag_gems.device)
        inp2 = bool(random.randint(0, 2))
    else:
        inp1 = _ixor_randint(shape, dtype)
        # 0x00FF fits every integer dtype including int8's signed window when
        # taken modulo the type, matching torch's wrap-on-assign semantics.
        inp2 = 0x00FF if dtype is not torch.int8 else 0x7F
    ref_inp1 = utils.to_reference(inp1.clone())

    ref_out = ref_inp1.__ixor__(inp2)
    res_out = _candidate_ixor(inp1, inp2)

    utils.gems_assert_equal(res_out, ref_out)


# --- spec-grid families -----------------------------------------------------
IXOR_SPEC_SHAPES = [
    (),
    (1,),
    (1024, 1024),
    (20, 320, 15),
    (16, 128, 64, 60),
    (16, 7, 57, 32, 29),
]
IXOR_DTYPES = utils.BYTE_DTYPES + [torch.int16, torch.int32, torch.int64]

IXOR_RANGES = ["[-1,1]", "[0,1]", "[-1,0]", "[0,max]", "[min,0]"]


def _ixor_range_tensor(shape, dtype, range_name, seed):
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
    if dtype is torch.uint8:
        lo = max(lo, 0)
    n = 1
    for d in shape:
        n *= d
    if n == 0:
        return torch.zeros(shape, dtype=dtype, device=flag_gems.device)
    span = hi - lo
    vals = torch.rand(n, generator=gen).mul(span).add(lo).round()
    vals = vals.clamp(lo, hi).clamp(int(info.min), int(info.max))
    vals[0] = lo
    if n > 1:
        vals[-1] = hi
    return vals.to(dtype).reshape(shape).to(flag_gems.device)


@pytest.mark.ixor
@pytest.mark.parametrize("range_name", IXOR_RANGES)
@pytest.mark.parametrize("dtype", IXOR_DTYPES)
@pytest.mark.parametrize("shape", [(16,), (4, 8)])
def test_ixor_value_ranges(shape, dtype, range_name):
    # Pinned-endpoint ranges: both operands draw from the same window so the
    # XOR of boundary values (0^0, min^0, 0^max) is exercised per cell.
    seed = hash((str(dtype), range_name, shape)) % (2**31)
    inp1 = _ixor_range_tensor(shape, dtype, range_name, seed)
    inp2 = _ixor_range_tensor(shape, dtype, range_name, seed + 1)

    ref_out = utils.to_reference(inp1.clone()).__ixor__(utils.to_reference(inp2))
    res_out = flag_gems.xor_(inp1, inp2)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.ixor
@pytest.mark.parametrize("shape", IXOR_SPEC_SHAPES)
@pytest.mark.parametrize("dtype", IXOR_DTYPES)
def test_ixor_spec_shapes(shape, dtype):
    # 0-5 dim sweep: scalar, single-element and large multi-dim payloads.
    torch.manual_seed(hash((str(dtype), shape)) % (2**31))
    info = torch.iinfo(dtype)
    high = min(256, int(info.max) + 1)
    inp1 = torch.randint(0, high, shape, dtype=dtype, device="cpu").to(flag_gems.device)
    inp2 = torch.randint(0, high, shape, dtype=dtype, device="cpu").to(flag_gems.device)

    ref_out = utils.to_reference(inp1.clone()).__ixor__(utils.to_reference(inp2))
    res_out = flag_gems.xor_(inp1, inp2)

    utils.gems_assert_equal(res_out, ref_out)


IXOR_BROADCAST_PAIRS = [
    ((1024, 1024), (1024,)),
    ((1024, 1024), (1024, 1)),
    ((20, 320, 15), (320, 15)),
    ((20, 320, 15), (20, 1, 1)),
    ((16, 128, 64, 60), (64, 60)),
    ((16, 128, 64, 60), (1, 1, 64, 1)),
]


IXOR_SIGNED_DTYPES = [torch.int8, torch.int16, torch.int32, torch.int64]
IXOR_SIGNED_SCALARS = [0, 1, -1, 127, -128]


@pytest.mark.ixor
@pytest.mark.parametrize("dtype", IXOR_SIGNED_DTYPES)
@pytest.mark.parametrize("shape", [(16,), (20, 320, 15)])
@pytest.mark.parametrize("scalar", IXOR_SIGNED_SCALARS)
def test_ixor_scalar_params(shape, dtype, scalar):
    # Signed scalar xor: boundary values (0, +/-1, signed max, signed min) are
    # all inside every signed dtype's window, so no skips arise and the
    # wrapped-number truncation path is exercised per (dtype, scalar) cell.
    inp1 = (
        torch.randint(0, 256, shape, dtype=torch.uint8).to(dtype).to(flag_gems.device)
    )

    ref_out = utils.to_reference(inp1.clone()).__ixor__(scalar)
    res_out = flag_gems.xor_scalar_(inp1, scalar)

    utils.gems_assert_equal(res_out, ref_out)


IXOR_UNSIGNED_SCALARS = [0, 1, 127, 255]


@pytest.mark.ixor
@pytest.mark.parametrize("dtype", [torch.uint8])
@pytest.mark.parametrize("shape", [(16,), (20, 320, 15)])
@pytest.mark.parametrize("scalar", IXOR_UNSIGNED_SCALARS)
def test_ixor_scalar_params_unsigned(shape, dtype, scalar):
    # Unsigned scalar xor: the full uint8 window incl. 255, no skips.
    inp1 = torch.randint(0, 256, shape, dtype=torch.uint8).to(flag_gems.device)

    ref_out = utils.to_reference(inp1.clone()).__ixor__(scalar)
    res_out = flag_gems.xor_scalar_(inp1, scalar)

    utils.gems_assert_equal(res_out, ref_out)


IXOR_BIT_PATTERNS = [0x0000, 0xFFFF, 0xAAAA, 0x5555, 0xFF00, 0x00FF, 0x8000, 0x0001]


@pytest.mark.ixor
@pytest.mark.parametrize("pattern2", IXOR_BIT_PATTERNS)
@pytest.mark.parametrize("pattern1", IXOR_BIT_PATTERNS)
@pytest.mark.parametrize("dtype", IXOR_DTYPES)
def test_ixor_bit_patterns(dtype, pattern1, pattern2):
    # Structured bit patterns: alternating/edge bits XOR to known complements,
    # so each cell checks a distinct carry-free bit interaction.
    info = torch.iinfo(dtype)
    v1 = pattern1 & int(info.max)
    v2 = pattern2 & int(info.max)
    if dtype is not torch.uint8:
        # keep values inside the signed window
        v1 = min(v1, int(info.max))
        v2 = min(v2, int(info.max))
    inp1 = torch.tensor([v1], dtype=dtype, device=flag_gems.device)
    inp2 = torch.tensor([v2], dtype=dtype, device=flag_gems.device)

    ref_out = utils.to_reference(inp1.clone()).__ixor__(utils.to_reference(inp2))
    res_out = flag_gems.xor_(inp1, inp2)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.ixor
@pytest.mark.parametrize("other", [True, False])
@pytest.mark.parametrize("self_val", [True, False])
@pytest.mark.parametrize("shape", [(), (8,), (4, 8)])
def test_ixor_bool_matrix(shape, self_val, other):
    # Full (self, other) bool product: tensor and 0-dim paths must both match
    # the logical xor truth table.
    if shape == ():
        inp = torch.tensor(self_val, device=flag_gems.device)
        if isinstance(other, bool):
            ref_out = utils.to_reference(inp.clone()).__ixor__(other)
            res_out = flag_gems.xor_scalar_(inp, other)
        else:
            oth = torch.tensor(other, device=flag_gems.device)
            ref_out = utils.to_reference(inp.clone()).__ixor__(utils.to_reference(oth))
            res_out = flag_gems.xor_(inp, oth)
    else:
        n = 1
        for d in shape:
            n *= d
        inp = torch.full(shape, self_val, device=flag_gems.device)
        oth = torch.tensor(other, device=flag_gems.device)
        ref_out = utils.to_reference(inp.clone()).__ixor__(utils.to_reference(oth))
        res_out = flag_gems.xor_(inp, oth)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.ixor
@pytest.mark.parametrize("dtype", IXOR_DTYPES)
@pytest.mark.parametrize(
    "shapes", [((1024, 1024), (1024,)), ((16, 128, 64, 60), (60,))]
)
def test_ixor_inplace_identity(shapes, dtype):
    # In-place identity contract: returned tensor IS the input with original
    # data_ptr/shape/stride; the other operand is unmodified.
    shape_a, shape_b = shapes
    info = torch.iinfo(dtype)
    high = min(256, int(info.max) + 1)
    inp = torch.randint(0, high, shape_a, dtype=dtype, device="cpu").to(
        flag_gems.device
    )
    other = torch.randint(0, high, shape_b, dtype=dtype, device="cpu").to(
        flag_gems.device
    )
    ptr_before = inp.data_ptr()
    stride_before = tuple(inp.stride())
    other_copy = other.clone()

    res_out = flag_gems.xor_(inp, other)

    assert res_out is inp
    assert res_out.data_ptr() == ptr_before
    assert tuple(res_out.stride()) == stride_before
    assert torch.equal(other, other_copy)


@pytest.mark.ixor
@pytest.mark.parametrize(
    "range_name", ["[0,max]", "[min,0]", "[-1,0]", "[-1,1]", "[0,1]"]
)
@pytest.mark.parametrize("dtype", IXOR_DTYPES)
@pytest.mark.parametrize("shape", [(1024, 1024), (20, 320, 15), (16, 128, 64, 60)])
def test_ixor_range_big_shape(shape, dtype, range_name):
    # Pinned-endpoint value ranges on large shapes: per (dtype, range, shape)
    # triple, endpoints (0, min, max) reach the xor.
    seed = (hash((str(dtype), range_name, shape)) % (2**31)) + 11
    inp1 = _ixor_range_tensor(shape, dtype, range_name, seed)
    inp2 = _ixor_range_tensor(shape, dtype, range_name, seed + 3)

    ref_out = utils.to_reference(inp1.clone()).__ixor__(utils.to_reference(inp2))
    res_out = flag_gems.xor_(inp1, inp2)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.ixor
@pytest.mark.parametrize("shape", [(16, 7, 57, 32, 29), (16, 128, 64, 60)])
@pytest.mark.parametrize("dtype", IXOR_SIGNED_DTYPES)
@pytest.mark.parametrize("scalar", [0, 1, -1])
def test_ixor_scalar_big_shape(shape, dtype, scalar):
    # Scalar xor on 4/5-d payloads: the broadcast-scalar path must match ATen
    # at scale for the sign-critical scalars 0, 1, -1 (signed dtypes only, so
    # no skips arise; uint8 is covered by the unsigned scalar tests).
    inp = torch.randint(0, 256, shape, dtype=torch.uint8).to(dtype).to(flag_gems.device)

    ref_out = utils.to_reference(inp.clone()).__ixor__(scalar)
    res_out = flag_gems.xor_scalar_(inp, scalar)

    utils.gems_assert_equal(res_out, ref_out)
