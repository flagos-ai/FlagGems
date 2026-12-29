# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils


@pytest.mark.fix_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_fix_(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device) * 10
    ref_inp = utils.to_reference(inp.clone(), True)

    ref_out = ref_inp.fix_()
    res_out = flag_gems.fix_(inp)

    # In-place: result and the mutated input must match the reference.
    utils.gems_assert_close(res_out, ref_out, dtype)
    utils.gems_assert_close(inp, ref_out, dtype)


@pytest.mark.fix_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES)
def test_fix__byte(shape, dtype):
    # ATen fix_ accepts integer dtypes and leaves them unchanged.
    inp = utils.randint_in_range(shape, dtype).to(flag_gems.device)
    ref_inp = utils.to_reference(inp.clone())
    if flag_gems.vendor_name == "ascend":
        ref_inp = ref_inp.cpu()

    ref_out = ref_inp.fix_()
    res_out = flag_gems.fix_(inp)

    utils.gems_assert_equal(res_out, ref_out)
    utils.gems_assert_equal(inp, ref_out)


@pytest.mark.fix_
@pytest.mark.skipif(not utils.fp64_is_supported, reason="FP64 is unavailable")
def test_fix__float64_keeps_every_bit():
    # float32 has neither the resolution nor the range of float64: the first
    # value lies closer to a whole number than its resolution.
    values = [-1 + 2.0**-30, -0.5, 2.0**53 + 2.0, -(2.0**53 + 2.0), 1e300, -1e300]
    inp = torch.tensor(values, dtype=torch.float64, device=flag_gems.device)
    ref_inp = utils.to_reference(inp.clone(), True)

    ref_out = ref_inp.fix_()
    res_out = flag_gems.fix_(inp)

    # In-place: result and the mutated input must match the reference.
    assert res_out is inp
    utils.gems_assert_equal(inp, ref_out)


# ---------------------------------------------------------------------------
# fix_ spec grid
#
# fix_ is the in-place twin of fix: truncation toward zero for floats and a
# no-op for integers.  All five spec value ranges sit inside the valid domain.
# ---------------------------------------------------------------------------

FIX_INPLACE_SPEC_SHAPES = utils.POINTWISE_SHAPES

FIX_INPLACE_VALUE_RANGES = [
    ("[-1,1]", -1.0, 1.0),
    ("[0,1]", 0.0, 1.0),
    ("[-1,0]", -1.0, 0.0),
    ("[0,max]", 0.0, None),  # None = dtype max, resolved per dtype
    ("[min,0]", None, 0.0),
]

FIX_INPLACE_SPEC_DTYPES = [
    torch.int8,
    torch.uint8,
    torch.int32,
    torch.int64,
    torch.float32,
    torch.bfloat16,
    torch.float16,
] + utils.FP8_DTYPES


def _cast_fix_input(values, dtype):
    if flag_gems.vendor_name == "ascend" and dtype in utils.FP8_DTYPES:
        # 910B cannot cast between FP32 and FP8. Quantize the same input
        # on CPU and check that its encoding reaches the device losslessly.
        encoded = values.cpu().to(dtype).view(torch.uint8)
        raw = encoded.to(values.device)
        utils.gems_assert_equal(raw.cpu(), encoded)
        return raw.view(dtype)
    return values.to(dtype)


def _snapshot_float(inp):
    if flag_gems.vendor_name == "ascend" and inp.dtype in utils.FP8_DTYPES:
        return inp.view(torch.uint8).cpu().view(inp.dtype).float()
    return inp.float().cpu()


def _make_fix_inplace_input(dtype, shape, low, high):
    """Sample a fix_ operand in [low, high] with both ends pinned."""
    if dtype.is_floating_point:
        if high is None:
            high = float(torch.finfo(dtype).max)
        if low is None:
            low = float(torch.finfo(dtype).min)
        values = torch.rand(shape, dtype=torch.float32, device=flag_gems.device)
        # Two-sided linear map: values in [0, 0.5] cover [low, 0] and values
        # in [0.5, 1) cover [0, high], so no intermediate exceeds the larger
        # endpoint magnitude (a single low + values*(high-low) overflows fp32
        # when the range spans the full dtype, e.g. bf16 [min, max]).
        inp = torch.empty_like(values)
        lower = values < 0.5
        inp[lower] = low + values[lower] * 2 * (0.0 - low)
        inp[~lower] = (values[~lower] - 0.5) * 2 * high
        if inp.numel() > 1:
            edges = torch.tensor(
                [low, high], dtype=torch.float32, device=flag_gems.device
            )
            inp.view(-1)[:2] = edges
        return _cast_fix_input(inp, dtype)
    if high is None:
        high = torch.iinfo(dtype).max
    if low is None:
        low = torch.iinfo(dtype).min
    info = torch.iinfo(dtype)
    low = max(int(low), int(info.min))
    high = min(int(high), int(info.max))
    low = min(low, high)
    high = min(high, torch.iinfo(torch.int64).max - 1)
    inp = torch.randint(low, high + 1, shape, dtype=dtype, device="cpu").to(
        flag_gems.device
    )
    if inp.numel() > 1:
        edges = torch.tensor([low, high], dtype=dtype, device="cpu").to(
            flag_gems.device
        )
        inp.view(-1)[:2] = edges
    return inp


@pytest.mark.fix_
@pytest.mark.parametrize("shape", FIX_INPLACE_SPEC_SHAPES)
@pytest.mark.parametrize("dtype", FIX_INPLACE_SPEC_DTYPES)
@pytest.mark.parametrize("value_range", FIX_INPLACE_VALUE_RANGES)
def test_fix__range(shape, dtype, value_range):
    # In-place truncation toward zero over the five spec value ranges. fp8
    # has no ATen fix_ kernel; the reference is the float32 upcast, quantized
    # back to the fp8 dtype so both sides carry identical output rounding.
    _, low, high = value_range
    inp = _make_fix_inplace_input(dtype, shape, low, high)
    if dtype.is_floating_point:
        snapshot = _snapshot_float(inp).clone()
    else:
        # int32 values above 2**24 lose precision in fp32; the reference for
        # integer dtypes runs on the original values.
        snapshot = inp.cpu().clone()

    res_out = flag_gems.fix_(inp)

    assert res_out is inp
    assert res_out.dtype == dtype
    ref_out = torch.fix(snapshot).to(dtype)
    if dtype.is_floating_point:
        utils.gems_assert_close(
            _snapshot_float(inp), ref_out.float().cpu(), torch.float32, equal_nan=True
        )
    else:
        utils.gems_assert_equal(inp.cpu(), ref_out)


@pytest.mark.fix_
@pytest.mark.parametrize("shape", FIX_INPLACE_SPEC_SHAPES)
@pytest.mark.parametrize("dtype", [torch.int8, torch.uint8, torch.int32, torch.int64])
def test_fix__integer_identity(shape, dtype):
    # Integer dtypes pass through fix_ unchanged, including the dtype extremes.
    inp = _make_fix_inplace_input(dtype, shape, None, None)
    reference = utils.to_reference(inp.clone())
    res_out = flag_gems.fix_(inp)

    utils.gems_assert_equal(res_out, reference)
    assert res_out.dtype == dtype


@pytest.mark.fix_
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES + utils.FP8_DTYPES)
@pytest.mark.parametrize(
    "scenario,payload",
    [
        ("nan", [float("nan"), -1.5, 0.0, 2.5]),
        ("signed_zero", [-0.0, 0.0, -1.5, 1.5]),
        ("mixed", [float("nan"), -0.5, 0.5, -0.0]),
    ],
)
def test_fix__special_values(dtype, scenario, payload):
    # NaN propagates through trunc and -0.0 stays -0.0 for the negative
    # branch. The reference runs in fp32 for fp8 (no ATen fix_ kernel there).
    inp = _cast_fix_input(
        torch.tensor(payload, dtype=torch.float32, device=flag_gems.device), dtype
    )
    snapshot = _snapshot_float(inp).clone()
    ref_out = torch.fix(snapshot).to(dtype)
    res_out = flag_gems.fix_(inp)

    assert res_out is inp
    actual = _snapshot_float(inp)
    expected = ref_out.float().cpu()
    utils.gems_assert_close(actual, expected, torch.float32, equal_nan=True)
    if flag_gems.vendor_name == "ascend":
        zeros = expected == 0
        utils.gems_assert_equal(actual[zeros].signbit(), expected[zeros].signbit())


@pytest.mark.fix_
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize(
    "scenario,payload",
    [
        ("inf", [float("inf"), float("-inf"), 0.0, -0.0]),
        ("mixed", [float("nan"), float("inf"), float("-inf"), -0.5, 0.5]),
    ],
)
def test_fix__infinite_values(dtype, scenario, payload):
    # +-inf propagate through trunc for the regular float dtypes (fp8 is
    # covered by the finite payload grid above).
    inp = torch.tensor(payload, dtype=torch.float32, device=flag_gems.device).to(dtype)
    ref_out = torch.fix(_snapshot_float(inp)).to(dtype)
    res_out = flag_gems.fix_(inp)

    utils.gems_assert_close(
        res_out.float().cpu(), ref_out.float().cpu(), torch.float32, equal_nan=True
    )


@pytest.mark.fix_
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.int64])
def test_fix__noncontiguous(dtype):
    # A sliced input is materialized before the flat-offset kernel runs and
    # written back into the self tensor.
    if dtype.is_floating_point:
        inp = torch.randn(8, 18, dtype=dtype, device=flag_gems.device) * 10
        inp = inp[::2, ::3]
        snapshot = _snapshot_float(inp).clone()
    else:
        # randn has no int64 kernel on CUDA; integers pass through fix_
        # unchanged, so the sliced layout is what this case exercises.
        inp = utils.randint_in_range((8, 18), dtype).to(flag_gems.device)[::2, ::3]
        snapshot = inp.cpu().clone()

    res_out = flag_gems.fix_(inp)

    assert res_out is inp
    ref_out = torch.fix(snapshot)
    if dtype.is_floating_point:
        utils.gems_assert_close(
            _snapshot_float(inp), ref_out.float().cpu(), torch.float32
        )
    else:
        utils.gems_assert_equal(inp.cpu(), ref_out)


@pytest.mark.fix_
@pytest.mark.parametrize("dtype", [torch.float32, torch.int64])
def test_fix__empty_and_zero_dim(dtype):
    # Empty and 0-dim tensors: nothing to truncate, shape is preserved.
    empty = torch.empty(0, dtype=dtype, device=flag_gems.device)
    res_out = flag_gems.fix_(empty)
    assert res_out.shape == empty.shape

    zero_dim = torch.tensor(
        -1.5 if dtype.is_floating_point else -2, dtype=dtype, device=flag_gems.device
    )
    expected = torch.fix(zero_dim.cpu().clone())
    res_out = flag_gems.fix_(zero_dim)
    utils.gems_assert_equal(res_out, expected)


@pytest.mark.fix_
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend backend coverage")
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_fix_ascend_strided_storage(dtype, caplog):
    inp = torch.tensor(
        [-0.5, -0.0, 17.75, -2.75, 3.5, float("inf"), float("nan"), -11.5],
        device=flag_gems.device,
        dtype=dtype,
    ).repeat(21, 1)
    ref = inp.cpu()
    view = inp[1::2, :7].T
    ref[1::2, :7].T.fix_()
    metadata = (view.data_ptr(), view.storage_offset(), view.shape, view.stride())
    with caplog.at_level("DEBUG", logger=utils.gems_log_logger(flag_gems.fix_)):
        out = flag_gems.fix_(view)
    assert f"{utils.gems_log_prefix(flag_gems.fix_)} FIX_" in caplog.text
    assert out is view
    assert (out.data_ptr(), out.storage_offset(), out.shape, out.stride()) == metadata
    actual = inp.cpu()
    utils.gems_assert_equal(actual, ref, equal_nan=True)
    non_nan = ~ref.isnan()
    utils.gems_assert_equal(actual[non_nan].signbit(), ref[non_nan].signbit())


@pytest.mark.fix_
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend backend coverage")
def test_fix_ascend_version():
    inp = torch.tensor([-0.25, -1.75, 1.75], device=flag_gems.device)
    ref = inp.cpu().fix_()
    version = inp._version
    assert flag_gems.fix_(inp) is inp
    assert inp._version == version + 1
    actual = inp.cpu()
    utils.gems_assert_equal(actual, ref)
    utils.gems_assert_equal(actual.signbit(), ref.signbit())


@pytest.mark.fix_
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend backend coverage")
def test_fix_ascend_inplace_autograd():
    source = torch.tensor([-0.25, -1.75, 1.75], device=flag_gems.device)
    source.requires_grad_()
    inp = source.clone()
    version = inp._version
    assert flag_gems.fix_(inp) is inp
    with pytest.raises(RuntimeError, match="leaf Variable"):
        flag_gems.fix_(source)
    assert inp._version == version + 1
    utils.gems_assert_equal(source.cpu(), torch.tensor([-0.25, -1.75, 1.75]))
    inp.sum().backward()
    utils.gems_assert_equal(source.grad.cpu(), torch.zeros(3))


@pytest.mark.fix_
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend backend coverage")
@pytest.mark.parametrize("strided", [False, True])
def test_fix_ascend_forward_ad(strided):
    def run(storage, op):
        primal = storage[:, ::2] if strided else storage
        tangent = torch.full_like(storage, 3)
        tangent_view = tangent[:, ::2] if strided else tangent
        with torch.autograd.forward_ad.dual_level():
            dual = torch.autograd.forward_ad.make_dual(primal, tangent_view)
            original = torch.autograd.forward_ad.unpack_dual(dual).tangent
            tangent_version = original._version
            version = dual._version
            result = op(dual)
            actual = torch.autograd.forward_ad.unpack_dual(result)
            assert result is dual and result._version == version + 1
            assert actual.tangent is not None
            assert actual.tangent.data_ptr() == original.data_ptr()
            assert actual.tangent._version == tangent_version + 1
            return storage.cpu(), tangent.cpu(), actual.tangent.cpu()

    values = torch.tensor([[-0.25, 0.75, -1.75, 1.75], [2.75, -0.0, 3.75, -3.75]])
    expected = run(values.clone(), torch.Tensor.fix_)
    actual = run(values.to(flag_gems.device), flag_gems.fix_)
    for output, reference in zip(actual, expected):
        utils.gems_assert_equal(output, reference)
    utils.gems_assert_equal(actual[0].signbit(), expected[0].signbit())


@pytest.mark.fix_
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend backend coverage")
@pytest.mark.parametrize("kind", ["leaf", "leaf_view", "split", "chunk", "no_grad"])
def test_fix_ascend_rejects_before_write(kind):
    leaf = torch.tensor(
        [-1.75, 2.25, -0.5, 3.25], device=flag_gems.device, requires_grad=True
    )
    base = leaf if kind in ("leaf", "leaf_view") else leaf.clone()
    if kind == "leaf":
        view = base
    elif kind == "leaf_view":
        view = base[1:]
    elif kind == "split":
        view = base.split(2)[0]
    elif kind == "chunk":
        view = base.chunk(2)[0]
    else:
        with torch.no_grad():
            view = base[1:]
    before = base.detach().cpu()
    version = base._version
    with pytest.raises(RuntimeError):
        flag_gems.fix_(view)
    assert base._version == version
    utils.gems_assert_equal(base.detach().cpu(), before)


@pytest.mark.fix_
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend backend coverage")
def test_fix_ascend_inference_rejects_before_write():
    with torch.inference_mode():
        data = torch.tensor([-1.75, 2.25], device=flag_gems.device)
    before = data.cpu()
    with pytest.raises(RuntimeError, match="InferenceMode"):
        flag_gems.fix_(data)
    utils.gems_assert_equal(data.cpu(), before)


@pytest.mark.fix_
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend backend coverage")
@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.float8_e5m2])
def test_fix_ascend_fp8_encodings(dtype):
    # Exercise every byte, including subnormals, signed zeros and NaNs.
    codes = torch.arange(256, dtype=torch.uint8)
    expected = torch.fix(codes.view(dtype).float()).to(dtype).view(torch.uint8)
    storage = torch.full((770,), 17, dtype=torch.uint8)
    storage[1:769:3] = codes
    device_storage = storage.to(flag_gems.device)
    view = device_storage[1:769:3].view(dtype)
    version = view._version
    assert flag_gems.fix_(view) is view
    assert view._version == version + 1
    storage[1:769:3] = expected
    utils.gems_assert_equal(device_storage.cpu(), storage)
