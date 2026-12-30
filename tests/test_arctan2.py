import pytest
import torch

import flag_gems

from . import accuracy_utils as utils


@pytest.mark.arctan2
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES + utils.SMALL_INT_DTYPES)
def test_arctan2(shape, dtype):
    # Integer inputs are promoted to float32 by arctan2, matching ATen.
    if dtype in utils.SMALL_INT_DTYPES:
        x = utils.randint_in_range(shape, dtype).to(flag_gems.device)
        y = utils.randint_in_range(shape, dtype).to(flag_gems.device)
    else:
        x = torch.randn(shape, dtype=dtype, device=flag_gems.device)
        y = torch.randn(shape, dtype=dtype, device=flag_gems.device)

    ref_x = utils.to_reference(x, True)
    ref_y = utils.to_reference(y, True)
    ref_out = torch.arctan2(ref_x, ref_y)

    res_out = flag_gems.arctan2(x, y)

    utils.gems_assert_close(
        res_out, ref_out, utils.promoted_float_dtype(dtype, "arctan2")
    )


@pytest.mark.arctan2_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_arctan2_(shape, dtype):
    x = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    y = torch.randn(shape, dtype=dtype, device=flag_gems.device)

    # An in-place reference may alias x on backends without FP64 upcasting.
    ref_x = utils.to_reference(x.clone(), True)
    ref_y = utils.to_reference(y, True)
    ref_out = ref_x.arctan2_(ref_y)

    x1 = x.clone()
    res_out = flag_gems.arctan2_(x1, y)

    utils.gems_assert_close(res_out, ref_out, dtype)
    utils.gems_assert_close(x1, ref_x, dtype)
    assert res_out is x1


@pytest.mark.arctan2_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.SMALL_INT_DTYPES + utils.BOOL_TYPES)
def test_arctan2__integer_rejects(shape, dtype):
    # ATen raises for in-place arctan2 on integer/bool inputs; FlagGems mirrors
    # that instead of silently truncating.
    x = utils.make_reduction_input(shape, dtype)
    y = utils.make_reduction_input(shape, dtype)
    with pytest.raises(RuntimeError):
        flag_gems.arctan2_(x, y)


@pytest.mark.arctan2
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_arctan2_special_values(dtype):
    x = torch.tensor(
        [
            0.0,
            float("inf"),
            -float("inf"),
            1.0,
            1.0,
            float("nan"),
            1.0,
        ],
        dtype=dtype,
        device=flag_gems.device,
    )
    y = torch.tensor(
        [
            0.0,
            1.0,
            1.0,
            float("inf"),
            -float("inf"),
            1.0,
            float("nan"),
        ],
        dtype=dtype,
        device=flag_gems.device,
    )

    ref_x = utils.to_reference(x, True)
    ref_y = utils.to_reference(y, True)
    ref_out = torch.arctan2(ref_x, ref_y)

    res_out = flag_gems.arctan2(x, y)

    # NaN cannot be compared by the default gems_assert_close,
    # because equal_nan=False by default.
    ref_nan_mask = torch.isnan(ref_out)
    res_nan_mask = torch.isnan(res_out)

    assert torch.equal(res_nan_mask.cpu(), ref_nan_mask.cpu())

    utils.gems_assert_close(
        res_out[~res_nan_mask],
        ref_out[~ref_nan_mask],
        dtype,
    )


@pytest.mark.arctan2
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_arctan2_broadcast(dtype):
    x = torch.randn((4, 1), dtype=dtype, device=flag_gems.device)
    y = torch.randn((1, 4), dtype=dtype, device=flag_gems.device)

    ref_x = utils.to_reference(x, True)
    ref_y = utils.to_reference(y, True)
    ref_out = torch.arctan2(ref_x, ref_y)

    res_out = flag_gems.arctan2(x, y)

    utils.gems_assert_close(res_out, ref_out, dtype)


# ---------------------------------------------------------------------------
# Domain-matrix additions: value-range coverage ([0,1], [-1,0], full domain and
# the quadrant mix) crossed with shapes and dtypes.
# ---------------------------------------------------------------------------

ARCTAN2_VALUE_RANGES = [
    "full_domain",
    "positive",
    "negative",
    "large_values",
    "small_values",
]


def _arctan2_range_input(shape, dtype, range_name):
    """Build inputs for the arctan2 quadrant matrix. arctan2 is defined on the
    whole plane, so the out-of-domain bands of asin/atanh are replaced by
    large/small magnitude bands."""
    if range_name == "full_domain":
        return torch.randn(shape, dtype=dtype, device=flag_gems.device)
    if range_name == "positive":
        return torch.empty(shape, dtype=dtype, device=flag_gems.device).uniform_(
            0.0, 1.0
        )
    if range_name == "negative":
        return torch.empty(shape, dtype=dtype, device=flag_gems.device).uniform_(
            -1.0, 0.0
        )
    if range_name == "large_values":
        # fp16 is out of bounds above 65504, so the band is capped there;
        # bf16/fp32 still span [1e3, 1e6].
        hi = 65000.0 if dtype == torch.float16 else 1e6
        return torch.empty(shape, dtype=dtype, device=flag_gems.device).uniform_(
            1e3, hi
        )
    if range_name == "small_values":
        return torch.empty(shape, dtype=dtype, device=flag_gems.device).uniform_(
            -1e-3, 1e-3
        )
    raise ValueError(f"Unknown range_name: {range_name}")


@pytest.mark.arctan2
@pytest.mark.parametrize("range_name", ARCTAN2_VALUE_RANGES)
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_arctan2_range(shape, dtype, range_name):
    x = _arctan2_range_input(shape, dtype, range_name)
    y = _arctan2_range_input(shape, dtype, range_name)
    ref_x = utils.to_reference(x, True)
    ref_y = utils.to_reference(y, True)

    ref_out = torch.arctan2(ref_x, ref_y)
    res_out = flag_gems.arctan2(x, y)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.arctan2
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.SMALL_INT_DTYPES)
def test_arctan2_integer(shape, dtype):
    # Integer inputs are promoted to float32; boundary values
    # {-2, -1, 0, 1, 2} cover all four quadrants plus the axes.
    x = utils.randint_in_range(shape, dtype, low=-2, high=3).to(flag_gems.device)
    y = utils.randint_in_range(shape, dtype, low=-2, high=3).to(flag_gems.device)

    ref_x = utils.to_reference(x, True)
    ref_y = utils.to_reference(y, True)
    ref_out = torch.arctan2(ref_x, ref_y)

    res_out = flag_gems.arctan2(x, y)

    utils.gems_assert_close(
        res_out, ref_out, utils.promoted_float_dtype(dtype, "arctan2")
    )


@pytest.mark.arctan2
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.ALL_INT_DTYPES)
def test_arctan2_all_integer(shape, dtype):
    # Wider integer dtypes (int16/32/64) promote to float32 the same way int8
    # and uint8 do; the window covers all four quadrants.
    x = utils.randint_in_range(shape, dtype, low=-2, high=3).to(flag_gems.device)
    y = utils.randint_in_range(shape, dtype, low=-2, high=3).to(flag_gems.device)

    ref_x = utils.to_reference(x, True)
    ref_y = utils.to_reference(y, True)
    ref_out = torch.arctan2(ref_x, ref_y)

    res_out = flag_gems.arctan2(x, y)

    utils.gems_assert_close(
        res_out, ref_out, utils.promoted_float_dtype(dtype, "arctan2")
    )


@pytest.mark.arctan2
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_arctan2_boundary_values(dtype):
    # Axes and diagonals: arctan2(0, 0) = 0, arctan2(+, 0) = pi/2,
    # arctan2(-, 0) = -pi/2, arctan2(0, +) = 0, arctan2(0, -) = pi.
    values = torch.tensor(
        [-2.0, -1.0, 0.0, 1.0, 2.0],
        dtype=dtype,
        device=flag_gems.device,
    )
    ref_values = utils.to_reference(values, True)

    ref_out = torch.arctan2(ref_values, ref_values)
    res_out = flag_gems.arctan2(values, values)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.arctan2
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_arctan2_noncontiguous(dtype):
    # Param coverage type 5: non-contiguous inputs must produce the same
    # values as their contiguous copies.
    inp = torch.randn((4, 8), dtype=dtype, device=flag_gems.device)
    noncontig = inp.repeat(2, 1)[::2]
    assert not noncontig.is_contiguous()
    ref_inp = utils.to_reference(noncontig.contiguous(), True)

    ref_out = torch.arctan2(ref_inp, ref_inp)
    res_out = flag_gems.arctan2(noncontig, noncontig)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.arctan2
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_arctan2_zero_size(dtype):
    # Param coverage type 5: 0-size tensors must pass through unchanged.
    for shape in [(0,), (0, 3), (2, 0, 4)]:
        x = torch.randn(shape, dtype=dtype, device=flag_gems.device)
        y = torch.randn(shape, dtype=dtype, device=flag_gems.device)

        ref_x = utils.to_reference(x, True)
        ref_y = utils.to_reference(y, True)
        ref_out = torch.arctan2(ref_x, ref_y)
        res_out = flag_gems.arctan2(x, y)

        utils.gems_assert_close(res_out, ref_out, dtype)
        assert res_out.numel() == 0


@pytest.mark.arctan2_
@pytest.mark.parametrize("range_name", ARCTAN2_VALUE_RANGES)
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_arctan2__range(shape, dtype, range_name):
    x = _arctan2_range_input(shape, dtype, range_name)
    y = _arctan2_range_input(shape, dtype, range_name)

    ref_x = utils.to_reference(x.clone(), True)
    ref_y = utils.to_reference(y, True)
    ref_out = ref_x.arctan2_(ref_y)

    x1 = x.clone()
    res_out = flag_gems.arctan2_(x1, y)

    utils.gems_assert_close(res_out, ref_out, dtype)
    utils.gems_assert_close(x1, ref_x, dtype)
    assert res_out is x1


@pytest.mark.arctan2_
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_arctan2__noncontiguous(dtype):
    inp = torch.randn((4, 8), dtype=dtype, device=flag_gems.device)
    noncontig = inp.repeat(2, 1)[::2]
    assert not noncontig.is_contiguous()
    ref_inp = utils.to_reference(noncontig.contiguous().clone(), True)

    ref_out = ref_inp.arctan2_(ref_inp)
    res_out = flag_gems.arctan2_(noncontig, noncontig)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.arctan2_
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend arctan2_ kernel")
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_arctan2__ascend_ieee(dtype, caplog):
    values = torch.tensor(
        [-float("inf"), -1.0, -0.0, 0.0, 1.0, float("inf"), float("nan")],
        dtype=dtype,
    )
    first, second = torch.meshgrid(values, values, indexing="ij")
    first, second = first.flatten(), second.flatten()
    expected = first.double().arctan2_(second.double())
    result = first.to(flag_gems.device)
    other = second.to(flag_gems.device)
    prior_version = result._version

    with caplog.at_level("DEBUG", logger=utils.gems_log_logger(flag_gems.arctan2_)):
        returned = flag_gems.arctan2_(result, other)

    assert f"{utils.gems_log_prefix(flag_gems.arctan2_)} ARCTAN2_" in caplog.text
    assert returned is result
    assert result._version == prior_version + 1
    actual = result.cpu()
    utils.gems_assert_close(actual, expected, dtype, equal_nan=True)
    zeros = expected == 0
    utils.gems_assert_equal(
        torch.signbit(actual[zeros]), torch.signbit(expected[zeros])
    )
    utils.gems_assert_equal(other.cpu().view(torch.uint8), second.view(torch.uint8))


@pytest.mark.arctan2_
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend arctan2_ kernel")
@pytest.mark.parametrize("width", [31, 32, 33, 4095, 4096, 4097])
def test_arctan2__ascend_broadcast_strides(width):
    # A rank-nine sliced destination, broadcast RHS, and untouched guard lanes.
    shape = (2, 1, 1, 1, 1, 1, 3, 1, 2 * width)
    backing = torch.randn(shape, dtype=torch.float32)
    other = torch.randint(-9, 10, (3, 1, 1), dtype=torch.int32)
    reference = backing.double()
    expected = reference[..., ::2]
    expected.arctan2_(other)

    device_backing = backing.view(-1).to(flag_gems.device).view(shape)
    view = device_backing[..., ::2]
    original_ptr, original_stride = view.data_ptr(), view.stride()
    result = flag_gems.arctan2_(view, other.to(flag_gems.device))

    assert result is view
    assert view.data_ptr() == original_ptr and view.stride() == original_stride
    # Ascend's native copy rejects rank-nine strided tensors. Transfer the
    # contiguous backing allocation and inspect the two views on CPU.
    actual = device_backing.view(-1).cpu().view(shape)
    utils.gems_assert_close(actual[..., ::2], expected, torch.float32)
    utils.gems_assert_equal(actual[..., 1::2], backing[..., 1::2])


@pytest.mark.arctan2_
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend arctan2_ kernel")
def test_arctan2__ascend_cpu_scalar_and_empty():
    other = torch.tensor(-2.0)
    input = torch.tensor([0.0, -1.0, 2.0])
    actual = input.to(flag_gems.device)
    assert flag_gems.arctan2_(actual, other) is actual
    utils.gems_assert_close(
        actual.cpu(), input.double().arctan2_(other.double()), torch.float32
    )

    empty = torch.empty((0, 3), device=flag_gems.device)
    version = empty._version
    assert flag_gems.arctan2_(empty, other) is empty
    assert empty._version == version + 1 and empty.shape == (0, 3)


@pytest.mark.arctan2_
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend arctan2_ kernel")
def test_arctan2__ascend_aliasing():
    cpu = torch.tensor([-4.0, -3.0, -2.0, -1.0, 1.0, 2.0, 3.0, 4.0])
    device = cpu.to(flag_gems.device)
    with pytest.raises(RuntimeError, match="single memory location"):
        flag_gems.arctan2_(device[:6], device[1:7])
    with pytest.raises(RuntimeError, match="single memory location"):
        flag_gems.arctan2_(device[:1].expand(3), device[3:6])
    utils.gems_assert_equal(device.cpu(), cpu)

    # The two views share storage, but occupy disjoint addresses.
    cpu = cpu.double()
    cpu[::2].arctan2_(cpu[1::2])
    flag_gems.arctan2_(device[::2], device[1::2])
    utils.gems_assert_close(device.cpu(), cpu, torch.float32)


@pytest.mark.arctan2_
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend arctan2_ kernel")
@pytest.mark.parametrize(
    "left_dtype,right_dtype",
    [
        (torch.float64, torch.float64),
        (torch.float64, torch.float32),
        (torch.float32, torch.float64),
    ],
)
def test_arctan2__ascend_binary64_range(left_dtype, right_dtype):
    def axis(dtype):
        extremes = [1e-240, 1e200] if dtype == torch.float64 else [1e-32, 1e30]
        return torch.tensor(
            [
                -float("inf"),
                -extremes[1],
                -1.0,
                -extremes[0],
                -0.0,
                0.0,
                extremes[0],
                1.0,
                extremes[1],
                float("inf"),
                float("nan"),
            ],
            dtype=dtype,
        )

    left, right = axis(left_dtype), axis(right_dtype)
    original = left[:, None].repeat(1, right.numel())
    expected = original.double().clone().arctan2_(right.double())
    destination = original.to(flag_gems.device)
    other = right.to(flag_gems.device)
    assert flag_gems.arctan2_(destination, other) is destination
    actual = destination.cpu()
    utils.gems_assert_close(actual, expected, left_dtype, atol=1e-6, equal_nan=True)
    # Preserve the stricter mixed-dtype regression bound as well.
    utils.gems_assert_close(
        actual.double(), expected, torch.float64, atol=1e-6, equal_nan=True
    )
    zeros = expected == 0
    utils.gems_assert_equal(
        torch.signbit(actual[zeros]), torch.signbit(expected[zeros])
    )

    if left_dtype == right_dtype:
        scalar = torch.tensor(1e200, dtype=left_dtype, device=flag_gems.device)
        other_scalar = torch.tensor(-1e200, dtype=right_dtype, device=flag_gems.device)
        assert flag_gems.arctan2_(scalar, other_scalar) is scalar
        utils.gems_assert_close(
            scalar.cpu(),
            torch.tensor(2.356194490192345, dtype=left_dtype),
            left_dtype,
            atol=7e-7,
        )


@pytest.mark.arctan2_
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend arctan2_ kernel")
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize(
    "layout", ["scalar", "row", "column", "transpose", "slice", "general", "alias"]
)
def test_arctan2__ascend_layouts(dtype, layout):
    # Leave a guard on either side and check every element of the backing.
    backing = torch.randn((97, 519), dtype=dtype)
    original = backing.to(flag_gems.device)
    expected = backing.double()
    step = 2 if layout == "slice" else 1
    view = original[:, 1:-1:step]
    ref = expected[:, 1:-1:step]
    shape = view.shape
    if layout == "general":
        view = view.view(97, 11, 47)
        ref = ref.view(97, 11, 47)
        shape = (1, 11, 1)
    elif layout == "row":
        shape = (1, view.size(1))
    elif layout == "column":
        shape = (view.size(0), 1)
    elif layout == "scalar":
        view = original
        ref = expected
        shape = ()
    rhs = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    if layout == "transpose":
        rhs = rhs.t().contiguous().t()
    elif layout == "alias":
        rhs = view
    ref.arctan2_(ref if layout == "alias" else rhs.cpu().double())
    ptr, version, strides = view.data_ptr(), view._version, view.stride()
    result = flag_gems.arctan2_(view, rhs)
    assert result is view and result.data_ptr() == ptr
    assert result.stride() == strides and result._version == version + 1
    assert result.device == original.device and result.dtype == dtype
    utils.gems_assert_close(original.cpu(), expected, dtype)
    if layout != "scalar":
        utils.gems_assert_equal(original.cpu()[:, [0, -1]], backing[:, [0, -1]])


@pytest.mark.arctan2_
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend arctan2_ kernel")
@pytest.mark.parametrize("rhs_shape", [(2, 4), (1, 2, 3), (3, 2)])
def test_arctan2__ascend_incompatible_shape(rhs_shape):
    left = torch.randn((2, 3))
    right = torch.randn(rhs_shape)
    with pytest.raises(RuntimeError):
        left.clone().arctan2_(right)
    destination = left.to(flag_gems.device)
    with pytest.raises(RuntimeError):
        flag_gems.arctan2_(destination, right.to(flag_gems.device))
    utils.gems_assert_equal(destination.cpu(), left)


@pytest.mark.arctan2_
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend arctan2_ kernel")
@pytest.mark.parametrize("step", [2, 3, 7, 9, 17, 33, 65])
def test_arctan2__ascend_offset_and_guards(step):
    backing = torch.randn(263 * step + 2)
    backing[::step] = -0.0
    source = torch.randn(263)
    destination = backing.to(flag_gems.device)
    view = destination[1:-1:step]
    expected = backing[1:-1:step].double().arctan2_(source.double())
    assert flag_gems.arctan2_(view, source.to(flag_gems.device)) is view
    actual = destination.cpu()
    utils.gems_assert_close(actual[1:-1:step], expected, backing.dtype)
    guards = torch.ones_like(backing, dtype=torch.bool)
    guards[1:-1:step] = False
    utils.gems_assert_equal(
        actual.view(torch.int32)[guards], backing.view(torch.int32)[guards]
    )


@pytest.mark.arctan2_
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend arctan2_ kernel")
def test_arctan2__ascend_version_guards():
    op = flag_gems.arctan2_
    empty = torch.empty(0, 3, device=flag_gems.device)
    rhs = torch.ones(3, device=flag_gems.device)
    version = empty._version
    assert op(empty, rhs) is empty
    assert empty._version == version + 1
    leaf = torch.ones(3, device=flag_gems.device, requires_grad=True)
    for target in (leaf, leaf[:]):
        version = target._version
        with pytest.raises(RuntimeError, match="leaf"):
            op(target, rhs)
        assert target._version == version
        utils.gems_assert_equal(target.detach().cpu(), torch.ones(3))

    with torch.no_grad():
        assert op(leaf, rhs) is leaf
    assert leaf._version == version + 1
    version = leaf._version
    before = leaf.detach().cpu()
    with pytest.raises(RuntimeError):
        op(leaf.detach(), rhs[:2])
    assert leaf._version == version
    utils.gems_assert_equal(leaf.detach().cpu(), before)


@pytest.mark.arctan2_
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend arctan2_ kernel")
@pytest.mark.parametrize(
    "neg_left,neg_right", [(True, False), (False, True), (True, True)]
)
def test_arctan2__ascend_lazy_sign(neg_left, neg_right):
    base = torch.tensor([[0.0, 7.0, -0.0, 8.0, 1.0], [-1.0, 9.0, 3.0, 4.0, -2.0]])
    rhs = torch.tensor([1.0, 0.0, -3.0])
    backing = base.to(flag_gems.device)
    x = rhs.to(flag_gems.device)
    y = backing[:, ::2]
    if neg_left:
        y = y._neg_view()
    if neg_right:
        x = x._neg_view()
    expected = base.double()
    view = expected[:, ::2]
    logical = -view if neg_left else view.clone()
    logical.arctan2_(-rhs.double() if neg_right else rhs.double())
    view.copy_(-logical if neg_left else logical)
    version = y._version
    assert flag_gems.arctan2_(y, x) is y
    assert y._version == version + 1 and y.is_neg() == neg_left
    actual = backing.cpu()
    utils.gems_assert_close(actual, expected, backing.dtype)
    zeros = expected == 0
    utils.gems_assert_equal(
        torch.signbit(actual[zeros]), torch.signbit(expected[zeros])
    )


@pytest.mark.arctan2_
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend arctan2_ kernel")
@pytest.mark.parametrize("left_grad", [True, False])
def test_arctan2__ascend_grad(left_grad):
    def run(op, device):
        y = torch.tensor(
            [[1.0, -2.0], [3.0, 4.0]], device=device, requires_grad=left_grad
        )
        x = torch.tensor([-2.0, 3.0], device=device, requires_grad=True)
        dst = y * 2
        version = dst._version
        assert op(dst, x) is dst
        assert dst._version == version + 1
        dst.sum().backward()
        return dst.detach().cpu(), x.grad.cpu(), y.grad.cpu() if left_grad else None

    expected = run(torch.Tensor.arctan2_, "cpu")
    actual = run(flag_gems.arctan2_, flag_gems.device)
    for result, ref in zip(actual, expected):
        if ref is not None:
            utils.gems_assert_close(result, ref, ref.dtype)


@pytest.mark.arctan2_
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend arctan2_ kernel")
def test_arctan2__ascend_binary64_grad():
    def run(op, device):
        y = torch.tensor([1e30, 1e-30, -1e80, 1e-80], dtype=torch.float64)
        x = torch.tensor([1e30, -2e-30, 2e80, 2e-80], dtype=torch.float64)
        y = y.to(device).requires_grad_()
        x = x.to(device).requires_grad_()
        dst = y.clone()
        assert op(dst, x) is dst
        return torch.autograd.grad(dst, (y, x), torch.ones_like(dst))

    ref = run(torch.Tensor.arctan2_, "cpu")
    actual = run(flag_gems.arctan2_, flag_gems.device)
    for grad, expected in zip(actual, ref):
        # A fixed absolute tolerance would accept a zero derivative at 1e30.
        utils.gems_assert_close(grad, expected, torch.float64, atol=0.0)


@pytest.mark.arctan2_
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend arctan2_ kernel")
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_arctan2__ascend_broadcast_grad(dtype):
    def run(op, device):
        y = torch.tensor([[1, -2, 3], [2, -1, -3]], dtype=dtype, device=device)
        x = torch.tensor([[-2], [1]], dtype=dtype, device=device)
        y.requires_grad_()
        x.requires_grad_()
        dst = y.clone()
        assert op(dst, x) is dst
        grad = torch.ones_like(y)
        first = torch.autograd.grad(dst, (y, x), grad, retain_graph=True)
        again = torch.autograd.grad(dst, (y, x), grad)
        for g, repeat in zip(first, again):
            utils.gems_assert_equal(g.cpu(), repeat.cpu())
        assert first[1].shape == x.shape
        return first

    ref = run(torch.Tensor.arctan2_, "cpu")
    actual = run(flag_gems.arctan2_, flag_gems.device)
    for grad, expected in zip(actual, ref):
        utils.gems_assert_close(grad, expected, dtype)


@pytest.mark.arctan2_
@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend arctan2_ kernel")
@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64]
)
def test_arctan2__ascend_grad_axes(dtype):
    inf, nan = float("inf"), float("nan")
    tiny = 1e-80 if dtype == torch.float64 else 1e-30
    left = torch.tensor(
        [0.0, -0.0, 0.0, -0.0, 1.0, -1.0, tiny, inf, 1.0, nan, 1.0], dtype=dtype
    )
    right = torch.tensor(
        [0.0, 0.0, -0.0, -0.0, 0.0, -0.0, -tiny, 1.0, -inf, 1.0, nan], dtype=dtype
    )

    def run(op, device):
        y = left.to(device).detach().requires_grad_()
        x = right.to(device).detach().requires_grad_()
        dst = y.clone()
        assert op(dst, x) is dst
        return torch.autograd.grad(dst, (y, x), torch.ones_like(left).to(device))

    expected = run(torch.Tensor.arctan2_, "cpu")
    actual = run(flag_gems.arctan2_, flag_gems.device)
    for value, ref in zip(actual, expected):
        value = value.cpu()
        utils.gems_assert_close(value, ref, dtype, atol=0.0, equal_nan=True)
        zeros = ref == 0
        utils.gems_assert_equal(torch.signbit(value[zeros]), torch.signbit(ref[zeros]))
