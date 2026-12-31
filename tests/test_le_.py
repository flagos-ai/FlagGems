import pytest
import torch

import flag_gems

from . import accuracy_utils as utils

LE_SCALAR_VALUE_SCALARS = [0, -1, 1.5, -0.5, float("inf"), float("-inf"), float("nan")]
ASCEND_EXTENDED_DTYPES = [
    torch.float16,
    torch.bfloat16,
    torch.float32,
    torch.float64,
    torch.int8,
    torch.uint8,
    torch.int16,
    torch.int32,
    torch.int64,
    torch.bool,
]


@pytest.mark.le_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_le_(shape, dtype):
    inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp2 = torch.randn(shape, dtype=dtype, device=flag_gems.device)

    ref_inp1 = utils.to_reference(inp1.clone(), True)
    ref_inp2 = utils.to_reference(inp2, True)
    ref_out = ref_inp1.le_(ref_inp2)

    res_out = flag_gems.le_(inp1, inp2)

    utils.gems_assert_close(res_out, ref_out, dtype)
    utils.gems_assert_close(inp1, ref_inp1, dtype)
    assert res_out is inp1


@pytest.mark.le_scalar_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_le_scalar_(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    scalar = 0

    ref_inp = utils.to_reference(inp.clone(), True)
    ref_out = ref_inp.le_(scalar)

    res_out = flag_gems.le_scalar_(inp, scalar)

    utils.gems_assert_close(res_out, ref_out, dtype)
    utils.gems_assert_close(inp, ref_inp, dtype)
    assert res_out is inp


@pytest.mark.le_scalar_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES)
def test_le_scalar__small_int(shape, dtype):
    # int8/uint8 inputs compare in place: the 0/1 bool result is written back
    # into the input's own dtype (uint8 stays zero-extended, so no wrap).
    if dtype == torch.uint8:
        inp = torch.randint(0, 100, shape, dtype=dtype, device=flag_gems.device)
    else:
        inp = torch.randint(-100, 100, shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp.clone())

    ref_out = ref_inp.le_(0)
    res_out = flag_gems.le_scalar_(inp, 0)

    assert res_out.dtype == dtype
    assert res_out is inp
    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.le_scalar_
@pytest.mark.skipif(
    flag_gems.device != "cuda" or not utils.FP8_DTYPES,
    reason="float8 accuracy coverage requires CUDA and PyTorch float8 support",
)
@pytest.mark.parametrize("dtype", utils.FP8_DTYPES)
def test_le_scalar__float8(dtype):
    # In-place le on fp8 stores the 0/1 bool result back into the fp8 tensor.
    # ATen's compare_cuda rejects fp8 outright, so the reference runs through
    # float32, round-trips to the fp8 dtype, and the comparison is byte-level
    # (view(torch.uint8)). The value range avoids the e4m3 NaN boundary (fp8
    # e4m3fn has no inf; overflow saturates to NaN, which would make the
    # byte-level assertion depend on the cast path).
    utils.init_seed(0)
    inp = (
        torch.empty(32, 17, dtype=torch.float32, device=flag_gems.device)
        .uniform_(-3.0, 3.0)
        .to(dtype)
    )
    ref_inp = utils.to_reference(inp.clone()).float()

    ref_out = ref_inp.le_(0).to(dtype)
    res_out = flag_gems.le_scalar_(inp, 0)

    assert res_out.dtype == dtype
    assert res_out is inp
    utils.gems_assert_equal(res_out.view(torch.uint8), ref_out.view(torch.uint8))


@pytest.mark.le_scalar_
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("value_range", utils.VALUE_RANGES)
@pytest.mark.parametrize("scalar", LE_SCALAR_VALUE_SCALARS)
def test_le_scalar_value_ranges(dtype, value_range, scalar):
    torch.manual_seed(0)
    inp = utils.make_range_input((17, 131), dtype, value_range)
    ref_inp = utils.to_reference(inp.clone(), True)

    ref_out = ref_inp.le_(scalar)
    res_out = flag_gems.le_scalar_(inp, scalar)

    assert res_out is inp
    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.le_scalar_
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_le_scalar_noncontiguous(dtype):
    # 1-D dilated slice
    base1 = torch.randn((4097,), dtype=dtype, device=flag_gems.device)
    ref_base1 = utils.to_reference(base1.clone(), True)
    view1 = base1[::3]
    ref_view1 = ref_base1[::3]
    ref_out1 = ref_view1.le_(-0.25)
    res_out1 = flag_gems.le_scalar_(view1, -0.25)
    assert res_out1 is view1
    utils.gems_assert_close(res_out1, ref_out1, dtype)
    utils.gems_assert_close(base1, ref_base1, dtype)

    # 2-D transposed and strided slice
    base2 = torch.randn((37, 53), dtype=dtype, device=flag_gems.device)
    ref_base2 = utils.to_reference(base2.clone(), True)
    view2 = base2.t()[::2, 1::3]
    ref_view2 = ref_base2.t()[::2, 1::3]
    ref_out2 = ref_view2.le_(0.25)
    res_out2 = flag_gems.le_scalar_(view2, 0.25)
    assert res_out2 is view2
    utils.gems_assert_close(res_out2, ref_out2, dtype)
    utils.gems_assert_close(base2, ref_base2, dtype)

    # 3-D permuted and sliced view
    base3 = torch.randn((9, 17, 13), dtype=dtype, device=flag_gems.device)
    ref_base3 = utils.to_reference(base3.clone(), True)
    view3 = base3.permute(2, 0, 1)[1::2, :, ::3]
    ref_view3 = ref_base3.permute(2, 0, 1)[1::2, :, ::3]
    ref_out3 = ref_view3.le_(0.0)
    res_out3 = flag_gems.le_scalar_(view3, 0.0)
    assert res_out3 is view3
    utils.gems_assert_close(res_out3, ref_out3, dtype)
    utils.gems_assert_close(base3, ref_base3, dtype)


@pytest.mark.le_scalar_
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_le_scalar_empty_and_special(dtype):
    empty = torch.empty((2, 0, 3), dtype=dtype, device=flag_gems.device)
    ref_empty = utils.to_reference(empty.clone(), True)
    ref_empty.le_(0)
    res_empty = flag_gems.le_scalar_(empty, 0)
    assert res_empty is empty
    assert res_empty.shape == (2, 0, 3)

    special = torch.tensor(
        [-float("inf"), -1.0, -0.0, 0.0, 1.0, float("inf"), float("nan")],
        dtype=dtype,
        device=flag_gems.device,
    )
    for scalar in (0, -0.0, 1.0, float("inf"), float("-inf"), float("nan")):
        inp = special.clone()
        ref_inp = utils.to_reference(inp.clone(), True)
        ref_out = ref_inp.le_(scalar)
        res_out = flag_gems.le_scalar_(inp, scalar)
        assert res_out is inp
        utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend backend")
@pytest.mark.le_scalar_
@pytest.mark.parametrize("dtype", ASCEND_EXTENDED_DTYPES)
@pytest.mark.parametrize("shape", [(13,), (17, 257), (512, 512)])
def test_le_scalar_all_dtypes_ascend(shape, dtype):
    torch.manual_seed(0)
    if dtype == torch.bool:
        inp = torch.randint(0, 2, shape, dtype=torch.bool, device="cpu").to(
            flag_gems.device
        )
        scalars = [False, True, 0, 1, -1, 0.5, 0.9999999999, float("nan")]
    elif dtype.is_floating_point:
        inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
        scalars = [0, -0.0, 0.5, -1.25, float("inf"), float("-inf"), float("nan")]
    else:
        info = torch.iinfo(dtype)
        lo = max(int(info.min), -1000)
        hi = min(int(info.max), 1000)
        inp = torch.randint(lo, hi, shape, dtype=dtype, device="cpu").to(
            flag_gems.device
        )
        scalars = [0, -5, 17, 1.5, float("nan"), float("inf"), float("-inf")]
        if dtype == torch.int8:
            scalars.extend([200, -200])
        elif dtype == torch.uint8:
            scalars.extend([-1, 300])
        elif dtype == torch.int16:
            scalars.append(40000)

    for scalar in scalars:
        cand = inp.clone()
        ref = cand.cpu().clone().le_(scalar)
        res = flag_gems.le_scalar_(cand, scalar)
        assert res is cand
        assert res.dtype == dtype
        utils.gems_assert_equal(res.cpu(), ref)


@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend backend")
@pytest.mark.le_scalar_
def test_le_scalar_rounding_and_default_dtype_ascend():
    # IEEE-754 RNE scalar rounding for fp16 / bf16
    fp16_in = torch.tensor(
        [1.0, 1.0009765625, 65504.0, float("inf")],
        dtype=torch.float16,
        device=flag_gems.device,
    )
    for sc in (1.00048828125, 1.00048828126, 65505.0, 100000.0):
        c = fp16_in.clone()
        ref = c.cpu().clone().le_(sc)
        res = flag_gems.le_scalar_(c, sc)
        utils.gems_assert_equal(res.cpu(), ref)

    bf16_in = torch.tensor(
        [1.0, 1.0078125], dtype=torch.bfloat16, device=flag_gems.device
    )
    for sc in (1.00390625, 1.00390637):
        c = bf16_in.clone()
        ref = c.cpu().clone().le_(sc)
        res = flag_gems.le_scalar_(c, sc)
        utils.gems_assert_equal(res.cpu(), ref)

    # Non-contiguous fp64 and int64 views
    for dt in (torch.float64, torch.int64):
        if dt == torch.float64:
            base = torch.tensor(
                [
                    [
                        -float("inf"),
                        -0.0,
                        0.0,
                        float("inf"),
                        float("nan"),
                        -float("nan"),
                    ],
                    [-1.5, -5e-324, 5e-324, 1.5, 2.0, -2.0],
                ],
                dtype=dt,
                device=flag_gems.device,
            )
            sc = -0.0
        else:
            base = torch.tensor(
                [[-(1 << 63), -1, 0, 1, (1 << 53), (1 << 63) - 1]] * 2,
                dtype=dt,
                device=flag_gems.device,
            )
            sc = 1 << 53
        ref_base = base.cpu().clone()
        view = base[:, ::2]
        ref_view = ref_base[:, ::2]
        ref_view.le_(sc)
        res = flag_gems.le_scalar_(view, sc)
        assert res is view
        utils.gems_assert_equal(base.cpu(), ref_base, equal_nan=True)

    # Respect torch.get_default_dtype() == float64 for bool & int32 + float scalar
    prev_default = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        b_in = torch.tensor([False, True], dtype=torch.bool, device=flag_gems.device)
        b_ref = b_in.cpu().clone().le_(0.9999999999)
        b_res = flag_gems.le_scalar_(b_in, 0.9999999999)
        utils.gems_assert_equal(b_res.cpu(), b_ref)

        i_in = torch.tensor(
            [0, 16777216, 16777217], dtype=torch.int32, device=flag_gems.device
        )
        i_ref = i_in.cpu().clone().le_(16777216.0)
        i_res = flag_gems.le_scalar_(i_in, 16777216.0)
        utils.gems_assert_equal(i_res.cpu(), i_ref)
    finally:
        torch.set_default_dtype(prev_default)


@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend backend")
@pytest.mark.le_scalar_
def test_le_scalar_bool_promotion_and_noncanonical_true():
    inp = torch.tensor([False, True], dtype=torch.bool, device=flag_gems.device)
    expected = torch.tensor([False, True], dtype=torch.bool).le_(0.9999999999)
    result = flag_gems.le_scalar_(inp, 0.9999999999)
    utils.gems_assert_equal(result, expected)

    # A uint8 view can contain a non-canonical bool byte.  ATen treats any
    # nonzero byte as True, whereas a signed int8 reinterpretation sees 0xff
    # as -1 and gives the wrong result for comparison with zero.
    raw = torch.tensor([255], dtype=torch.uint8, device=flag_gems.device)
    bool_view = raw.view(torch.bool)
    expected_bool = torch.tensor([True], dtype=torch.bool).le_(0)
    result_bool = flag_gems.le_scalar_(bool_view, 0)
    utils.gems_assert_equal(result_bool, expected_bool)


@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend backend")
@pytest.mark.le_scalar_
def test_le_scalar_inplace_safety_and_version_ascend():
    # Reject 0-stride aliased broadcast views
    base = torch.randn((4,), dtype=torch.float32, device=flag_gems.device)
    expanded = base.expand(3, 4)
    with pytest.raises(RuntimeError, match="single memory location"):
        flag_gems.le_scalar_(expanded, 0.0)

    # Reject leaf tensor requiring grad
    leaf = torch.randn(
        (8,), dtype=torch.float32, device=flag_gems.device, requires_grad=True
    )
    with pytest.raises(RuntimeError, match="leaf Variable"):
        flag_gems.le_scalar_(leaf, 0.0)

    # Increment autograd version counter on direct in-place call
    x = torch.randn((16,), dtype=torch.float32, device=flag_gems.device)
    v0 = x._version
    flag_gems.le_scalar_(x, 0.0)
    assert x._version == v0 + 1

    # Reject view of leaf tensor requiring grad without mutating base storage
    leaf_base = torch.ones(
        (8,), dtype=torch.float32, device=flag_gems.device, requires_grad=True
    )
    leaf_view = leaf_base.view(2, 4)
    with pytest.raises(RuntimeError, match="leaf Variable"):
        flag_gems.le_scalar_(leaf_view, 0.0)
    utils.gems_assert_equal(
        leaf_base.detach().cpu(), torch.ones((8,), dtype=torch.float32)
    )

    # Non-leaf in-place comparison produces zero input gradients
    base = torch.tensor(
        [1.0, 2.0, -3.0, 4.0],
        dtype=torch.float32,
        device=flag_gems.device,
        requires_grad=True,
    )
    non_leaf = base * 2.0
    out = flag_gems.le_scalar_(non_leaf, 3.0)
    assert out is non_leaf
    assert non_leaf.grad_fn is not None
    non_leaf.sum().backward()
    utils.gems_assert_equal(base.grad.cpu(), torch.zeros((4,), dtype=torch.float32))


@pytest.mark.skipif(flag_gems.vendor_name != "ascend", reason="Ascend backend")
@pytest.mark.le_scalar_
@pytest.mark.parametrize("default_dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("int_dtype", [torch.int16, torch.int32, torch.int64])
def test_le_scalar_low_precision_default_dtype_int_promotion(default_dtype, int_dtype):
    """Integer tensor vs float scalar must honor low-precision default_dtype rounding."""
    prev_default = torch.get_default_dtype()
    try:
        torch.set_default_dtype(default_dtype)
        if int_dtype == torch.int16:
            vals = [-32768, -2050, 255, 256, 257, 258, 2047, 2048, 2049, 2050, 32767]
            scalars = [256.0, 2048.0, float("-inf"), float("inf"), float("nan")]
        else:
            vals = [
                -65521,
                -65520,
                -65519,
                255,
                256,
                257,
                258,
                2047,
                2048,
                2049,
                2050,
                2056,
                2057,
                65504,
                65519,
                65520,
            ]
            scalars = [
                256.0,
                2048.0,
                65504.0,
                -65520.0,
                float("-inf"),
                float("inf"),
                float("nan"),
            ]
        for sc in scalars:
            inp = torch.tensor(vals, dtype=int_dtype, device=flag_gems.device)
            ref = inp.cpu().clone().le_(sc)
            res = flag_gems.le_scalar_(inp, sc)
            assert res is inp
            utils.gems_assert_equal(res.cpu(), ref)
    finally:
        torch.set_default_dtype(prev_default)


@pytest.mark.le_scalar_
def test_le_scalar_log(caplog):
    inp = torch.randn((16,), dtype=torch.float32, device=flag_gems.device)
    ref_inp = utils.to_reference(inp.clone(), True)
    ref_out = ref_inp.le_(0)

    with caplog.at_level("DEBUG", logger=utils.gems_log_logger(flag_gems.le_scalar_)):
        res_out = flag_gems.le_scalar_(inp, 0)

    assert f"{utils.gems_log_prefix(flag_gems.le_scalar_)} LE_SCALAR_" in caplog.text
    assert res_out is inp
    utils.gems_assert_close(res_out, ref_out, torch.float32)
