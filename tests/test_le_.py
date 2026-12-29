import pytest
import torch

import flag_gems

from . import accuracy_utils as utils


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
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_le_scalar_noncontiguous(dtype):
    base = torch.randn((37, 53), dtype=dtype, device=flag_gems.device)
    ref_base = utils.to_reference(base.clone(), True)

    view = base.t()[::2, 1::3]
    ref_view = ref_base.t()[::2, 1::3]

    ref_out = ref_view.le_(0.25)
    res_out = flag_gems.le_scalar_(view, 0.25)

    assert res_out is view
    utils.gems_assert_close(res_out, ref_out, dtype)
    utils.gems_assert_close(base, ref_base, dtype)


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
def test_le_scalar_bool_promotion_and_noncanonical_true():
    inp = torch.tensor([False, True], dtype=torch.bool, device=flag_gems.device)
    ref = utils.to_reference(inp.clone(), True)
    expected = ref.le_(0.9999999999)
    result = flag_gems.le_scalar_(inp, 0.9999999999)
    utils.gems_assert_equal(result, expected)

    # A uint8 view can contain a non-canonical bool byte.  ATen treats any
    # nonzero byte as True, whereas a signed int8 reinterpretation sees 0xff
    # as -1 and gives the wrong result for comparison with zero.
    raw = torch.tensor([255], dtype=torch.uint8, device=flag_gems.device)
    bool_view = raw.view(torch.bool)
    ref_bool = utils.to_reference(bool_view.clone(), True)
    expected_bool = ref_bool.le_(0)
    result_bool = flag_gems.le_scalar_(bool_view, 0)
    utils.gems_assert_equal(result_bool, expected_bool)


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
