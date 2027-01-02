import pytest
import torch

import flag_gems

from . import accuracy_utils as utils


@pytest.mark.less_equal_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_less_equal_(shape, dtype):
    inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp2 = torch.randn(shape, dtype=dtype, device=flag_gems.device)

    ref_inp1 = utils.to_reference(inp1.clone(), True)
    ref_inp2 = utils.to_reference(inp2, True)
    ref_out = ref_inp1.less_equal_(ref_inp2)

    res_out = flag_gems.less_equal_(inp1, inp2)

    utils.gems_assert_close(res_out, ref_out, dtype)
    utils.gems_assert_close(inp1, ref_inp1, dtype)
    assert res_out is inp1


@pytest.mark.less_equal_scalar_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_less_equal_scalar_(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    scalar = 0

    ref_inp = utils.to_reference(inp.clone(), True)
    ref_out = ref_inp.less_equal_(scalar)

    res_out = flag_gems.less_equal_scalar_(inp, scalar)

    utils.gems_assert_close(res_out, ref_out, dtype)
    utils.gems_assert_close(inp, ref_inp, dtype)
    assert res_out is inp


@pytest.mark.less_equal_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES)
def test_less_equal__byte(shape, dtype):
    inp1 = torch.randint(1, 8, shape, dtype=dtype, device=flag_gems.device)
    inp2 = torch.randint(1, 8, shape, dtype=dtype, device=flag_gems.device)
    ref_inp1 = utils.to_reference(inp1.clone())
    ref_inp2 = utils.to_reference(inp2)

    ref_out = ref_inp1.less_equal_(ref_inp2)
    res_out = flag_gems.less_equal_(inp1, inp2)

    assert res_out.dtype == ref_out.dtype
    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.less_equal_scalar_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES)
def test_less_equal_scalar__byte(shape, dtype):
    inp = torch.randint(1, 8, shape, dtype=dtype, device=flag_gems.device)
    scalar = 4
    ref_inp = utils.to_reference(inp.clone())

    ref_out = ref_inp.less_equal_(scalar)
    res_out = flag_gems.less_equal_scalar_(inp, scalar)

    assert res_out.dtype == ref_out.dtype
    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.less_equal_scalar_
@pytest.mark.parametrize("dtype", utils.FP8_DTYPES)
def test_less_equal_scalar__fp8_rejected(dtype):
    # Native less_equal_ has no fp8 CUDA kernel; the in-place op must reject
    # fp8 cleanly instead of failing inside the Triton compiler (the store
    # path cannot cast the bool result back to a float8 element type).
    inp = torch.randn(4, dtype=torch.float32, device=flag_gems.device).to(dtype)
    with pytest.raises(NotImplementedError):
        flag_gems.less_equal_scalar_(inp, 0)
