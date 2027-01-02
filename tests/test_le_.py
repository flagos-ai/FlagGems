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
