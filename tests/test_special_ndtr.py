import pytest
import torch

import flag_gems

from . import accuracy_utils as utils


@pytest.mark.special_ndtr
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_special_ndtr(shape, dtype):
    x = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_x = utils.to_reference(x)
    if dtype in (torch.float16, torch.bfloat16):
        ref_out = torch.ops.aten.special_ndtr(ref_x.float()).to(dtype)
    else:
        ref_out = torch.ops.aten.special_ndtr(ref_x)
    act_out = flag_gems.special_ndtr(x)
    # ndtr uses a polynomial approximation which introduces numerical differences
    # from the reference implementation; tolerances are set per-dtype to account for
    # the limited precision of fp16 and bf16.
    atol = (
        5e-4 if dtype == torch.float16 else (2e-3 if dtype == torch.bfloat16 else 1e-4)
    )
    utils.gems_assert_close(act_out, ref_out, dtype, atol=atol)


# ATen promotes int8/uint8 inputs to float32 (INT_TO_FLOAT promotion) and
# returns float32; the FlagGems kernel follows the same promotion. ndtr is a
# sigmoid-like CDF over the whole real line, so the full int8 range is a valid
# input domain and no value needs to be excluded.
@pytest.mark.special_ndtr
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES)
def test_special_ndtr_small_int(shape, dtype):
    inp = torch.randint(
        -128, 128, shape, dtype=torch.int32, device=flag_gems.device
    ).to(dtype)
    ref_inp = utils.to_reference(inp)
    ref_out = torch.ops.aten.special_ndtr(ref_inp)
    act_out = flag_gems.special_ndtr(inp)
    assert act_out.dtype == torch.float32
    utils.gems_assert_close(act_out, ref_out, torch.float32)


# ATen has no ndtr CUDA kernel for float8 (the op fails inside mul_cuda); the
# FlagGems kernel computes in fp32 and rounds back to the fp8 storage dtype, so
# the result is compared byte-for-byte against the fp32 reference round-tripped
# through the same cast.
@pytest.mark.special_ndtr
@pytest.mark.skipif(
    flag_gems.device != "cuda" or not utils.FP8_DTYPES,
    reason="float8 accuracy coverage requires CUDA and PyTorch float8 support",
)
@pytest.mark.parametrize("dtype", utils.FP8_DTYPES)
def test_special_ndtr_float8(dtype):
    """ATen ndtr is not implemented for float8; verify the uint8 byte pattern."""
    utils.init_seed(0)
    inp = torch.randn(32, 17, dtype=torch.float32, device=flag_gems.device).to(dtype)

    res_out = flag_gems.special_ndtr(inp)

    assert res_out.dtype == dtype
    ref_inp = utils.to_reference(inp)
    ref_out = torch.ops.aten.special_ndtr(ref_inp.float()).to(dtype)
    utils.gems_assert_equal(res_out.view(torch.uint8), ref_out.view(torch.uint8))
