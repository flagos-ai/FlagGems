import pytest
import torch

import flag_gems

from . import accuracy_utils as utils

_FLOAT_DTYPES = [torch.float32]
if flag_gems.runtime.device.support_fp64:
    _FLOAT_DTYPES.append(torch.float64)


@pytest.mark.special_modified_bessel_k0
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
# Half/BFloat16 not supported by PyTorch reference for modified_bessel_k0
@pytest.mark.parametrize("dtype", _FLOAT_DTYPES)
def test_special_modified_bessel_k0(shape, dtype):
    if flag_gems.vendor_name == "enflame" and dtype == torch.float64:
        pytest.skip("enflame doesn't support fp64")
    # K0 is only defined for x > 0, so generate positive inputs only
    inp = torch.rand(shape, dtype=dtype, device=flag_gems.device) + 0.1
    ref_inp = utils.to_reference(inp, True)
    ref_out = torch.special.modified_bessel_k0(ref_inp)
    res_out = flag_gems.special_modified_bessel_k0(inp)
    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.special_modified_bessel_k0_out
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
# Half/BFloat16 not supported by PyTorch reference for modified_bessel_k0
@pytest.mark.parametrize("dtype", _FLOAT_DTYPES)
def test_special_modified_bessel_k0_out(shape, dtype):
    if flag_gems.vendor_name == "enflame" and dtype == torch.float64:
        pytest.skip("enflame doesn't support fp64")
    # K0 is only defined for x > 0, so generate positive inputs only
    x = torch.rand(shape, dtype=dtype, device=flag_gems.device) + 0.1
    ref_x = utils.to_reference(x)
    out_ref = torch.empty_like(ref_x)
    ref_out = torch.ops.aten.special_modified_bessel_k0.out(ref_x, out=out_ref)
    out_act = torch.empty_like(x)
    act_out = flag_gems.special_modified_bessel_k0_out(x, out_act)
    utils.gems_assert_close(act_out, ref_out, dtype)
    utils.gems_assert_close(out_act, out_ref, dtype)


# ATen promotes int8/uint8 inputs to float32 (INT_TO_FLOAT promotion) and
# returns float32, so the reference runs through the native int path directly.
# K0 is only defined for x > 0: x < 0 gives NaN and x == 0 gives +inf, and the
# full int grids include both regions, so the comparison uses equal_nan.
@pytest.mark.special_modified_bessel_k0
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES)
def test_special_modified_bessel_k0_small_int(shape, dtype):
    inp = torch.randint(
        -128, 128, shape, dtype=torch.int32, device=flag_gems.device
    ).to(dtype)
    if dtype is torch.uint8:
        # uint8 has no negative values: randint requires lo >= 0.
        inp = torch.randint(
            0, 256, shape, dtype=torch.int32, device=flag_gems.device
        ).to(dtype)
    ref_inp = utils.to_reference(inp)
    ref_out = torch.special.modified_bessel_k0(ref_inp)
    act_out = flag_gems.special_modified_bessel_k0(inp)
    assert act_out.dtype == torch.float32
    utils.gems_assert_close(act_out, ref_out, torch.float32, equal_nan=True)


# ATen promotes integer inputs to float32 for the out variant as well, so the
# out buffer must be float32 ("result type Float can't be cast to ... Char"
# otherwise).
@pytest.mark.special_modified_bessel_k0_out
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES)
def test_special_modified_bessel_k0_out_small_int(shape, dtype):
    if dtype is torch.uint8:
        inp = torch.randint(
            0, 256, shape, dtype=torch.int32, device=flag_gems.device
        ).to(dtype)
    else:
        inp = torch.randint(
            -128, 128, shape, dtype=torch.int32, device=flag_gems.device
        ).to(dtype)
    ref_inp = utils.to_reference(inp)
    ref_out = torch.special.modified_bessel_k0(ref_inp)
    out = torch.empty(inp.shape, dtype=torch.float32, device=flag_gems.device)
    act_out = flag_gems.special_modified_bessel_k0_out(inp, out)
    assert out.dtype == torch.float32
    assert act_out.data_ptr() == out.data_ptr()
    utils.gems_assert_close(act_out, ref_out, torch.float32, equal_nan=True)


# ATen has no modified_bessel_k0 CUDA kernel for float8; the FlagGems kernel
# computes in fp32 and rounds back to the fp8 storage dtype, so the result is
# compared byte-for-byte against the fp32 reference round-tripped through the
# same cast.
@pytest.mark.special_modified_bessel_k0
@pytest.mark.skipif(
    flag_gems.device != "cuda" or not utils.FP8_DTYPES,
    reason="float8 accuracy coverage requires CUDA and PyTorch float8 support",
)
@pytest.mark.parametrize("dtype", utils.FP8_DTYPES)
def test_special_modified_bessel_k0_float8(dtype):
    """ATen k0 is not implemented for float8; verify the uint8 byte pattern."""
    utils.init_seed(0)
    inp = torch.randn(32, 17, dtype=torch.float32, device=flag_gems.device).to(dtype)

    res_out = flag_gems.special_modified_bessel_k0(inp)

    assert res_out.dtype == dtype
    ref_inp = utils.to_reference(inp)
    ref_out = torch.special.modified_bessel_k0(ref_inp.float()).to(dtype)
    utils.gems_assert_equal(res_out.view(torch.uint8), ref_out.view(torch.uint8))
