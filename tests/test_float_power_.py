import pytest
import torch

import flag_gems

from . import accuracy_utils as utils


def _float_power_reference(base, exponent):
    """float_power reference rounded to the in-place destination dtype.

    Ascend has no fp64 datapath; the native pow behind the reference deviates
    up to ~2.5e-6 from the exact fp64 result, past the fp32 tolerance.  Compute
    the fp64 reference on CPU there, then cast to the input dtype the same way
    ``copy_`` does on fp64-capable backends.
    """
    if flag_gems.vendor_name == "ascend":
        dtype = base.dtype
        ref_base = base.cpu().to(torch.float64)
        ref_exp = (
            exponent.cpu().to(torch.float64)
            if isinstance(exponent, torch.Tensor)
            else exponent
        )
        return torch.float_power(ref_base, ref_exp).to(dtype)
    ref_base = utils.to_reference(base.clone(), True)
    ref_exp = (
        utils.to_reference(exponent, True)
        if isinstance(exponent, torch.Tensor)
        else exponent
    )
    # PyTorch's float_power_ has issues with non-float64 types, so use workaround
    ref_out = torch.float_power(ref_base, ref_exp)
    ref_base.copy_(ref_out)
    return ref_base


@pytest.mark.float_power_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_float_power_(shape, dtype):
    if flag_gems.vendor_name == "tsingmicro" and dtype == torch.float32:
        pytest.skip("Skipping fp32 float_power_ test on tsingmicro platform")

    inp1 = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    inp2 = torch.randn(shape, dtype=dtype, device=flag_gems.device)

    if flag_gems.vendor_name == "kunlunxin":
        inp1 = inp1.uniform_(-1, 1)
        inp2 = inp2.uniform_(-1, 1)

    ref_out = _float_power_reference(inp1, inp2)

    res_out = flag_gems.float_power_tensor_tensor_(inp1, inp2)

    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)


@pytest.mark.float_power_
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_float_power_scalar(shape, dtype):
    if flag_gems.vendor_name == "tsingmicro" and dtype == torch.float32:
        pytest.skip("Skipping fp32 float_power_ test on tsingmicro platform")

    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    scalar = 2.0

    if flag_gems.vendor_name == "kunlunxin":
        inp = inp.uniform_(-1, 1)

    ref_out = _float_power_reference(inp, scalar)

    res_out = flag_gems.float_power_tensor_scalar_(inp, scalar)

    utils.gems_assert_close(res_out, ref_out, dtype, equal_nan=True)
