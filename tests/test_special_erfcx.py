import pytest
import torch

import flag_gems

from . import accuracy_utils as utils


@pytest.mark.special_erfcx
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
# erfcx only supports float32 (and float64)
@pytest.mark.parametrize("dtype", [torch.float32])
def test_special_erfcx(shape, dtype):
    inp = torch.randn(shape, dtype=dtype, device=flag_gems.device)
    ref_inp = utils.to_reference(inp)

    ref_out = torch.special.erfcx(ref_inp)
    res_out = flag_gems.special_erfcx(inp)

    utils.gems_assert_close(res_out, ref_out, dtype)


@pytest.mark.special_erfcx
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES)
def test_special_erfcx_small_int(shape, dtype):
    """int8/uint8 inputs promote to float32 (ATen INT_TO_FLOAT promotion)."""
    utils.init_seed(0)
    inp = torch.randint(1, 8, shape, dtype=torch.int32, device=flag_gems.device).to(
        dtype
    )
    ref_inp = utils.to_reference(inp)

    ref_out = torch.special.erfcx(ref_inp.float()).to(torch.float32)
    res_out = flag_gems.special_erfcx(inp)

    assert res_out.dtype == torch.float32
    utils.gems_assert_close(res_out, ref_out, torch.float32)
