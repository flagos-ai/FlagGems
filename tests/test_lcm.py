import pytest
import torch

import flag_gems

from . import accuracy_utils as utils


@pytest.mark.lcm
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.INT_DTYPES)
def test_lcm(shape, dtype):
    inp1 = torch.randint(1, 100, shape, dtype=dtype, device=flag_gems.device)
    inp2 = torch.randint(1, 100, shape, dtype=dtype, device=flag_gems.device)
    ref_inp1 = utils.to_reference(inp1)
    ref_inp2 = utils.to_reference(inp2)

    ref_out = torch.lcm(ref_inp1, ref_inp2)
    res_out = flag_gems.lcm(inp1, inp2)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.lcm
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES)
def test_lcm_low_precision(shape, dtype):
    # Native lcm accepts int8/uint8; uint8 results wrap around modulo 256,
    # which the Triton kernel reproduces (verified against the native reference).
    inp1 = torch.randint(1, 100, shape, dtype=dtype, device=flag_gems.device)
    inp2 = torch.randint(1, 100, shape, dtype=dtype, device=flag_gems.device)
    ref_inp1 = utils.to_reference(inp1)
    ref_inp2 = utils.to_reference(inp2)

    ref_out = torch.lcm(ref_inp1, ref_inp2)
    res_out = flag_gems.lcm(inp1, inp2)

    utils.gems_assert_equal(res_out, ref_out)
