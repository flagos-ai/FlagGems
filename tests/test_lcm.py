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


@pytest.mark.lcm
@pytest.mark.lcm_
@pytest.mark.parametrize("dtype", [torch.int8] + utils.ALL_INT_DTYPES)
def test_lcm_signed_minimum(dtype):
    # The LCM of INT_MIN and a nonzero signed partner wraps to INT_MIN.
    # Avoid CPU INT_MIN / -1, which traps on some builds.
    low = torch.iinfo(dtype).min
    a = torch.tensor(
        [low, low, low, low, 0, 1, -1, 3, 0], dtype=dtype, device=flag_gems.device
    )
    b = torch.tensor(
        [0, 1, 2, low, low, low, low, low, 0], dtype=dtype, device=flag_gems.device
    )
    expected = torch.tensor([0, low, low, low, 0, low, low, low, 0], dtype=dtype)
    utils.gems_assert_equal(flag_gems.lcm(a, b), expected)
    assert flag_gems.lcm_(a, b) is a
    utils.gems_assert_equal(a, expected)
