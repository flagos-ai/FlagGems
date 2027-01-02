import random

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils

# __xor__ only supports integer and boolean dtypes
INT_DTYPES = [torch.int16, torch.int32, torch.int64]
BOOL_TYPES = [torch.bool]


@pytest.mark.xor
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", INT_DTYPES + BOOL_TYPES)
def test_xor(shape, dtype):
    if dtype in BOOL_TYPES:
        inp1 = torch.randint(0, 2, size=shape, dtype=dtype, device="cpu").to(
            flag_gems.device
        )
        inp2 = torch.randint(0, 2, size=shape, dtype=dtype, device="cpu").to(
            flag_gems.device
        )
    else:
        inp1 = torch.randint(
            low=-0x7FFF, high=0x7FFF, size=shape, dtype=dtype, device="cpu"
        ).to(flag_gems.device)
        inp2 = torch.randint(
            low=-0x7FFF, high=0x7FFF, size=shape, dtype=dtype, device="cpu"
        ).to(flag_gems.device)
    ref_inp1 = utils.to_reference(inp1)
    ref_inp2 = utils.to_reference(inp2)

    ref_out = ref_inp1 ^ ref_inp2
    res_out = flag_gems.xor(inp1, inp2)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.xor
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", utils.BYTE_DTYPES)
def test_xor_small_int(shape, dtype):
    # ATen bitwise_xor accepts int8/uint8 and keeps the integer output
    # dtype. Inputs span the full byte range; float/fp8 inputs are outside
    # the ATen bitwise_xor contract and are not tested.
    inp1 = torch.randint(
        low=-128, high=128, size=shape, dtype=torch.int32, device=flag_gems.device
    ).to(dtype)
    inp2 = torch.randint(
        low=-128, high=128, size=shape, dtype=torch.int32, device=flag_gems.device
    ).to(dtype)
    ref_inp1 = utils.to_reference(inp1)
    ref_inp2 = utils.to_reference(inp2)

    ref_out = ref_inp1 ^ ref_inp2
    res_out = flag_gems.xor(inp1, inp2)

    assert res_out.dtype == dtype
    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.xor
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", INT_DTYPES + BOOL_TYPES)
def test_xor_scalar(shape, dtype):
    if dtype in BOOL_TYPES:
        inp1 = torch.randint(0, 2, size=shape, dtype=dtype, device="cpu").to(
            flag_gems.device
        )
        inp2 = bool(random.randint(0, 2))
    else:
        inp1 = torch.randint(
            low=-0x7FFF, high=0x7FFF, size=shape, dtype=dtype, device="cpu"
        ).to(flag_gems.device)
        inp2 = 0x00FF
    ref_inp1 = utils.to_reference(inp1)

    ref_out = ref_inp1 ^ inp2
    res_out = flag_gems.xor_scalar(inp1, inp2)

    utils.gems_assert_equal(res_out, ref_out)
