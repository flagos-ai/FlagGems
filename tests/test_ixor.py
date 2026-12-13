import random

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils

# __ixor__ only supports integer and boolean dtypes
INT_DTYPES = utils.BYTE_DTYPES + [torch.int16, torch.int32, torch.int64]
BOOL_TYPES = [torch.bool]


def _ixor_randint(shape, dtype, low=-0x7FFF, high=0x7FFF):
    # Clamp the default 16-bit window to the dtype's own range for byte dtypes.
    if dtype is torch.uint8:
        low, high = max(low, 0), min(high, 0xFF)
    elif dtype is torch.int8:
        low, high = max(low, -0x80), min(high, 0x7F)
    return torch.randint(low, high, size=shape, dtype=dtype, device="cpu").to(
        flag_gems.device
    )


def _candidate_ixor(inp, other):
    expected_device, expected_dtype = inp.device, inp.dtype
    expected_shape = tuple(inp.shape)
    original_pointer = inp.data_ptr()
    candidate = getattr(flag_gems, "ixor", None)
    if candidate is None:
        candidate = getattr(flag_gems, "__ixor__", None)
    if candidate is None:
        candidate = (
            flag_gems.xor_ if isinstance(other, torch.Tensor) else flag_gems.xor_scalar_
        )
    result = candidate(inp, other)
    assert isinstance(result, torch.Tensor)
    assert result is inp
    assert result.data_ptr() == original_pointer
    assert result.device == expected_device
    assert result.dtype == expected_dtype
    assert tuple(result.shape) == expected_shape
    return result


@pytest.mark.ixor
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", INT_DTYPES + BOOL_TYPES)
def test_ixor(shape, dtype):
    if dtype in BOOL_TYPES:
        inp1 = torch.randint(0, 2, size=shape, dtype=dtype, device=flag_gems.device)
        inp2 = torch.randint(0, 2, size=shape, dtype=dtype, device=flag_gems.device)
    else:
        inp1 = _ixor_randint(shape, dtype)
        inp2 = _ixor_randint(shape, dtype)
    ref_inp1 = utils.to_reference(inp1.clone())
    ref_inp2 = utils.to_reference(inp2)

    ref_out = ref_inp1.__ixor__(ref_inp2)
    res_out = _candidate_ixor(inp1, inp2)

    utils.gems_assert_equal(res_out, ref_out)


@pytest.mark.ixor
@pytest.mark.parametrize("shape", utils.POINTWISE_SHAPES)
@pytest.mark.parametrize("dtype", INT_DTYPES + BOOL_TYPES)
def test_ixor_scalar(shape, dtype):
    if dtype in BOOL_TYPES:
        inp1 = torch.randint(0, 2, size=shape, dtype=dtype, device=flag_gems.device)
        inp2 = bool(random.randint(0, 2))
    else:
        inp1 = _ixor_randint(shape, dtype)
        # 0x00FF fits every integer dtype including int8's signed window when
        # taken modulo the type, matching torch's wrap-on-assign semantics.
        inp2 = 0x00FF if dtype is not torch.int8 else 0x7F
    ref_inp1 = utils.to_reference(inp1.clone())

    ref_out = ref_inp1.__ixor__(inp2)
    res_out = _candidate_ixor(inp1, inp2)

    utils.gems_assert_equal(res_out, ref_out)
