import pytest
import torch

import flag_gems
from flag_gems.ops.heaviside import heaviside_out

from . import accuracy_utils as utils

# ATen's heaviside preserves the input dtype (TensorIterator, no opmath), so
# byte dtypes get byte outputs; the float generator below only feeds float
# dtypes, integer dtypes take the randint branch.
HEAVISIDE_INT_DTYPES = utils.BYTE_DTYPES


def _heaviside_inputs(shape, dtype):
    """Build (self, values) with ~10% zeros in self, per dtype family."""
    if dtype in HEAVISIDE_INT_DTYPES:
        # torch.randint rejects negative bounds for uint8, so unsigned inputs
        # draw from [0, 3); the negative branch is covered by int8.
        low = 0 if dtype is torch.uint8 else -2
        self_tensor = torch.randint(low, 3, shape, dtype=dtype, device="cpu").to(
            flag_gems.device
        )
        values_tensor = torch.randint(1, 9, shape, dtype=dtype, device="cpu").to(
            flag_gems.device
        )
        mask = torch.rand(shape, device=flag_gems.device) < 0.1
        self_tensor[mask] = 0
    else:
        self_tensor = torch.randn(shape, dtype=dtype, device=flag_gems.device)
        values_tensor = torch.randn(shape, dtype=dtype, device=flag_gems.device)
        mask = torch.rand(shape, device=flag_gems.device) < 0.1
        self_tensor[mask] = 0.0
    return self_tensor, values_tensor


@pytest.mark.heaviside
@pytest.mark.parametrize("shape", [(2, 3), (128, 256), (512, 512)])
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES + HEAVISIDE_INT_DTYPES)
def test_heaviside_tensor(shape, dtype):
    self_tensor, values_tensor = _heaviside_inputs(shape, dtype)

    ref_self = utils.to_reference(self_tensor)
    ref_values = utils.to_reference(values_tensor)

    ref_out = torch.ops.aten.heaviside(ref_self, ref_values)

    act_out = flag_gems.heaviside(self_tensor, values_tensor)

    utils.gems_assert_close(act_out, ref_out, dtype=dtype)


@pytest.mark.heaviside
@pytest.mark.parametrize("shape", [(2, 3), (128, 256), (512, 512)])
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES + HEAVISIDE_INT_DTYPES)
def test_heaviside_out(shape, dtype):
    self_tensor, values_tensor = _heaviside_inputs(shape, dtype)

    ref_self = utils.to_reference(self_tensor)
    ref_values = utils.to_reference(values_tensor)
    ref_out_buf = torch.empty_like(ref_self)

    ref_out = torch.ops.aten.heaviside.out(ref_self, ref_values, out=ref_out_buf)

    act_out_buf = torch.empty_like(self_tensor)
    act_out = heaviside_out(self_tensor, values_tensor, out=act_out_buf)

    utils.gems_assert_close(act_out, ref_out, dtype=dtype)
