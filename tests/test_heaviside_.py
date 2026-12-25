# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils

# fp8 is not implemented by either ATen or the gems kernel (the kernel gate
# raises RuntimeError), so it never enters the positive parametrization; byte
# dtypes are supported by both and follow the float path with integer inputs.
HEAVISIDE__DTYPES = utils.FLOAT_DTYPES + utils.BYTE_DTYPES


@pytest.mark.heaviside_
@pytest.mark.parametrize("shape", [(2, 3), (128, 256), (512, 512)])
@pytest.mark.parametrize("dtype", HEAVISIDE__DTYPES)
@pytest.mark.parametrize("values_kind", ["same", "scalar", "row", "col"])
@pytest.mark.parametrize("zero_fraction", [0.0, 0.2])
def test_heaviside_(shape, dtype, values_kind, zero_fraction):
    if dtype in utils.BYTE_DTYPES:
        # torch.randint rejects negative bounds for uint8.
        low = 0 if dtype is torch.uint8 else -2
        self_input = torch.randint(low, 3, shape, dtype=dtype, device="cpu").to(
            flag_gems.device
        )
        rand = lambda *s: torch.randint(1, 9, s, dtype=dtype, device="cpu").to(
            flag_gems.device
        )
    else:
        self_input = torch.randn(shape, dtype=dtype, device=flag_gems.device)
        rand = lambda *s: torch.randn(s, dtype=dtype, device=flag_gems.device)
    if zero_fraction > 0.0:
        zmask = torch.rand(shape, device=flag_gems.device) < zero_fraction
        self_input = self_input.masked_fill(zmask, 0)

    if values_kind == "same":
        values = rand(*shape)
    elif values_kind == "scalar":
        values = rand()
    elif values_kind == "row":
        values = rand(1, shape[1])
    else:  # col
        values = rand(shape[0], 1)

    ref_self = utils.to_reference(self_input, True)
    ref_values = utils.to_reference(values, True)
    ref_out = torch.ops.aten.heaviside_(ref_self, ref_values)

    act_self = self_input.clone()
    res_out = flag_gems.heaviside_(act_self, values)

    # In-place: result and mutated self both match the reference.
    utils.gems_assert_close(res_out, ref_out, dtype)
    utils.gems_assert_close(act_self, ref_out, dtype)


@pytest.mark.heaviside_
@pytest.mark.parametrize("dtype", utils.FP8_DTYPES)
def test_heaviside__unsupported_dtype(dtype):
    if flag_gems.vendor_name == "enflame":
        pytest.skip(
            "enflame GCU aborts while constructing fp8 device tensors "
            "(torch.zeros with dtype=fp8), before heaviside_ is called"
        )
    # The gems entrypoint rejects fp8 with RuntimeError, mirroring ATen's
    # NotImplementedError, instead of crashing inside Triton compilation.
    inp = torch.zeros(8, dtype=dtype, device=flag_gems.device)
    values = torch.ones(8, dtype=dtype, device=flag_gems.device)
    with pytest.raises((RuntimeError, TypeError)):
        flag_gems.heaviside_(inp, values)
