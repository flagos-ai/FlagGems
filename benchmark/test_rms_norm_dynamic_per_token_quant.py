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

from . import base, consts


@pytest.mark.rms_norm_dynamic_per_token_quant
def test_rms_norm_dynamic_per_token_quant():
    def input_fn(shape, dtype, device):
        input = torch.randn(shape, dtype=dtype, device=device)
        weight = torch.randn(shape[-1], dtype=dtype, device=device)
        yield input, weight, 1e-5, torch.int8

    def reference(input, weight, epsilon, quant_dtype):
        values = input.float()
        inv_rms = (values.square().mean(-1, keepdim=True) + epsilon).rsqrt()
        weighted = (values * inv_rms * weight.float()).to(input.dtype).float()
        absmax = weighted.abs().amax(-1, keepdim=True)
        scales = absmax / 127
        multiplier = torch.where(absmax > 0, absmax, 1.0).reciprocal() * 127.0
        output = (weighted * multiplier).round().clamp(-127, 127)
        return output.to(quant_dtype), scales

    bench = base.GenericBenchmark2DOnly(
        input_fn=input_fn,
        op_name="rms_norm_dynamic_per_token_quant",
        torch_op=reference,
        dtypes=consts.FLOAT_DTYPES,
    )
    bench.set_gems(flag_gems.rms_norm_dynamic_per_token_quant)
    bench.run()
