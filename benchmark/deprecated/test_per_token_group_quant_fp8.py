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

import random

import pytest
import torch

import flag_gems
from flag_gems.deprecated.per_token_group_quant_fp8 import SUPPORTED_FP8_DTYPE

from .. import base

# The latency baseline below calls ``x_.abs().max(dim=-1)`` on a bf16 device
# tensor, which topsaten cannot serve on Enflame GCU: the int64 index output is
# rejected ("int64 idx requires gcu400+ with int64/fp32/int32 data type") and
# the uncaught C++ error aborts the benchmark process. The FlagGems kernel
# itself matches a CPU-computed reference, so only the baseline is blocked.
ENFLAME_SKIP_REASON = (
    "baseline aten::max.dim is unimplemented for bf16 on the GCU backend "
    "(topsaten aborts: 'int64 idx requires gcu400+ with int64/fp32/int32 "
    "data type')"
)


class PerTokenGroupQuantFp8Benchmark(base.GenericBenchmark):
    def set_more_shapes(self):
        return []


def _input_fn(shape, dtype, device):
    num_tokens, d, group_size = shape
    scale_ue8m0 = random.choice([True, False])
    x = torch.rand(num_tokens, d, dtype=dtype, device=device)

    yield (x, group_size, scale_ue8m0)


def torch_per_token_group_quant_fp8_ref(x, group_size, scale_ue8m0):
    dtype = SUPPORTED_FP8_DTYPE
    eps = 1e-10
    assert (
        x.shape[-1] % group_size == 0
    ), "the last dimension of `x` cannot be divisible by `group_size`"
    assert x.is_contiguous(), "`x` is not contiguous"

    finfo = torch.finfo(dtype)
    fp8_min = finfo.min
    fp8_max = finfo.max

    x_ = x.reshape(x.numel() // group_size, group_size)
    amax = x_.abs().max(dim=-1, keepdim=True)[0].clamp(min=eps).to(torch.float32)
    x_s = amax / fp8_max
    if scale_ue8m0:
        min_val = torch.tensor(1e-10, dtype=x_s.dtype, device=x_s.device)
        x_s = torch.exp2(torch.ceil(torch.log2(torch.maximum(x_s.abs(), min_val))))
    x_q = (x_ / x_s).clamp(min=fp8_min, max=fp8_max).to(dtype)
    x_q = x_q.reshape(x.shape)
    x_s = x_s.reshape(x.shape[:-1] + (x.shape[-1] // group_size,))
    return x_q, x_s


@pytest.mark.skip_native(vendors=["enflame"], reason=ENFLAME_SKIP_REASON)
@pytest.mark.per_token_group_quant_fp8
def test_per_token_group_quant_fp8():
    bench = PerTokenGroupQuantFp8Benchmark(
        op_name="per_token_group_quant_fp8",
        input_fn=_input_fn,
        torch_op=torch_per_token_group_quant_fp8_ref,
        dtypes=[torch.bfloat16],
    )
    bench.set_gems(flag_gems.per_token_group_quant_fp8)
    bench.run()
