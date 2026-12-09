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


"""NVIDIA native baseline for
`scaled_dot_product_fused_attention_overrideable_backward`.

Mirrors benchmark/test_scaled_dot_product_fused_attention_overrideable_backward.py
(SdpFusedOverrideableAttentionBackwardBenchmark):
    op_name  = "scaled_dot_product_fused_attention_overrideable_backward"
    torch_op = None
    dtypes   = float16, bfloat16

The benchmark declares that it has no native baseline, and says so in its own
words:

    # This aten op is a privateuse1 hook with no CUDA kernel, so there is no
    # native torch latency to compare against; only benchmark the gems latency.
    DEFAULT_METRICS = ["latency"]

It passes torch_op=None and asks for the latency metric only, so it never
looks up a native baseline and would ignore one if it were published.  There is
nothing to collect here; native() returns None.
"""

import torch

OP_NAME = "scaled_dot_product_fused_attention_overrideable_backward"
DTYPES = [torch.float16, torch.bfloat16]
IS_INPLACE = False
NATIVE_UNAVAILABLE_REASON = (
    "the benchmark passes torch_op=None and asks for the latency metric only: "
    "aten::_scaled_dot_product_fused_attention_overrideable_backward is a "
    "PrivateUse1 hook with no CUDA kernel, so there is no native baseline to "
    "time and the benchmark never reads one."
)


def native():
    # The benchmark has no native leg at all; see NATIVE_UNAVAILABLE_REASON.
    return None


def grid():
    return []


def key_shape(binding):
    return []


def build_inputs(binding, dtype, device):
    raise RuntimeError(NATIVE_UNAVAILABLE_REASON)


def config(binding, dtype):
    return {}
