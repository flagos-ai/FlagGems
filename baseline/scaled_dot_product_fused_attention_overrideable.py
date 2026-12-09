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


"""NVIDIA native baseline for `scaled_dot_product_fused_attention_overrideable`.

Mirrors benchmark/test_scaled_dot_product_fused_attention_overrideable.py
(ScaledDotProductFusedAttentionOverrideableBenchmark):
    op_name  = "scaled_dot_product_fused_attention_overrideable"
    torch_op = torch_ref
    dtypes   = consts.FLOAT_DTYPES
    shapes   = DEFAULT_SHAPES, (batch, num_heads, seq_len, head_size)
    inputs   = (query, key, value, None, 0.0, is_causal, False, None),
               parametrized over is_causal

The benchmark has no torch reference.  Its torch_op is

    def torch_ref(query, key, value, ...):
        return flag_gems.ops.scaled_dot_product_attention_forward(
            query, key, value, is_causal=is_causal)

which is a FlagGems operator, not a torch one, so the "native" leg of this
benchmark already measures FlagGems.  aten::_scaled_dot_product_fused_attention_overrideable
itself is a PrivateUse1 hook with no CUDA kernel, so there is nothing on this
host to time in its place either.  Timing the aten attention operator that
happens to be closest (_scaled_dot_product_flash_attention, say) would publish
a different operator's latency under this name, so native() returns None.
"""

import torch

OP_NAME = "scaled_dot_product_fused_attention_overrideable"
DTYPES = [torch.float16, torch.float32, torch.bfloat16]
IS_INPLACE = False
NATIVE_UNAVAILABLE_REASON = (
    "the benchmark's torch_op is flag_gems.ops.scaled_dot_product_attention_forward, "
    "a FlagGems operator rather than a torch one, and "
    "aten::_scaled_dot_product_fused_attention_overrideable is a PrivateUse1 "
    "hook with no CUDA kernel, so this host has no native operator to time."
)

# ScaledDotProductFusedAttentionOverrideableBenchmark.DEFAULT_SHAPES.
_SHAPES = [
    (2, 8, 64, 64),
    (4, 8, 128, 64),
    (2, 8, 128, 128),
    (1, 16, 256, 64),
]
_IS_CAUSAL = (False, True)


def native():
    # No torch operator for this benchmark; see NATIVE_UNAVAILABLE_REASON.
    return None


def grid():
    return [
        {"shape": list(shape), "is_causal": is_causal}
        for is_causal in _IS_CAUSAL
        for shape in _SHAPES
    ]


def key_shape(binding):
    import json

    return json.dumps(
        {"shape": binding["shape"], "is_causal": binding["is_causal"]}, sort_keys=True
    )


def build_inputs(binding, dtype, device):
    shape = tuple(binding["shape"])
    query = torch.randn(shape, device=device, dtype=dtype)
    key = torch.randn(shape, device=device, dtype=dtype)
    value = torch.randn(shape, device=device, dtype=dtype)
    return (query, key, value, None, 0.0, binding["is_causal"], False, None), {}


def config(binding, dtype):
    shape = list(binding["shape"])
    dt = str(dtype)
    tensor = {"shape": shape, "dtype": dt}
    return {
        "inputs": {
            "args": [
                tensor,
                tensor,
                tensor,
                None,
                0.0,
                binding["is_causal"],
                False,
                None,
            ],
            "kwargs": {},
        },
        "dims": {"shape": shape},
    }
