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


"""NVIDIA native baseline for `_flash_attention_forward`.

Mirrors benchmark/test_flash_attention_forward.py
(FlashAttentionForwardBenchmark, via test__flash_attention_forward):
    op_name  = "_flash_attention_forward"
    torch_op = torch.ops.aten._flash_attention_forward.default
    dtypes   = float16, bfloat16
    inputs   = _flash_attention_forward_input_fn, which wraps
               flash_attention_forward_input_fn and moves scale into the
               keyword dict

The generated shell refused with "TypeError: cannot unpack non-iterable
NoneType object": two benchmark entries in this file share the op_name
"_flash_attention_forward" and the planner cannot choose between them.  Only
one of them runs on this host.  The other,
test_hygon_fp32_flash_attention_forward, is gated on
`flag_gems.vendor_name != "hygon"` and its torch_op is
fp32_math_attention_forward, an einsum/softmax/einsum composition that could
not be collected anyway.  This module mirrors the aten entry.

The sibling op_name "flash_attention_forward" is a third entry in the same
file: same class and same case list, but its torch_op is the
torch_flash_attention_forward wrapper, whose recorded call has a different
shape (q, k, v, scale, is_causal, ...).  It already has its own published data
and its own module; this one is the raw aten overload, where max_q and max_k
are positional and scale is a keyword.

set_shapes probes the device for alibi support before adding eight alibi cases.
It is not supported on this host: flash_attention_forward, which shares this
exact case list, published 25 shapes, and 25 is the count with the alibi cases
left out.  So `use_alibi` is False in every case below and alibi_slopes never
appears in the recorded call.
"""

import math

import torch

OP_NAME = "_flash_attention_forward"
IS_INPLACE = False
DTYPES = [torch.float16, torch.bfloat16]
NATIVE_UNAVAILABLE_REASON = None

_FIELDS = (
    "batch",
    "num_head",
    "num_head_k",
    "q_seq_len",
    "kv_seq_len",
    "head_size",
    "is_causal",
    "dropout_p",
    "return_debug_mask",
    "window_size_left",
    "window_size_right",
    "use_alibi",
)


def _cases():
    """FlashAttentionForwardBenchmark.set_shapes with supports_alibi False."""
    shapes = []
    for head_size in (64, 128, 192, 256):
        for is_causal in (False, True):
            shapes.append(
                (
                    4,
                    8,
                    8,
                    1024,
                    128,
                    head_size,
                    is_causal,
                    0.0,
                    False,
                    None,
                    None,
                    False,
                )
            )
    for batch, num_head, q_seq_len, kv_seq_len in ((1, 1, 128, 2048), (4, 8, 17, 1030)):
        for is_causal in (False, True):
            shapes.append(
                (
                    batch,
                    num_head,
                    num_head,
                    q_seq_len,
                    kv_seq_len,
                    128,
                    is_causal,
                    0.0,
                    False,
                    None,
                    None,
                    False,
                )
            )
    # Split-KV like cases (q_seq_len=1, num_head_k < num_head).
    for is_causal in (False, True):
        shapes.append((1, 4, 1, 1, 1024, 128, is_causal, 0.0, False, None, None, False))
    # Sliding window attention.
    for batch, num_head, q_seq_len, kv_seq_len in (
        (1, 1, 128, 2048),
        (8, 32, 1024, 1024),
        (8, 32, 1024, 128),
        (8, 32, 17, 1030),
    ):
        for window_size_left, window_size_right in ((256, 0), (128, 128)):
            shapes.append(
                (
                    batch,
                    num_head,
                    num_head,
                    q_seq_len,
                    kv_seq_len,
                    128,
                    False,
                    0.0,
                    False,
                    window_size_left,
                    window_size_right,
                    False,
                )
            )
    shapes.append((8, 32, 32, 1024, 1024, 192, False, 0.0, False, 256, 0, False))
    for is_causal in (False, True):
        shapes.append(
            (1, 1, 1, 1024, 1024, 128, is_causal, 0.2, True, None, None, False)
        )
    return list(dict.fromkeys(shapes))


_CASES = _cases()


def native():
    global NATIVE_UNAVAILABLE_REASON
    try:
        op = torch.ops.aten._flash_attention_forward.default
    except (AttributeError, RuntimeError) as exc:
        NATIVE_UNAVAILABLE_REASON = str(exc)
        return None
    return op if callable(op) else None


def grid():
    return [dict(zip(_FIELDS, case)) for case in _CASES]


def key_shape(binding):
    import json

    return json.dumps({"case": [binding[field] for field in _FIELDS]}, sort_keys=True)


def build_inputs(binding, dtype, device):
    """flash_attention_forward_input_fn, then the _flash_* wrapper around it."""
    batch = binding["batch"]
    num_head = binding["num_head"]
    num_head_k = binding["num_head_k"]
    q_seq_len = binding["q_seq_len"]
    kv_seq_len = binding["kv_seq_len"]
    head_size = binding["head_size"]

    query = torch.empty(
        (batch, q_seq_len, num_head, head_size), device=device, dtype=dtype
    ).uniform_(-0.05, 0.05)
    key = torch.empty(
        (batch, kv_seq_len, num_head_k, head_size), device=device, dtype=dtype
    ).uniform_(-0.05, 0.05)
    value = torch.empty(
        (batch, kv_seq_len, num_head_k, head_size), device=device, dtype=dtype
    ).uniform_(-0.05, 0.05)
    scale = float(1.0 / math.sqrt(head_size))

    kwargs = {}
    if (
        binding["window_size_left"] is not None
        or binding["window_size_right"] is not None
    ):
        kwargs["window_size_left"] = binding["window_size_left"]
        kwargs["window_size_right"] = binding["window_size_right"]
    kwargs["scale"] = scale

    return (
        query,
        key,
        value,
        None,
        None,
        query.shape[-3],
        key.shape[-3],
        binding["dropout_p"],
        binding["is_causal"],
        binding["return_debug_mask"],
    ), kwargs


def config(binding, dtype):
    """Rebuild the consumer-side view of this very call.

    torch_op is an OpOverload, which exposes only (*args, **kwargs) to
    inspect, so the envelope form is what baseline.py matches on.
    """
    import inspect

    from _common import describe as describe_call

    op = native()
    args, kwargs = build_inputs(binding, dtype, "cuda")
    try:
        bound = inspect.signature(op).bind(*args, **kwargs)
        bound.apply_defaults()
        named = describe_call((), bound.arguments)["kwargs"]
    except (TypeError, ValueError):
        named = None
    if not named or {"args", "kwargs"} & set(named):
        return {"inputs": describe_call(args, kwargs)}
    return {"inputs": named}
