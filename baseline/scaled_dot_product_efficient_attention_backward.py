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


"""NVIDIA native baseline for `scaled_dot_product_efficient_attention_backward`.

Mirrors benchmark/test_flash_attention_backward.py
(SdpEfficientAttentionBackwardBenchmark, line 1225):
    op_name  = "scaled_dot_product_efficient_attention_backward"
    torch_op = _sdp_eff_attn_bwd_aten, a wrapper over
               torch.ops.aten._scaled_dot_product_efficient_attention_backward
    dtypes   = float16, bfloat16
    cases    = (batch, H_q, H_k, seq_len, head_size, is_causal, has_bias,
                grad_input_mask)

Not EfficientAttentionBackwardBenchmark in the same file: that class carries
op_name "efficient_attention_backward", which is a different operator with its
own 28 shapes and its own published data.  The two differ only in a prefix, so
the case list below is copied from this class's own set_shapes.

The generated shell refused on "external import: import pytest".

grad_input_mask is an argument of the measured call and decides which of the
four gradients the kernel computes, so it is in the key; six of the cases exist
only to sweep it.  H_q and H_k are both in the case tuple and the benchmark
returns early when they differ, so every surviving case has H_q == H_k; both
are kept in the key because the case tuple is what set_shapes emits.

The saved state comes from aten::_scaled_dot_product_efficient_attention with
compute_log_sumexp=True, run in build_inputs and so outside the timed call.
The benchmark clips its log-sum-exp to the real sequence length, casts to
float32 and makes it contiguous before passing it on, which is what the
recorded call carries.
"""

import json
import math

import torch

OP_NAME = "scaled_dot_product_efficient_attention_backward"
IS_INPLACE = False
DTYPES = [torch.float16, torch.bfloat16]
NATIVE_UNAVAILABLE_REASON = None

_SAFE_HEAD_SIZES = (64, 128)
_DROPOUT_P = 0.0
_BIAS_SCALE = 0.1
_FULL_GRAD = (True, True, True, False)
_BIAS_GRAD = (True, True, True, True)


def _cases():
    """SdpEfficientAttentionBackwardBenchmark.set_shapes, deduplicated."""
    shapes = []
    for head_size in _SAFE_HEAD_SIZES:
        for is_causal in (False, True):
            shapes.append((4, 16, 16, 1024, head_size, is_causal, False, _FULL_GRAD))
            shapes.append((2, 16, 16, 2048, head_size, is_causal, False, _FULL_GRAD))
    for mask in (
        (True, False, False, False),
        (False, True, False, False),
        (False, False, True, False),
        (True, True, False, False),
        (True, False, True, False),
        (False, True, True, False),
    ):
        shapes.append((2, 16, 16, 1024, 64, False, False, mask))
    for num_heads in (8, 16, 32):
        shapes.append((2, num_heads, num_heads, 1024, 64, False, False, _FULL_GRAD))
        shapes.append((2, num_heads, num_heads, 1024, 128, True, False, _FULL_GRAD))
    for seq_len in (512, 1024):
        shapes.append((2, 8, 8, seq_len, 64, False, True, _BIAS_GRAD))
        shapes.append((2, 8, 8, seq_len, 128, False, True, _BIAS_GRAD))
    for batch, num_heads, seq_len in (
        (2, 16, 512),
        (4, 16, 1024),
        (1, 32, 1024),
        (8, 8, 1024),
        (1, 8, 2048),
        (2, 16, 2048),
    ):
        shapes.append(
            (batch, num_heads, num_heads, seq_len, 128, False, False, _FULL_GRAD)
        )
    shapes.append((1, 8, 8, 4096, 128, False, False, _FULL_GRAD))
    shapes.append((1, 8, 8, 4096, 64, True, False, _FULL_GRAD))
    shapes.append((2, 16, 16, 4096, 128, False, False, _FULL_GRAD))
    shapes.append((4, 16, 16, 4096, 128, False, False, _FULL_GRAD))
    shapes.append((1, 32, 32, 4096, 128, False, False, _FULL_GRAD))
    return list(dict.fromkeys(shapes))


def _is_unsafe_decode_causal(seq_len, is_causal):
    return seq_len == 1 and is_causal


_CASES = [
    case
    for case in _cases()
    if not _is_unsafe_decode_causal(case[3], case[5]) and case[1] == case[2]
]


def native():
    global NATIVE_UNAVAILABLE_REASON
    try:
        op = torch.ops.aten._scaled_dot_product_efficient_attention_backward
    except (AttributeError, RuntimeError) as exc:
        NATIVE_UNAVAILABLE_REASON = str(exc)
        return None
    if not callable(op):
        return None

    def _sdp_eff_attn_bwd_aten(
        dOut_bhsd,
        Q_bhsd,
        K_bhsd,
        V_bhsd,
        attn_bias,
        out_bhsd,
        logsumexp,
        philox_seed,
        philox_offset,
        dropout_p,
        grad_input_mask,
        is_causal,
        scale=None,
    ):
        return op(
            dOut_bhsd,
            Q_bhsd,
            K_bhsd,
            V_bhsd,
            attn_bias,
            out_bhsd,
            logsumexp,
            philox_seed,
            philox_offset,
            dropout_p,
            list(grad_input_mask),
            is_causal,
            scale=scale,
        )

    return _sdp_eff_attn_bwd_aten


def grid():
    return [
        {"case": [list(x) if isinstance(x, tuple) else x for x in case]}
        for case in _CASES
    ]


def key_shape(binding):
    return json.dumps({"case": binding["case"]}, sort_keys=True)


def build_inputs(binding, dtype, device):
    (
        batch,
        h_q,
        h_k,
        seq_len,
        head_size,
        is_causal,
        has_bias,
        grad_input_mask,
    ) = binding["case"]
    scale = 1.0 / math.sqrt(head_size)

    query = torch.empty(
        batch, h_q, seq_len, head_size, dtype=dtype, device=device
    ).uniform_(-0.05, 0.05)
    key = torch.empty(
        batch, h_k, seq_len, head_size, dtype=dtype, device=device
    ).uniform_(-0.05, 0.05)
    value = torch.empty(
        batch, h_k, seq_len, head_size, dtype=dtype, device=device
    ).uniform_(-0.05, 0.05)
    grad_out = torch.randn(batch, h_q, seq_len, head_size, dtype=dtype, device=device)
    attn_bias = (
        torch.randn(batch, h_q, seq_len, seq_len, dtype=dtype, device=device)
        * _BIAS_SCALE
        if has_bias
        else None
    )

    # Input preparation, outside the timed call: the benchmark's
    # efficient_attn_sdp_forward_native.
    results = torch.ops.aten._scaled_dot_product_efficient_attention(
        query,
        key,
        value,
        attn_bias,
        compute_log_sumexp=True,
        dropout_p=_DROPOUT_P,
        is_causal=is_causal,
        scale=scale,
    )
    out, lse, philox_seed, philox_offset = results[:4]
    lse_clipped = lse[:, :, :seq_len].float().contiguous()
    return (
        grad_out,
        query,
        key,
        value,
        attn_bias,
        out,
        lse_clipped,
        philox_seed,
        philox_offset,
        _DROPOUT_P,
        list(grad_input_mask),
        is_causal,
    ), {"scale": scale}


def config(binding, dtype):
    """Rebuild the consumer-side view of this very call.

    The benchmark's torch_op is a plain Python function, so baseline.py can
    match by real parameter names; this wrapper carries the same ones.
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
