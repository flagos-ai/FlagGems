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

"""NVIDIA native baseline for `scaled_dot_product_cudnn_attention_backward`.

Mirrors benchmark/test_flash_attention_backward.py
(CudnnAttentionBackwardBenchmark):
    op_name  = "scaled_dot_product_cudnn_attention_backward"
    torch_op = _cudnn_attn_bwd_aten, a wrapper over
               torch.ops.aten._scaled_dot_product_cudnn_attention_backward
    dtypes   = float16, bfloat16
    cases    = (batch, num_heads, seq_len, head_size, is_causal, has_bias)

The generated shell refused on "external import: import pytest".  Unlike the
flash benchmark next to it, this one is not parametrized: is_causal and
has_bias are the last two entries of each case, so the shape list is the grid,
deduplicated -- (2, 16, 2048, 128, False, False) comes out of two of its loops,
and two identical records would make every match ambiguous.

Everything stays BHSD here; cuDNN's attention takes that layout directly, which
is why this benchmark has none of the transposes the flash one needs.

has_bias adds a (batch, heads, seq, seq) additive mask, scaled by 0.1 as the
benchmark scales it.  It is both an argument of the measured call and an input
to the forward that produces the saved state, so it changes the work twice
over; it is in the key.

The saved state comes from aten::_scaled_dot_product_cudnn_attention with
compute_log_sumexp=True, run in build_inputs and so outside the timed call.  Its
log-sum-exp is cast to float32, which is what the recorded call carries.
cum_seq_q and cum_seq_k are None, the dense (non-varlen) path.

native() keeps the wrapper's parameter names, in order: the benchmark's
torch_op is a plain Python function, so baseline.py matches this call by name.
"""

import json
import math

import torch

OP_NAME = "scaled_dot_product_cudnn_attention_backward"
IS_INPLACE = False
DTYPES = [torch.float16, torch.bfloat16]
SCHEMA = "aten::_scaled_dot_product_cudnn_attention_backward(Tensor grad_out, Tensor query, Tensor key, Tensor value, Tensor out, Tensor logsumexp, Tensor philox_seed, Tensor philox_offset, Tensor attn_bias, Tensor cum_seq_q, Tensor cum_seq_k, SymInt max_q, SymInt max_k, float dropout_p, bool is_causal, *, float? scale=None) -> (Tensor, Tensor, Tensor)"  # noqa: E501
NATIVE_UNAVAILABLE_REASON = None

_SAFE_HEAD_SIZES = (64, 128)
_DROPOUT_P = 0.0
_BIAS_SCALE = 0.1


def _cases():
    """CudnnAttentionBackwardBenchmark.set_shapes, deduplicated."""
    shapes = []
    for head_size in _SAFE_HEAD_SIZES:
        for is_causal in (False, True):
            shapes.append((4, 16, 1024, head_size, is_causal, False))
            shapes.append((2, 16, 2048, head_size, is_causal, False))
    for head_size in (64, 128):
        shapes.append((2, 8, 512, head_size, False, True))
        shapes.append((2, 8, 1024, head_size, False, True))
    for batch, num_heads, seq_len in (
        (4, 8, 512),
        (2, 16, 512),
        (4, 16, 1024),
        (1, 32, 1024),
        (8, 8, 1024),
        (1, 8, 2048),
        (2, 16, 2048),
    ):
        shapes.append((batch, num_heads, seq_len, 128, False, False))
        shapes.append((batch, num_heads, seq_len, 128, True, False))
    shapes.append((1, 8, 4096, 64, False, False))
    shapes.append((1, 8, 4096, 128, False, False))
    shapes.append((1, 8, 4096, 128, True, False))
    shapes.append((2, 16, 4096, 128, False, False))
    shapes.append((4, 16, 4096, 128, False, False))
    return list(dict.fromkeys(shapes))


def _is_unsafe_decode_causal(seq_len, is_causal):
    return seq_len == 1 and is_causal


_CASES = [case for case in _cases() if not _is_unsafe_decode_causal(case[2], case[4])]


def native():
    global NATIVE_UNAVAILABLE_REASON
    try:
        op = torch.ops.aten._scaled_dot_product_cudnn_attention_backward
    except (AttributeError, RuntimeError) as exc:
        NATIVE_UNAVAILABLE_REASON = str(exc)
        return None
    if not callable(op):
        return None

    def _cudnn_attn_bwd_aten(
        dOut_bhsd,
        Q_bhsd,
        K_bhsd,
        V_bhsd,
        out_bhsd,
        lse,
        philox_seed,
        philox_offset,
        attn_bias,
        cum_seq_q,
        cum_seq_k,
        max_q,
        max_k,
        dropout_p,
        is_causal,
        scale=None,
    ):
        return op(
            dOut_bhsd,
            Q_bhsd,
            K_bhsd,
            V_bhsd,
            out_bhsd,
            lse,
            philox_seed,
            philox_offset,
            attn_bias,
            cum_seq_q,
            cum_seq_k,
            max_q,
            max_k,
            dropout_p,
            is_causal,
            scale=scale,
        )

    return _cudnn_attn_bwd_aten


def grid():
    return [{"case": list(case)} for case in _CASES]


def key_shape(binding):
    return json.dumps({"case": binding["case"]}, sort_keys=True)


def build_inputs(binding, dtype, device):
    batch, num_heads, seq_len, head_size, is_causal, has_bias = binding["case"]
    scale = 1.0 / math.sqrt(head_size)

    query = torch.empty(
        batch, num_heads, seq_len, head_size, dtype=dtype, device=device
    ).uniform_(-0.05, 0.05)
    key = torch.empty(
        batch, num_heads, seq_len, head_size, dtype=dtype, device=device
    ).uniform_(-0.05, 0.05)
    value = torch.empty(
        batch, num_heads, seq_len, head_size, dtype=dtype, device=device
    ).uniform_(-0.05, 0.05)
    grad_out = torch.randn(
        batch, num_heads, seq_len, head_size, dtype=dtype, device=device
    )
    attn_bias = (
        torch.randn(batch, num_heads, seq_len, seq_len, dtype=dtype, device=device)
        * _BIAS_SCALE
        if has_bias
        else None
    )

    # Input preparation, outside the timed call: the benchmark's
    # cudnn_attn_forward_native.
    results = torch.ops.aten._scaled_dot_product_cudnn_attention(
        query,
        key,
        value,
        attn_bias,
        compute_log_sumexp=True,
        dropout_p=_DROPOUT_P,
        is_causal=is_causal,
        return_debug_mask=False,
        scale=scale,
    )
    out, lse_4d, philox_seed, philox_offset = results[:4]
    return (
        grad_out,
        query,
        key,
        value,
        out,
        lse_4d.float(),
        philox_seed,
        philox_offset,
        attn_bias,
        None,
        None,
        seq_len,
        seq_len,
        _DROPOUT_P,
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
