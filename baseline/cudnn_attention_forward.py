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


"""NVIDIA native baseline for `cudnn_attention_forward`.

Mirrors benchmark/test_cudnn_attention_forward.py
(CudnnAttentionForwardBenchmark):
    op_name  = "cudnn_attention_forward"
    torch_op = _cudnn_attn_fwd_aten, a wrapper over
               torch.ops.aten._cudnn_attention_forward
    dtypes   = float16, bfloat16
    cases    = (batch, num_heads, seq_len, head_size, is_causal, has_bias)

The generated shell refused on "repository/external import: from
flag_gems.utils.random_utils import set_philox_state".  That call only pins the
philox counter so the dropout mask is reproducible, and this benchmark always
passes dropout_p=0.0, so nothing in the measured call depends on it; it is
dropped here rather than reproduced.

set_shapes is a grid, not a parametrization: is_causal and has_bias are the
last two entries of each case.  Two of its loops both produce
(2, 16, 2048, 128, False, False) and (4, 16, 1024, 128, False, False), so the
list is deduplicated -- two identical records would make every match ambiguous.

Everything stays BHSD; cuDNN takes that layout directly.  has_bias adds a
(batch, heads, seq, seq) additive mask scaled by 0.1, so it is in the key.
cum_seq_q and cum_seq_k are None, the dense (non-varlen) path, and
compute_logsumexp is always True.
"""

import json
import math

import torch

OP_NAME = "cudnn_attention_forward"
IS_INPLACE = False
DTYPES = [torch.float16, torch.bfloat16]
NATIVE_UNAVAILABLE_REASON = None

_SAFE_HEAD_SIZES = (64, 128)
_DROPOUT_P = 0.0
_BIAS_SCALE = 0.1
_COMPUTE_LOGSUMEXP = True
_RETURN_DEBUG_MASK = False


def _cases():
    """CudnnAttentionForwardBenchmark.set_shapes, deduplicated."""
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
    shapes.append((1, 8, 4096, 128, False, True))
    shapes.append((2, 16, 4096, 128, False, False))
    shapes.append((4, 16, 4096, 128, False, False))
    return list(dict.fromkeys(shapes))


def _is_unsafe_decode_causal(seq_len, is_causal):
    return seq_len == 1 and is_causal


_CASES = [case for case in _cases() if not _is_unsafe_decode_causal(case[2], case[4])]


def native():
    global NATIVE_UNAVAILABLE_REASON
    try:
        op = torch.ops.aten._cudnn_attention_forward
    except (AttributeError, RuntimeError) as exc:
        NATIVE_UNAVAILABLE_REASON = str(exc)
        return None
    if not callable(op):
        return None

    def _cudnn_attn_fwd_aten(
        Q,
        K,
        V,
        attn_bias,
        cum_seq_q,
        cum_seq_k,
        max_q,
        max_k,
        compute_logsumexp,
        dropout_p,
        is_causal,
        return_debug_mask,
        scale=None,
    ):
        return op(
            Q,
            K,
            V,
            attn_bias,
            cum_seq_q,
            cum_seq_k,
            max_q,
            max_k,
            compute_logsumexp,
            dropout_p,
            is_causal,
            return_debug_mask,
            scale=scale,
        )

    return _cudnn_attn_fwd_aten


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
    attn_bias = (
        torch.randn(batch, num_heads, seq_len, seq_len, dtype=dtype, device=device)
        * _BIAS_SCALE
        if has_bias
        else None
    )
    return (
        query,
        key,
        value,
        attn_bias,
        None,
        None,
        seq_len,
        seq_len,
        _COMPUTE_LOGSUMEXP,
        _DROPOUT_P,
        is_causal,
        _RETURN_DEBUG_MASK,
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
