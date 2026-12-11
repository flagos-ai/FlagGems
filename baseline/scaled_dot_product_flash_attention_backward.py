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

"""NVIDIA native baseline for `scaled_dot_product_flash_attention_backward`.

Mirrors benchmark/test_flash_attention_backward.py
(SdpFlashAttentionBackwardBenchmark):
    op_name  = "scaled_dot_product_flash_attention_backward"
    torch_op = _sdp_flash_attn_bwd_aten, a wrapper over
               torch.ops.aten._scaled_dot_product_flash_attention_backward
    dtypes   = float16, bfloat16
    cases    = (batch, num_heads, seq_len, head_size) x is_causal

The generated shell refused on "external import: import pytest", which the
benchmark uses to skip vendors and to parametrize is_causal.

is_causal comes from the parametrization, not from the shape list: the test's
own input_fn drops the fifth element of each entry and substitutes its own
value, so the grid is the deduplicated (batch, num_heads, seq_len, head_size)
set crossed with False and True.  A decode-shaped case (seq_len 1) with
is_causal is skipped, as the benchmark skips it -- causal masking of a single
query row is the unsafe case its _is_unsafe_decode_causal guards.

native() keeps the wrapper's parameter names, in order, because baseline.py can
match this call by name -- the benchmark's torch_op is a plain Python function.
The transpose the wrapper does for the vendors whose native SDPA is BHSD is not
done on NVIDIA, so the body here passes the tensors through.

The saved state comes from aten::_flash_attention_forward, run in build_inputs
and so outside the timed call.  Three details of its result travel into the
backward and are visible in the recorded call: logsumexp is cast to float32
even for a half input, `out` is produced in BHSD and handed over transposed to
BSHD and contiguous, and the philox seed and offset are the two entries of the
forward's rng_state.  cum_seq_q and cum_seq_k are None here, which is what the
dense (non-varlen) path passes.
"""

import json
import math

import torch

OP_NAME = "scaled_dot_product_flash_attention_backward"
IS_INPLACE = False
DTYPES = [torch.float16, torch.bfloat16]
SCHEMA = "aten::_scaled_dot_product_flash_attention_backward(Tensor grad_out, Tensor query, Tensor key, Tensor value, Tensor out, Tensor logsumexp, Tensor cum_seq_q, Tensor cum_seq_k, SymInt max_q, SymInt max_k, float dropout_p, bool is_causal, Tensor philox_seed, Tensor philox_offset, *, float? scale=None) -> (Tensor, Tensor, Tensor)"  # noqa: E501
NATIVE_UNAVAILABLE_REASON = None

_SAFE_HEAD_SIZES = (64, 128)
_DROPOUT_P = 0.0


def _shapes():
    """SdpFlashAttentionBackwardBenchmark.set_shapes, keeping only the part the
    test's input_fn reads: it replaces the entry's is_causal with its own."""
    shapes = []
    for head_size in _SAFE_HEAD_SIZES:
        shapes.append((4, 8, 1024, head_size))
    for batch, num_heads, seq_len in (
        (1, 1, 128),
        (2, 4, 256),
        (4, 8, 512),
        (2, 16, 512),
        (1, 32, 1024),
        (8, 8, 256),
        (1, 8, 2048),
    ):
        shapes.append((batch, num_heads, seq_len, 128))
    for num_heads in (8, 16, 32):
        shapes.append((1, num_heads, 1, 128))
        shapes.append((4, num_heads, 1, 128))
    for seq_len in (17, 65, 129, 513, 1025):
        shapes.append((2, 8, seq_len, 64))
    return list(dict.fromkeys(shapes))


def _is_unsafe_decode_causal(seq_len, is_causal):
    return seq_len == 1 and is_causal


_CASES = [
    (batch, num_heads, seq_len, head_size, is_causal)
    for batch, num_heads, seq_len, head_size in _shapes()
    for is_causal in (False, True)
    if not _is_unsafe_decode_causal(seq_len, is_causal)
]


def native():
    global NATIVE_UNAVAILABLE_REASON
    try:
        op = torch.ops.aten._scaled_dot_product_flash_attention_backward
    except (AttributeError, RuntimeError) as exc:
        NATIVE_UNAVAILABLE_REASON = str(exc)
        return None
    if not callable(op):
        return None

    def _sdp_flash_attn_bwd_aten(
        dOut_bshd,
        Q_bshd,
        K_bshd,
        V_bshd,
        out_bshd,
        lse,
        cum_seq_q,
        cum_seq_k,
        max_q,
        max_k,
        dropout_p,
        is_causal,
        philox_seed,
        philox_offset,
        scale=None,
    ):
        # On NVIDIA the wrapper passes the BSHD tensors straight through; the
        # transpose in the benchmark is for the BHSD-native vendors.
        return op(
            dOut_bshd,
            Q_bshd,
            K_bshd,
            V_bshd,
            out_bshd,
            lse,
            cum_seq_q,
            cum_seq_k,
            max_q,
            max_k,
            dropout_p,
            is_causal,
            philox_seed,
            philox_offset,
            scale=scale,
        )

    return _sdp_flash_attn_bwd_aten


def grid():
    return [{"case": list(case)} for case in _CASES]


def key_shape(binding):
    return json.dumps({"case": binding["case"]}, sort_keys=True)


def build_inputs(binding, dtype, device):
    batch, num_heads, seq_len, head_size, is_causal = binding["case"]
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

    # Input preparation, outside the timed call: the benchmark's
    # sdp_flash_attn_forward_native, which feeds the BSHD forward and hands
    # back a BHSD out, a float32 lse and the two philox entries.
    out, lse, philox_seed, philox_offset = _forward_state(
        query, key, value, is_causal, scale, seq_len
    )

    query_bshd = query.transpose(1, 2).contiguous()
    key_bshd = key.transpose(1, 2).contiguous()
    value_bshd = value.transpose(1, 2).contiguous()
    out_bshd = out.transpose(1, 2).contiguous()
    grad_out_bshd = grad_out.transpose(1, 2).contiguous()
    return (
        grad_out_bshd,
        query_bshd,
        key_bshd,
        value_bshd,
        out_bshd,
        lse,
        None,
        None,
        seq_len,
        seq_len,
        _DROPOUT_P,
        is_causal,
        philox_seed,
        philox_offset,
    ), {"scale": scale}


def _forward_state(query, key, value, is_causal, scale, seq_len):
    query_fa = query.transpose(1, 2).contiguous()
    key_fa = key.transpose(1, 2).contiguous()
    value_fa = value.transpose(1, 2).contiguous()
    output, lse, rng_state, _, _ = torch.ops.aten._flash_attention_forward(
        query_fa,
        key_fa,
        value_fa,
        None,
        None,
        seq_len,
        seq_len,
        _DROPOUT_P,
        is_causal,
        False,
        scale=scale,
    )
    out = output.transpose(1, 2).contiguous()
    return out, lse.float(), rng_state[0], rng_state[1]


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
