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

"""NVIDIA native baseline for `flash_attention_backward`.

Mirrors benchmark/test_flash_attention_backward.py
(FlashAttentionBackwardBenchmark):
    op_name  = "flash_attention_backward"
    torch_op = torch.ops.aten._flash_attention_backward.default
    dtypes   = float16, bfloat16
    cases    = (batch, num_heads, q_seq_len, kv_seq_len, head_size, is_causal)

The generated shell refused on "external import: import pytest" -- the
benchmark imports it to skip vendors and to parametrize.  The four
parametrizations (head_size 64/128 x causal False/True) each filter the shape
list down to their own pair and run under one op_name, so the grid here is the
whole list.

The list is deduplicated, which the benchmark does not need to do and this
module does: (2, 16, 2048, 2048, 128, False) is produced by four of its loops.
Two identical records would make every match ambiguous, and baseline.py then
reports no baseline at all.

Q, K and V are BSHD -- (batch, seq, heads, dim) -- which is the layout this
operator takes on NVIDIA; the benchmark only transposes for the vendors whose
native SDPA is BHSD.  They are drawn with uniform_(-0.05, 0.05), as the
benchmark draws them, because flash attention's own softmax is what the
magnitude has to stay inside.

out, logsumexp and the philox state can only come from the forward, so
aten::_flash_attention_forward runs in build_inputs and stays outside the timed
call.  Its rng_state and its unused output are passed through as philox_seed and
philox_offset, which is what the benchmark passes and what the forward returns
in those positions.

dropout_p is 0.0 throughout, so the philox state is never consumed and the
flag_gems seeding the benchmark does before building its inputs has nothing to
reproduce here.  scale travels as a keyword, as the operator's signature puts
it after the positional list.
"""

import json
import math

import torch

OP_NAME = "flash_attention_backward"
IS_INPLACE = False
DTYPES = [torch.float16, torch.bfloat16]
SCHEMA = "aten::_flash_attention_backward(Tensor grad_out, Tensor query, Tensor key, Tensor value, Tensor out, Tensor logsumexp, Tensor cum_seq_q, Tensor cum_seq_k, SymInt max_q, SymInt max_k, float dropout_p, bool is_causal, Tensor philox_seed, Tensor philox_offset, *, float? scale=None, SymInt? window_size_left=None, SymInt? window_size_right=None) -> (Tensor, Tensor, Tensor)"  # noqa: E501
NATIVE_UNAVAILABLE_REASON = None

_HEAD_SIZES = (64, 128)
_DROPOUT_P = 0.0


def _cases():
    """FlashAttentionBackwardBenchmark.set_shapes, before its own filter.

    Each parametrization keeps the entries whose (head_size, is_causal) match
    its own, so the union over the four of them is this whole list.
    """
    shapes = []
    for head_size in _HEAD_SIZES:
        for is_causal in (False, True):
            shapes.append((4, 16, 1024, 1024, head_size, is_causal))
            shapes.append((2, 16, 2048, 2048, head_size, is_causal))
    for seq_len in (1024, 2048, 4096, 8192):
        shapes.append((2, 16, seq_len, seq_len, 128, False))
        shapes.append((2, 16, seq_len, seq_len, 128, True))
    for num_heads in (8, 16, 32, 64):
        shapes.append((2, num_heads, 2048, 2048, 128, False))
        shapes.append((2, num_heads, 2048, 2048, 128, True))
    for batch in (1, 2, 4, 8):
        shapes.append((batch, 16, 2048, 2048, 128, False))
    shapes.append((1, 8, 4096, 4096, 128, False))
    shapes.append((1, 8, 4096, 4096, 128, True))
    shapes.append((2, 16, 4096, 4096, 128, False))
    shapes.append((2, 16, 4096, 4096, 128, True))
    shapes.append((4, 16, 4096, 4096, 128, False))
    shapes.append((4, 16, 4096, 4096, 128, True))
    shapes.append((1, 32, 4096, 4096, 128, False))
    shapes.append((2, 32, 2048, 2048, 64, False))
    # Several loops produce the same entry; one record per workload.
    return list(dict.fromkeys(shapes))


_CASES = _cases()


def native():
    global NATIVE_UNAVAILABLE_REASON
    try:
        op = torch.ops.aten._flash_attention_backward.default
    except (AttributeError, RuntimeError) as exc:
        NATIVE_UNAVAILABLE_REASON = str(exc)
        return None
    return op if callable(op) else None


def grid():
    return [{"case": list(case)} for case in _CASES]


def key_shape(binding):
    return json.dumps({"case": binding["case"]}, sort_keys=True)


def build_inputs(binding, dtype, device):
    (
        batch,
        num_heads,
        q_seq_len,
        kv_seq_len,
        head_size,
        is_causal,
    ) = binding["case"]
    scale = 1.0 / math.sqrt(head_size)

    query = torch.empty(
        batch, q_seq_len, num_heads, head_size, dtype=dtype, device=device
    ).uniform_(-0.05, 0.05)
    key = torch.empty(
        batch, kv_seq_len, num_heads, head_size, dtype=dtype, device=device
    ).uniform_(-0.05, 0.05)
    value = torch.empty(
        batch, kv_seq_len, num_heads, head_size, dtype=dtype, device=device
    ).uniform_(-0.05, 0.05)
    grad_out = torch.randn(
        batch, q_seq_len, num_heads, head_size, dtype=dtype, device=device
    )
    # Input preparation: the saved forward state this operator needs.
    out, logsumexp, rng_state, unused, _ = torch.ops.aten._flash_attention_forward(
        query,
        key,
        value,
        None,
        None,
        q_seq_len,
        kv_seq_len,
        _DROPOUT_P,
        is_causal,
        False,
        scale=scale,
    )
    return (
        grad_out,
        query,
        key,
        value,
        out,
        logsumexp,
        None,
        None,
        q_seq_len,
        kv_seq_len,
        _DROPOUT_P,
        is_causal,
        rng_state,
        unused,
    ), {"scale": scale}


def config(binding, dtype):
    """Rebuild the consumer-side view of this very call.

    The operator is C-implemented, so the benchmark side records the args/kwargs
    envelope and this has to be the envelope too.
    """
    from _common import describe as describe_call

    args, kwargs = build_inputs(binding, dtype, "cuda")
    return {"inputs": describe_call(args, kwargs)}
