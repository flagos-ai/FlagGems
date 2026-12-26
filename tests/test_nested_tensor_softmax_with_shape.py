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

from itertools import accumulate

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils

# (B, H, T_max, seq_lens)
# seq_lens[b] <= T_max encodes the per-batch sequence length.
CONFIGS = [
    (2, 2, 8, [3, 8]),
    (3, 1, 13, [1, 7, 13]),
    (4, 2, 24, [4, 12, 20, 24]),
]


def _reference(attn, seq_lens):
    """Manual reference: masked softmax over the last dim using seq_lens."""
    B, T_max, H, _ = attn.shape
    out = torch.zeros_like(attn)
    for b in range(B):
        T = int(seq_lens[b])
        if T <= 0:
            continue
        out[b, :T, :, :T] = torch.softmax(attn[b, :T, :, :T], dim=-1)
    return out


@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("B, H, T_max, seq_lens", CONFIGS)
@pytest.mark.nested_tensor_softmax_with_shape
def test_nested_tensor_softmax_with_shape(dtype, B, H, T_max, seq_lens):
    # self: nested tensor [B, T_i, H, T_max] holding per-head attention scores.
    self_components = [
        torch.randn(seq_lens[b], H, T_max, dtype=dtype, device=flag_gems.device)
        for b in range(B)
    ]
    self_nt = torch.nested.nested_tensor(
        self_components, layout=torch.jagged, device=flag_gems.device
    )

    # query: nested tensor [B, T_i, E] whose ragged dim encodes the seq lengths.
    E = 4
    query_components = [
        torch.randn(seq_lens[b], E, dtype=dtype, device=flag_gems.device)
        for b in range(B)
    ]
    query_nt = torch.nested.nested_tensor(
        query_components, layout=torch.jagged, device=flag_gems.device
    )

    ref_padded = utils.to_reference(self_nt.to_padded_tensor(0.0))
    ref_out = _reference(ref_padded, seq_lens)
    res_out = flag_gems._nested_tensor_softmax_with_shape(self_nt, query_nt)

    utils.gems_assert_close(res_out, ref_out, dtype)


# Full-length case has no masking to exercise; it validates the unmasked path
# across the same dtype set as the masked case.
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.nested_tensor_softmax_with_shape
def test_nested_tensor_softmax_with_shape_full_length(dtype):
    # All sequences have length T_max: no masking should occur.
    B, H, T_max = 2, 2, 16
    seq_lens = [T_max, T_max]

    self_components = [
        torch.randn(seq_lens[b], H, T_max, dtype=dtype, device=flag_gems.device)
        for b in range(B)
    ]
    self_nt = torch.nested.nested_tensor(
        self_components, layout=torch.jagged, device=flag_gems.device
    )
    query_components = [
        torch.randn(seq_lens[b], 4, dtype=dtype, device=flag_gems.device)
        for b in range(B)
    ]
    query_nt = torch.nested.nested_tensor(
        query_components, layout=torch.jagged, device=flag_gems.device
    )

    ref_padded = utils.to_reference(self_nt.to_padded_tensor(0.0))
    ref_out = _reference(ref_padded, seq_lens)
    res_out = flag_gems._nested_tensor_softmax_with_shape(self_nt, query_nt)

    utils.gems_assert_close(res_out, ref_out, dtype)


def _jagged_inputs(scores, seq_lens, cache_lengths=True):
    offsets = torch.tensor([0, *accumulate(seq_lens)], device=scores.device)
    lengths = (
        dict(min_seqlen=min(seq_lens, default=0), max_seqlen=max(seq_lens, default=0))
        if cache_lengths
        else {}
    )
    query = scores.new_zeros((scores.shape[0], 4))
    return (
        torch.nested.nested_tensor_from_jagged(scores, offsets, **lengths),
        torch.nested.nested_tensor_from_jagged(query, offsets, **lengths),
    )


@pytest.mark.nested_tensor_softmax_with_shape
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("t_max", [1, 7, 128, 4096, 4097, 8192, 8200])
def test_nested_tensor_softmax_with_shape_block_boundaries(dtype, t_max):
    scores = torch.zeros((t_max, 1, t_max), dtype=dtype, device=flag_gems.device)
    scores[..., -1] = 10.0
    if t_max > 4096:
        # The first tile may be all -inf while a later tile is still valid.
        scores[0, :, :4096] = -torch.inf
    if t_max > 1:
        scores[-1].fill_(-torch.inf)

    res = flag_gems._nested_tensor_softmax_with_shape(*_jagged_inputs(scores, [t_max]))
    # Compare in row chunks to keep temporary allocations bounded for large T.
    for out_chunk, scores_chunk in zip(res[0].split(512), scores.split(512)):
        ref = torch.softmax(utils.to_reference(scores_chunk), dim=-1)
        utils.gems_assert_close(out_chunk, ref, dtype, equal_nan=True)


@pytest.mark.nested_tensor_softmax_with_shape
def test_nested_tensor_softmax_with_shape_writes_jagged_padding():
    seq_lens = [3, 4097, 5000]
    t_max = max(seq_lens)
    scores = torch.zeros(
        (sum(seq_lens), 1, t_max), dtype=torch.float16, device=flag_gems.device
    )
    for logits, seq_len in zip(scores.split(seq_lens), seq_lens):
        logits[..., seq_len - 1] = 10.0
        logits[..., seq_len:] = 123.0
    inputs = _jagged_inputs(scores, seq_lens)

    # Prime the allocator for both the padded input and the output allocation.
    shape = (len(seq_lens), t_max, 1, t_max)
    poison_input = scores.new_full(shape, 777.0)
    poison_output = scores.new_full(shape, 777.0)
    del poison_input, poison_output

    res = flag_gems._nested_tensor_softmax_with_shape(*inputs)
    for batch, (logits, seq_len) in enumerate(zip(scores.split(seq_lens), seq_lens)):
        assert torch.count_nonzero(res[batch, seq_len:]).item() == 0
        assert torch.count_nonzero(res[batch, :seq_len, :, seq_len:]).item() == 0
        for out_chunk, scores_chunk in zip(
            res[batch, :seq_len, :, :seq_len].split(512),
            logits[..., :seq_len].split(512),
        ):
            ref = torch.softmax(utils.to_reference(scores_chunk), dim=-1)
            utils.gems_assert_close(out_chunk, ref, scores.dtype)


@pytest.mark.nested_tensor_softmax_with_shape
@pytest.mark.parametrize("batch_size", [0, 2])
def test_nested_tensor_softmax_with_shape_empty(batch_size):
    scores = torch.empty((0, 1, 0), device=flag_gems.device)
    res = flag_gems._nested_tensor_softmax_with_shape(
        *_jagged_inputs(scores, [0] * batch_size)
    )
    assert res.shape == (batch_size, 0, 1, 0)


@pytest.mark.nested_tensor_softmax_with_shape
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
def test_nested_tensor_softmax_with_shape_empty_sequence(dtype):
    # CPU ATen takes [B, H, T, T] scores and strided nested query metadata.
    seq_lens = [0, 1, 7]
    scores = torch.randn((sum(seq_lens), 1, 7), dtype=dtype, device=flag_gems.device)
    scores[0].fill_(-torch.inf)
    attn, query = _jagged_inputs(scores, seq_lens)
    query_cpu = torch.nested.nested_tensor(
        [torch.zeros(t, 4, dtype=dtype) for t in seq_lens], layout=torch.strided
    )
    ref = torch.ops.aten._nested_tensor_softmax_with_shape(
        attn.to_padded_tensor(0.0).cpu().transpose(1, 2), query_cpu
    ).transpose(1, 2)
    res = flag_gems._nested_tensor_softmax_with_shape(attn, query)
    utils.gems_assert_close(res.cpu(), ref, dtype, equal_nan=True)


@pytest.mark.nested_tensor_softmax_with_shape
def test_nested_tensor_softmax_with_shape_uncached_max_length():
    # to_padded_tensor may use a larger row dimension without cached lengths.
    seq_lens = [1, 3]
    scores = torch.randn((4, 1, 3), device=flag_gems.device)
    attn, query = _jagged_inputs(scores, seq_lens, cache_lengths=False)
    ref = _reference(utils.to_reference(attn.to_padded_tensor(0.0)), seq_lens)
    res = flag_gems._nested_tensor_softmax_with_shape(attn, query)
    utils.gems_assert_close(res, ref, scores.dtype)
