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
import time
from typing import Optional

import pytest
import torch

import flag_gems

from . import accuracy_utils as utils
from . import conftest as cfg

random.seed(time.time() // 100)


# Copied from transformers.models.llama.modeling_llama.rotate_half
# https://github.com/huggingface/transformers/blob/main/src/transformers/models/llama/modeling_llama.py
def rotate_half(x):
    """Rotates half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


# Copied from transformers.models.cohere.modeling_cohere.rotate_half
# https://github.com/huggingface/transformers/blob/main/src/transformers/models/cohere/modeling_cohere.py
def rotate_interleave(x):
    """Rotates interleave the hidden dims of the input."""
    x1 = x[..., ::2]
    x2 = x[..., 1::2]
    return torch.stack((-x2, x1), dim=-1).flatten(-2)


def _torch_apply_rotary_pos_emb(
    q,
    k,
    cos,
    sin,
    position_ids: Optional[torch.Tensor] = None,
    rotary_interleaved: bool = False,
):
    q = q.float()
    k = k.float()
    if position_ids is None:
        cos = cos[None, : q.size(-3), None, :]
        sin = sin[None, : q.size(-3), None, :]
    else:
        cos = cos[position_ids].unsqueeze(-2)  # [bs, seq_len, 1, dim/2]
        sin = sin[position_ids].unsqueeze(-2)  # [bs, seq_len, 1, dim/2]
    if rotary_interleaved:
        cos = torch.repeat_interleave(cos, 2, dim=-1)  # [bs, seq_len, 1, dim]
        sin = torch.repeat_interleave(sin, 2, dim=-1)  # [bs, seq_len, 1, dim]
        rotate_fn = rotate_interleave
    else:
        cos = torch.cat([cos, cos], dim=-1)  # [bs, seq_len, 1, dim]
        sin = torch.cat([sin, sin], dim=-1)  # [bs, seq_len, 1, dim]
        rotate_fn = rotate_half

    q_embed = (q * cos) + (rotate_fn(q) * sin)
    k_embed = (k * cos) + (rotate_fn(k) * sin)

    return q_embed, k_embed


def _get_rope_cos_sin(max_seq_len, dim, dtype, base=10000, device=flag_gems.device):
    inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float().to(device) / dim))
    t = torch.arange(max_seq_len, device=device, dtype=inv_freq.dtype)
    freqs = torch.outer(t, inv_freq)
    cos = freqs.cos().to(dtype)
    sin = freqs.sin().to(dtype)

    return cos, sin


@pytest.mark.apply_rotary_pos_emb
@pytest.mark.parametrize("batch_size", [2] if cfg.TO_CPU or cfg.QUICK_MODE else [4, 8])
@pytest.mark.parametrize(
    "max_seq_len", [16] if cfg.TO_CPU or cfg.QUICK_MODE else [512, 2048]
)
@pytest.mark.parametrize(
    "q_heads,k_heads",
    [(8, 1)] if cfg.QUICK_MODE else [(8, 1), (6, 2), (1, 1), (8, 8)],
)
@pytest.mark.parametrize(
    "head_dim", [8] if cfg.TO_CPU or cfg.QUICK_MODE else [64, 96, 128, 256]
)
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("rotary_interleaved", [True, False])
@pytest.mark.parametrize("has_pos_id", [True, False])
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
def test_apply_rotary_pos_emb(
    batch_size,
    max_seq_len,
    q_heads,
    k_heads,
    head_dim,
    dtype,
    has_pos_id,
    rotary_interleaved,
):
    seq_len = torch.randint(1, max_seq_len, (1,)).item()
    q = torch.randn(
        (batch_size, seq_len, q_heads, head_dim), dtype=dtype, device=flag_gems.device
    )
    k = torch.randn(
        (batch_size, seq_len, k_heads, head_dim), dtype=dtype, device=flag_gems.device
    )

    position_ids = torch.randint(
        0, max_seq_len, (batch_size, seq_len), device=flag_gems.device
    )
    cos, sin = _get_rope_cos_sin(max_seq_len, head_dim, dtype, device=flag_gems.device)

    ref_q = utils.to_reference(q, True)
    ref_k = utils.to_reference(k, True)
    ref_cos = utils.to_reference(cos, True)
    ref_sin = utils.to_reference(sin, True)
    ref_position_ids = utils.to_reference(position_ids)

    q_embed_ref, k_embed_ref = _torch_apply_rotary_pos_emb(
        q=ref_q,
        k=ref_k,
        cos=ref_cos,
        sin=ref_sin,
        position_ids=ref_position_ids if has_pos_id else None,
        rotary_interleaved=rotary_interleaved,
    )
    q_embed_out, k_embed_out = flag_gems.apply_rotary_pos_emb(
        q=q,
        k=k,
        cos=cos,
        sin=sin,
        position_ids=position_ids if has_pos_id else None,
        rotary_interleaved=rotary_interleaved,
    )

    utils.gems_assert_close(q_embed_out, q_embed_ref, dtype)
    utils.gems_assert_close(k_embed_out, k_embed_ref, dtype)


@pytest.mark.apply_rotary_pos_emb
@pytest.mark.skipif(
    flag_gems.vendor_name != "ascend",
    reason="pins the Ascend single-wave in-place launch path (#5624)",
)
def test_gems_rope_inplace_matches_out_of_place():
    """In-place must rotate exactly like out-of-place.

    On Ascend an in-place kernel launched with more programs than the number of
    AI cores runs in several program waves, and the later waves used to
    overwrite the rows the earlier waves were still writing, corrupting the
    first tile (issue #5624).
    """
    from flag_gems.modules.rotary_embedding import gems_rope_forward

    torch.manual_seed(42)
    batch, seq_len, heads, head_dim = 1, 129, 32, 128
    query = torch.randn(
        (batch, seq_len, heads, head_dim), dtype=torch.float32, device=flag_gems.device
    )
    key = torch.randn(
        (batch, seq_len, heads, head_dim), dtype=torch.float32, device=flag_gems.device
    )
    cos = torch.rand(
        seq_len, head_dim // 2, dtype=torch.float32, device=flag_gems.device
    )
    sin = torch.rand(
        seq_len, head_dim // 2, dtype=torch.float32, device=flag_gems.device
    )

    ref_q, ref_k = gems_rope_forward(
        query.clone(), key.clone(), cos, sin, inplace=False
    )
    q_in, k_in = query.clone(), key.clone()
    out_q, out_k = gems_rope_forward(q_in, k_in, cos, sin, inplace=True)

    # In-place must write through the caller's buffers ...
    assert out_q.data_ptr() == q_in.data_ptr()
    assert out_k.data_ptr() == k_in.data_ptr()
    # ... and produce the same numbers as the out-of-place path.
    ref_q = utils.to_reference(ref_q, True)
    ref_k = utils.to_reference(ref_k, True)
    utils.gems_assert_close(q_in, ref_q, torch.float32)
    utils.gems_assert_close(k_in, ref_k, torch.float32)


@pytest.mark.apply_rotary_pos_emb
@pytest.mark.parametrize("q_heads,k_heads", [(8, 1), (4, 4)])
@pytest.mark.parametrize("dtype", utils.FLOAT_DTYPES)
@pytest.mark.parametrize("rotary_interleaved", [True, False])
@pytest.mark.parametrize("has_pos_id", [True, False])
@pytest.mark.skipif(
    flag_gems.vendor_name == "tsingmicro", reason="Issue #4131: not working"
)
def test_gems_rope_forward_inplace_autograd(
    monkeypatch, q_heads, k_heads, dtype, rotary_interleaved, has_pos_id
):
    import flag_gems.modules.rotary_embedding as rope_module

    monkeypatch.setattr(rope_module, "use_c_extension", False)

    batch_size, seq_len, max_seq_len, head_dim = 2, 8, 16, 32
    q_leaf = torch.randn(
        (batch_size, seq_len, q_heads, head_dim),
        dtype=dtype,
        device=flag_gems.device,
        requires_grad=True,
    )
    k_leaf = torch.randn(
        (batch_size, seq_len, k_heads, head_dim),
        dtype=dtype,
        device=flag_gems.device,
        requires_grad=True,
    )
    position_ids = (
        torch.randint(0, max_seq_len, (batch_size, seq_len), device=flag_gems.device)
        if has_pos_id
        else None
    )
    cos, sin = _get_rope_cos_sin(max_seq_len, head_dim, dtype, device=flag_gems.device)
    grad_q = torch.randn_like(q_leaf)
    grad_k = torch.randn_like(k_leaf)

    ref_q = utils.to_reference(q_leaf.detach(), True).requires_grad_(True)
    ref_k = utils.to_reference(k_leaf.detach(), True).requires_grad_(True)
    ref_cos = utils.to_reference(cos, True)
    ref_sin = utils.to_reference(sin, True)
    ref_pos = utils.to_reference(position_ids) if position_ids is not None else None

    q_ref, k_ref = _torch_apply_rotary_pos_emb(
        ref_q, ref_k, ref_cos, ref_sin, ref_pos, rotary_interleaved
    )
    torch.autograd.backward(
        (q_ref, k_ref),
        (
            utils.to_reference(grad_q).to(q_ref.dtype),
            utils.to_reference(grad_k).to(k_ref.dtype),
        ),
    )

    q_in = q_leaf.clone()
    k_in = k_leaf.clone()
    q_out, k_out = rope_module.gems_rope_forward(
        q_in,
        k_in,
        cos,
        sin,
        position_ids=position_ids,
        rotary_interleaved=rotary_interleaved,
        inplace=True,
    )
    assert q_out is q_in and k_out is k_in
    torch.autograd.backward((q_out, k_out), (grad_q, grad_k))

    utils.gems_assert_close(q_out, q_ref, dtype)
    utils.gems_assert_close(k_out, k_ref, dtype)
    utils.gems_assert_close(q_leaf.grad, ref_q.grad, dtype)
    utils.gems_assert_close(k_leaf.grad, ref_k.grad, dtype)
