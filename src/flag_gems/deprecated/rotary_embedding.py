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

import logging
from typing import Optional

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)


@libentry()
@triton.jit
def apply_rotary_pos_emb_kernel(
    oq_ptr,
    ok_ptr,
    q_ptr,  # (n_tokens, q_heads, head_dim)
    k_ptr,  # (n_tokens, k_heads, head_dim)
    cos_ptr,  # (max_seq_len, dim // 2)
    sin_ptr,  # (max_seq_len, dim // 2)
    pos_ptr,  # (n_tokens, )
    q_stride_s,
    q_stride_h,
    q_stride_d,
    k_stride_s,
    k_stride_h,
    k_stride_d,
    oq_stride_s,
    oq_stride_h,
    oq_stride_d,
    ok_stride_s,
    ok_stride_h,
    ok_stride_d,
    p_stride_s,
    cos_stride_s,
    sin_stride_s,
    seq_len,
    NUM_Q_HEADS: tl.constexpr,
    NUM_K_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    PADDED_HEAD_DIM: tl.constexpr,
    ROTARY_INTERLEAVED: tl.constexpr,
    MAX_POSITION_EMBEDDINGS: tl.constexpr,
):
    s_id = tl.program_id(0).to(tl.int64)

    if pos_ptr is None:
        pos_id = s_id % seq_len
    else:
        pos_ptr += s_id * p_stride_s
        pos_id = tl.load(pos_ptr)
    cos_ptr += pos_id * cos_stride_s
    sin_ptr += pos_id * sin_stride_s

    # note: set TRITON_DEBUG=1 to enable this check
    tl.device_assert(pos_id < MAX_POSITION_EMBEDDINGS, "position id out of bound")

    ordered_block = tl.arange(0, PADDED_HEAD_DIM)
    mask = ordered_block < HEAD_DIM
    if ROTARY_INTERLEAVED:
        odd_mask = ordered_block % 2 == 0
        rotated_block = tl.where(odd_mask, ordered_block + 1, ordered_block - 1)
        sin_cos_block = ordered_block // 2
        cos = tl.load(cos_ptr + sin_cos_block, mask=mask, other=0.0).to(tl.float32)
        sin = tl.load(sin_ptr + sin_cos_block, mask=mask, other=0.0).to(tl.float32)
        sin = tl.where(odd_mask, -sin, sin)
    else:
        rotated_block = (ordered_block + HEAD_DIM // 2) % HEAD_DIM
        sin_cos_block = ordered_block % (HEAD_DIM // 2)
        cos = tl.load(cos_ptr + sin_cos_block, mask=mask, other=0.0).to(tl.float32)
        sin = tl.load(sin_ptr + sin_cos_block, mask=mask, other=0.0).to(tl.float32)
        sin = tl.where(rotated_block < HEAD_DIM // 2, sin, -sin)

    oq_ptr += s_id * oq_stride_s
    q_ptr += s_id * q_stride_s

    for off_h in range(0, NUM_Q_HEADS):
        ordered_cols = off_h * q_stride_h + (ordered_block * q_stride_d)
        rotated_cols = off_h * q_stride_h + (rotated_block * q_stride_d)
        output_offs = off_h * oq_stride_h + (ordered_block * oq_stride_d)

        q = tl.load(q_ptr + ordered_cols, mask=mask, other=0.0)
        rotated_q = tl.load(q_ptr + rotated_cols, mask=mask, other=0.0)
        y = q * cos + rotated_q * sin
        tl.store(oq_ptr + output_offs, y, mask=mask)

    ok_ptr += s_id * ok_stride_s
    k_ptr += s_id * k_stride_s

    for off_h in range(0, NUM_K_HEADS):
        ordered_cols = off_h * k_stride_h + (ordered_block * k_stride_d)
        rotated_cols = off_h * k_stride_h + (rotated_block * k_stride_d)
        output_offs = off_h * ok_stride_h + (ordered_block * ok_stride_d)

        k = tl.load(k_ptr + ordered_cols, mask=mask, other=0.0)
        rotated_k = tl.load(k_ptr + rotated_cols, mask=mask, other=0.0)
        y = k * cos + rotated_k * sin
        tl.store(ok_ptr + output_offs, y, mask=mask)


@libentry()
@triton.jit
def apply_rotary_pos_emb_inplace_kernel(
    q_ptr,  # (n_tokens, q_heads, head_dim)
    k_ptr,  # (n_tokens, k_heads, head_dim)
    cos_ptr,  # (max_seq_len, dim // 2)
    sin_ptr,  # (max_seq_len, dim // 2)
    pos_ptr,  # (n_tokens, )
    q_stride_s,
    q_stride_h,
    q_stride_d,
    k_stride_s,
    k_stride_h,
    k_stride_d,
    p_stride_s,
    cos_stride_s,
    sin_stride_s,
    seq_len,
    NUM_Q_HEADS: tl.constexpr,
    NUM_K_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    PADDED_HEAD_DIM: tl.constexpr,
    ROTARY_INTERLEAVED: tl.constexpr,
    MAX_POSITION_EMBEDDINGS: tl.constexpr,
):
    s_id = tl.program_id(0).to(tl.int64)

    if pos_ptr is None:
        pos_id = s_id % seq_len
    else:
        pos_ptr += s_id * p_stride_s
        pos_id = tl.load(pos_ptr)
    cos_ptr += pos_id * cos_stride_s
    sin_ptr += pos_id * sin_stride_s

    # note: set TRITON_DEBUG=1 to enable this check
    tl.device_assert(pos_id < MAX_POSITION_EMBEDDINGS, "position id out of bound")

    max_block_heads: tl.constexpr = min(8, max(1, 1024 // PADDED_HEAD_DIM))
    block_q_heads: tl.constexpr = min(
        triton.next_power_of_2(NUM_Q_HEADS), max_block_heads
    )
    block_k_heads: tl.constexpr = min(
        triton.next_power_of_2(NUM_K_HEADS), max_block_heads
    )
    pair = tl.arange(0, PADDED_HEAD_DIM // 2)
    pair_mask = pair < HEAD_DIM // 2
    cos = tl.load(cos_ptr + pair, mask=pair_mask, other=0.0).to(tl.float32)
    sin = tl.load(sin_ptr + pair, mask=pair_mask, other=0.0).to(tl.float32)

    q_ptr += s_id * q_stride_s
    for off_h in range(0, NUM_Q_HEADS, block_q_heads):
        heads = off_h + tl.arange(0, block_q_heads)
        head_offsets = heads[:, None] * q_stride_h
        if ROTARY_INTERLEAVED and max(NUM_Q_HEADS, NUM_K_HEADS) > 1:
            cols = tl.arange(0, PADDED_HEAD_DIM)
            offsets = head_offsets + cols[None, :] * q_stride_d
            mask = (heads[:, None] < NUM_Q_HEADS) & (cols[None, :] < HEAD_DIM)
            values = tl.load(q_ptr + offsets, mask=mask, other=0.0)
            q0, q1 = tl.split(values.reshape((block_q_heads, PADDED_HEAD_DIM // 2, 2)))
            y0 = q0 * cos[None, :] - q1 * sin[None, :]
            y1 = q1 * cos[None, :] + q0 * sin[None, :]
            output = tl.interleave(y0, y1)
            tl.store(q_ptr + offsets, output, mask=mask)
        else:
            if ROTARY_INTERLEAVED:
                ordered = 2 * pair
                pair_delta = q_stride_d
            else:
                ordered = pair
                pair_delta = (HEAD_DIM // 2) * q_stride_d
            offsets = head_offsets + ordered[None, :] * q_stride_d
            mask = (heads[:, None] < NUM_Q_HEADS) & pair_mask[None, :]
            q0 = tl.load(q_ptr + offsets, mask=mask, other=0.0)
            q1 = tl.load(q_ptr + offsets + pair_delta, mask=mask, other=0.0)
            y0 = q0 * cos[None, :] - q1 * sin[None, :]
            y1 = q1 * cos[None, :] + q0 * sin[None, :]
            tl.store(q_ptr + offsets, y0, mask=mask)
            tl.store(q_ptr + offsets + pair_delta, y1, mask=mask)

    k_ptr += s_id * k_stride_s
    for off_h in range(0, NUM_K_HEADS, block_k_heads):
        heads = off_h + tl.arange(0, block_k_heads)
        head_offsets = heads[:, None] * k_stride_h
        if ROTARY_INTERLEAVED and max(NUM_Q_HEADS, NUM_K_HEADS) > 1:
            cols = tl.arange(0, PADDED_HEAD_DIM)
            offsets = head_offsets + cols[None, :] * k_stride_d
            mask = (heads[:, None] < NUM_K_HEADS) & (cols[None, :] < HEAD_DIM)
            values = tl.load(k_ptr + offsets, mask=mask, other=0.0)
            k0, k1 = tl.split(values.reshape((block_k_heads, PADDED_HEAD_DIM // 2, 2)))
            y0 = k0 * cos[None, :] - k1 * sin[None, :]
            y1 = k1 * cos[None, :] + k0 * sin[None, :]
            output = tl.interleave(y0, y1)
            tl.store(k_ptr + offsets, output, mask=mask)
        else:
            if ROTARY_INTERLEAVED:
                ordered = 2 * pair
                pair_delta = k_stride_d
            else:
                ordered = pair
                pair_delta = (HEAD_DIM // 2) * k_stride_d
            offsets = head_offsets + ordered[None, :] * k_stride_d
            mask = (heads[:, None] < NUM_K_HEADS) & pair_mask[None, :]
            k0 = tl.load(k_ptr + offsets, mask=mask, other=0.0)
            k1 = tl.load(k_ptr + offsets + pair_delta, mask=mask, other=0.0)
            y0 = k0 * cos[None, :] - k1 * sin[None, :]
            y1 = k1 * cos[None, :] + k0 * sin[None, :]
            tl.store(k_ptr + offsets, y0, mask=mask)
            tl.store(k_ptr + offsets + pair_delta, y1, mask=mask)


@triton.jit(
    do_not_specialize=[
        "n_tokens",
        "q_stride_s",
        "k_stride_s",
        "oq_stride_s",
        "ok_stride_s",
        "p_stride_s",
        "cos_stride_s",
        "sin_stride_s",
    ]
)
def _rotary_neox_inplace_fast_kernel(
    oq_ptr,
    ok_ptr,
    q_ptr,
    k_ptr,
    cos_ptr,
    sin_ptr,
    pos_ptr,
    n_tokens,
    q_stride_s,
    q_stride_h: tl.constexpr,
    k_stride_s,
    k_stride_h: tl.constexpr,
    oq_stride_s,
    oq_stride_h: tl.constexpr,
    ok_stride_s,
    ok_stride_h: tl.constexpr,
    p_stride_s,
    cos_stride_s,
    sin_stride_s,
    NUM_Q_HEADS: tl.constexpr,
    NUM_K_HEADS: tl.constexpr,
    HALF_DIM: tl.constexpr,
    PADDED_HALF_DIM: tl.constexpr,
    HEADS_PER_CTA: tl.constexpr,
):
    t_id = tl.program_id(0).to(tl.int64)
    h_grp = tl.program_id(1)

    pos_id = tl.load(pos_ptr + t_id * p_stride_s).to(tl.int64)
    d_offs = tl.arange(0, PADDED_HALF_DIM)
    EVEN_D: tl.constexpr = HALF_DIM == PADDED_HALF_DIM

    if EVEN_D:
        cos = tl.load(cos_ptr + pos_id * cos_stride_s + d_offs).to(tl.float32)[None, :]
        sin = tl.load(sin_ptr + pos_id * sin_stride_s + d_offs).to(tl.float32)[None, :]
    else:
        d_mask = d_offs < HALF_DIM
        cos = tl.load(
            cos_ptr + pos_id * cos_stride_s + d_offs, mask=d_mask, other=0.0
        ).to(tl.float32)[None, :]
        sin = tl.load(
            sin_ptr + pos_id * sin_stride_s + d_offs, mask=d_mask, other=0.0
        ).to(tl.float32)[None, :]

    h_offs = h_grp * HEADS_PER_CTA + tl.arange(0, HEADS_PER_CTA)
    q_mask_h = h_offs < NUM_Q_HEADS
    if h_grp * HEADS_PER_CTA < NUM_Q_HEADS:
        q_base = q_ptr + t_id * q_stride_s + h_offs[:, None] * q_stride_h
        oq_base = oq_ptr + t_id * oq_stride_s + h_offs[:, None] * oq_stride_h
        if EVEN_D:
            q1 = tl.load(
                q_base + d_offs[None, :], mask=q_mask_h[:, None], other=0.0
            ).to(tl.float32)
            q2 = tl.load(
                q_base + HALF_DIM + d_offs[None, :], mask=q_mask_h[:, None], other=0.0
            ).to(tl.float32)
            tl.store(
                oq_base + d_offs[None, :],
                (q1 * cos - q2 * sin).to(oq_ptr.dtype.element_ty),
                mask=q_mask_h[:, None],
            )
            tl.store(
                oq_base + HALF_DIM + d_offs[None, :],
                (q2 * cos + q1 * sin).to(oq_ptr.dtype.element_ty),
                mask=q_mask_h[:, None],
            )
        else:
            qm = q_mask_h[:, None] & (d_offs[None, :] < HALF_DIM)
            q1 = tl.load(q_base + d_offs[None, :], mask=qm, other=0.0).to(tl.float32)
            q2 = tl.load(q_base + HALF_DIM + d_offs[None, :], mask=qm, other=0.0).to(
                tl.float32
            )
            tl.store(
                oq_base + d_offs[None, :],
                (q1 * cos - q2 * sin).to(oq_ptr.dtype.element_ty),
                mask=qm,
            )
            tl.store(
                oq_base + HALF_DIM + d_offs[None, :],
                (q2 * cos + q1 * sin).to(oq_ptr.dtype.element_ty),
                mask=qm,
            )

    k_idx = h_offs - NUM_Q_HEADS
    k_mask_h = (k_idx >= 0) & (k_idx < NUM_K_HEADS)
    if (h_grp + 1) * HEADS_PER_CTA > NUM_Q_HEADS:
        safe_k_idx = tl.where(k_mask_h, k_idx, 0)
        k_base = k_ptr + t_id * k_stride_s + safe_k_idx[:, None] * k_stride_h
        ok_base = ok_ptr + t_id * ok_stride_s + safe_k_idx[:, None] * ok_stride_h
        if EVEN_D:
            k1 = tl.load(
                k_base + d_offs[None, :], mask=k_mask_h[:, None], other=0.0
            ).to(tl.float32)
            k2 = tl.load(
                k_base + HALF_DIM + d_offs[None, :], mask=k_mask_h[:, None], other=0.0
            ).to(tl.float32)
            tl.store(
                ok_base + d_offs[None, :],
                (k1 * cos - k2 * sin).to(ok_ptr.dtype.element_ty),
                mask=k_mask_h[:, None],
            )
            tl.store(
                ok_base + HALF_DIM + d_offs[None, :],
                (k2 * cos + k1 * sin).to(ok_ptr.dtype.element_ty),
                mask=k_mask_h[:, None],
            )
        else:
            km = k_mask_h[:, None] & (d_offs[None, :] < HALF_DIM)
            k1 = tl.load(k_base + d_offs[None, :], mask=km, other=0.0).to(tl.float32)
            k2 = tl.load(k_base + HALF_DIM + d_offs[None, :], mask=km, other=0.0).to(
                tl.float32
            )
            tl.store(
                ok_base + d_offs[None, :],
                (k1 * cos - k2 * sin).to(ok_ptr.dtype.element_ty),
                mask=km,
            )
            tl.store(
                ok_base + HALF_DIM + d_offs[None, :],
                (k2 * cos + k1 * sin).to(ok_ptr.dtype.element_ty),
                mask=km,
            )


@torch.library.custom_op("flag_gems::_rotary_neox_fast_op", mutates_args=())
def _rotary_neox_fast_op(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    position_ids: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    n_tokens, q_heads, head_dim = q.shape
    k_heads = k.shape[1]
    oq = torch.empty((n_tokens, q_heads, head_dim), device=q.device, dtype=q.dtype)
    ok = torch.empty((n_tokens, k_heads, head_dim), device=k.device, dtype=k.dtype)
    if n_tokens == 0:
        return oq, ok
    half_dim = head_dim // 2
    padded_half_dim = max(triton.next_power_of_2(half_dim), 16)
    heads_per_cta = 4
    num_warps = 2 if padded_half_dim * heads_per_cta <= 256 else 4
    grid = (n_tokens, triton.cdiv(q_heads + k_heads, heads_per_cta))
    with torch_device_fn.device(q.device):
        _rotary_neox_inplace_fast_kernel[grid](
            oq,
            ok,
            q,
            k,
            cos,
            sin,
            position_ids,
            n_tokens,
            q.stride(0),
            q.stride(1),
            k.stride(0),
            k.stride(1),
            oq.stride(0),
            oq.stride(1),
            ok.stride(0),
            ok.stride(1),
            position_ids.stride(0),
            cos.stride(0),
            sin.stride(0),
            NUM_Q_HEADS=q_heads,
            NUM_K_HEADS=k_heads,
            HALF_DIM=half_dim,
            PADDED_HALF_DIM=padded_half_dim,
            HEADS_PER_CTA=heads_per_cta,
            num_warps=num_warps,
        )
    return oq, ok


@_rotary_neox_fast_op.register_fake
def _(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    position_ids: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    n_tokens, q_heads, head_dim = q.shape
    k_heads = k.shape[1]
    return (
        q.new_empty((n_tokens, q_heads, head_dim)),
        k.new_empty((n_tokens, k_heads, head_dim)),
    )


def apply_rotary_pos_emb(
    q,
    k,
    cos,
    sin,
    position_ids: Optional[torch.IntTensor] = None,
    rotary_interleaved: bool = False,
    inplace: bool = False,
):
    """
    Apply rotary position embedding to q and k

    Args:
        q: (*, q_heads, head_dim)
        k: (*, k_heads, head_dim)
        cos: (max_seq_len, head_dim // 2)
        sin: (max_seq_len, head_dim // 2)
        position_ids: (*, ), optional, position ids for each token
        rotary_interleaved: whether the head_dim is rotated in an interleaved way

    Returns:
        q_embed: (*, q_heads, head_dim)
        k_embed: (*, k_heads, head_dim)
    """
    if not torch.compiler.is_compiling():
        logger.debug("GEMS ROTARY_POS_EMBEDDING")
    assert (
        k.shape[-1] == q.shape[-1]
    ), f"q and k must have the same last dimension, got {q.shape} and {k.shape}"
    assert (
        cos.shape[-1] == sin.shape[-1]
    ), f"cos and sin must have the same last dimension, got {cos.shape} and {sin.shape}"
    assert (
        cos.shape[-1] * 2 == q.shape[-1]
    ), f"cos/sin dim must be half of q/k dim, got {cos.shape} and {q.shape}"
    assert cos.stride(-1) == 1, "cos must be contiguous at the last dimension"
    assert sin.stride(-1) == 1, "sin must be contiguous at the last dimension"

    q_shape = q.shape
    k_shape = k.shape

    assert (
        q.shape[:-2] == k.shape[:-2]
    ), f"q and k must have the same length, got {q.shape[:-2]} and {k.shape[:-2]}"
    if position_ids is None:
        assert (
            len(q.shape) == 4
        ), f"q must have 4 dimensions if position_ids is not provided, got {q.shape}"
        seq_len = q.shape[-3]
    else:
        assert (
            position_ids.shape == q.shape[:-2]
        ), f"position_ids must have the same length as q, got {position_ids.shape} and {q.shape[:-2]}"

        position_ids = position_ids.view(-1)
        seq_len = None

    q = q.view(-1, q.shape[-2], q.shape[-1])
    k = k.view(-1, k.shape[-2], k.shape[-1])

    n_tokens, q_heads, head_dim = q.shape

    # The block size must be the next power of two, sometimes we need to pad it.
    padded_head_dim = max(triton.next_power_of_2(head_dim), 16)

    if inplace:
        k_heads = k.shape[-2]
        if (
            not rotary_interleaved
            and position_ids is not None
            and q.stride(-1) == 1
            and k.stride(-1) == 1
            and head_dim % 2 == 0
            and q.dtype in (torch.float16, torch.bfloat16, torch.float32)
            and k.dtype == q.dtype
        ):
            if not torch.compiler.is_compiling() and n_tokens == 0:
                return q.view(q_shape), k.view(k_shape)
            if torch.compiler.is_compiling() and not torch.is_grad_enabled():
                oq, ok = _rotary_neox_fast_op(q, k, cos, sin, position_ids)
                return oq.view(q_shape), ok.view(k_shape)
            half_dim = head_dim // 2
            padded_half_dim = max(triton.next_power_of_2(half_dim), 16)
            total_heads = q_heads + k_heads
            heads_per_cta = 4
            num_warps = 2 if padded_half_dim * heads_per_cta <= 256 else 4
            grid = (n_tokens, triton.cdiv(total_heads, heads_per_cta))
            with torch_device_fn.device(q.device):
                _rotary_neox_inplace_fast_kernel[grid](
                    q,
                    k,
                    q,
                    k,
                    cos,
                    sin,
                    position_ids,
                    n_tokens,
                    q.stride(0),
                    q.stride(1),
                    k.stride(0),
                    k.stride(1),
                    q.stride(0),
                    q.stride(1),
                    k.stride(0),
                    k.stride(1),
                    position_ids.stride(0),
                    cos.stride(0),
                    sin.stride(0),
                    NUM_Q_HEADS=q_heads,
                    NUM_K_HEADS=k_heads,
                    HALF_DIM=half_dim,
                    PADDED_HALF_DIM=padded_half_dim,
                    HEADS_PER_CTA=heads_per_cta,
                    num_warps=num_warps,
                )
            return q.view(q_shape), k.view(k_shape)

        grid = (n_tokens,)
        with torch_device_fn.device(q.device):
            apply_rotary_pos_emb_inplace_kernel[grid](
                q,
                k,
                cos,
                sin,
                position_ids,
                q.stride(0),
                q.stride(1),
                q.stride(2),
                k.stride(0),
                k.stride(1),
                k.stride(2),
                position_ids.stride(0) if position_ids is not None else 0,
                cos.stride(0),
                sin.stride(0),
                seq_len,
                q.shape[-2],
                k.shape[-2],
                head_dim,
                padded_head_dim,
                rotary_interleaved,
                MAX_POSITION_EMBEDDINGS=cos.shape[0],
            )
        return q.view(q_shape), k.view(k_shape)
    else:
        q_embed = torch.empty_like(q)
        k_embed = torch.empty_like(k)

        grid = (n_tokens,)
        with torch_device_fn.device(q_embed.device):
            apply_rotary_pos_emb_kernel[grid](
                q_embed,
                k_embed,
                q,
                k,
                cos,
                sin,
                position_ids,
                q.stride(0),
                q.stride(1),
                q.stride(2),
                k.stride(0),
                k.stride(1),
                k.stride(2),
                q_embed.stride(0),
                q_embed.stride(1),
                q_embed.stride(2),
                k_embed.stride(0),
                k_embed.stride(1),
                k_embed.stride(2),
                position_ids.stride(0) if position_ids is not None else 0,
                cos.stride(0),
                sin.stride(0),
                seq_len,
                q.shape[-2],
                k.shape[-2],
                head_dim,
                padded_head_dim,
                rotary_interleaved,
                MAX_POSITION_EMBEDDINGS=cos.shape[0],
            )
        q_embed = q_embed.view(q_shape)
        k_embed = k_embed.view(k_shape)
        return q_embed, k_embed
