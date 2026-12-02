# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import logging
from typing import Optional

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils.fast_launcher import int_spec, launch_compiled_kernel
from flag_gems.utils.tile_solver import get_device_topology

logger = logging.getLogger(__name__)
_GET_DEVICE = getattr(torch._C, "_cuda_getDevice", torch.cuda.current_device)
_ROPE_META = {(w, 1): {"num_warps": w, "num_stages": 1} for w in (1, 2, 4, 8)}


# Why paired-element 2D head-grouped RoPE (`1 CTA per token` over `(c0, c1)` pairs):
#   1. Race-Free In-Place Execution (`inplace=True`): On Wave64 / multi-warp GPUs, splitting
#      a rotary pair `(x[d], x[d + D/2])` across distinct threads or warps that read and
#      write the same buffer causes read-after-write hazards. Loading `(q0, q1)` and `(k0, k1)`
#      together in the same thread and writing both rotated outputs eliminates data races.
#   2. L1/Register `cos`/`sin` Reuse: Loads `[1, PADDED_HALF_DIM]` `(cos, sin)` once per token
#      and broadcasts across `[BLOCK_H, PADDED_HALF_DIM]` Q and K head tiles in registers.
@triton.jit
def apply_rotary_pos_emb_kernel(
    oq_ptr,
    ok_ptr,
    q_ptr,
    k_ptr,
    cos_ptr,
    sin_ptr,
    pos_ptr,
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
    HALF_HEAD_DIM: tl.constexpr,
    PADDED_HALF_DIM: tl.constexpr,
    BLOCK_H: tl.constexpr,
    ROTARY_INTERLEAVED: tl.constexpr,
    HAS_POS_IDS: tl.constexpr,
    EVEN_D: tl.constexpr,
):
    """Race-free paired-element rotary embedding with 2D head-grouped cos/sin broadcast."""
    s_id = tl.program_id(0).to(tl.int64)
    pos_id = (
        tl.load(pos_ptr + s_id * p_stride_s).to(tl.int64)
        if HAS_POS_IDS
        else (s_id % seq_len)
    )

    d_offs = tl.arange(0, PADDED_HALF_DIM)
    d_mask = d_offs < HALF_HEAD_DIM
    cos_row, sin_row = cos_ptr + pos_id * cos_stride_s, sin_ptr + pos_id * sin_stride_s
    if EVEN_D:
        cos = tl.load(cos_row + d_offs).to(tl.float32)[None, :]
        sin = tl.load(sin_row + d_offs).to(tl.float32)[None, :]
    else:
        cos = tl.load(cos_row + d_offs, mask=d_mask, other=0.0).to(tl.float32)[None, :]
        sin = tl.load(sin_row + d_offs, mask=d_mask, other=0.0).to(tl.float32)[None, :]

    h_arange, d_row = tl.arange(0, BLOCK_H)[:, None], d_offs[None, :]
    # Pair indices: adjacent (2d, 2d+1) for interleaved RoPE, split halves (d, d+D/2) for NeoX.
    c0 = (2 * d_row) if ROTARY_INTERLEAVED else d_row
    c1 = (2 * d_row + 1) if ROTARY_INTERLEAVED else (d_row + HALF_HEAD_DIM)

    q_base, oq_base = q_ptr + s_id * q_stride_s, oq_ptr + s_id * oq_stride_s
    for h_base in range(0, NUM_Q_HEADS, BLOCK_H):
        h_offs = h_base + h_arange
        mask = (
            (h_offs < NUM_Q_HEADS)
            if EVEN_D
            else ((h_offs < NUM_Q_HEADS) & d_mask[None, :])
        )
        q0 = tl.load(
            q_base + h_offs * q_stride_h + c0 * q_stride_d, mask=mask, other=0.0
        ).to(tl.float32)
        q1 = tl.load(
            q_base + h_offs * q_stride_h + c1 * q_stride_d, mask=mask, other=0.0
        ).to(tl.float32)
        tl.store(
            oq_base + h_offs * oq_stride_h + c0 * oq_stride_d,
            (q0 * cos - q1 * sin).to(oq_ptr.dtype.element_ty),
            mask=mask,
        )
        tl.store(
            oq_base + h_offs * oq_stride_h + c1 * oq_stride_d,
            (q1 * cos + q0 * sin).to(oq_ptr.dtype.element_ty),
            mask=mask,
        )

    k_base, ok_base = k_ptr + s_id * k_stride_s, ok_ptr + s_id * ok_stride_s
    for h_base in range(0, NUM_K_HEADS, BLOCK_H):
        h_offs = h_base + h_arange
        mask = (
            (h_offs < NUM_K_HEADS)
            if EVEN_D
            else ((h_offs < NUM_K_HEADS) & d_mask[None, :])
        )
        k0 = tl.load(
            k_base + h_offs * k_stride_h + c0 * k_stride_d, mask=mask, other=0.0
        ).to(tl.float32)
        k1 = tl.load(
            k_base + h_offs * k_stride_h + c1 * k_stride_d, mask=mask, other=0.0
        ).to(tl.float32)
        tl.store(
            ok_base + h_offs * ok_stride_h + c0 * ok_stride_d,
            (k0 * cos - k1 * sin).to(ok_ptr.dtype.element_ty),
            mask=mask,
        )
        tl.store(
            ok_base + h_offs * ok_stride_h + c1 * ok_stride_d,
            (k1 * cos + k0 * sin).to(ok_ptr.dtype.element_ty),
            mask=mask,
        )


@triton.jit
def apply_rotary_pos_emb_inplace_kernel(
    q_ptr,
    k_ptr,
    cos_ptr,
    sin_ptr,
    pos_ptr,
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
    HALF_HEAD_DIM: tl.constexpr,
    PADDED_HALF_DIM: tl.constexpr,
    BLOCK_H: tl.constexpr,
    ROTARY_INTERLEAVED: tl.constexpr,
    HAS_POS_IDS: tl.constexpr,
    EVEN_D: tl.constexpr,
):
    """In-place rotary embedding wrapper forwarding `q_ptr`/`k_ptr` as both inputs and outputs."""
    apply_rotary_pos_emb_kernel(
        q_ptr,
        k_ptr,
        q_ptr,
        k_ptr,
        cos_ptr,
        sin_ptr,
        pos_ptr,
        q_stride_s,
        q_stride_h,
        q_stride_d,
        k_stride_s,
        k_stride_h,
        k_stride_d,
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
        NUM_Q_HEADS,
        NUM_K_HEADS,
        HALF_HEAD_DIM,
        PADDED_HALF_DIM,
        BLOCK_H,
        ROTARY_INTERLEAVED,
        HAS_POS_IDS,
        EVEN_D,
    )


def apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    position_ids: Optional[torch.IntTensor] = None,
    rotary_interleaved: bool = False,
    inplace: bool = False,
):
    """Apply rotary position embedding to `q` and `k` using a race-free paired-element kernel."""
    logger.debug("GEMS ROTARY_POS_EMBEDDING")
    assert (
        k.shape[-1] == q.shape[-1]
        and cos.shape[-1] == sin.shape[-1]
        and cos.shape[-1] * 2 == q.shape[-1]
    )
    assert cos.stride(-1) == 1 and sin.stride(-1) == 1 and q.shape[:-2] == k.shape[:-2]

    q_shape, k_shape = q.shape, k.shape
    has_pos = position_ids is not None
    if not has_pos:
        assert (
            len(q_shape) == 4
        ), f"q must have 4 dimensions if position_ids is not provided, got {q_shape}"
        seq_len, pos_1d, p_stride = int(q_shape[-3]), cos, 0
    else:
        assert position_ids.shape == q_shape[:-2]
        pos_1d = (
            position_ids.view(-1)
            if position_ids.is_contiguous()
            else position_ids.reshape(-1)
        )
        seq_len, p_stride = 1, int(pos_1d.stride(0))

    q_3d, k_3d = q.reshape(-1, q_shape[-2], q_shape[-1]), k.reshape(
        -1, k_shape[-2], k_shape[-1]
    )
    # If reshape materialized a copy on non-contiguous views, write into temporaries and copy back.
    if inplace and (q_3d.data_ptr() != q.data_ptr() or k_3d.data_ptr() != k.data_ptr()):
        oq_3d, ok_3d, copy_back = torch.empty_like(q_3d), torch.empty_like(k_3d), True
    elif inplace:
        oq_3d, ok_3d, copy_back = q_3d, k_3d, False
    else:
        oq_3d, ok_3d, copy_back = torch.empty_like(q_3d), torch.empty_like(k_3d), False

    n_tokens, q_heads, head_dim = q_3d.shape
    k_heads = k_3d.shape[1]
    if n_tokens == 0:
        return (q, k) if inplace else (oq_3d.view(q_shape), ok_3d.view(k_shape))

    half_head_dim = head_dim // 2
    padded_half_dim = max(triton.next_power_of_2(half_head_dim), 16)
    even_d = half_head_dim == padded_half_dim
    # Size head tile and warp count to hardware warp width so each CTA processes multiple heads.
    max_heads = max(q_heads, k_heads)
    block_h = (
        8
        if max_heads >= 8
        else (4 if max_heads >= 4 else max(triton.next_power_of_2(max_heads), 1))
    )
    num_warps = min(
        max((block_h * padded_half_dim) // get_device_topology().warp_size, 1), 8
    )

    qs0, qs1, qs2 = int(q_3d.stride(0)), int(q_3d.stride(1)), int(q_3d.stride(2))
    ks0, ks1, ks2 = int(k_3d.stride(0)), int(k_3d.stride(1)), int(k_3d.stride(2))
    oqs0, oqs1, oqs2 = int(oq_3d.stride(0)), int(oq_3d.stride(1)), int(oq_3d.stride(2))
    oks0, oks1, oks2 = int(ok_3d.stride(0)), int(ok_3d.stride(1)), int(ok_3d.stride(2))
    cs0, ss0, interleaved = (
        int(cos.stride(0)),
        int(sin.stride(0)),
        bool(rotary_interleaved),
    )

    dev_idx = q.device.index if q.device.index is not None else _GET_DEVICE()
    ptr_mask = (
        oq_3d.data_ptr()
        | ok_3d.data_ptr()
        | q_3d.data_ptr()
        | k_3d.data_ptr()
        | cos.data_ptr()
        | sin.data_ptr()
        | pos_1d.data_ptr()
    )
    spec_key = (
        "rope_paired_2d",
        dev_idx,
        q.dtype,
        cos.dtype,
        pos_1d.dtype,
        int_spec(qs0),
        int_spec(qs1),
        int_spec(qs2),
        int_spec(ks0),
        int_spec(ks1),
        int_spec(ks2),
        int_spec(oqs0),
        int_spec(oqs1),
        int_spec(oqs2),
        int_spec(oks0),
        int_spec(oks1),
        int_spec(oks2),
        int_spec(p_stride),
        int_spec(cs0),
        int_spec(ss0),
        int_spec(seq_len),
        q_heads,
        k_heads,
        half_head_dim,
        padded_half_dim,
        block_h,
        interleaved,
        has_pos,
        even_d,
        num_warps,
    )
    rt_args = (
        oq_3d,
        ok_3d,
        q_3d,
        k_3d,
        cos,
        sin,
        pos_1d,
        qs0,
        qs1,
        qs2,
        ks0,
        ks1,
        ks2,
        oqs0,
        oqs1,
        oqs2,
        oks0,
        oks1,
        oks2,
        p_stride,
        cs0,
        ss0,
        seq_len,
    )
    full_args = (
        *rt_args,
        q_heads,
        k_heads,
        half_head_dim,
        padded_half_dim,
        block_h,
        interleaved,
        has_pos,
        even_d,
    )
    if not launch_compiled_kernel(
        spec_key,
        n_tokens,
        dev_idx,
        (ptr_mask & 15) == 0,
        apply_rotary_pos_emb_kernel,
        rt_args,
        full_args,
        _ROPE_META[(num_warps, 1)],
        disallow_when_profiling=True,
    ):
        with torch_device_fn.device(q.device):
            apply_rotary_pos_emb_kernel[(n_tokens,)](
                *rt_args,
                NUM_Q_HEADS=q_heads,
                NUM_K_HEADS=k_heads,
                HALF_HEAD_DIM=half_head_dim,
                PADDED_HALF_DIM=padded_half_dim,
                BLOCK_H=block_h,
                ROTARY_INTERLEAVED=interleaved,
                HAS_POS_IDS=has_pos,
                EVEN_D=even_d,
                num_warps=num_warps,
                num_stages=1,
            )

    if copy_back:
        q.copy_(oq_3d.view(q_shape))
        k.copy_(ok_3d.view(k_shape))
        return q, k
    return (q, k) if inplace else (oq_3d.view(q_shape), ok_3d.view(k_shape))
