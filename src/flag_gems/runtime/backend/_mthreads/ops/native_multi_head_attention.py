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
import math
import warnings

import torch
import triton
import triton.language as tl
from torch import Tensor

from flag_gems.ops._native_multi_head_attention import (
    _mha_attention_kernel,
    _mha_attention_materialized_kernel,
    _mha_average_weights_kernel,
    _next_power_of_2,
    _out_projection_kernel,
    _qkv_projection_kernel,
)
from flag_gems.runtime import torch_device_fn

logger = logging.getLogger(__name__)


@triton.jit
def _transpose_weight_kernel(
    W,
    WT,
    R,
    C,
    BLOCK_R: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid_r = tl.program_id(0)
    pid_c = tl.program_id(1)
    rr = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
    cc = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = (rr[:, None] < R) & (cc[None, :] < C)
    x = tl.load(W + rr[:, None] * C + cc[None, :], mask=mask, other=0.0)
    y = tl.trans(x)
    out_mask = (cc[:, None] < C) & (rr[None, :] < R)
    tl.store(WT + cc[:, None] * R + rr[None, :], y, mask=out_mask)


@triton.jit
def _qkv_fused_gemm_kernel(
    A0,
    A1,
    A2,
    WT,
    Bias,
    Out,
    M,
    D,
    R,
    SELF_ATTENTION: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    n0 = pid_n * BLOCK_N
    group = n0 // D
    if SELF_ATTENTION:
        inp = A0
    else:
        if group == 0:
            inp = A0
        elif group == 1:
            inp = A1
        else:
            inp = A2
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = (n0 - group * D) + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, D, BLOCK_K):
        kk = k0 + offs_k
        a = tl.load(
            inp + offs_m[:, None] * D + kk[None, :],
            mask=(offs_m[:, None] < M) & (kk[None, :] < D),
            other=0.0,
        )
        b = tl.load(
            WT + kk[:, None] * R + (group * D + offs_n)[None, :],
            mask=(kk[:, None] < D) & (offs_n[None, :] < D),
            other=0.0,
        )
        acc += tl.dot(a, b, allow_tf32=False)
    bias = tl.load(Bias + group * D + offs_n, mask=offs_n < D, other=0.0)
    acc += bias[None, :]
    out_ptrs = Out + group * (M * D) + offs_m[:, None] * D + offs_n[None, :]
    tl.store(
        out_ptrs,
        acc,
        mask=(offs_m[:, None] < M) & (offs_n[None, :] < D),
    )


@triton.jit
def _out_gemm_kernel(
    A,
    WT,
    Bias,
    Out,
    M,
    D,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rk = tl.arange(0, BLOCK_K)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, D, BLOCK_K):
        kk = k0 + rk
        a = tl.load(
            A + rm[:, None] * D + kk[None, :],
            mask=(rm[:, None] < M) & (kk[None, :] < D),
            other=0.0,
        )
        b = tl.load(
            WT + kk[:, None] * D + rn[None, :],
            mask=(kk[:, None] < D) & (rn[None, :] < D),
            other=0.0,
        )
        acc += tl.dot(a, b, allow_tf32=False)
    bias = tl.load(Bias + rn, mask=rn < D, other=0.0)
    acc += bias[None, :]
    tl.store(
        Out + rm[:, None] * D + rn[None, :],
        acc,
        mask=(rm[:, None] < M) & (rn[None, :] < D),
    )


@triton.jit
def _mha_attention_scores_kernel(
    Q,
    K,
    V,
    Mask,
    Scores,
    Out,
    Mbuf,
    Lbuf,
    scale,
    T,
    D,
    DH,
    NH,
    HAS_MASK: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_bh = tl.program_id(0)
    pid_m = tl.program_id(1)
    b = pid_bh // NH
    h = pid_bh % NH
    head_offset = h * DH

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, BLOCK_D)
    q_mask = (offs_m[:, None] < T) & (offs_d[None, :] < DH)
    q_ptrs = Q + b * (T * D) + offs_m[:, None] * D + head_offset + offs_d[None, :]
    q = tl.load(q_ptrs, mask=q_mask, other=0.0)

    m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, BLOCK_D], dtype=tl.float32)

    for start_n in range(0, T, BLOCK_N):
        n_offsets = start_n + offs_n
        k_ptrs = (
            K + b * (T * D) + n_offsets[None, :] * D + head_offset + offs_d[:, None]
        )
        k_mask = (n_offsets[None, :] < T) & (offs_d[:, None] < DH)
        k = tl.load(k_ptrs, mask=k_mask, other=0.0)

        v_ptrs = (
            V + b * (T * D) + n_offsets[:, None] * D + head_offset + offs_d[None, :]
        )
        v_mask = (n_offsets[:, None] < T) & (offs_d[None, :] < DH)
        v = tl.load(v_ptrs, mask=v_mask, other=0.0)

        qk = tl.dot(q, k, allow_tf32=False) * scale
        if HAS_MASK:
            mask_ptrs = (
                Mask + pid_bh * (T * T) + offs_m[:, None] * T + n_offsets[None, :]
            )
            mask_vals = tl.load(
                mask_ptrs,
                mask=(offs_m[:, None] < T) & (n_offsets[None, :] < T),
                other=0,
            )
            qk = tl.where(mask_vals == 1, float("-inf"), qk)
        qk = tl.where(n_offsets[None, :] < T, qk, float("-inf"))

        s_ptrs = Scores + pid_bh * (T * T) + offs_m[:, None] * T + n_offsets[None, :]
        tl.store(
            s_ptrs,
            qk,
            mask=(offs_m[:, None] < T) & (n_offsets[None, :] < T),
        )

        m_ij = tl.maximum(m_i, tl.max(qk, 1))
        p = tl.where(qk == float("-inf"), 0.0, tl.exp(qk - m_ij[:, None]))
        correction = tl.where(m_i == float("-inf"), 0.0, tl.exp(m_i - m_ij))
        l_i = l_i * correction + tl.sum(p, 1)
        acc = acc * correction[:, None] + tl.dot(p, v, allow_tf32=False)
        m_i = m_ij

    acc = acc / l_i[:, None]
    o_ptrs = Out + b * (T * D) + offs_m[:, None] * D + head_offset + offs_d[None, :]
    tl.store(o_ptrs, acc.to(Out.dtype.element_ty), mask=q_mask)

    row_mask = offs_m < T
    ml_offsets = pid_bh * T + offs_m
    tl.store(Mbuf + ml_offsets, m_i, mask=row_mask)
    tl.store(Lbuf + ml_offsets, l_i, mask=row_mask)


@triton.jit
def _mha_normalize_scores_kernel(
    Scores,
    Mbuf,
    Lbuf,
    T,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_bh = tl.program_id(2)
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (offs_m[:, None] < T) & (offs_n[None, :] < T)
    m = tl.load(Mbuf + pid_bh * T + offs_m, mask=offs_m < T, other=0.0)
    sum_l = tl.load(Lbuf + pid_bh * T + offs_m, mask=offs_m < T, other=1.0)
    s_ptrs = Scores + pid_bh * (T * T) + offs_m[:, None] * T + offs_n[None, :]
    s = tl.load(s_ptrs, mask=mask, other=float("-inf"))
    p = tl.where(
        s == float("-inf"),
        0.0,
        tl.exp2((s - m[:, None]) * 1.4426950408889634) / sum_l[:, None],
    )
    tl.store(s_ptrs, p, mask=mask)


@triton.jit
def _mha_average_from_scores_kernel(
    Scores,
    Mbuf,
    Lbuf,
    Out,
    NH: tl.constexpr,
    T,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    b = tl.program_id(2)
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (offs_m[:, None] < T) & (offs_n[None, :] < T)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for h in range(NH):
        bh = b * NH + h
        m = tl.load(Mbuf + bh * T + offs_m, mask=offs_m < T, other=0.0)
        sum_l = tl.load(Lbuf + bh * T + offs_m, mask=offs_m < T, other=1.0)
        s = tl.load(
            Scores + bh * (T * T) + offs_m[:, None] * T + offs_n[None, :],
            mask=mask,
            other=float("-inf"),
        )
        p = tl.where(
            s == float("-inf"),
            0.0,
            tl.exp2((s - m[:, None]) * 1.4426950408889634) / sum_l[:, None],
        )
        acc += p
    acc = acc * (1.0 / NH)
    tl.store(
        Out + b * (T * T) + offs_m[:, None] * T + offs_n[None, :],
        acc,
        mask=mask,
    )


def _qkv_projection_config(M: int, D: int, dtype: torch.dtype):
    if dtype in (torch.float16, torch.bfloat16):
        if M <= 256:
            return 16, 16, 32, 2, None
        return 32, 64, 64, 8, None
    if M <= 256:
        return 16, 16, 64, 4, None
    if M <= 1024:
        return 64, 32, 32, 8, None
    return 64, 16, 32, 4, None


def _out_projection_config(M: int, D: int, dtype: torch.dtype):
    if dtype in (torch.float16, torch.bfloat16):
        if M <= 256:
            return 16, 16, 32, 2, None
        return 32, 64, 64, 8, None
    if M <= 256:
        return 16, 16, 64, 4, None
    if M <= 1024:
        return 16, 16, 32, 4, None
    return 32, 16, 32, 2, None


def _materialized_attention_config(dtype: torch.dtype, T: int, head_dim: int):
    if dtype in (torch.float16, torch.bfloat16):
        # Smaller BLOCK_M keeps the PV dot on the musa_wmma path instead of
        # falling back to scalar fp32 FMA when num_warps is high.
        return 32, 4, True
    return 16, 8, True


def _streaming_attention_config(
    dtype: torch.dtype, D: int, head_dim: int, need_weights: bool
):
    if dtype == torch.float32 and need_weights:
        if D <= 64:
            return 32, 32, 4
        return 32, 16, 2
    return 64, 64, 4


def _launch_config(bm: int, bn: int, bk: int, num_warps: int, num_stages):
    kwargs = {
        "BLOCK_M": bm,
        "BLOCK_N": bn,
        "BLOCK_K": bk,
        "num_warps": num_warps,
    }
    if num_stages is not None:
        kwargs["num_stages"] = num_stages
    return kwargs


def native_multi_head_attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    embed_dim: int,
    num_head: int,
    qkv_weight: Tensor,
    qkv_bias: Tensor,
    proj_weight: Tensor,
    proj_bias: Tensor,
    mask: Tensor = None,
    need_weights: bool = True,
    average_attn_weights: bool = True,
    mask_type=None,
):
    logger.debug("GEMS_MTHREADS NATIVE_MULTI_HEAD_ATTENTION")

    B, T, D = query.shape
    head_dim = D // num_head

    if query.numel() == 0:
        out = torch.empty_like(query)
        if need_weights:
            weights = torch.empty((B, T, T), dtype=query.dtype, device=query.device)
        else:
            weights = None
        return out, weights

    scale = 1.0 / math.sqrt(head_dim)

    M = B * T
    BLOCK_D = max(16, _next_power_of_2(head_dim))
    is_self_attention = query is key and key is value
    use_fast_fp32_proj = query.dtype == torch.float32 and M >= 2048 and D % 32 == 0

    if use_fast_fp32_proj:
        qkv_w_contig = qkv_weight.contiguous()
        qkv_wt = torch.empty((D, 3 * D), dtype=query.dtype, device=query.device)
        qkv_out = torch.empty((3 * M, D), dtype=query.dtype, device=query.device)
        with torch_device_fn.device(query.device):
            _transpose_weight_kernel[(triton.cdiv(3 * D, 32), triton.cdiv(D, 32))](
                qkv_w_contig,
                qkv_wt,
                3 * D,
                D,
                BLOCK_R=32,
                BLOCK_C=32,
                num_warps=4,
            )
            _qkv_fused_gemm_kernel[(triton.cdiv(M, 64), (3 * D) // 32)](
                query,
                key,
                value,
                qkv_wt,
                qkv_bias,
                qkv_out,
                M,
                D,
                3 * D,
                SELF_ATTENTION=is_self_attention,
                BLOCK_M=64,
                BLOCK_N=32,
                BLOCK_K=32,
                num_warps=4,
            )
    else:
        qkv_out = torch.empty((3 * M, D), dtype=query.dtype, device=query.device)
        qkv_bm, qkv_bn, qkv_bk, qkv_warps, qkv_stages = _qkv_projection_config(
            M, D, query.dtype
        )
        grid = (triton.cdiv(M, qkv_bm), triton.cdiv(D, qkv_bn), 3)
        with torch_device_fn.device(query.device):
            _qkv_projection_kernel[grid](
                query,
                key,
                value,
                qkv_weight.contiguous(),
                qkv_bias,
                qkv_out,
                M,
                D,
                SELF_ATTENTION=is_self_attention,
                **_launch_config(qkv_bm, qkv_bn, qkv_bk, qkv_warps, qkv_stages),
            )
    q = qkv_out[0:M].view(B, T, D)
    k = qkv_out[M : 2 * M].view(B, T, D)
    v = qkv_out[2 * M : 3 * M].view(B, T, D)

    has_mask = mask is not None
    if has_mask:
        if mask_type == 0:
            mask4d = mask.unsqueeze(0).unsqueeze(0)
        elif mask_type == 1:
            mask4d = mask.unsqueeze(1).unsqueeze(1)
        else:
            mask4d = mask
            if mask4d.dim() == 2:
                mask4d = mask4d.unsqueeze(0).unsqueeze(0)
            elif mask4d.dim() == 3:
                mask4d = mask4d.unsqueeze(0)
        mask_bool = (
            mask4d.expand(B, num_head, T, T)
            .contiguous()
            .to(torch.bool)
            .reshape(B * num_head, T, T)
        )
        mask_int8 = mask_bool.to(torch.int8)
    else:
        mask_int8 = q

    out = torch.empty((B, T, D), dtype=query.dtype, device=query.device)
    if need_weights:
        weights = torch.empty(
            (B * num_head, T, T), dtype=query.dtype, device=query.device
        )
    else:
        weights = torch.empty((1,), dtype=query.dtype, device=query.device)

    if query.dtype in (torch.float16, torch.bfloat16):
        use_materialized_kernel = need_weights and T <= 256 and head_dim <= 64
    else:
        use_materialized_kernel = need_weights and T <= 128 and head_dim <= 64

    use_custom_fp32_streaming = (
        query.dtype == torch.float32
        and need_weights
        and not use_materialized_kernel
        and head_dim <= 64
    )
    m_buf = None
    l_buf = None

    with torch_device_fn.device(query.device):
        if use_materialized_kernel:
            attn_bm, attn_warps, transpose_k = _materialized_attention_config(
                query.dtype, T, head_dim
            )
            attn_bn = max(16, _next_power_of_2(T))
            grid = (B * num_head, triton.cdiv(T, attn_bm))
            _mha_attention_materialized_kernel[grid](
                q,
                k,
                v,
                mask_int8,
                out,
                weights,
                scale,
                T,
                D,
                head_dim,
                num_head,
                HAS_MASK=has_mask,
                TRANSPOSE_K=transpose_k,
                BLOCK_M=attn_bm,
                BLOCK_N=attn_bn,
                BLOCK_D=BLOCK_D,
                num_warps=attn_warps,
            )
        elif use_custom_fp32_streaming:
            attn_bm, attn_bn, attn_warps = _streaming_attention_config(
                query.dtype, D, head_dim, need_weights
            )
            m_buf = torch.empty(
                (B * num_head, T), dtype=torch.float32, device=query.device
            )
            l_buf = torch.empty(
                (B * num_head, T), dtype=torch.float32, device=query.device
            )
            grid = (B * num_head, triton.cdiv(T, attn_bm))
            _mha_attention_scores_kernel[grid](
                q,
                k,
                v,
                mask_int8,
                weights,
                out,
                m_buf,
                l_buf,
                scale,
                T,
                D,
                head_dim,
                num_head,
                HAS_MASK=has_mask,
                BLOCK_M=attn_bm,
                BLOCK_N=attn_bn,
                BLOCK_D=BLOCK_D,
                num_warps=attn_warps,
            )
        else:
            attn_bm, attn_bn, attn_warps = _streaming_attention_config(
                query.dtype, D, head_dim, need_weights
            )
            grid = (B * num_head, triton.cdiv(T, attn_bm))
            _mha_attention_kernel[grid](
                q,
                k,
                v,
                mask_int8,
                out,
                weights,
                scale,
                T,
                D,
                head_dim,
                num_head,
                NEED_WEIGHTS=need_weights,
                HAS_MASK=has_mask,
                BLOCK_M=attn_bm,
                BLOCK_N=attn_bn,
                BLOCK_D=BLOCK_D,
                num_warps=attn_warps,
            )

    proj_out = torch.empty((M, D), dtype=query.dtype, device=query.device)
    if use_fast_fp32_proj:
        proj_w_contig = proj_weight.contiguous()
        proj_wt = torch.empty((D, D), dtype=query.dtype, device=query.device)
        with torch_device_fn.device(query.device):
            _transpose_weight_kernel[(triton.cdiv(D, 32), triton.cdiv(D, 32))](
                proj_w_contig,
                proj_wt,
                D,
                D,
                BLOCK_R=32,
                BLOCK_C=32,
                num_warps=4,
            )
            _out_gemm_kernel[(triton.cdiv(M, 64), D // 32)](
                out,
                proj_wt,
                proj_bias,
                proj_out,
                M,
                D,
                BLOCK_M=64,
                BLOCK_N=32,
                BLOCK_K=32,
                num_warps=4,
            )
    else:
        out_bm, out_bn, out_bk, out_warps, out_stages = _out_projection_config(
            M, D, query.dtype
        )
        grid = (triton.cdiv(M, out_bm), triton.cdiv(D, out_bn))
        with torch_device_fn.device(query.device):
            _out_projection_kernel[grid](
                out,
                proj_weight.contiguous(),
                proj_bias,
                proj_out,
                M,
                D,
                **_launch_config(out_bm, out_bn, out_bk, out_warps, out_stages),
            )
    out = proj_out.view(B, T, D)

    if need_weights:
        if use_custom_fp32_streaming:
            if average_attn_weights:
                avg_weights = torch.empty(
                    (B, T, T), dtype=query.dtype, device=query.device
                )
                grid = (
                    triton.cdiv(T, 16),
                    triton.cdiv(T, 64),
                    B,
                )
                with torch_device_fn.device(query.device):
                    _mha_average_from_scores_kernel[grid](
                        weights,
                        m_buf,
                        l_buf,
                        avg_weights,
                        NH=num_head,
                        T=T,
                        BLOCK_M=16,
                        BLOCK_N=64,
                        num_warps=4,
                    )
                return out, avg_weights
            else:
                grid = (
                    triton.cdiv(T, 16),
                    triton.cdiv(T, 64),
                    B * num_head,
                )
                with torch_device_fn.device(query.device):
                    _mha_normalize_scores_kernel[grid](
                        weights,
                        m_buf,
                        l_buf,
                        T,
                        BLOCK_M=16,
                        BLOCK_N=64,
                        num_warps=4,
                    )
                return out, weights.reshape(B, num_head, T, T)
        if average_attn_weights:
            avg_weights = torch.empty((B, T, T), dtype=query.dtype, device=query.device)
            AVG_BLOCK_M = 16
            AVG_BLOCK_N = 64
            grid = (B, triton.cdiv(T, AVG_BLOCK_M) * triton.cdiv(T, AVG_BLOCK_N))
            with torch_device_fn.device(query.device):
                _mha_average_weights_kernel[grid](
                    weights,
                    avg_weights,
                    num_head,
                    T,
                    BLOCK_M=AVG_BLOCK_M,
                    BLOCK_N=AVG_BLOCK_N,
                    num_warps=4,
                )
            return out, avg_weights
        else:
            weights = weights.reshape(B, num_head, T, T)
            return out, weights
    else:
        return out, None


def _native_multi_head_attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    embed_dim: int,
    num_head: int,
    qkv_weight: Tensor,
    qkv_bias: Tensor,
    proj_weight: Tensor,
    proj_bias: Tensor,
    mask: Tensor = None,
    need_weights: bool = True,
    average_attn_weights: bool = True,
    mask_type=None,
):
    warnings.warn(
        "_native_multi_head_attention is deprecated "
        "and will be removed in a future release; "
        "use native_multi_head_attention instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return native_multi_head_attention(
        query,
        key,
        value,
        embed_dim,
        num_head,
        qkv_weight,
        qkv_bias,
        proj_weight,
        proj_bias,
        mask,
        need_weights,
        average_attn_weights,
        mask_type,
    )
