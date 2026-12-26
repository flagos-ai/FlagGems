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
"""Kunlunxin flash-attention backward.

The generic fused backward kernels do not fit the native 64-event pipeline
budget.  The aligned dense 16-bit shapes (the benchmark family) therefore
precompute the two unscaled attention products in FP32 with the Gems bmm
kernel (16-bit operand bandwidth, FP32 output) and run two small elementwise +
dot kernels that consume the saved ``out``/``logsumexp`` state.  General
shapes (GQA, local windows, varlen, arbitrary head dimensions/tails, empty
inputs) use a straightforward FP32 composition over the saved state so every
accepted input keeps exact contract and accuracy.
"""

import logging

import torch
import triton
import triton.language as tl

import flag_gems

logger = logging.getLogger(__name__)

_LOG2E = 1.4426950408889634
_FAST_BLOCK = 128


@triton.jit
def _fa_bwd_dq_kernel(
    S,
    DP,
    K,
    LSE,
    DELTA,
    DQ,
    MASK,
    SQ,
    H: tl.constexpr,
    D: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    scale_l2,
    scale,
    CAUSAL: tl.constexpr,
):
    bh = tl.program_id(0)
    pid = tl.program_id(1)
    b = bh // H
    h = bh % H
    rows = pid * BM + tl.arange(0, BM)
    d = tl.arange(0, D)
    lse = tl.load(LSE + bh * SQ + rows) * 1.4426950408889634
    delta = tl.load(DELTA + bh * SQ + rows)
    dq = tl.zeros((BM, D), dtype=tl.float32)
    qoff = (bh * SQ + rows[:, None]) * SQ
    c = tl.arange(0, BN)
    if CAUSAL:
        n_end = (pid + 1) * BM
    else:
        n_end = SQ
    for n in range(0, n_end, BN):
        cols = n + c
        off = qoff + cols[None, :]
        s = tl.load(S + off).to(tl.float32)
        dp = tl.load(DP + off).to(tl.float32)
        p = tl.exp2(s * scale_l2 - lse[:, None])
        if CAUSAL:
            ml = tl.load(MASK + rows[:, None] * SQ + cols[None, :]).to(tl.float32)
            p = p * ml
        ds = p * (dp - delta[:, None])
        ki = ((b * SQ + cols[:, None]) * H + h) * D + d[None, :]
        k = tl.load(K + ki)
        dq = tl.dot(ds, k.to(tl.float32), dq, input_precision="ieee")
    qi = ((b * SQ + rows[:, None]) * H + h) * D + d[None, :]
    tl.store(DQ + qi, (dq * scale).to(DQ.dtype.element_ty))


@triton.jit
def _fa_bwd_dkv_kernel(
    S,
    DP,
    Q,
    DO,
    LSE,
    DELTA,
    DKT,
    DVT,
    MASK,
    SQ,
    H: tl.constexpr,
    D: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    scale_l2,
    scale,
    CAUSAL: tl.constexpr,
):
    bh = tl.program_id(0)
    pid = tl.program_id(1)
    cols = pid * BN + tl.arange(0, BN)
    d = tl.arange(0, D)
    dkt = tl.zeros((D, BN), dtype=tl.float32)
    dvt = tl.zeros((D, BN), dtype=tl.float32)
    if CAUSAL:
        m_start = pid * BN
    else:
        m_start = 0
    for m in range(m_start, SQ, BM):
        rows = m + tl.arange(0, BM)
        lse = tl.load(LSE + bh * SQ + rows) * 1.4426950408889634
        delta = tl.load(DELTA + bh * SQ + rows)
        off = (bh * SQ + rows[:, None]) * SQ + cols[None, :]
        s = tl.load(S + off).to(tl.float32)
        dp = tl.load(DP + off).to(tl.float32)
        p = tl.exp2(s * scale_l2 - lse[:, None])
        if CAUSAL:
            ml = tl.load(MASK + rows[:, None] * SQ + cols[None, :]).to(tl.float32)
            p = p * ml
        ds = p * (dp - delta[:, None])
        qt = tl.load(Q + (bh * SQ + rows[None, :]) * D + d[:, None])
        dot_ = tl.load(DO + (bh * SQ + rows[None, :]) * D + d[:, None])
        dkt = tl.dot(qt.to(tl.float32), ds, dkt, input_precision="ieee")
        dvt = tl.dot(dot_.to(tl.float32), p, dvt, input_precision="ieee")
    o = (bh * D + d[:, None]) * SQ + cols[None, :]
    tl.store(DKT + o, (dkt * scale).to(DKT.dtype.element_ty))
    tl.store(DVT + o, dvt.to(DVT.dtype.element_ty))


@triton.jit
def _causal_mask_kernel(OUT, S, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    total = S * S
    in_bounds = offs < total
    rows = offs // S
    cols = offs % S
    value = tl.where(cols <= rows, 1.0, 0.0).to(tl.float16)
    tl.store(OUT + offs, value, mask=in_bounds)


_CAUSAL_MASKS = {}


def _causal_mask(seqlen, device):
    key = (seqlen, str(device))
    mask = _CAUSAL_MASKS.get(key)
    if mask is None:
        if len(_CAUSAL_MASKS) >= 8:
            _CAUSAL_MASKS.clear()
        mask = torch.empty((seqlen, seqlen), dtype=torch.float16, device=device)
        block = 1024
        grid = (triton.cdiv(seqlen * seqlen, block),)
        _causal_mask_kernel[grid](mask, seqlen, BLOCK=block, num_warps=4)
        _CAUSAL_MASKS[key] = mask
    return mask


@triton.jit
def _valid_mask_kernel(
    OUT,
    SQ,
    SK,
    SHIFT,
    WL,
    WR,
    CAUSAL: tl.constexpr,
    HAS_WL: tl.constexpr,
    HAS_WR: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    total = SQ * SK
    in_bounds = offs < total
    rows = offs // SK
    cols = offs % SK
    aligned = rows + SHIFT
    keep = in_bounds
    if CAUSAL:
        keep = keep & (cols <= aligned)
    if HAS_WL:
        keep = keep & (cols >= aligned - WL)
    if HAS_WR:
        keep = keep & (cols <= aligned + WR)
    tl.store(OUT + offs, keep, mask=in_bounds)


def _valid_mask(sq, sk, shift, wl, wr, is_causal, device):
    valid = torch.empty((sq, sk), dtype=torch.bool, device=device)
    block = 1024
    grid = (triton.cdiv(sq * sk, block),)
    _valid_mask_kernel[grid](
        valid,
        sq,
        sk,
        shift,
        0 if wl is None or wl < 0 else wl,
        0 if wr is None or wr < 0 else wr,
        CAUSAL=is_causal,
        HAS_WL=wl is not None and wl >= 0,
        HAS_WR=wr is not None and wr >= 0,
        BLOCK=block,
        num_warps=4,
    )
    return valid


def _fast_dense_backward(grad_out, query, key, value, out, logsumexp, scale, is_causal):
    batch, seqlen, num_heads, head_dim = query.shape
    bh = batch * num_heads

    q_work, k_work, v_work, do_work = query, key, value, grad_out
    q_bh = q_work.permute(0, 2, 1, 3).contiguous().reshape(bh, seqlen, head_dim)
    kt = k_work.permute(0, 2, 3, 1).contiguous().reshape(bh, head_dim, seqlen)
    do_bh = do_work.permute(0, 2, 1, 3).contiguous().reshape(bh, seqlen, head_dim)
    vt = v_work.permute(0, 2, 3, 1).contiguous().reshape(bh, head_dim, seqlen)
    lse_bh = logsumexp.contiguous().reshape(bh, seqlen)

    delta = (
        flag_gems.sum_dim(flag_gems.mul(out.float(), grad_out.float()), [-1])
        .permute(0, 2, 1)
        .contiguous()
        .reshape(bh, seqlen)
    )

    # Accumulate the unscaled QK^T and dO V^T products in FP32. FP16 inputs let
    # the Gems bmm kernel keep FP16 operand bandwidth while the FP32 output
    # avoids overflowing the unscaled scores (e.g. FP16 Q=K=32, D=64 sums to
    # 65536 before scaling by 1/8).
    scores = torch.empty((bh, seqlen, seqlen), dtype=torch.float32, device=query.device)
    dp = torch.empty_like(scores)
    flag_gems.bmm_out(q_bh, kt, scores)
    flag_gems.bmm_out(do_bh, vt, dp)

    dq = torch.empty_like(q_work)
    dkt = torch.empty((bh, head_dim, seqlen), dtype=q_work.dtype, device=query.device)
    dvt = torch.empty_like(dkt)

    scale_l2 = scale * _LOG2E
    mask = _causal_mask(seqlen, query.device) if is_causal else scores

    block = _FAST_BLOCK
    _fa_bwd_dq_kernel[(bh, seqlen // block)](
        scores,
        dp,
        k_work,
        lse_bh,
        delta,
        dq,
        mask,
        seqlen,
        H=num_heads,
        D=head_dim,
        BM=block,
        BN=block,
        scale_l2=scale_l2,
        scale=scale,
        CAUSAL=is_causal,
        num_warps=4,
        num_stages=1,
    )
    _fa_bwd_dkv_kernel[(bh, seqlen // block)](
        scores,
        dp,
        q_bh,
        do_bh,
        lse_bh,
        delta,
        dkt,
        dvt,
        mask,
        seqlen,
        H=num_heads,
        D=head_dim,
        BM=block,
        BN=block,
        scale_l2=scale_l2,
        scale=scale,
        CAUSAL=is_causal,
        num_warps=4,
        num_stages=1,
    )

    dk = dkt.view(batch, num_heads, head_dim, seqlen).permute(0, 3, 1, 2).contiguous()
    dv = dvt.view(batch, num_heads, head_dim, seqlen).permute(0, 3, 1, 2).contiguous()
    return dq, dk, dv


def _seq_backward_gems(
    q,
    k,
    v,
    grad_out,
    out,
    lse,
    scale,
    is_causal,
    wl,
    wr,
    *,
    bias=None,
    need_dbias=False,
    causal_top_left=False,
):
    """fp32 backward for one sequence using the saved out/lse state."""
    sq, hq, dim = q.shape
    sk, hk, _ = k.shape
    device = q.device
    dq = torch.zeros((sq, hq, dim), dtype=torch.float32, device=device)
    dk = torch.zeros((sk, hk, dim), dtype=torch.float32, device=device)
    dv = torch.zeros((sk, hk, dim), dtype=torch.float32, device=device)
    dbias = (
        torch.zeros((hq, sq, sk), dtype=torch.float32, device=device)
        if need_dbias and bias is not None
        else None
    )
    if sq == 0 or sk == 0:
        return dq, dk, dv, dbias

    group = hq // hk
    qf = q.to(torch.float32)
    kf = k.to(torch.float32)
    vf = v.to(torch.float32)
    dof = grad_out.to(torch.float32)
    outf = out.to(torch.float32)

    q_heads = qf.permute(1, 0, 2).contiguous()  # [hq, sq, D]
    k_full = kf.repeat_interleave(group, dim=1).permute(1, 0, 2).contiguous()
    v_full = vf.repeat_interleave(group, dim=1).permute(1, 0, 2).contiguous()
    do_heads = dof.permute(1, 0, 2).contiguous()
    out_heads = outf.permute(1, 0, 2).contiguous()

    valid = _valid_mask(
        sq,
        sk,
        0 if causal_top_left else sk - sq,
        wl,
        wr,
        is_causal,
        device,
    )
    valid3 = valid.unsqueeze(0)

    scores = flag_gems.bmm(q_heads, k_full.transpose(-1, -2).contiguous())
    scores = flag_gems.mul(scores, scale)
    if bias is not None:
        scores = flag_gems.add(scores, bias.to(torch.float32))
    lse3 = lse.to(torch.float32).unsqueeze(-1)
    zero_scores = flag_gems.zeros_like(scores)
    diff = flag_gems.where_self(valid3, flag_gems.sub(scores, lse3), zero_scores)
    p = flag_gems.where_self(valid3, flag_gems.exp(diff), zero_scores)

    dp = flag_gems.bmm(do_heads, v_full.transpose(-1, -2).contiguous())
    delta = flag_gems.sum_dim(flag_gems.mul(out_heads, do_heads), [-1])
    ds = flag_gems.mul(p, flag_gems.sub(dp, delta.unsqueeze(-1)))
    if dbias is not None:
        dbias = ds

    dq_h = flag_gems.mul(flag_gems.bmm(ds, k_full), scale)
    dk_h = flag_gems.mul(
        flag_gems.bmm(q_heads.transpose(-1, -2).contiguous(), ds)
        .transpose(-1, -2)
        .contiguous(),
        scale,
    )
    dv_h = (
        flag_gems.bmm(do_heads.transpose(-1, -2).contiguous(), p)
        .transpose(-1, -2)
        .contiguous()
    )

    dq = dq_h.permute(1, 0, 2).contiguous()
    if group != 1:
        dk_h = flag_gems.sum_dim(dk_h.reshape(hk, group, sk, dim), [1])
        dv_h = flag_gems.sum_dim(dv_h.reshape(hk, group, sk, dim), [1])
    dk = dk_h.permute(1, 0, 2).contiguous()
    dv = dv_h.permute(1, 0, 2).contiguous()
    return dq, dk, dv, dbias


def _general_backward(
    grad_out,
    query,
    key,
    value,
    out,
    logsumexp,
    cum_seq_q,
    cum_seq_k,
    dropout_p,
    is_causal,
    scale,
    window_size_left,
    window_size_right,
):
    if dropout_p != 0.0:
        raise NotImplementedError(
            "Kunlunxin flash_attention_backward does not support dropout"
        )
    if query.ndim not in (3, 4):
        raise ValueError("flash_attention_backward expects BSHD or packed THD tensors")
    if (
        query.dtype not in (torch.float16, torch.bfloat16)
        or key.dtype != query.dtype
        or value.dtype != query.dtype
        or out.dtype != query.dtype
        or grad_out.dtype != query.dtype
    ):
        raise ValueError(
            "flash_attention_backward requires matching float16 or bfloat16 tensors"
        )
    if any(t.device != query.device for t in (key, value, out, grad_out, logsumexp)):
        raise ValueError("flash_attention_backward tensors must be on the same device")
    if query.shape != out.shape or query.shape != grad_out.shape:
        raise ValueError("incompatible query/output/gradient shapes")
    if key.shape != value.shape:
        raise ValueError("incompatible key/value shapes")
    if grad_out.shape[-1] != query.shape[-1] or grad_out.shape[-2] != query.shape[-2]:
        raise ValueError("gradient head dimensions must match query")
    dim = query.shape[-1]
    if dim <= 0 or dim > 256 or dim % 8 or key.shape[-1] != dim:
        raise ValueError("head dimension must match and be a multiple of 8 in [8, 256]")
    if logsumexp.dtype != torch.float32:
        raise ValueError("logsumexp must be float32")

    scale_val = dim**-0.5 if scale is None else float(scale)
    wl = -1 if window_size_left is None else int(window_size_left)
    wr = -1 if window_size_right is None else int(window_size_right)
    wl = max(-1, wl)
    wr = max(-1, wr)
    if is_causal:
        wr = 0
    max_k = key.shape[1] if query.ndim == 4 else key.shape[0]
    if wl >= max_k:
        wl = -1
    if wr >= max_k:
        wr = -1
    wl_arg = None if wl < 0 else wl
    wr_arg = None if wr < 0 else wr

    varlen = query.ndim == 3
    if varlen:
        if cum_seq_q is None or cum_seq_k is None:
            raise ValueError("packed tensors require both cumulative sequence arrays")
        q_offsets = cum_seq_q.detach().cpu().tolist()
        k_offsets = cum_seq_k.detach().cpu().tolist()
        batch = len(q_offsets) - 1
        expected_lse = (query.shape[1], query.shape[0])
        if tuple(logsumexp.shape) != expected_lse:
            raise ValueError(f"logsumexp must be float32 with shape {expected_lse}")
        dq = torch.zeros_like(query, dtype=torch.float32)
        dk = torch.zeros_like(key, dtype=torch.float32)
        dv = torch.zeros_like(value, dtype=torch.float32)
        lse = logsumexp
        for idx in range(batch):
            q0, q1 = int(q_offsets[idx]), int(q_offsets[idx + 1])
            k0, k1 = int(k_offsets[idx]), int(k_offsets[idx + 1])
            if q1 == q0 or k1 == k0:
                continue
            dq_s, dk_s, dv_s, _ = _seq_backward_gems(
                query[q0:q1],
                key[k0:k1],
                value[k0:k1],
                grad_out[q0:q1],
                out[q0:q1],
                lse[:, q0:q1].contiguous(),
                scale_val,
                is_causal,
                wl_arg,
                wr_arg,
            )
            dq[q0:q1] = dq_s
            dk[k0:k1] += dk_s
            dv[k0:k1] += dv_s
        return dq.to(query.dtype), dk.to(key.dtype), dv.to(value.dtype)

    if (cum_seq_q is not None and cum_seq_q.numel() > 0) or (
        cum_seq_k is not None and cum_seq_k.numel() > 0
    ):
        raise ValueError("dense tensors require undefined cumulative sequence arrays")
    batch, sq, hq, _ = query.shape
    hk = key.shape[-2]
    if key.shape[0] != batch:
        raise ValueError("query and key batch sizes must match")
    if hq <= 0 or hk <= 0 or hq % hk:
        raise ValueError("query heads must be a positive multiple of KV heads")
    if tuple(logsumexp.shape) != (batch, hq, sq):
        raise ValueError(f"logsumexp must be float32 with shape {(batch, hq, sq)}")
    if batch == 0 or sq == 0 or key.shape[1] == 0:
        return (
            torch.zeros_like(query),
            torch.zeros_like(key),
            torch.zeros_like(value),
        )
    dq = torch.zeros_like(query, dtype=torch.float32)
    dk = torch.zeros_like(key, dtype=torch.float32)
    dv = torch.zeros_like(value, dtype=torch.float32)
    for idx in range(batch):
        dq_s, dk_s, dv_s, _ = _seq_backward_gems(
            query[idx],
            key[idx],
            value[idx],
            grad_out[idx],
            out[idx],
            logsumexp[idx].contiguous(),
            scale_val,
            is_causal,
            wl_arg,
            wr_arg,
        )
        dq[idx] = dq_s
        dk[idx] = dk_s
        dv[idx] = dv_s
    return dq.to(query.dtype), dk.to(key.dtype), dv.to(value.dtype)


def flash_attention_backward(
    grad_out,
    query,
    key,
    value,
    out,
    logsumexp,
    cum_seq_q,
    cum_seq_k,
    max_q,
    max_k,
    dropout_p,
    is_causal,
    rng_state,
    unused,
    *,
    scale=None,
    window_size_left=None,
    window_size_right=None,
):
    logger.debug("GEMS_KUNLUNXIN FLASH_ATTENTION_BACKWARD")
    dim = query.shape[-1]
    varlen = query.ndim == 3
    fast_ok = (
        not varlen
        and dropout_p == 0.0
        and query.ndim == 4
        and query.shape == out.shape
        and query.shape == grad_out.shape
        and key.shape == value.shape
        and query.dtype in (torch.float16, torch.bfloat16)
        and key.dtype == query.dtype
        and value.dtype == query.dtype
        and out.dtype == query.dtype
        and grad_out.dtype == query.dtype
        and query.dtype == key.dtype
        and logsumexp.dtype == torch.float32
        and dim in (64, 128)
        and key.shape[-1] == dim
        and query.shape[-2] == key.shape[-2]
        and query.shape[1] == key.shape[1]
        and query.shape[1] >= _FAST_BLOCK
        and query.shape[1] % _FAST_BLOCK == 0
        and (cum_seq_q is None or cum_seq_q.numel() == 0)
        and (cum_seq_k is None or cum_seq_k.numel() == 0)
        and query.is_contiguous()
        and key.is_contiguous()
        and value.is_contiguous()
        and out.is_contiguous()
        and grad_out.is_contiguous()
        and (window_size_left is None or int(window_size_left) < 0)
        and (window_size_right is None or int(window_size_right) < 0)
        and tuple(logsumexp.shape) == (query.shape[0], query.shape[2], query.shape[1])
        and all(
            t.device == query.device for t in (key, value, out, grad_out, logsumexp)
        )
    )
    if fast_ok:
        scale_val = dim**-0.5 if scale is None else float(scale)
        return _fast_dense_backward(
            grad_out, query, key, value, out, logsumexp, scale_val, bool(is_causal)
        )
    return _general_backward(
        grad_out,
        query,
        key,
        value,
        out,
        logsumexp,
        cum_seq_q,
        cum_seq_k,
        dropout_p,
        is_causal,
        scale,
        window_size_left,
        window_size_right,
    )


def _is_packed_varlen(cu_seq_q, cu_seq_k):
    return (
        cu_seq_q is not None
        and cu_seq_k is not None
        and cu_seq_q.numel() > 0
        and cu_seq_k.numel() > 0
    )


def _dense_backward_compose(
    grad_out,
    query,
    key,
    value,
    out,
    logsumexp,
    *,
    scale=None,
    is_causal=False,
    causal_top_left=True,
    attn_bias=None,
    need_dbias=False,
    window_size_left=None,
    window_size_right=None,
):
    """Dense BSHD backward from the saved out/logsumexp state via fp32 torch ops."""
    if query.ndim != 4 or key.ndim != 4 or value.ndim != 4:
        raise ValueError("dense backward expects BSHD tensors")
    if query.shape != out.shape or query.shape != grad_out.shape:
        raise ValueError("incompatible query/output/gradient shapes")
    if key.shape != value.shape:
        raise ValueError("incompatible key/value shapes")
    batch, sq, hq, dim = query.shape
    hk = key.shape[-2]
    if hq <= 0 or hk <= 0 or hq % hk:
        raise ValueError("query heads must be a positive multiple of KV heads")
    if logsumexp.ndim != 3 or tuple(logsumexp.shape) != (batch, hq, sq):
        raise ValueError(f"logsumexp must have shape {(batch, hq, sq)}")
    if attn_bias is not None and tuple(attn_bias.shape) != (
        batch,
        hq,
        sq,
        key.shape[1],
    ):
        raise ValueError("attn_bias must have shape (batch, heads, seqlen_q, seqlen_k)")
    if need_dbias and attn_bias is None:
        need_dbias = False

    scale_val = dim**-0.5 if scale is None else float(scale)
    wl = -1 if window_size_left is None else int(window_size_left)
    wr = -1 if window_size_right is None else int(window_size_right)
    wl = max(-1, wl)
    wr = max(-1, wr)
    if is_causal:
        wr = 0
    max_k = key.shape[1]
    if wl >= max_k:
        wl = -1
    if wr >= max_k:
        wr = -1
    wl_arg = None if wl < 0 else wl
    wr_arg = None if wr < 0 else wr

    dq = torch.zeros_like(query, dtype=torch.float32)
    dk = torch.zeros_like(key, dtype=torch.float32)
    dv = torch.zeros_like(value, dtype=torch.float32)
    dbias_f = torch.zeros_like(attn_bias, dtype=torch.float32) if need_dbias else None
    if batch == 0 or sq == 0 or key.shape[1] == 0:
        dbias = None if dbias_f is None else dbias_f.to(attn_bias.dtype)
        return (
            dq.to(query.dtype),
            dk.to(key.dtype),
            dv.to(value.dtype),
            dbias,
        )
    lse = logsumexp.contiguous()
    for idx in range(batch):
        bias_b = None if attn_bias is None else attn_bias[idx]
        dq_s, dk_s, dv_s, dbias_s = _seq_backward_gems(
            query[idx],
            key[idx],
            value[idx],
            grad_out[idx],
            out[idx],
            lse[idx],
            scale_val,
            is_causal,
            wl_arg,
            wr_arg,
            bias=bias_b,
            need_dbias=need_dbias,
            causal_top_left=causal_top_left,
        )
        dq[idx] = dq_s
        dk[idx] = dk_s
        dv[idx] = dv_s
        if dbias_f is not None:
            dbias_f[idx] = dbias_s
    dbias = None if dbias_f is None else dbias_f.to(attn_bias.dtype)
    return dq.to(query.dtype), dk.to(key.dtype), dv.to(value.dtype), dbias


def scaled_dot_product_flash_attention_backward(
    grad_out,
    query,
    key,
    value,
    out,
    logsumexp,
    cum_seq_q,
    cum_seq_k,
    max_q,
    max_k,
    dropout_p,
    is_causal,
    philox_seed,
    philox_offset,
    *,
    scale=None,
):
    logger.debug("GEMS_KUNLUNXIN SCALED_DOT_PRODUCT_FLASH_ATTENTION_BACKWARD")
    if dropout_p != 0.0:
        raise NotImplementedError(
            "Kunlunxin scaled_dot_product_flash_attention_backward "
            "does not support dropout"
        )
    if _is_packed_varlen(cum_seq_q, cum_seq_k):
        raise NotImplementedError(
            "Kunlunxin scaled_dot_product_flash_attention_backward "
            "does not support varlen"
        )
    lse = logsumexp.squeeze(-1) if logsumexp.ndim == 4 else logsumexp
    lse = lse[:, :, : query.shape[1]].contiguous()
    dq, dk, dv, _ = _dense_backward_compose(
        grad_out,
        query,
        key,
        value,
        out,
        lse,
        scale=scale,
        is_causal=bool(is_causal),
        causal_top_left=True,
    )
    return dq, dk, dv


def scaled_dot_product_cudnn_attention_backward(
    grad_out,
    query,
    key,
    value,
    out,
    logsumexp,
    philox_seed,
    philox_offset,
    attn_bias,
    cum_seq_q,
    cum_seq_k,
    max_q,
    max_k,
    dropout_p,
    is_causal,
    *,
    scale=None,
    bias_requires_grad=False,
):
    logger.debug("GEMS_KUNLUNXIN SCALED_DOT_PRODUCT_CUDNN_ATTENTION_BACKWARD")
    if dropout_p != 0.0:
        raise NotImplementedError(
            "Kunlunxin scaled_dot_product_cudnn_attention_backward "
            "does not support dropout"
        )
    if _is_packed_varlen(cum_seq_q, cum_seq_k):
        raise NotImplementedError(
            "Kunlunxin scaled_dot_product_cudnn_attention_backward "
            "does not support varlen"
        )
    lse = logsumexp.squeeze(-1) if logsumexp.ndim == 4 else logsumexp
    # Dense callers can supply dO with the head and sequence axes swapped
    # relative to the saved output. Keep the normal layout when ambiguous.
    if (
        grad_out.ndim == 4
        and grad_out.shape != out.shape
        and grad_out.transpose(1, 2).shape == out.shape
    ):
        grad_out = grad_out.transpose(1, 2)
    grad_out_bshd = grad_out.permute(0, 2, 1, 3).contiguous()
    query_bshd = query.permute(0, 2, 1, 3).contiguous()
    key_bshd = key.permute(0, 2, 1, 3).contiguous()
    value_bshd = value.permute(0, 2, 1, 3).contiguous()
    out_bshd = out.permute(0, 2, 1, 3).contiguous()
    lse = lse.contiguous()
    dq, dk, dv, _ = _dense_backward_compose(
        grad_out_bshd,
        query_bshd,
        key_bshd,
        value_bshd,
        out_bshd,
        lse,
        scale=scale,
        is_causal=bool(is_causal),
        causal_top_left=True,
        attn_bias=attn_bias,
        need_dbias=bool(bias_requires_grad and attn_bias is not None),
    )
    return (
        dq.permute(0, 2, 1, 3).contiguous(),
        dk.permute(0, 2, 1, 3).contiguous(),
        dv.permute(0, 2, 1, 3).contiguous(),
    )


def efficient_attention_backward(
    grad_out_,
    query,
    key,
    value,
    bias,
    out,
    cu_seqlens_q,
    cu_seqlens_k,
    max_seqlen_q,
    max_seqlen_k,
    logsumexp,
    dropout_p,
    philox_seed,
    philox_offset,
    custom_mask_type,
    bias_requires_grad,
    *,
    scale=None,
    num_splits_key=None,
    window_size=None,
    shared_storage_dqdkdv=False,
):
    logger.debug("GEMS_KUNLUNXIN EFFICIENT_ATTENTION_BACKWARD")
    assert dropout_p == 0.0, "dropout is unsupported"
    assert (cu_seqlens_q is None or cu_seqlens_q.numel() == 0) and (
        cu_seqlens_k is None or cu_seqlens_k.numel() == 0
    ), "varlen attention is unsupported"
    assert num_splits_key is None, "split-key attention is unsupported"
    assert not shared_storage_dqdkdv, "shared gradient storage is unsupported"

    if custom_mask_type == 0:
        is_causal, wl, wr = False, -1, -1
    elif custom_mask_type == 1:
        is_causal, wl, wr = True, -1, -1
    elif custom_mask_type == 2:
        is_causal = False
        wl = 0
        wr = max_seqlen_q + max_seqlen_k + 1
    else:
        raise ValueError(f"unsupported custom_mask_type: {custom_mask_type}")
    if window_size is not None and window_size >= 0:
        wl = wr = window_size

    q_len = query.shape[1]
    lse = logsumexp[:, :, :q_len].contiguous()
    need_dbias = bool(bias_requires_grad and bias is not None)
    return _dense_backward_compose(
        grad_out_,
        query,
        key,
        value,
        out,
        lse,
        scale=scale,
        is_causal=is_causal,
        causal_top_left=True,
        attn_bias=bias,
        need_dbias=need_dbias,
        window_size_left=wl,
        window_size_right=wr,
    )


def scaled_dot_product_efficient_attention_backward(
    grad_out,
    query,
    key,
    value,
    attn_bias,
    out,
    logsumexp,
    philox_seed,
    philox_offset,
    dropout_p,
    grad_input_mask,
    is_causal=False,
    *,
    scale=None,
):
    logger.debug("GEMS_KUNLUNXIN SCALED_DOT_PRODUCT_EFFICIENT_ATTENTION_BACKWARD")
    need_dq, need_dk, need_dv, need_dbias = grad_input_mask
    if dropout_p != 0.0:
        raise NotImplementedError(
            "Kunlunxin efficient attention backward does not support dropout"
        )

    q_len = query.shape[2]
    lse = logsumexp[:, :, :q_len].contiguous()
    grad_out_bshd = grad_out.permute(0, 2, 1, 3).contiguous()
    query_bshd = query.permute(0, 2, 1, 3).contiguous()
    key_bshd = key.permute(0, 2, 1, 3).contiguous()
    value_bshd = value.permute(0, 2, 1, 3).contiguous()
    out_bshd = out.permute(0, 2, 1, 3).contiguous()
    dbias_needed = bool(need_dbias and attn_bias is not None)
    dq, dk, dv, dbias = _dense_backward_compose(
        grad_out_bshd,
        query_bshd,
        key_bshd,
        value_bshd,
        out_bshd,
        lse,
        scale=scale,
        is_causal=bool(is_causal),
        causal_top_left=True,
        attn_bias=attn_bias,
        need_dbias=dbias_needed,
    )
    dq = dq.permute(0, 2, 1, 3).contiguous()
    dk = dk.permute(0, 2, 1, 3).contiguous()
    dv = dv.permute(0, 2, 1, 3).contiguous()
    if not need_dq:
        dq = torch.zeros_like(query)
    if not need_dk:
        dk = torch.zeros_like(key)
    if not need_dv:
        dv = torch.zeros_like(value)
    if not dbias_needed:
        dbias = None
    return dq, dk, dv, dbias
