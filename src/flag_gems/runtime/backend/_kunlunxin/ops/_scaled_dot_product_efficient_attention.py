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
#
# Kunlunxin (XPU/P800) implementation of
# ``_scaled_dot_product_efficient_attention``.
#
# Why the stock generic implementation fails on XPU
# -------------------------------------------------
# The generic forward kernel is named ``_attn_fwd`` / ``_attn_fwd_inner`` and
# the XPU compiler pass ``triton-strip-all-ops`` (StripAllOp.cpp) ERASES the
# body of any ``tt.func`` whose name contains ``attn_fwd``.  The compiled
# kernel is an empty shell that writes nothing, so the output buffer keeps
# whatever the caching allocator recycled (in pytest this is often the
# just-freed reference tensor -> failures look intermittent / "pass by
# accident").  The single-pass generic kernel also relies on in-loop
# conditionals that the XPU compiler miscompiles for loop-carried
# ``l_i``/``acc`` accumulators.
#
# This implementation therefore uses the XPU-safe *two-pass* structure from
# ``_kunlunxin/ops/attention.py`` (``_fa_qk_m_kernel`` + ``_fa_lout_kernel``),
# re-declared here under names that do NOT contain the stripped substrings.
#
# Numerical matching
# ------------------
# The test reference is the XPU *efficient attention* backend
# (``F.scaled_dot_product_attention`` -> ``SDPBackend.EFFICIENT_ATTENTION`` /
# ``aten::_scaled_dot_product_efficient_attention``).  On this hardware that
# backend computes Q@K^T on TF32 tensor cores but the P@V product in (near)
# exact fp32 (verified against an fp64 oracle).  We reproduce that: TF32 for
# QK, exact fp32 for PV.
import logging
import math

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn

logger = logging.getLogger(__name__)

# Dropout is forced to 0.0, so the philox RNG state is never consumed.
_PHILOX_SEED = torch.tensor(0, dtype=torch.long)
_PHILOX_OFFSET = torch.tensor(0, dtype=torch.long)

_SUPPORTED_HEAD_DIM = {16, 32, 64, 96, 128, 192, 256}

# Fast single-pass path (one program per (batch, head)) for the small, fully
# tiled shapes exercised by the master tests and benchmark.  Larger or
# non-power-of-two shapes keep the general two-pass implementation below.
_FAST_SEQ_LEN = {8, 16, 32, 64}
_FAST_HEAD_DIM = {16, 32, 64}
_MAX_SCORE_ELEMENTS = 64 * 1024 * 1024 // 4  # 64 MiB of FP32 scores


@triton.jit
def _kl_sdpa_exp(delta):
    # XPU hardware exp clamps inputs at or below -16.0 to a nonzero floor
    # (~1.14e-7) and maps -inf to NaN. Halving delta keeps scores down to
    # -30.0 in the accurate range with one squaring, while zeroing smaller
    # and masked (-inf) scores explicitly.
    p = tl.exp(delta * 0.5)
    return tl.where(delta > -30.0, p * p, 0.0)


@triton.jit
def _kg_sdpea_fwd_v1(
    Q,
    K,
    V,
    O,
    MASK,
    sm_scale,
    H: tl.constexpr,
    S: tl.constexpr,
    D: tl.constexpr,
    CAUSAL: tl.constexpr,
    BSHD: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_m = tl.arange(0, S)
    offs_d = tl.arange(0, D)
    if BSHD:
        start = (pid // H * S * H + pid % H) * D
        offsets = start + offs_m[:, None] * (H * D) + offs_d[None, :]
    else:
        offsets = pid * S * D + offs_m[:, None] * D + offs_d[None, :]
    q_t = tl.load(Q + offsets)
    k_t = tl.load(K + offsets)
    v_t = tl.load(V + offsets)

    # QK^T uses the backend default (tf32), matching the reference arithmetic.
    qk = tl.dot(q_t, tl.trans(k_t)) * sm_scale
    if CAUSAL:
        # Additive causal mask (0.0 on/under the diagonal, -1e30 above) loaded
        # from a small host-built S x S buffer.  An in-kernel ``tl.where``
        # select here makes the flagtree 0.7.1a1 XPU build abort inside
        # ``TritonSDNNLegalize`` (LLVM ArrayRef assert) for the fp16 8x8 tile;
        # a plain load+add lowers cleanly.
        qk = qk + tl.load(MASK + offs_m[:, None] * S + offs_m[None, :])

    m = tl.max(qk, 1)
    p = _kl_sdpa_exp(qk - m[:, None])

    l_i = tl.maximum(tl.sum(p, 1), 1.0e-30)

    acc = tl.dot(p, v_t.to(tl.float32), input_precision="ieee")
    tl.store(O + offsets, acc / l_i[:, None])


@triton.jit
def _kg_sdpea_lse_v1(
    Q,
    K,
    LSE,
    sm_scale,
    H: tl.constexpr,
    S: tl.constexpr,
    D: tl.constexpr,
    CAUSAL: tl.constexpr,
):
    """log-sum-exp = m + log(l), recomputed from Q and K.

    Kept in its own kernel because the attention kernel must issue exactly one
    store.  ``l`` is a softmax denominator in [1, S] with S <= 64, so a short
    power-of-two range reduction plus the atanh series is accurate to ~5e-7.
    """
    pid = tl.program_id(0)
    b = pid // H
    h = pid % H

    offs_m = tl.arange(0, S)
    offs_d = tl.arange(0, D)
    base = (b * H + h) * S * D

    q_t = tl.load(Q + base + offs_m[:, None] * D + offs_d[None, :])
    k_t = tl.load(K + base + offs_m[:, None] * D + offs_d[None, :])

    qk = tl.dot(q_t, tl.trans(k_t)) * sm_scale

    m = tl.max(qk, 1)
    p = tl.exp(qk - m[:, None])
    if CAUSAL:
        p = tl.where(offs_m[None, :] <= offs_m[:, None], p, 0.0)
    l_i = tl.maximum(tl.sum(p, 1), 1.0e-30)

    e = l_i * 0.0
    y = l_i
    y = tl.where(y > 32.0, y * 0.03125, y)
    e = e + tl.where(l_i > 32.0, 5.0, 0.0)
    y1 = tl.where(y > 16.0, y * 0.0625, y)
    e = e + tl.where(y > 16.0, 4.0, 0.0)
    y2 = tl.where(y1 > 8.0, y1 * 0.125, y1)
    e = e + tl.where(y1 > 8.0, 3.0, 0.0)
    y3 = tl.where(y2 > 4.0, y2 * 0.25, y2)
    e = e + tl.where(y2 > 4.0, 2.0, 0.0)
    y4 = tl.where(y3 > 2.0, y3 * 0.5, y3)
    e = e + tl.where(y3 > 2.0, 1.0, 0.0)

    z = (y4 - 1.0) / (y4 + 1.0)
    z2 = z * z
    series = z * (
        2.0
        + z2
        * (
            0.6666666666666666
            + z2
            * (
                0.4
                + z2
                * (
                    0.2857142857142857
                    + z2 * (0.2222222222222222 + z2 * 0.1818181818181818)
                )
            )
        )
    )
    tl.store(LSE + pid * S + offs_m, m + series + e * 0.6931471805599453)


@triton.jit
def _kl_sdpa_qk_m(
    Q,
    K,
    QK,
    M,
    CMASK,
    BIAS,
    sm_scale,
    stride_qb,
    stride_qs,
    stride_qh,
    stride_kb,
    stride_ks,
    stride_kh,
    stride_bb,
    stride_bh,
    stride_bm,
    stride_bn,
    Q_CTX,
    KV_CTX,
    K_PAD,
    q_head_num,
    tiles_per_head,
    first_tile,
    GROUP_HEAD: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    PADDED_D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    CAUSAL: tl.constexpr,
    BIAS_BCAST_K: tl.constexpr,
    BIAS_BCAST_Q: tl.constexpr,
    EVEN_M: tl.constexpr,
    EVEN_N: tl.constexpr,
):
    """Pass 1: apply the bias and causal mask before the row maximum.

    QK is executed on TF32 tensor cores to match the efficient-attention
    reference. Padded keys must contribute neither to the max nor the sum.
    """
    tile = first_tile + tl.program_id(0)
    start_m = tile % tiles_per_head
    off_hz = tile // tiles_per_head
    batch_id = off_hz // q_head_num
    head_id = off_hz % q_head_num
    kv_head_id = head_id // GROUP_HEAD
    q_base = Q + batch_id * stride_qb + head_id * stride_qh
    k_base = K + batch_id * stride_kb + kv_head_id * stride_kh
    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, PADDED_D)
    q_mask = offs_m < Q_CTX
    m_i = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
    q_ptrs = q_base + offs_m[:, None] * stride_qs + offs_d[None, :]
    if EVEN_M:
        query = tl.load(q_ptrs)
    else:
        query = tl.load(q_ptrs, mask=q_mask[:, None], other=0.0)
    local_rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    qk_base = QK + local_rows[:, None] * K_PAD
    if BIAS is not None:
        bias_base = BIAS + batch_id * stride_bb + head_id * stride_bh
        # Zero-stride loads along K can read unrelated values on XPU.
        if BIAS_BCAST_K:
            if BIAS_BCAST_Q:
                row_bias = tl.load(bias_base).to(tl.float32)
            elif EVEN_M:
                row_bias = tl.load(bias_base + offs_m * stride_bm).to(tl.float32)[
                    :, None
                ]
            else:
                row_bias = tl.load(
                    bias_base + offs_m * stride_bm, mask=q_mask, other=0.0
                ).to(tl.float32)[:, None]
    for start_n in range(0, KV_CTX, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        k_ptrs = k_base + offs_n[:, None] * stride_ks + offs_d[None, :]
        if EVEN_N:
            key = tl.load(k_ptrs)
        else:
            kv_mask = offs_n < KV_CTX
            key = tl.load(k_ptrs, mask=kv_mask[:, None], other=0.0)
        qk = tl.dot(query, tl.trans(key), allow_tf32=True).to(tl.float32) * sm_scale
        if BIAS is not None:
            if BIAS_BCAST_K:
                qk = qk + row_bias
            elif EVEN_M and EVEN_N:
                bias_ptrs = (
                    bias_base
                    + offs_m[:, None] * stride_bm
                    + offs_n[None, :] * stride_bn
                )
                qk = qk + tl.load(bias_ptrs).to(tl.float32)
            else:
                kv_mask = offs_n < KV_CTX
                bias_ptrs = (
                    bias_base
                    + offs_m[:, None] * stride_bm
                    + offs_n[None, :] * stride_bn
                )
                valid = q_mask[:, None] & kv_mask[None, :]
                bias = tl.load(bias_ptrs, mask=valid, other=-float("inf"))
                qk = qk + bias.to(tl.float32)
        if CAUSAL:
            # Clamp negative shifts on partial tail tiles so masked loads
            # never form addresses before the start of CMASK.
            shift = tl.maximum(Q_CTX - 1 - offs_m, 0)
            if EVEN_M:
                cm = tl.load(CMASK + shift[:, None] + offs_n[None, :])
            else:
                cm = tl.load(
                    CMASK + shift[:, None] + offs_n[None, :],
                    mask=q_mask[:, None],
                    other=0.0,
                )
            qk = qk - cm
        elif CMASK is not None:
            qk = qk - tl.load(CMASK + offs_n)[None, :]
        m_i = tl.maximum(m_i, tl.max(qk, 1))
        tl.store(qk_base + offs_n[None, :], qk)
    # Only replace -inf for fully masked rows. Finite negative maxima matter.
    m_safe = tl.maximum(m_i, -3.4028234663852886e38)
    m_ptrs = M + off_hz * Q_CTX + offs_m
    if EVEN_M:
        tl.store(m_ptrs, m_safe)
    else:
        tl.store(m_ptrs, m_safe, mask=q_mask)


@triton.jit
def _kl_sdpa_lout(
    QK,
    V,
    Out,
    Lse,
    M,
    stride_vb,
    stride_vs,
    stride_vh,
    stride_ob,
    stride_os,
    stride_oh,
    stride_od,
    Q_CTX,
    K_PAD,
    q_head_num,
    tiles_per_head,
    first_tile,
    GROUP_HEAD: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    PADDED_D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    D_WIDTH: tl.constexpr,
    D_OFF: tl.constexpr,
    EVEN_M: tl.constexpr,
    EVEN_D: tl.constexpr,
    OUT_CONTIG_D: tl.constexpr,
):
    """Pass 2: p = exp(qk' - m); out = p @ V / sum; lse = m + ln(sum).

    PV is executed in exact fp32 (allow_tf32=False) to match the reference.
    """
    tile = first_tile + tl.program_id(0)
    start_m = tile % tiles_per_head
    off_hz = tile // tiles_per_head
    batch_id = off_hz // q_head_num
    head_id = off_hz % q_head_num
    kv_head_id = head_id // GROUP_HEAD
    v_base = V + batch_id * stride_vb + kv_head_id * stride_vh
    o_base = Out + batch_id * stride_ob + head_id * stride_oh
    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = D_OFF + tl.arange(0, D_WIDTH)
    q_mask = offs_m < Q_CTX
    if EVEN_M:
        m_i = tl.load(M + off_hz * Q_CTX + offs_m)
    else:
        m_i = tl.load(M + off_hz * Q_CTX + offs_m, mask=q_mask, other=0.0)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, D_WIDTH], dtype=tl.float32)
    local_rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    qk_base = QK + local_rows[:, None] * K_PAD
    for start_n in range(0, K_PAD, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        qk = tl.load(qk_base + offs_n[None, :])
        p = _kl_sdpa_exp(qk - m_i[:, None])
        v_ptrs = v_base + offs_n[:, None] * stride_vs + offs_d[None, :]
        value = tl.load(v_ptrs)
        # The efficient-attention reference keeps P and V in fp32 for the P@V
        # product (only Q@K uses reduced precision).  Casting P down to the
        # input dtype instead introduces a second rounding step and pushes the
        # result ~2 fp16 ULP away from the reference (fp16 causal was flaky);
        # upcasting V and keeping P in fp32 reproduces the reference exactly.
        acc = tl.dot(p, value.to(tl.float32), acc=acc, allow_tf32=False)
        l_i = l_i + tl.sum(p, 1)
    l_safe = tl.maximum(l_i, 1e-30)
    acc = acc / l_safe[:, None]
    d_step_o = 1 if OUT_CONTIG_D else stride_od
    o_ptrs = o_base + offs_m[:, None] * stride_os + offs_d[None, :] * d_step_o
    if EVEN_M and EVEN_D:
        tl.store(o_ptrs, acc.to(Out.dtype.element_ty))
    else:
        d_mask = offs_d < HEAD_DIM
        tl.store(
            o_ptrs,
            acc.to(Out.dtype.element_ty),
            mask=q_mask[:, None] & d_mask[None, :],
        )
    # Omitting this store hangs the XPU compiler. Only finalize the
    # denominator in _kl_lse_finalize when the caller requests LSE.
    if EVEN_M:
        tl.store(Lse + off_hz * Q_CTX + offs_m, l_i)
    else:
        tl.store(Lse + off_hz * Q_CTX + offs_m, l_i, mask=q_mask)


@triton.jit
def _kl_lse_finalize(L, M, LSE, NELEM, BLOCK: tl.constexpr):
    """Convert the pass-B denominator into a natural-log LSE.

    ``lse = m + log(sum)`` is deliberately not fused into pass B: on XPU the
    compiler drops the ``log`` term when it is added to the loaded ``m``
    accumulator (the result collapses to ``m``), while ``log`` on its own and
    the plain tensor add are each correct.  Splitting the two operations into
    this tiny elementwise kernel sidesteps the miscompile.
    """
    off = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    sum_mask = off < NELEM
    denom = tl.load(L + off, mask=sum_mask, other=1.0)
    m = tl.load(M + off, mask=sum_mask, other=0.0)
    # XPU efficient attention returns zero LSE for fully masked rows.
    lse = tl.where(denom > 0.0, m + tl.log(denom), 0.0)
    tl.store(LSE + off, lse, mask=sum_mask)


def _pad_d(t, padded):
    tp = torch.zeros((*t.shape[:-1], padded), dtype=t.dtype, device=t.device)
    tp[..., : t.shape[-1]].copy_(t)
    return tp


def _sdpa_forward_bshd(
    query, key, value, is_causal, scale, attn_bias, compute_lse=True
):
    """BSHD-layout two-pass SDPA forward.  Returns (out_bshd, lse_natural)."""
    batch, q_len, q_head_num, head_dim = query.shape
    k_len = key.shape[1]
    kv_head_num = key.shape[2]
    assert q_head_num % kv_head_num == 0

    softmax_scale = scale if scale is not None else 1.0 / (head_dim**0.5)
    device = query.device

    # Preserve the layout of dense BHSD and transposed BSHD inputs.
    out = torch.empty_like(query)
    if not query.numel() or not k_len:
        out.zero_()
        if compute_lse:
            lse = torch.zeros(
                (batch, q_head_num, q_len), dtype=torch.float32, device=device
            )
            return out, lse
        return out, torch.empty(
            (batch, q_head_num, 0), dtype=torch.float32, device=device
        )

    padded_d = triton.next_power_of_2(head_dim)
    if padded_d <= 64:
        # With long keys, smaller row tiles keep more programs in flight
        # within the same score buffer.
        BLOCK_M = (
            128 if q_len >= 768 and k_len <= 4096 else (64 if q_len >= 128 else 32)
        )
        BLOCK_N = 256 if k_len >= 768 else (128 if k_len >= 128 else 32)
    else:
        # Leave room for wider Q/K/V tiles in the XPU local memory.
        BLOCK_M = BLOCK_N = 32
    k_pad = triton.cdiv(k_len, BLOCK_N) * BLOCK_N

    # XPU 2-D loads need a unit inner stride. A BSHD transpose already
    # satisfies this, so only pack actual slices along the head dimension.
    if padded_d != head_dim:
        q_in = _pad_d(query, padded_d)
        k_in = _pad_d(key, padded_d)
    else:
        q_in = query if query.stride(-1) == 1 else query.contiguous()
        k_in = key if key.stride(-1) == 1 else key.contiguous()
    # A masked V load can corrupt the last partial tile on XPU. Pad V once
    # so the output pass always reads a complete tile.
    if k_pad != k_len or padded_d != head_dim:
        v_in = value.new_zeros((batch, k_pad, kv_head_num, padded_d))
        v_in[:, :k_len, :, :head_dim].copy_(value)
    else:
        v_in = value if value.stride(-1) == 1 else value.contiguous()

    cmask = None
    bias_strides = (0, 0, 0, 0)
    if attn_bias is not None:
        # SDPA lowers boolean masks to additive bias before ATen dispatch.
        # Expand as a view so shared masks do not allocate B * H copies.
        if attn_bias.device != device or not attn_bias.is_floating_point():
            raise RuntimeError(
                "attn_bias must be a floating tensor on the query device"
            )
        shape = (batch, q_head_num, q_len, k_len)
        attn_bias = attn_bias.expand(shape)
        if attn_bias.stride(-1) > 1 and attn_bias.stride(-2) != 1:
            # XPU misreads 2-D slices such as bias[..., 1::2]. Pack only
            # distinct elements, preserving any broadcast across heads.
            unique = tuple(
                slice(1) if s == 0 else slice(None) for s in attn_bias.stride()
            )
            attn_bias = attn_bias[unique].contiguous().expand(shape)
        bias_strides = attn_bias.stride()
    if is_causal or (k_pad != k_len and bias_strides[-1] == 0):
        # A causal row i allows j <= i + k_len - q_len. A tail mask only
        # needs the first k_pad entries. Avoid a dense Q-by-K mask.
        length = k_pad + q_len - 1 if is_causal else k_pad
        cmask = torch.zeros((length,), dtype=torch.float32, device=device)
        cmask[k_len:].fill_(float("inf"))

    # Number tiles across both heads and query rows. Chunking this flat
    # range keeps the score scratch bounded even for large batch/head counts.
    tiles_per_head = triton.cdiv(q_len, BLOCK_M)
    total_tiles = batch * q_head_num * tiles_per_head
    capacity = max(1, _MAX_SCORE_ELEMENTS // (BLOCK_M * k_pad))
    chunk = min(total_tiles, capacity)
    qk_buf = torch.empty((chunk, BLOCK_M, k_pad), dtype=torch.float32, device=device)
    m_buf = torch.empty((batch, q_head_num, q_len), dtype=torch.float32, device=device)
    if compute_lse or padded_d > 128:
        lse = torch.empty(
            (batch, q_head_num, q_len), dtype=torch.float32, device=device
        )
    else:
        # Pass 2 reads each tile's row max once before overwriting the same
        # disjoint slice with the denominator when padded_d fits in one pass.
        lse = m_buf
    if not compute_lse:
        empty_lse = m_buf.new_empty((batch, q_head_num, 0))
    even_m = q_len % BLOCK_M == 0
    even_n = k_len == k_pad
    even_d = head_dim == padded_d
    out_contig_d = out.stride(3) == 1
    common = dict(
        tiles_per_head=tiles_per_head,
        GROUP_HEAD=q_head_num // kv_head_num,
        HEAD_DIM=head_dim,
        PADDED_D=padded_d,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        EVEN_M=even_m,
    )
    with torch_device_fn.device(device):
        for first_tile in range(0, total_tiles, chunk):
            grid = (min(chunk, total_tiles - first_tile),)
            _kl_sdpa_qk_m[grid](
                q_in,
                k_in,
                qk_buf,
                m_buf,
                cmask,
                attn_bias,
                softmax_scale,
                q_in.stride(0),
                q_in.stride(1),
                q_in.stride(2),
                k_in.stride(0),
                k_in.stride(1),
                k_in.stride(2),
                *bias_strides,
                q_len,
                k_len,
                k_pad,
                q_head_num,
                CAUSAL=is_causal,
                BIAS_BCAST_K=bias_strides[-1] == 0,
                BIAS_BCAST_Q=bias_strides[-2] == 0,
                EVEN_N=even_n,
                first_tile=first_tile,
                num_warps=8,
                num_stages=1,
                **common,
            )
            d_off = 0
            while d_off < padded_d:
                _kl_sdpa_lout[grid](
                    qk_buf,
                    v_in,
                    out,
                    lse,
                    m_buf,
                    v_in.stride(0),
                    v_in.stride(1),
                    v_in.stride(2),
                    out.stride(0),
                    out.stride(1),
                    out.stride(2),
                    out.stride(3),
                    q_len,
                    k_pad,
                    q_head_num,
                    first_tile=first_tile,
                    D_WIDTH=min(128, padded_d - d_off),
                    D_OFF=d_off,
                    EVEN_D=even_d,
                    OUT_CONTIG_D=out_contig_d,
                    num_warps=8,
                    num_stages=1,
                    **common,
                )
                d_off += 128
        if compute_lse:
            # Finalise ``lse = m + log(sum)``.  Pass B leaves the raw
            # denominator in ``lse``; this elementwise pass turns it into the
            # natural-log LSE.
            n_lse = batch * q_head_num * q_len
            BLOCK_LSE = 1024
            _kl_lse_finalize[(triton.cdiv(n_lse, BLOCK_LSE),)](
                lse,
                m_buf,
                lse,
                n_lse,
                BLOCK=BLOCK_LSE,
                num_warps=4,
            )
    return out, lse if compute_lse else empty_lse


def _fast_path_eligible(query, key, value, is_causal, compute_log_sumexp):
    """Single-pass fast path applies only to fully tiled BHSD shapes.

    The fast kernels load one whole ``S x D`` head tile per program with
    ``tl.arange``, so sequence lengths must be a supported power of two and
    Q/K/V must share the same head count.  Everything else keeps the general
    two-pass implementation so the operator's existing shape/head-dimension
    coverage is not reduced.

    ``is_causal and compute_log_sumexp`` is also excluded: that combination
    makes the fast log-sum-exp kernel's softmax denominator smaller than one
    (the global row max can lie in a masked column), outside the atanh series'
    range, so it is routed to the general implementation which masks ``qk``
    before the max.
    """
    _, q_heads, q_len, head_dim = query.shape
    if q_len == 128:
        # The vision path fits a whole head in one tile. The small LSE
        # approximation only covers lengths up to 64.
        return (
            not is_causal
            and not compute_log_sumexp
            and head_dim == 64
            and query.shape == key.shape == value.shape
            and query.stride() == key.stride() == value.stride()
            and (query.is_contiguous() or query.transpose(1, 2).is_contiguous())
        )
    if not query.is_contiguous():
        return (
            not compute_log_sumexp
            and q_len in _FAST_SEQ_LEN
            and head_dim in _FAST_HEAD_DIM
            and query.shape == key.shape == value.shape
            and query.stride() == key.stride() == value.stride()
            and query.transpose(1, 2).is_contiguous()
        )
    return (
        not (is_causal and compute_log_sumexp)
        and q_len in _FAST_SEQ_LEN
        and head_dim in _FAST_HEAD_DIM
        and key.shape[1] == q_heads
        and value.shape[1] == q_heads
        and key.shape[2] == q_len
        and value.shape[2] == q_len
        and key.shape[3] == head_dim
        and value.shape[3] == head_dim
    )


def _sdpa_forward_fast(query, key, value, is_causal, scale, compute_log_sumexp):
    """One-program-per-head single-pass forward for the tiled small shapes."""
    batch, head_num, seq_len, head_dim = query.shape
    softmax_scale = scale if scale is not None else 1.0 / math.sqrt(head_dim)

    q = query
    bshd = not query.is_contiguous()
    k = key if bshd or key.is_contiguous() else key.contiguous()
    v = value if bshd or value.is_contiguous() else value.contiguous()

    output = torch.empty_like(q)
    log_sum_exp = torch.empty(
        (batch, head_num, seq_len if compute_log_sumexp else 0),
        dtype=torch.float32,
        device=q.device,
    )

    grid = (batch * head_num,)
    # Small additive causal mask shared by every (batch, head) program.  Built
    # with a broadcast comparison (0.0 on/under the diagonal, -1e30 above) so
    # the kernel only needs a load+add; see the kernel comment for why the
    # in-kernel select is avoided.
    if is_causal:
        rows = torch.arange(seq_len, device=q.device)[:, None]
        cols = torch.arange(seq_len, device=q.device)[None, :]
        causal_mask = ((cols > rows).to(torch.float32) * -1.0e30).contiguous()
    else:
        causal_mask = output
    common = dict(
        H=head_num,
        S=seq_len,
        D=head_dim,
        CAUSAL=bool(is_causal),
        num_stages=1,
    )
    with torch_device_fn.device(q.device):
        _kg_sdpea_fwd_v1[grid](
            q, k, v, output, causal_mask, softmax_scale, BSHD=bshd, **common
        )
        if compute_log_sumexp:
            _kg_sdpea_lse_v1[grid](q, k, log_sum_exp, softmax_scale, **common)
    return output, log_sum_exp


def _scaled_dot_product_efficient_attention(
    query,
    key,
    value,
    attn_bias=None,
    compute_log_sumexp=False,
    dropout_p=0.0,
    is_causal=False,
    scale=None,
):
    logger.debug("GEMS_KUNLUNXIN _SCALED_DOT_PRODUCT_EFFICIENT_ATTENTION")

    assert dropout_p == 0.0, "Currently only support dropout_p=0.0"

    HEAD_DIM_Q, HEAD_DIM_K = query.shape[-1], key.shape[-1]
    HEAD_DIM_V = value.shape[-1]
    assert HEAD_DIM_Q == HEAD_DIM_K and HEAD_DIM_K == HEAD_DIM_V
    assert HEAD_DIM_K in _SUPPORTED_HEAD_DIM

    if attn_bias is None and _fast_path_eligible(
        query, key, value, is_causal, compute_log_sumexp
    ):
        output, log_sumexp = _sdpa_forward_fast(
            query, key, value, is_causal, scale, compute_log_sumexp
        )
        return output, log_sumexp, _PHILOX_SEED, _PHILOX_OFFSET

    # BHSD -> BSHD (stride views; no data movement).
    q = query.transpose(1, 2)
    k = key.transpose(1, 2)
    v = value.transpose(1, 2)

    out_bshd, log_sumexp = _sdpa_forward_bshd(
        q, k, v, is_causal, scale, attn_bias, compute_lse=compute_log_sumexp
    )

    # BSHD -> BHSD view; the lse is already the natural-log base.
    output = out_bshd.transpose(1, 2)

    return output, log_sumexp, _PHILOX_SEED, _PHILOX_OFFSET
