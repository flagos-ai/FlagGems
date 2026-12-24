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

"""MetaX specialization of scaled_dot_product_attention forward.

Why this exists (issue #11494): on MetaX C550 the shared-memory limit is 64KB
per block. At head_dim=256 none of the generic ``_attn_fwd`` autotune configs
actually fit once the compiled kernel adds its m/l accumulators — even the two
whose block estimate equals 65536 bytes overflow at launch. The generic kernel
only ships ``num_stages`` in {2, 3, 4} for the small-block shapes, so there is
no genuinely-fitting candidate and ``flag_gems.scaled_dot_product_attention_forward``
raises ``OutOfResources``.

So this module provides a MetaX ``_attn_fwd`` that adds ``num_stages=1``
small-block configs (notably BLOCK_M=64, BLOCK_N=16, which needs ~49152 bytes
and leaves headroom for the accumulators). The launch-time OutOfResources retry
already in ``LibTuner`` then selects a config that fits, and the deeper-pipelined
configs are still benchmarked and preferred at the smaller head dims where they
fit, so there is no performance regression.

Second fix (non-square causal alignment): the generic kernel implements
*upper-left* causal masking (key j attended by query i iff ``j <= i``), but
MetaX's native SDPA reference uses *lower-right* alignment for non-square inputs
(``j <= i + (kv_len - q_len)``), the standard flash-attention convention. For
q_len == kv_len the two coincide, which is why only non-square causal cases
mismatched (steady ~5e-2 error, no NaN). The kernel below applies lower-right
masking (``DELTA = KV_CTX - Q_CTX``) uniformly for both MHA and grouped-query,
in a single masked pass so correctness does not depend on the DELTA-shifted band
being BLOCK_N aligned. Under lower-right with q_len > kv_len the leading queries
attend no key; those fully-masked rows are forced to 0 in the epilogue
(otherwise the finite -1e6 mask fill gives ``exp2(0)=1`` and spurious uniform
attention).

Nothing in the generic implementation is modified; the backend op registrar
(``SpecOpRegistrar``) overrides the generic forward with the function defined
here.
"""

import logging
from functools import partial

import torch
import triton
import triton.language as tl

from flag_gems import runtime
from flag_gems.ops import attention as _generic_attention
from flag_gems.ops.flash_kernel import keep
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry, libtuner
from flag_gems.utils.shape_utils import broadcasted_stride

logger = logging.getLogger(__name__)


# num_stages=1 small-block configs, the ones the generic kernel is missing.
# These are what make head_dim=256 fit inside C550's 64KB shared memory.
_METAX_STAGE1_CONFIGS = [
    triton.Config(
        {"BLOCK_M": BM, "BLOCK_N": BN, "PRE_LOAD_V": 0}, num_stages=1, num_warps=w
    )
    for BM in [64, 128]
    for BN in [16, 32]
    for w in [4, 8]
]


def _dedup_configs(configs):
    """Drop configs that are identical in block sizes, warps and stages.

    The stage-1 additions overlap with the yaml-derived configs `keep` retains
    (and their PRE_LOAD_V variants), so the raw list carries duplicates that
    would only waste autotune time. Keep the first occurrence of each.
    """
    seen = set()
    unique = []
    for cfg in configs:
        key = (
            tuple(sorted(cfg.kwargs.items())),
            cfg.num_warps,
            cfg.num_stages,
        )
        if key not in seen:
            seen.add(key)
            unique.append(cfg)
    return unique


# must_keep extends the generic SMALL_HEAD_DIM_CONFIGS with the stage-1 configs
# so `keep` retains every small-block candidate plus the two large configs it
# always keeps. The autotuner (and its launch-time OutOfResources retry) then
# has at least one genuinely-fitting config for head_dim=256.
_METAX_MUST_KEEP = _generic_attention.SMALL_HEAD_DIM_CONFIGS + _METAX_STAGE1_CONFIGS
# Mirror the generic build (yaml configs + small-head-dim configs, filtered by
# `keep`) and additionally feed in the stage-1 configs, so the result is the
# generic config set plus the stage-1 fallbacks, de-duplicated.
_METAX_CONFIGS = _dedup_configs(
    filter(
        partial(keep, must_keep=_METAX_MUST_KEEP),
        list(runtime.get_tuned_config("attention")) + _METAX_MUST_KEEP,
    )
)


@triton.jit
def _metax_attn_fwd_inner(
    acc,
    l_i,
    m_i,
    query,
    K_block_ptr,
    V_block_ptr,
    mask_block_ptr,
    stride_k_seqlen,
    stride_v_seqlen,
    stride_attn_mask_kv_seqlen,
    qk_scale,
    q_load_mask,
    lo,
    hi,
    delta,
    BLOCK_M: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_N: tl.constexpr,
    CAUSAL: tl.constexpr,
    offs_m,
    offs_n,
    KV_CTX,
    fp8_v: tl.constexpr,
    HAS_ATTN_MASK: tl.constexpr,
    PRE_LOAD_V: tl.constexpr,
    HEAD_DIM_ACTUAL: tl.constexpr,
):
    # Single masked pass over key blocks [lo, hi). Unlike the generic two-stage
    # (off-band unmasked + on-band masked) split, every block applies the causal
    # mask, so correctness never depends on the lower-right band boundary being
    # BLOCK_N aligned. `delta = KV_CTX - Q_CTX` shifts the causal diagonal to the
    # bottom-right to match MetaX's native SDPA reference.
    LOG2E = 1.44269504  # log2(e)
    hd_mask = tl.arange(0, HEAD_DIM) < HEAD_DIM_ACTUAL

    for start_n in range(lo, hi, BLOCK_N):
        kv_load_mask = (start_n + offs_n) < KV_CTX
        key = tl.load(
            K_block_ptr, mask=hd_mask[:, None] & kv_load_mask[None, :], other=0.0
        )
        if PRE_LOAD_V:
            value = tl.load(
                V_block_ptr, mask=kv_load_mask[:, None] & hd_mask[None, :], other=0.0
            )

        qk = tl.dot(query, key, allow_tf32=False)
        qk = tl.where(kv_load_mask[None, :], qk, -float("inf"))

        if HAS_ATTN_MASK:
            attn_mask = tl.load(
                mask_block_ptr,
                mask=q_load_mask[:, None] & kv_load_mask[None, :],
                other=0.0,
            )

        if CAUSAL:
            # lower-right: query i attends key j iff j <= i + delta
            mask = (offs_m[:, None] + delta) >= (start_n + offs_n[None, :])
            if HAS_ATTN_MASK:
                qk = qk * qk_scale + attn_mask
                qk *= LOG2E
                qk = qk + tl.where(mask, 0, -1.0e6)
            else:
                qk = qk * qk_scale * LOG2E + tl.where(mask, 0, -1.0e6)
        else:
            qk *= qk_scale * LOG2E
            if HAS_ATTN_MASK:
                qk = qk + attn_mask

        m_ij = tl.maximum(m_i, tl.max(qk, 1))
        qk -= m_ij[:, None]

        p = tl.math.exp2(qk)
        l_ij = tl.sum(p, 1)
        alpha = tl.math.exp2(m_i - m_ij)
        l_i = l_i * alpha + l_ij
        acc = acc * alpha[:, None]
        if not PRE_LOAD_V:
            value = tl.load(
                V_block_ptr, mask=kv_load_mask[:, None] & hd_mask[None, :], other=0.0
            )
        if fp8_v:
            p = p.to(tl.float8e5)
        else:
            p = p.to(query.dtype)
        p = p.to(value.dtype)
        acc = tl.dot(p, value, acc, allow_tf32=False)
        m_i = m_ij

        K_block_ptr += BLOCK_N * stride_k_seqlen
        V_block_ptr += BLOCK_N * stride_v_seqlen
        if HAS_ATTN_MASK:
            mask_block_ptr += BLOCK_N * stride_attn_mask_kv_seqlen

    return acc, l_i, m_i


@triton.jit
def _metax_attn_fwd(
    Q,
    K,
    V,
    attn_mask,
    sm_scale,
    M,
    Out,  #
    stride_q_batch,
    stride_q_head,
    stride_q_seqlen,
    stride_q_headsize,
    stride_k_batch,
    stride_k_head,
    stride_k_seqlen,
    stride_k_headsize,
    stride_v_batch,
    stride_v_head,
    stride_v_seqlen,
    stride_v_headsize,
    stride_attn_mask_batch,
    stride_attn_mask_head,
    stride_attn_mask_q_seqlen,
    stride_attn_mask_kv_seqlen,
    stride_o_batch,
    stride_o_head,
    stride_o_seqlen,
    stride_o_headsize,
    Z,
    q_head_num,
    kv_head_num,
    GROUP_HEAD: tl.constexpr,
    Q_CTX,
    KV_CTX,
    HEAD_DIM: tl.constexpr,
    HEAD_DIM_ACTUAL: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    STAGE: tl.constexpr,
    HAS_ATTN_MASK: tl.constexpr,
    PRE_LOAD_V: tl.constexpr,
):
    tl.static_assert(BLOCK_N <= HEAD_DIM)
    start_m = tl.program_id(0)
    off_hz = tl.program_id(1)
    batch_id = off_hz // q_head_num
    head_id = off_hz % q_head_num
    kv_head_id = head_id // GROUP_HEAD

    q_offset = (
        batch_id.to(tl.int64) * stride_q_batch + head_id.to(tl.int64) * stride_q_head
    )
    o_offset = (
        batch_id.to(tl.int64) * stride_o_batch + head_id.to(tl.int64) * stride_o_head
    )
    kv_offset = (
        batch_id.to(tl.int64) * stride_k_batch + kv_head_id.to(tl.int64) * stride_k_head
    )

    offs_headsize = tl.arange(0, HEAD_DIM)

    # initialize offsets
    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    q_load_mask = offs_m < Q_CTX
    offs_n = tl.arange(0, BLOCK_N)

    Q_block_ptr = (
        Q
        + q_offset
        + offs_m[:, None] * stride_q_seqlen
        + offs_headsize[None, :] * stride_q_headsize
    )
    K_block_ptr = (
        K
        + kv_offset
        + offs_n[None, :] * stride_k_seqlen
        + offs_headsize[:, None] * stride_k_headsize
    )
    V_block_ptr = (
        V
        + kv_offset
        + offs_n[:, None] * stride_v_seqlen
        + offs_headsize[None, :] * stride_v_headsize
    )

    if HAS_ATTN_MASK:
        attn_mask_offset = (
            batch_id.to(tl.int64) * stride_attn_mask_batch
            + head_id.to(tl.int64) * stride_attn_mask_head
        )
        mask_block_ptr = (
            attn_mask
            + attn_mask_offset
            + offs_m[:, None] * stride_attn_mask_q_seqlen
            + offs_n[None, :] * stride_attn_mask_kv_seqlen
        )
    else:
        mask_block_ptr = None

    O_block_ptr = (
        Out
        + o_offset
        + offs_m[:, None] * stride_o_seqlen
        + offs_headsize[None, :] * stride_o_headsize
    )

    m_i = tl.zeros([BLOCK_M], dtype=tl.float32) - float("inf")
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32) + 1.0
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)
    qk_scale = sm_scale
    hd_mask = offs_headsize < HEAD_DIM_ACTUAL
    query = tl.load(
        Q_block_ptr, mask=q_load_mask[:, None] & hd_mask[None, :], other=0.0
    )

    # Lower-right causal diagonal offset: query i attends key j iff
    # j <= i + (kv_len - q_len). This is the standard flash-attention non-square
    # causal convention and matches MetaX's native SDPA reference (maca3810) for
    # both MHA and grouped-query. For square inputs delta == 0 (= upper-left).
    delta = KV_CTX - Q_CTX
    if STAGE == 3:
        # keys up to the last query's diagonal in this block, clamped to kv range
        hi = tl.minimum((start_m + 1) * BLOCK_M + delta, KV_CTX)
        hi = tl.maximum(hi, 0)
        acc, l_i, m_i = _metax_attn_fwd_inner(
            acc,
            l_i,
            m_i,
            query,
            K_block_ptr,
            V_block_ptr,
            mask_block_ptr,
            stride_k_seqlen,
            stride_v_seqlen,
            stride_attn_mask_kv_seqlen,
            qk_scale,
            q_load_mask,
            0,
            hi,
            delta,
            BLOCK_M,
            HEAD_DIM,
            BLOCK_N,
            True,
            offs_m,
            offs_n,
            KV_CTX,
            V.dtype.element_ty == tl.float8e5,
            HAS_ATTN_MASK,
            PRE_LOAD_V,
            HEAD_DIM_ACTUAL,
        )
    else:
        acc, l_i, m_i = _metax_attn_fwd_inner(
            acc,
            l_i,
            m_i,
            query,
            K_block_ptr,
            V_block_ptr,
            mask_block_ptr,
            stride_k_seqlen,
            stride_v_seqlen,
            stride_attn_mask_kv_seqlen,
            qk_scale,
            q_load_mask,
            0,
            KV_CTX,
            delta,
            BLOCK_M,
            HEAD_DIM,
            BLOCK_N,
            False,
            offs_m,
            offs_n,
            KV_CTX,
            V.dtype.element_ty == tl.float8e5,
            HAS_ATTN_MASK,
            PRE_LOAD_V,
            HEAD_DIM_ACTUAL,
        )

    # epilogue
    m_i += tl.math.log2(l_i)
    acc = acc / l_i[:, None]
    if STAGE == 3:
        # Under lower-right (delta < 0, i.e. q_len > kv_len) the leading queries
        # with i + delta < 0 attend no key at all. Their row is fully masked, so
        # the finite -1e6 fill would give exp2(0)=1 and spurious uniform
        # attention; force those rows to 0 to match native's empty-softmax
        # output. For upper-left (delta 0) and q_len <= kv_len this is a no-op.
        acc = tl.where((offs_m[:, None] + delta) < 0, 0.0, acc)
    m_ptrs = M + off_hz * Q_CTX + offs_m
    tl.store(m_ptrs, m_i, mask=q_load_mask)
    tl.store(
        O_block_ptr,
        acc.to(Out.type.element_ty),
        mask=q_load_mask[:, None] & hd_mask[None, :],
    )


# MetaX _attn_fwd: lower-right causal kernel + MetaX-fitting autotune configs.
_attn_fwd = libentry()(
    libtuner(
        configs=_METAX_CONFIGS,
        key=["KV_CTX", "HEAD_DIM"],
    )(_metax_attn_fwd)
)


def scaled_dot_product_attention_forward(
    query,
    key,
    value,
    attn_mask=None,
    dropout_p=0.0,
    is_causal=False,
    scale=None,
    enable_gqa=False,
):
    # Host plumbing mirrors the generic forward; it differs only in launching
    # the MetaX-configured _attn_fwd above. Keep it in sync with the generic
    # flag_gems/ops/attention.py:scaled_dot_product_attention_forward.
    logger.debug("GEMS_METAX SCALED_DOT_PRODUCT_ATTENTION_FORWARD")
    # shape constraints
    HEAD_DIM_Q, HEAD_DIM_K = query.shape[-1], key.shape[-1]
    # when v is in float8_e5m2 it is transposed.
    HEAD_DIM_V = value.shape[-1]
    assert HEAD_DIM_Q == HEAD_DIM_K and HEAD_DIM_K == HEAD_DIM_V
    assert dropout_p == 0.0, "Currenty only support dropout_p=0.0"

    o = torch.empty_like(query, dtype=value.dtype)

    stage = 3 if is_causal else 1

    if scale is None:
        sm_scale = 1.0 / (HEAD_DIM_K**0.5)
    else:
        sm_scale = scale

    # Triton kernels require HEAD_DIM (constexpr block size) to be a power of 2.
    # We pass HEAD_DIM = next_power_of_2(HEAD_DIM_K) as the SRAM block size and
    # HEAD_DIM_ACTUAL = HEAD_DIM_K as the real dimension, then mask inside the kernel.
    # No tensor padding needed.
    HEAD_DIM_ACTUAL = HEAD_DIM_K
    HEAD_DIM_K = triton.next_power_of_2(HEAD_DIM_K)

    q_head_num = query.shape[1]
    kv_head_num = key.shape[1]
    assert enable_gqa or q_head_num == kv_head_num, (
        f"q_head_num {q_head_num} != kv_head_num {kv_head_num}, "
        "enable_gqa must be True to support different head numbers."
    )

    grid = lambda args: (  # noqa: E731
        triton.cdiv(query.shape[2], args["BLOCK_M"]),
        query.shape[0] * query.shape[1],
        1,
    )

    if attn_mask is not None:
        HAS_ATTN_MASK = True
        if attn_mask.dtype == torch.bool:
            attn_mask = attn_mask.to(query.dtype) * -1.0e6
        # The kernel indexes the full [B, H_q, S_q, S_k] attention matrix.
        # Singleton and omitted mask dimensions must therefore have zero stride.
        (
            stride_attn_mask_batch,
            stride_attn_mask_head,
            stride_attn_mask_q_seqlen,
            stride_attn_mask_kv_seqlen,
        ) = broadcasted_stride(
            attn_mask.shape,
            attn_mask.stride(),
            (query.shape[0], q_head_num, query.shape[2], key.shape[2]),
        )
    else:
        HAS_ATTN_MASK = False
        stride_attn_mask_batch = 1
        stride_attn_mask_head = 1
        stride_attn_mask_q_seqlen = 1
        stride_attn_mask_kv_seqlen = 1

    M = torch.empty(
        (query.shape[0], query.shape[1], query.shape[2]),
        device=query.device,
        dtype=torch.float32,
    )

    with torch_device_fn.device(query.device):
        _attn_fwd[grid](
            query,
            key,
            value,
            attn_mask,
            sm_scale,
            M,
            o,  #
            query.stride(0),
            query.stride(1),
            query.stride(2),
            query.stride(3),  #
            key.stride(0),
            key.stride(1),
            key.stride(2),
            key.stride(3),  #
            value.stride(0),
            value.stride(1),
            value.stride(2),
            value.stride(3),  #
            stride_attn_mask_batch,
            stride_attn_mask_head,
            stride_attn_mask_q_seqlen,
            stride_attn_mask_kv_seqlen,  #
            o.stride(0),
            o.stride(1),
            o.stride(2),
            o.stride(3),  #
            query.shape[0],
            q_head_num,
            kv_head_num,  #
            q_head_num // kv_head_num,  # group_head
            query.shape[2],  #
            key.shape[2],  #
            HEAD_DIM_K,  #
            HEAD_DIM_ACTUAL=HEAD_DIM_ACTUAL,  #
            STAGE=stage,  #
            HAS_ATTN_MASK=HAS_ATTN_MASK,  #
        )
    return o, M


class ScaleDotProductAttention(torch.autograd.Function):
    # Same autograd wrapper as the generic one, but the forward routes through
    # the MetaX-configured forward above so the autograd-aware entry point
    # (flag_gems.scaled_dot_product_attention, which the accuracy tests and
    # training use) also gets a config that fits C550 at head_dim=256. The
    # backward reuses the generic kernel: MetaX supplies 64KB-fitting tile
    # configs for it in _metax/tune_configs.yaml (attention_bwd) and passes
    # causal_delta so the causal mask matches the forward's lower-right
    # alignment on non-square inputs (#2849).
    @staticmethod
    def forward(
        ctx,
        query,
        key,
        value,
        attn_mask=None,
        dropout_p=0.0,
        is_causal=False,
        scale=None,
        enable_gqa=False,
    ):
        sm_scale = scale if scale is not None else 1.0 / (key.shape[-1] ** 0.5)
        o, M = scaled_dot_product_attention_forward(
            query,
            key,
            value,
            attn_mask,
            dropout_p,
            is_causal,
            sm_scale,
            enable_gqa,
        )

        ctx.save_for_backward(query, key, value, o, M)
        ctx.sm_scale = sm_scale
        ctx.causal = is_causal
        ctx.enable_gqa = enable_gqa
        return o

    @staticmethod
    def backward(ctx, do):
        query, key, value, o, M = ctx.saved_tensors
        is_causal = ctx.causal
        enable_gqa = ctx.enable_gqa
        sm_scale = ctx.sm_scale
        # The forward kernel applies lower-right causal alignment for
        # non-square inputs (key j visible iff j <= i + kv_len - q_len), so the
        # backward mask must use the same offset.
        causal_delta = key.shape[2] - query.shape[2]
        dq, dk, dv = _generic_attention.scaled_dot_product_attention_backward(
            do,
            query,
            key,
            value,
            o,
            M,
            attn_mask=None,
            dropout_p=0.0,
            is_causal=is_causal,
            scale=sm_scale,
            enable_gqa=enable_gqa,
            causal_delta=causal_delta,
        )
        return dq, dk, dv, None, None, None, None, None


def scaled_dot_product_attention(
    query,
    key,
    value,
    attn_mask=None,
    dropout_p=0.0,
    is_causal=False,
    scale=None,
    enable_gqa=False,
):
    return ScaleDotProductAttention.apply(
        query,
        key,
        value,
        attn_mask,
        dropout_p,
        is_causal,
        scale,
        enable_gqa,
    )
