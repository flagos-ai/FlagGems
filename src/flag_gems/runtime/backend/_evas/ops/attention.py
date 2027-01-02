import logging

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn

from ..utils.double_die import is_double_die_enabled
from ..utils.entry import libentry
from .flash_api import mha_fwd, mha_varlan_fwd, mha_varlan_fwd_opt

logger = logging.getLogger(__name__)


def _pad_head_dim(tensor: torch.Tensor, padded_head_dim: int) -> torch.Tensor:
    """Zero-pad the last dimension using slice copy instead of slow F.pad."""
    original_head_dim = tensor.shape[-1]
    padded = torch.zeros(
        (*tensor.shape[:-1], padded_head_dim),
        dtype=tensor.dtype,
        device=tensor.device,
    )
    padded[..., :original_head_dim].copy_(tensor)
    return padded


def flash_attention_forward(
    query,
    key,
    value,
    cumulative_sequence_length_q,
    cumulative_sequence_length_k,
    max_q,
    max_k,
    dropout_p,
    is_causal,
    return_debug_mask,
    *,
    scale=None,
    softcap=0.0,
    window_size_left=None,
    window_size_right=None,
    seqused_k=None,
    alibi_slopes=None,
    disable_splitkv=False,
):
    logger.debug("GEMS_EVAS FLASH_ATTENTION_FORWARD")
    assert (
        cumulative_sequence_length_q is None and cumulative_sequence_length_k is None
    ), "varlen is not supported yet."

    head_dim_q, head_dim_k = query.shape[-1], key.shape[-1]
    head_dim_v = value.shape[-1]
    assert head_dim_q == head_dim_k and head_dim_k == head_dim_v
    original_head_dim = head_dim_k
    supported_head_dims = (16, 32, 64, 96, 128, 192, 256)
    if head_dim_k not in supported_head_dims:
        padded_head_dim = next(
            (dim for dim in supported_head_dims if dim >= head_dim_k), None
        )
        assert padded_head_dim is not None, (
            f"Unsupported head dim {head_dim_k}, "
            f"max supported is {supported_head_dims[-1]}"
        )
        query = _pad_head_dim(query, padded_head_dim)
        key = _pad_head_dim(key, padded_head_dim)
        value = _pad_head_dim(value, padded_head_dim)
        head_dim_k = padded_head_dim

    softmax_scale = scale or 1.0 / (original_head_dim**0.5)
    non_null_window_left = window_size_left if window_size_left is not None else -1
    non_null_window_right = window_size_right if window_size_right is not None else -1

    out = torch.empty_like(query)
    out, _, _, _, lse, philox_seed, philox_offset, p = mha_fwd(
        query,
        key,
        value,
        out,
        alibi_slopes,
        dropout_p,
        softmax_scale,
        is_causal,
        non_null_window_left,
        non_null_window_right,
        softcap,
        return_debug_mask,
        disable_splitkv=disable_splitkv,
    )

    if head_dim_k != original_head_dim:
        out = out[..., :original_head_dim]
    return out, lse, philox_seed, philox_offset, p


def _materialize_bshd_view(t):
    bhsd = t.transpose(1, 2)
    if bhsd.is_contiguous():
        return t
    return bhsd.contiguous().transpose(1, 2)


def _flash_attention_forward(
    query,
    key,
    value,
    cumulative_sequence_length_q,
    cumulative_sequence_length_k,
    max_q,
    max_k,
    dropout_p,
    is_causal,
    return_debug_mask,
    *,
    scale=None,
    window_size_left=None,
    window_size_right=None,
    seqused_k=None,
    alibi_slopes=None,
):
    logger.debug("GEMS_EVAS _FLASH_ATTENTION_FORWARD")
    query = _materialize_bshd_view(query)
    key = _materialize_bshd_view(key)
    value = _materialize_bshd_view(value)
    return flash_attention_forward(
        query,
        key,
        value,
        cumulative_sequence_length_q,
        cumulative_sequence_length_k,
        max_q,
        max_k,
        dropout_p,
        is_causal,
        return_debug_mask,
        scale=scale,
        window_size_left=window_size_left,
        window_size_right=window_size_right,
        seqused_k=seqused_k,
        alibi_slopes=alibi_slopes,
    )


def _resolve_varlen_max_seqlen(max_seqlen, fallback: int) -> int:
    if isinstance(max_seqlen, torch.Tensor):
        if max_seqlen.device.type == "cpu":
            return int(max_seqlen.item())
        # Avoid a D2H host sync on device scalar metadata tensors; the EVAS
        # varlen kernel derives per-sequence bounds from cu_seqlens/seqused_k
        # and skips out-of-range query blocks via valid_m_block.
        # A batch count cannot bound the longest sequence by the average.
        # This safe upper bound can launch up to batch_size times more query
        # blocks for equal lengths. Pass a host maximum when known to avoid it.
        return int(fallback)
    if hasattr(max_seqlen, "item"):
        return int(max_seqlen.item())
    return int(max_seqlen)


def _flash_attn_varlen_evas(
    q,
    k,
    v,
    max_seqlen_q,
    cu_seqlens_q,
    max_seqlen_k,
    cu_seqlens_k,
    seqused_k,
    dropout_p,
    softmax_scale,
    causal,
    window_size,
    softcap,
    alibi_slopes,
    return_softmax_lse,
    block_table,
    out,
    lse=None,
    optimized=False,
):
    assert (
        cu_seqlens_k is not None or seqused_k is not None
    ), "cu_seqlens_k or seqused_k must be provided"
    assert (
        cu_seqlens_k is None or seqused_k is None
    ), "cu_seqlens_k and seqused_k cannot be provided at the same time"
    assert (
        block_table is None or seqused_k is not None
    ), "seqused_k must be provided if block_table is provided"
    if softmax_scale is None:
        softmax_scale = q.shape[-1] ** (-0.5)
    if window_size is None:
        real_window_size = (-1, -1)
    else:
        assert len(window_size) == 2
        real_window_size = (window_size[0], window_size[1])

    q, k, v = [x.contiguous() if x.stride(-1) != 1 else x for x in (q, k, v)]
    max_seqlen_q = _resolve_varlen_max_seqlen(max_seqlen_q, q.shape[0])
    k_fallback = (
        block_table.shape[1] * k.shape[1] if block_table is not None else k.shape[0]
    )
    max_seqlen_k = _resolve_varlen_max_seqlen(max_seqlen_k, k_fallback)
    if optimized:
        result, _, _, _, softmax_lse, *_ = mha_varlan_fwd_opt(
            q,
            k,
            v,
            out,
            lse,
            cu_seqlens_q,
            cu_seqlens_k,
            seqused_k,
            None,
            block_table,
            alibi_slopes,
            max_seqlen_q,
            max_seqlen_k,
            dropout_p,
            softmax_scale,
            False,
            causal,
            real_window_size[0],
            real_window_size[1],
            softcap,
            return_softmax_lse and dropout_p > 0,
            None,
        )
    else:
        result, _, _, _, softmax_lse, *_ = mha_varlan_fwd(
            q,
            k,
            v,
            out,
            cu_seqlens_q,
            cu_seqlens_k,
            seqused_k,
            None,
            block_table,
            alibi_slopes,
            max_seqlen_q,
            max_seqlen_k,
            dropout_p,
            softmax_scale,
            False,
            causal,
            real_window_size[0],
            real_window_size[1],
            softcap,
            return_softmax_lse and dropout_p > 0,
            None,
        )
    return (result, softmax_lse) if return_softmax_lse else result


def flash_attn_varlen_func(
    q,
    k,
    v,
    max_seqlen_q,
    cu_seqlens_q,
    max_seqlen_k,
    cu_seqlens_k=None,
    seqused_k=None,
    q_v=None,
    dropout_p=0.0,
    softmax_scale=None,
    causal=False,
    window_size=None,
    softcap=0.0,
    alibi_slopes=None,
    deterministic=False,
    return_attn_probs=False,
    block_table=None,
    return_softmax_lse=False,
    out=None,
    scheduler_metadata=None,
    q_descale=None,
    k_descale=None,
    v_descale=None,
    s_aux=None,
    num_splits: int = 0,
    cp_world_size: int = 1,
    cp_rank: int = 0,
    cp_tot_seqused_k=None,
    fa_version: int = 2,
):
    logger.debug("GEMS_EVAS FLASH_ATTN_VARLEN_FUNC")
    if fa_version != 2:
        raise RuntimeError("Only FA2 is implemented.")
    if num_splits > 0:
        raise RuntimeError("num_splits > 0 is not implemented in GEMS.")
    return _flash_attn_varlen_evas(
        q,
        k,
        v,
        max_seqlen_q,
        cu_seqlens_q,
        max_seqlen_k,
        cu_seqlens_k,
        seqused_k,
        dropout_p,
        softmax_scale,
        causal,
        window_size,
        softcap,
        alibi_slopes,
        return_softmax_lse,
        block_table,
        out,
    )


def flash_attn_varlen_opt_func(
    q,
    k,
    v,
    max_seqlen_q,
    cu_seqlens_q,
    max_seqlen_k,
    cu_seqlens_k=None,
    seqused_k=None,
    q_v=None,
    dropout_p=0.0,
    softmax_scale=None,
    causal=False,
    window_size=None,
    softcap=0.0,
    alibi_slopes=None,
    deterministic=False,
    return_attn_probs=False,
    block_table=None,
    return_softmax_lse=False,
    out=None,
    lse=None,
    scheduler_metadata=None,
    q_descale=None,
    k_descale=None,
    v_descale=None,
    s_aux=None,
    num_splits: int = 0,
    cp_world_size: int = 1,
    cp_rank: int = 0,
    cp_tot_seqused_k=None,
    fa_version: int = 2,
):
    logger.debug("GEMS_EVAS FLASH_ATTN_VARLEN_OPT_FUNC")
    if fa_version != 2:
        raise RuntimeError("Only FA2 is implemented.")
    if num_splits > 0:
        raise RuntimeError("num_splits > 0 is not implemented in GEMS.")
    return _flash_attn_varlen_evas(
        q,
        k,
        v,
        max_seqlen_q,
        cu_seqlens_q,
        max_seqlen_k,
        cu_seqlens_k,
        seqused_k,
        dropout_p,
        softmax_scale,
        causal,
        window_size,
        softcap,
        alibi_slopes,
        return_softmax_lse,
        block_table,
        out,
        lse=lse,
        optimized=True,
    )


# Modified from Triton tutorial: https://triton-lang.org/main/getting-started/tutorials/06-fused-attention.html
@triton.jit
def _attn_fwd_inner(
    acc,
    l_i,
    m_i,
    query,
    K_base,
    V_base,
    mask_base,
    stride_k_seqlen,
    stride_v_seqlen,
    stride_attn_mask_kv_seqlen,
    q_start,
    start_m,
    qk_scale,
    q_load_mask,
    BLOCK_M: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_N: tl.constexpr,
    STAGE: tl.constexpr,
    offs_m_local: tl.constexpr,
    offs_m_global: tl.constexpr,
    offs_n: tl.constexpr,
    KV_CTX,
    fp8_v: tl.constexpr,
    HAS_ATTN_MASK: tl.constexpr,
    PRE_LOAD_V: tl.constexpr,
):
    # range of values handled by this stage
    # Avoid integer division on start_m so FlagTree's affine analyzer keeps
    # causal attention in zero-copy local dual-die mode.
    global_start_m = q_start + start_m * BLOCK_M
    if BLOCK_M >= BLOCK_N:
        aligned_start_m = global_start_m
    else:
        aligned_start_m = 0

    if STAGE == 1:
        lo, hi = 0, aligned_start_m
    elif STAGE == 2:
        lo, hi = aligned_start_m, global_start_m + BLOCK_M
    else:
        lo, hi = 0, KV_CTX

    LOG2E = 1.44269504  # log2(e) constant

    # Pure-affine start_n indexing (no loop-carried pointers) unlocks FlagTree local dual-die.
    for start_n in range(lo, hi, BLOCK_N):
        col_n = start_n + offs_n
        kv_load_mask = col_n < KV_CTX
        # -- compute qk ----
        key = tl.load(
            K_base + col_n[None, :] * stride_k_seqlen,
            mask=kv_load_mask[None, :],
            other=0.0,
        )
        if PRE_LOAD_V:
            value = tl.load(
                V_base + col_n[:, None] * stride_v_seqlen,
                mask=kv_load_mask[:, None],
                other=0.0,
            )

        qk = tl.dot(query, key, allow_tf32=False)
        # incase not divisible.
        qk = tl.where(kv_load_mask[None, :], qk, -float("inf"))

        if HAS_ATTN_MASK:
            attn_mask = tl.load(
                mask_base + col_n[None, :] * stride_attn_mask_kv_seqlen,
                mask=q_load_mask[:, None] & kv_load_mask[None, :],
                other=0.0,
            )

        if STAGE == 2:
            mask = offs_m_global[:, None] >= col_n[None, :]

            if HAS_ATTN_MASK:
                qk = qk * qk_scale + attn_mask
                qk *= LOG2E
                qk = qk + tl.where(mask, 0, -1.0e6)
            else:
                qk = qk * qk_scale * LOG2E + tl.where(mask, 0, -1.0e6)

            m_ij = tl.maximum(m_i, tl.max(qk, 1))
            qk -= m_ij[:, None]
        else:
            qk *= qk_scale * LOG2E
            if HAS_ATTN_MASK:
                qk = qk + attn_mask
            m_ij = tl.maximum(m_i, tl.max(qk, 1))
            qk = qk - m_ij[:, None]

        p = tl.math.exp2(qk)
        l_ij = tl.sum(p, 1)
        # -- update m_i and l_i
        alpha = tl.math.exp2(m_i - m_ij)
        l_i = l_i * alpha + l_ij
        # -- update output accumulator --
        acc = acc * alpha[:, None]
        # update acc
        if not PRE_LOAD_V:
            value = tl.load(
                V_base + col_n[:, None] * stride_v_seqlen,
                mask=kv_load_mask[:, None],
                other=0.0,
            )
        if fp8_v:
            p = p.to(tl.float8e5)
        else:
            p = p.to(query.dtype)
        p = p.to(value.dtype)
        acc = tl.dot(p, value, acc, allow_tf32=False)
        # update m_i and l_i
        m_i = m_ij

    return acc, l_i, m_i


@triton.jit
def _attn_fwd_body(
    Q,
    K,
    V,
    attn_mask,
    sm_scale,
    Out,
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
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    STAGE: tl.constexpr,
    HAS_ATTN_MASK: tl.constexpr,
    PRE_LOAD_V: tl.constexpr,
    start_m,
    head_id,
    batch_id,
    q_start,
):
    if GROUP_HEAD == 1:
        kv_head_id = head_id
    else:
        kv_head_id = head_id // GROUP_HEAD

    q_offset = batch_id * stride_q_batch + head_id * stride_q_head
    o_offset = batch_id * stride_o_batch + head_id * stride_o_head
    k_offset = batch_id * stride_k_batch + kv_head_id * stride_k_head
    v_offset = batch_id * stride_v_batch + kv_head_id * stride_v_head

    offs_headsize = tl.arange(0, HEAD_DIM)

    # initialize offsets
    offs_m_local = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_m_global = q_start + offs_m_local
    q_load_mask = offs_m_local < Q_CTX
    offs_n = tl.arange(0, BLOCK_N)

    Q_block_ptr = (
        Q
        + q_offset
        + offs_m_local[:, None] * stride_q_seqlen
        + offs_headsize[None, :] * stride_q_headsize
    )
    K_base = K + k_offset + offs_headsize[:, None] * stride_k_headsize
    V_base = V + v_offset + offs_headsize[None, :] * stride_v_headsize

    if HAS_ATTN_MASK:
        attn_mask_offset = (
            batch_id * stride_attn_mask_batch + head_id * stride_attn_mask_head
        )
        mask_base = (
            attn_mask
            + attn_mask_offset
            + offs_m_global[:, None] * stride_attn_mask_q_seqlen
        )
    else:
        mask_base = None

    O_block_ptr = (
        Out
        + o_offset
        + offs_m_local[:, None] * stride_o_seqlen
        + offs_headsize[None, :] * stride_o_headsize
    )

    # initialize pointer to m and l
    m_i = tl.zeros([BLOCK_M], dtype=tl.float32) - float("inf")
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32) + 1.0
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)
    qk_scale = sm_scale
    # load query: it will stay in SRAM throughout
    query = tl.load(Q_block_ptr, mask=q_load_mask[:, None], other=0.0)
    # stage 1: off-band
    # For causal = True, STAGE = 3 and _attn_fwd_inner gets 1 as its STAGE
    # For causal = False, STAGE = 1, and _attn_fwd_inner gets 3 as its STAGE
    if STAGE & 1:
        acc, l_i, m_i = _attn_fwd_inner(
            acc,
            l_i,
            m_i,
            query,
            K_base,
            V_base,
            mask_base,
            stride_k_seqlen,
            stride_v_seqlen,
            stride_attn_mask_kv_seqlen,
            q_start,
            start_m,
            qk_scale,
            q_load_mask,
            BLOCK_M,
            HEAD_DIM,
            BLOCK_N,
            4 - STAGE,
            offs_m_local,
            offs_m_global,
            offs_n,
            KV_CTX,
            V.dtype.element_ty == tl.float8e5,
            HAS_ATTN_MASK,
            PRE_LOAD_V,
        )
    # stage 2: on-band
    if STAGE & 2:
        acc, l_i, m_i = _attn_fwd_inner(
            acc,
            l_i,
            m_i,
            query,
            K_base,
            V_base,
            mask_base,
            stride_k_seqlen,
            stride_v_seqlen,
            stride_attn_mask_kv_seqlen,
            q_start,
            start_m,
            qk_scale,
            q_load_mask,
            BLOCK_M,
            HEAD_DIM,
            BLOCK_N,
            2,
            offs_m_local,
            offs_m_global,
            offs_n,
            KV_CTX,
            V.dtype.element_ty == tl.float8e5,
            HAS_ATTN_MASK,
            PRE_LOAD_V,
        )
    # epilogue
    acc = acc / l_i[:, None]
    tl.store(O_block_ptr, acc.to(Out.type.element_ty), mask=q_load_mask[:, None])


@libentry()
@triton.jit
def _attn_fwd_kernel(
    Q,
    K,
    V,
    attn_mask,
    sm_scale,
    Out,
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
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    STAGE: tl.constexpr,
    HAS_ATTN_MASK: tl.constexpr,
    PRE_LOAD_V: tl.constexpr,
):
    start_m = tl.program_id(axis=0)
    head_id = tl.program_id(axis=1)
    batch_id = tl.program_id(axis=2)

    return _attn_fwd_body(
        Q,
        K,
        V,
        attn_mask,
        sm_scale,
        Out,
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
        GROUP_HEAD,
        Q_CTX,
        KV_CTX,
        HEAD_DIM,
        BLOCK_M,
        BLOCK_N,
        STAGE,
        HAS_ATTN_MASK,
        PRE_LOAD_V,
        start_m,
        head_id,
        batch_id,
        0,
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
    logger.debug("GEMS_EVAS SCALED_DOT_PRODUCT_ATTENTION_FORWARD")
    # shape constraints
    HEAD_DIM_Q, HEAD_DIM_K = query.shape[-1], key.shape[-1]
    # when v is in float8_e5m2 it is transposed.
    HEAD_DIM_V = value.shape[-1]
    assert HEAD_DIM_Q == HEAD_DIM_K and HEAD_DIM_K == HEAD_DIM_V
    assert dropout_p == 0.0, "Currenty only support dropout_p=0.0"

    stage = 3 if is_causal else 1

    if scale is None:
        sm_scale = 1.0 / (HEAD_DIM_K**0.5)
    else:
        sm_scale = scale

    q_head_num = query.shape[1]
    kv_head_num = key.shape[1]
    assert enable_gqa or q_head_num == kv_head_num, (
        f"q_head_num {q_head_num} != kv_head_num {kv_head_num}, "
        "enable_gqa must be True to support different head numbers."
    )

    if query.shape[2] == 0:
        return torch.empty_like(query, dtype=value.dtype)

    supported_head_dims = (16, 32, 64, 128, 256)
    original_head_dim = HEAD_DIM_K
    need_padded = HEAD_DIM_K not in supported_head_dims

    if need_padded:
        padded_head_dim = next(
            (dim for dim in supported_head_dims if dim >= HEAD_DIM_K),
            None,
        )
        assert padded_head_dim is not None, f"HEAD_DIM_K {HEAD_DIM_K} is not supported."
        query = _pad_head_dim(query, padded_head_dim)
        key = _pad_head_dim(key, padded_head_dim)
        value = _pad_head_dim(value, padded_head_dim)
        HEAD_DIM_K = padded_head_dim

    q_seq_len = query.shape[2]
    block_m = 16 if q_seq_len <= 16 else (32 if q_seq_len <= 32 else 64)
    block_n = 64
    grid = (
        triton.cdiv(q_seq_len, block_m),
        q_head_num,
        query.shape[0],
    )

    if attn_mask is not None:
        HAS_ATTN_MASK = True
        if attn_mask.dtype == torch.bool:
            attn_mask = attn_mask.to(query.dtype) * -1.0e6
        stride_attn_mask_batch = attn_mask.stride(0)
        stride_attn_mask_head = attn_mask.stride(1)
        stride_attn_mask_q_seqlen = attn_mask.stride(2)
        stride_attn_mask_kv_seqlen = attn_mask.stride(3)
    else:
        HAS_ATTN_MASK = False
        stride_attn_mask_batch = 1
        stride_attn_mask_head = 1
        stride_attn_mask_q_seqlen = 1
        stride_attn_mask_kv_seqlen = 1

    if query.device.type == "lpu" and is_double_die_enabled():
        if query.shape[0] > 1:
            split_dim = 0
        elif not is_causal and q_head_num > 1:
            split_dim = 1
        else:
            split_dim = None
        o = torch.ops.lpu.empty_with_format(
            list(query.shape),
            dtype=value.dtype,
            device=query.device,
            split_dim=split_dim,
            die_affinity=None if split_dim is not None else 0,
        )
    else:
        o = torch.empty_like(query, dtype=value.dtype)

    with torch_device_fn.device(query.device):
        _attn_fwd_kernel[grid](
            query,
            key,
            value,
            attn_mask,
            sm_scale,
            o,
            query.stride(0),
            query.stride(1),
            query.stride(2),
            query.stride(3),
            key.stride(0),
            key.stride(1),
            key.stride(2),
            key.stride(3),
            value.stride(0),
            value.stride(1),
            value.stride(2),
            value.stride(3),
            stride_attn_mask_batch,
            stride_attn_mask_head,
            stride_attn_mask_q_seqlen,
            stride_attn_mask_kv_seqlen,
            o.stride(0),
            o.stride(1),
            o.stride(2),
            o.stride(3),
            query.shape[0],
            q_head_num,
            kv_head_num,
            q_head_num // kv_head_num,
            q_seq_len,
            key.shape[2],
            HEAD_DIM_K,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            STAGE=stage,
            HAS_ATTN_MASK=HAS_ATTN_MASK,
            PRE_LOAD_V=False,
            num_warps=1,
            num_stages=1,
        )
    return o[..., :original_head_dim].contiguous() if need_padded else o


class ScaleDotProductAttention(torch.autograd.Function):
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

        return scaled_dot_product_attention_forward(
            query,
            key,
            value,
            attn_mask,
            dropout_p,
            is_causal,
            sm_scale,
            enable_gqa,
        )

    @staticmethod
    def backward(ctx, do):
        raise RuntimeError(
            "EVAS scaled_dot_product_attention does not support backward yet."
        )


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
    logger.debug("GEMS_EVAS SCALED_DOT_PRODUCT_ATTENTION")
    if not torch.is_grad_enabled() or not (
        query.requires_grad or key.requires_grad or value.requires_grad
    ):
        sm_scale = scale if scale is not None else 1.0 / (key.shape[-1] ** 0.5)
        return scaled_dot_product_attention_forward(
            query,
            key,
            value,
            attn_mask,
            dropout_p,
            is_causal,
            sm_scale,
            enable_gqa,
        )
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
