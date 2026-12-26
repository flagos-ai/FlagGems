import torch
import triton
import triton.language as tl

from .flash_attn_varlen_spec import (
    _flash_attn_varlen_reference,
    flash_attn_varlen_fun_impl,
)


@triton.jit
def flash_attn_varlen_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    out_ptr,
    cu_seqlens_q_ptr,
    cu_seqlens_k_ptr,
    max_seqlen_q,
    max_seqlen_k,
    stride_qh,
    stride_qm,
    stride_kh,
    stride_km,
    stride_vh,
    stride_vm,
    stride_oh,
    stride_om,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    # Placeholder for the future native FlagTree Iluvatar kernel.
    pass


def flash_attn_varlen_fun(
    q,
    k,
    v,
    cu_q,
    cu_k,
    softmax_scale,
    num_heads,
    max_seqlen_q,
    max_seqlen_k,
    causal=True,
):
    """Variable-length attention entry point.

    Input layout is q: [total_q, num_heads, head_dim] and
    k/v: [total_k, num_kv_heads, head_dim]. This functional reference path is
    used until the native FlagTree kernel is implemented.
    """
    return _flash_attn_varlen_reference(
        q,
        k,
        v,
        cu_q,
        cu_k,
        softmax_scale,
        num_heads,
        max_seqlen_q,
        max_seqlen_k,
        causal,
    )


__all__ = ["flash_attn_varlen_fun"]
