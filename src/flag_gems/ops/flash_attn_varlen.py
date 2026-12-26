import torch
import triton
import triton.language as tl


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
    # ========== 这里替换成你自己的kernel逻辑 ==========
    pass


def flash_attn_varlen(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k):
    """
    Varlen FlashAttention for IX backend
    Args:
        q: [total_q, head_dim]
        k: [total_k, head_dim]
        v: [total_k, head_dim]
        cu_seqlens_q: int32, [batch+1], 0 ~ total_q
        cu_seqlens_k: int32, [batch+1], 0 ~ total_k
        max_seqlen_q: int
        max_seqlen_k: int
    Returns:
        out: [total_q, head_dim]
    """
    out = torch.empty_like(q)
    batch = cu_seqlens_q.shape[0] - 1
    grid = (batch,)
    flash_attn_varlen_kernel[grid](
        q,
        k,
        v,
        out,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        q.stride(0),
        q.stride(1),
        k.stride(0),
        k.stride(1),
        v.stride(0),
        v.stride(1),
        out.stride(0),
        out.stride(1),
        BLOCK_M=64,
        BLOCK_N=64,
    )
    return out
