import torch
from . import _iluvatar_ops

def flash_attn_varlen_fun(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    softmax_scale: float,
    causal: bool = False
) -> torch.Tensor:
    """
    Iluvatar backend varlen flash attention
    Memory / bandwidth optimized for variable sequence length
    """
    if q.device.type == "iluvatar":
        return _iluvatar_ops.flash_attn_varlen(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, softmax_scale, causal)
    # reference fallback
    out_list = []
    for i in range(cu_seqlens_q.shape[0] - 1):
        q_seg = q[cu_seqlens_q[i]:cu_seqlens_q[i+1]]
        k_seg = k[cu_seqlens_k[i]:cu_seqlens_k[i+1]]
        v_seg = v[cu_seqlens_k[i]:cu_seqlens_k[i+1]]
        attn = torch.softmax(q_seg @ k_seg.transpose(-2, -1) * softmax_scale, dim=-1)
        if causal:
            mask = torch.tril(torch.ones(q_seg.size(-2), k_seg.size(-2), device=q_seg.device, dtype=torch.bool))
            attn = attn.masked_fill(~mask, 0.0)
        out_list.append(attn @ v_seg)
    return torch.cat(out_list, dim=0)
