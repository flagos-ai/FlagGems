import torch
from flag_gems.runtime import backends

def flash_attn_varlen_fun(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    softmax_scale: float,
    causal: bool
) -> torch.Tensor:
    """
    Iluvatar backend varlen flash attention
    TODO: Iluvatar adaptation + performance tuning
    """
    return backends.iluvatar.flash_attn_varlen_fun(
        q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, softmax_scale, causal
    )
