import torch
from flag_gems.runtime import backends
from flag_gems.utils import outer_supported

@outer_supported("iluvatar")
def flash_attn_varlen_fun(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    softmax_scale: float,
    causal: bool = True
) -> torch.Tensor:
    """
    Iluvatar backend varlen flash attention kernel
    Support variable-length sequence for Prefill & Decode
    """
    return backends.iluvatar.flash_attn_varlen_kernel(
        q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, softmax_scale, causal
    )
