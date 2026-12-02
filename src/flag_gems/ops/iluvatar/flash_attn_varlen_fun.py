import torch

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
    B = cu_seqlens_q.shape[0] - 1
    q_split = q.reshape(B, max_seqlen_q, *q.shape[1:])
    k_split = k.reshape(B, max_seqlen_k, *k.shape[1:])
    v_split = v.reshape(B, max_seqlen_k, *v.shape[1:])
    return torch.nn.functional.scaled_dot_product_attention(
        q_split.transpose(1,2),
        k_split.transpose(1,2),
        v_split.transpose(1,2),
        is_causal=causal, scale=softmax_scale
    ).transpose(1,2).reshape(-1, q.shape[1], q.shape[2])
