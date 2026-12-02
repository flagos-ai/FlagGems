import torch

def flash_mla(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    softmax_scale: float,
    causal: bool
) -> torch.Tensor:
    """
    Iluvatar backend FlashMLA
    TODO: Iluvatar adaptation + performance tuning
    """
    attn = torch.matmul(q, k.transpose(-1, -2)) * softmax_scale
    if causal:
        mask = torch.triu(torch.ones_like(attn), diagonal=1).bool()
        attn.masked_fill_(mask, -1e9)
    attn = torch.softmax(attn, -1)
    return torch.matmul(attn, v)
