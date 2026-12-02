import torch
from flag_gems.runtime import backends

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
    return backends.iluvatar.flash_mla(q, k, v, softmax_scale, causal)
