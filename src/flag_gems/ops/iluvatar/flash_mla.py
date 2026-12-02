import torch

def flash_mla(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, softmax_scale: float, causal: bool=False) -> torch.Tensor:
    if q.device.type == "iluvatar":
        try:
            from . import _iluvatar_ops
            return _iluvatar_ops.flash_mla(q, k, v, softmax_scale, causal)
        except ImportError:
            pass
    attn = torch.softmax(q @ k.transpose(-2,-1) * softmax_scale, dim=-1)
    if causal:
        mask = torch.tril(torch.ones(q.shape[-2], k.shape[-2], device=q.device, dtype=torch.bool))
        attn = attn.masked_fill(~mask, 0.0)
    return attn @ v
