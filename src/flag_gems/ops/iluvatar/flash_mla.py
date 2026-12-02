import torch

try:
    import _iluvatar_ops
    HAS_ILUVATAR = True
except ImportError:
    HAS_ILUVATAR = False

def flash_mla(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    if HAS_ILUVATAR and q.device.type == "iluvatar":
        try:
            out = torch.empty_like(q)
            _iluvatar_ops.flash_mla(q, k, v, out)
            return out
        except Exception:
            pass
    # fallback: torch naive mla
    return torch.nn.functional.scaled_dot_product_attention(q, k, v)
