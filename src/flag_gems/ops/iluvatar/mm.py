import torch

try:
    import _iluvatar_ops
    HAS_ILUVATAR = True
except ImportError:
    HAS_ILUVATAR = False

def mm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    if HAS_ILUVATAR and a.device.type == "iluvatar":
        try:
            out = torch.empty((a.shape[0], b.shape[1]), device=a.device, dtype=a.dtype)
            _iluvatar_ops.mm(a, b, out)
            return out
        except Exception:
            # kernel未实现，自动fallback到torch
            pass
    return torch.matmul(a, b)
