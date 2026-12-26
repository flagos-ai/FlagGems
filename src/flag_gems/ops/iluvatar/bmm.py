import torch

try:
    import _iluvatar_ops
    HAS_ILUVATAR = True
except ImportError:
    HAS_ILUVATAR = False

def bmm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    if HAS_ILUVATAR and a.device.type == "iluvatar":
        try:
            out = torch.empty((a.shape[0], a.shape[1], b.shape[2]), device=a.device, dtype=a.dtype)
            _iluvatar_ops.bmm(a, b, out)
            return out
        except Exception:
            pass
    return torch.bmm(a, b)
