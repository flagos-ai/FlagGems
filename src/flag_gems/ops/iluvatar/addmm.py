import torch

try:
    import _iluvatar_ops
    HAS_ILUVATAR = True
except ImportError:
    HAS_ILUVATAR = False

def addmm(bias: torch.Tensor, a: torch.Tensor, b: torch.Tensor, beta=1.0, alpha=1.0) -> torch.Tensor:
    if HAS_ILUVATAR and a.device.type == "iluvatar":
        try:
            out = torch.empty_like(bias)
            _iluvatar_ops.addmm(bias, a, b, out)
            return out
        except Exception:
            pass
    return torch.addmm(bias, a, b, beta=beta, alpha=alpha)
