import torch

def bmm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    if a.device.type == "iluvatar":
        try:
            from . import _iluvatar_ops
            return _iluvatar_ops.bmm(a, b)
        except ImportError:
            pass
    return torch.bmm(a, b)
