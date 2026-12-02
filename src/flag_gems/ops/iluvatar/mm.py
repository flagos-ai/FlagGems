import torch

def mm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    if a.device.type == "iluvatar":
        try:
            from . import _iluvatar_ops
            return _iluvatar_ops.mm(a, b)
        except ImportError:
            pass
    return torch.matmul(a, b)
