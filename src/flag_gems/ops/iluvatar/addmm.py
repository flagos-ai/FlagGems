import torch

def addmm(input: torch.Tensor, m1: torch.Tensor, m2: torch.Tensor, beta: float = 1.0, alpha: float = 1.0) -> torch.Tensor:
    if input.device.type == "iluvatar":
        try:
            from . import _iluvatar_ops
            return _iluvatar_ops.addmm(input, m1, m2, beta, alpha)
        except ImportError:
            pass
    return torch.addmm(input, m1, m2, beta=beta, alpha=alpha)
