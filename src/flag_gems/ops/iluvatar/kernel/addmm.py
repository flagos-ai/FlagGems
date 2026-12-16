import torch
from . import _iluvatar_ops

def addmm(input: torch.Tensor, m1: torch.Tensor, m2: torch.Tensor, beta: float = 1.0, alpha: float = 1.0) -> torch.Tensor:
    """
    Iluvatar backend addmm
    Native high-performance kernel
    """
    if input.device.type == "iluvatar":
        return _iluvatar_ops.addmm(input, m1, m2, beta, alpha)
    return torch.addmm(input, m1, m2, beta=beta, alpha=alpha)
