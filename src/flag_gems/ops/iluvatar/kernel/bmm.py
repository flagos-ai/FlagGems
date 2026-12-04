import torch
from . import _iluvatar_ops

def bmm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """
    Iluvatar backend batch matrix multiplication
    Native high-performance kernel
    """
    if a.device.type == "iluvatar":
        return _iluvatar_ops.bmm(a, b)
    return torch.bmm(a, b)
