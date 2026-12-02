import torch
from flag_gems.runtime import backends

def mm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """
    Iluvatar backend matrix multiplication
    TODO: replace stub with Iluvatar native high-performance kernel
    """
    return backends.iluvatar.mm(a, b)
