import torch
from flag_gems.runtime import backends

def bmm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """
    Iluvatar backend batch matrix multiplication
    TODO: replace stub with Iluvatar native high-performance kernel
    """
    return backends.iluvatar.bmm(a, b)
