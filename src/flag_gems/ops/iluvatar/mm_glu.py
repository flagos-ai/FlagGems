import torch
from flag_gems.runtime import backends

def mm_glu(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """
    Iluvatar backend mm + SwiGLU fused kernel
    TODO: replace stub with Iluvatar native high-performance kernel
    """
    return backends.iluvatar.mm_glu(a, b)
