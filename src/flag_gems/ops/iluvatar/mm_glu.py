import torch
from flag_gems.runtime import backends
from flag_gems.utils import outer_supported

@outer_supported("iluvatar")
def mm_glu(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor = None) -> torch.Tensor:
    """
    Iluvatar backend high-performance mm + SwiGLU fused kernel
    Speedup target: >=0.85 compared with baseline
    """
    out = backends.iluvatar.mm_glu_kernel(x, weight, bias)
    return out
