import torch
from . import _iluvatar_ops

def mm_glu(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """
    Iluvatar backend fused mm + SwiGLU
    Native fused kernel
    """
    if a.device.type == "iluvatar":
        return _iluvatar_ops.mm_glu(a, b)
    out = torch.matmul(a, b)
    x, gate = out.chunk(2, dim=-1)
    return x * torch.nn.functional.silu(gate)
