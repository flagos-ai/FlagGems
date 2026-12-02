import torch

def mm_glu(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """
    Iluvatar backend mm + SwiGLU fused kernel
    TODO: replace stub with Iluvatar native high-performance kernel
    """
    out = torch.matmul(a, b)
    g, x = out.chunk(2, -1)
    return x * torch.sigmoid(g)
