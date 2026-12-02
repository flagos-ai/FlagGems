import torch

def mm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """
    Iluvatar backend matrix multiplication
    TODO: replace stub with Iluvatar native high-performance kernel
    """
    return torch.matmul(a, b)
