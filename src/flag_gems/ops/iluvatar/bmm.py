import torch

def bmm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """
    Iluvatar backend batch matrix multiplication
    TODO: replace stub with Iluvatar native high-performance kernel
    """
    return torch.bmm(a, b)
