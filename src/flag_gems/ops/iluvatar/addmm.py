import torch

def addmm(input: torch.Tensor, mat1: torch.Tensor, mat2: torch.Tensor, beta=1.0, alpha=1.0) -> torch.Tensor:
    """
    Iluvatar backend addmm
    TODO: replace stub with Iluvatar native high-performance kernel
    """
    return torch.addmm(input, mat1, mat2, beta=beta, alpha=alpha)
