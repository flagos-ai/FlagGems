import torch

def addmm(input, mat1, mat2, *, beta=1, alpha=1, out=None):
    """
    Align with PyTorch / FlagGems convention:
    output = beta * input + alpha * (mat1 @ mat2)
    input supports broadcast
    """
    ref = torch.addmm(input, mat1, mat2, beta=beta, alpha=alpha)
    if out is not None:
        out.copy_(ref)
        return out
    return ref
