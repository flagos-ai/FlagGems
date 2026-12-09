import torch

def addmm(bias, mat1, mat2, *, beta=1, alpha=1):
    """
    Standard signature: addmm(bias, mat1, mat2, *, beta=1, alpha=1)
    Formula: out = beta * bias + alpha * (mat1 @ mat2)
    Support bias broadcasting, consistent with PyTorch.
    """
    mm_out = torch.matmul(mat1, mat2)
    out_shape = mm_out.shape
    bias_broad = torch.broadcast_to(bias, out_shape)
    return beta * bias_broad + alpha * mm_out
