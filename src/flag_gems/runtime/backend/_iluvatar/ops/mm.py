import torch

def mm_kernel(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor = None):
    if out is None:
        return a @ b
    torch.matmul(a, b, out=out)
    return out

def addmm_kernel(bias: torch.Tensor, mat1: torch.Tensor, mat2: torch.Tensor, *, beta=1, alpha=1, out=None):
    mm_val = mat1 @ mat2
    res = beta * bias + alpha * mm_val
    if out is not None:
        out.copy_(res)
        return out
    return res
