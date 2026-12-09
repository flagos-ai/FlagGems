import torch

def addmm(input, mat1, mat2, *, beta=1, alpha=1, out=None):
    """
    FlagGems / PyTorch standard addmm:
    out = beta * input + alpha * (mat1 @ mat2)
    input supports broadcast
    """
    # 后续替换成 Iluvatar 硬件 kernel 调用
    result = beta * input + alpha * torch.matmul(mat1, mat2)
    if out is not None:
        out.copy_(result)
        return out
    return result
