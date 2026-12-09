import torch

def addmm(input, mat1, mat2, *, beta=1, alpha=1, out=None):
    """
    对齐 PyTorch / FlagGems 标准签名：
    addmm(input, mat1, mat2, *, beta=1, alpha=1, out=None)
    output = beta * input + alpha * (mat1 @ mat2)
    input 自动支持广播
    """
    # 广播 input（bias）
    matmul_res = torch.matmul(mat1, mat2)
    bias = torch.broadcast_to(input, matmul_res.shape)
    result = beta * bias + alpha * matmul_res

    if out is not None:
        out.copy_(result)
        return out
    return result
