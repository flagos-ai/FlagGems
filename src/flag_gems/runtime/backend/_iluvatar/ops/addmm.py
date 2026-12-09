import torch

def addmm(input, mat1, mat2, *, beta=1, alpha=1, out=None):
    """
    Align with PyTorch addmm: output = beta * input + alpha * (mat1 @ mat2)
    input (bias) supports broadcasting
    """
    # 计算矩阵乘法结果
    mm_out = mat1 @ mat2
    # input 自动广播对齐 mm_out 的形状
    broadcast_input = torch.broadcast_to(input, mm_out.shape)
    result = beta * broadcast_input + alpha * mm_out

    if out is not None:
        out.copy_(result)
        return out
    return result
