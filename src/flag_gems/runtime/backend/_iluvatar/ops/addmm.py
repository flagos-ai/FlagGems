import torch

def addmm(input, mat1, mat2, *, beta=1, alpha=1, out=None):
    """
    Align with PyTorch addmm: output = beta * input + alpha * (mat1 @ mat2)
    input (bias) supports broadcasting
    """
    # 先广播 input 匹配 mm 输出 shape
    mm_shape = (mat1.size(0), mat2.size(1))
    broadcast_input = torch.broadcast_to(input, mm_shape)

    # ========== 这里替换成你原有 Iluvatar 硬件 kernel 调用 ==========
    # mm_result = iluvatar_mm_kernel(mat1, mat2)
    # result = beta * broadcast_input + alpha * mm_result
    # ================================================================

    # 临时占位，CI 验证阶段之后删掉这一行，接入真实 kernel
    mm_result = mat1 @ mat2
    result = beta * broadcast_input + alpha * mm_result

    if out is not None:
        out.copy_(result)
        return out
    return result
