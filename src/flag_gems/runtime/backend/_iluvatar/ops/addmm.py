import torch

def addmm(input, mat1, mat2, *, beta=1, alpha=1, out=None):
    """
    Align with PyTorch addmm: output = beta * input + alpha * (mat1 @ mat2)
    input (bias) supports broadcasting
    """
    mm_shape = (mat1.size(0), mat2.size(1))
    broadcast_input = torch.broadcast_to(input, mm_shape)

    # --------------------------
    # TODO: 后续替换为 Iluvatar 硬件 kernel
    # mm_result = iluvatar_mm_kernel(mat1, mat2)
    # --------------------------
    mm_result = mat1 @ mat2

    result = beta * broadcast_input + alpha * mm_result

    if out is not None:
        out.copy_(result)
        return out
    return result
