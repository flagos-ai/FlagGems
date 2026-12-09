import torch
from flag_gems.runtime.backend import get_current_backend

def addmm(bias, mat1, mat2, *, beta=1, alpha=1, out=None):
    """
    FlagGems addmm
    Formula: output = beta * bias + alpha * (mat1 @ mat2)
    Support bias broadcasting, match PyTorch and FlagGems convention.
    """
    backend = get_current_backend()
    out_shape = (*mat1.shape[:-1], mat2.shape[-1])
    bias = torch.broadcast_to(bias, out_shape)

    if backend.name == "iluvatar":
        from flag_gems.runtime.backend._iluvatar.ops import addmm_kernel
        return addmm_kernel(bias, mat1, mat2, beta=beta, alpha=alpha, out=out)
    else:
        return torch.addmm(bias, mat1, mat2, beta=beta, alpha=alpha, out=out)
