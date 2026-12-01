import torch
from flag_gems.runtime import backends
from flag_gems.utils import outer_supported

@outer_supported("iluvatar")
def addmm(input: torch.Tensor, mat1: torch.Tensor, mat2: torch.Tensor, beta=1.0, alpha=1.0) -> torch.Tensor:
    """
    Iluvatar backend high-performance addmm kernel
    Speedup target: >=0.9 compared with baseline
    """
    assert mat1.is_contiguous()
    assert mat2.is_contiguous()
    out = torch.empty_like(input)
    backends.iluvatar.addmm_kernel(input, mat1, mat2, beta, alpha, out)
    return out
