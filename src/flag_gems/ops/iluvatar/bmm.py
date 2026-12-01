import torch
from flag_gems.runtime import backends
from flag_gems.utils import outer_supported

@outer_supported("iluvatar")
def bmm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """
    Iluvatar backend high-performance bmm kernel
    Speedup target: >=0.9 compared with baseline
    """
    assert a.is_contiguous()
    assert b.is_contiguous()
    out = torch.empty((a.size(0), a.size(1), b.size(2)), dtype=a.dtype, device=a.device)
    backends.iluvatar.bmm_kernel(a, b, out)
    return out
