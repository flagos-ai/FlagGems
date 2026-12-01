import torch
from flag_gems.runtime import backends
from flag_gems.utils import outer_supported

@outer_supported("iluvatar")
def conv2d(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    stride: list,
    padding: list,
    dilation: list,
    groups: int
) -> torch.Tensor:
    """
    Iluvatar backend high-performance conv2d kernel
    Speedup target: >=0.9 compared with baseline
    """
    out = backends.iluvatar.conv2d_kernel(x, weight, bias, stride, padding, dilation, groups)
    return out
