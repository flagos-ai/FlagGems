import torch
from flag_gems.runtime import backends

def conv2d(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    stride: list[int],
    padding: list[int],
    dilation: list[int],
    groups: int
) -> torch.Tensor:
    """
    Iluvatar backend conv2d
    TODO: replace stub with Iluvatar native high-performance kernel
    """
    return backends.iluvatar.conv2d(x, weight, bias, stride, padding, dilation, groups)
