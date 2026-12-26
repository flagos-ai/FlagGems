import torch
from . import _iluvatar_ops

def conv2d(
    x: torch.Tensor,
    w: torch.Tensor,
    bias: torch.Tensor | None = None,
    stride: list[int] = (1, 1),
    padding: list[int] = (0, 0),
    dilation: list[int] = (1, 1),
    groups: int = 1
) -> torch.Tensor:
    """
    Iluvatar backend conv2d
    Native high-performance kernel
    """
    if x.device.type == "iluvatar":
        return _iluvatar_ops.conv2d(x, w, bias, stride, padding, dilation, groups)
    return torch.nn.functional.conv2d(x, w, bias, stride, padding, dilation, groups)
