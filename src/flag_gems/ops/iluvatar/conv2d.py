import torch

def conv2d(
    x: torch.Tensor,
    w: torch.Tensor,
    bias: torch.Tensor | None = None,
    stride = (1,1),
    padding = (1,1),
    dilation = (1,1),
    groups: int = 1
) -> torch.Tensor:
    if x.device.type == "iluvatar":
        try:
            from . import _iluvatar_ops
            return _iluvatar_ops.conv2d(x, w, bias, stride, padding, dilation, groups)
        except ImportError:
            pass
    return torch.nn.functional.conv2d(x, w, bias, stride=stride, padding=padding, dilation=dilation, groups=groups)
