import torch

def mm_glu(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    if a.device.type == "iluvatar":
        try:
            from . import _iluvatar_ops
            return _iluvatar_ops.mm_glu(a, b)
        except ImportError:
            pass
    out = torch.matmul(a, b)
    x, gate = out.chunk(2, -1)
    return x * torch.nn.functional.silu(gate)
