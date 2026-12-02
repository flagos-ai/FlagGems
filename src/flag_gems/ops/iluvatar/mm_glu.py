import torch

try:
    import _iluvatar_ops
    HAS_ILUVATAR = True
except ImportError:
    HAS_ILUVATAR = False

def mm_glu(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    if HAS_ILUVATAR and x.device.type == "iluvatar":
        try:
            out = torch.empty((x.shape[0], w.shape[1]//2), device=x.device, dtype=x.dtype)
            _iluvatar_ops.mm_glu(x, w, out)
            return out
        except Exception:
            pass
    y = torch.matmul(x, w)
    gate, val = y.chunk(2, dim=-1)
    return val * torch.nn.functional.silu(gate)
