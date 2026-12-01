import torch

from flag_gems.ops.neg import neg_func


def resolve_neg(A: torch.Tensor):
    if not A.is_neg():
        return A

    out = torch.empty(A.shape, dtype=A.dtype, device=A.device)
    if A.numel() == 0:
        return out

    return neg_func(A, out0=out)
