"""Select broadcast boolean coordinates through the EVAS word-safe gather."""

import torch

from .index import index


def masked_select(inp, mask):
    if mask.dtype != torch.bool:
        raise RuntimeError("masked_select expects a boolean mask")
    if inp.device != mask.device:
        raise RuntimeError("masked_select input and mask must share a device")
    inp, mask = torch.broadcast_tensors(  # allow-torch-compute: pure view broadcast
        inp, mask
    )
    return index(inp.contiguous(), [mask])
