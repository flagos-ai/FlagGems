"""Select broadcast boolean coordinates through the EVAS word-safe gather."""

import logging

import torch

from .index import index

logger = logging.getLogger(__name__)


def masked_select(inp, mask):
    logger.debug("GEMS_EVAS MASKED_SELECT")
    if mask.dtype != torch.bool:
        raise RuntimeError("masked_select expects a boolean mask")
    if inp.device != mask.device:
        raise RuntimeError("masked_select input and mask must share a device")
    inp, mask = torch.broadcast_tensors(  # allow-torch-compute: pure view broadcast
        inp, mask
    )
    return index(inp.contiguous(), [mask])
