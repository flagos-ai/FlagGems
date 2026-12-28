"""Mask inactive advanced coordinates before the checked word-safe gather."""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.utils import libentry
from flag_gems.utils.tensor_wrapper import StridedBuffer

from ..utils.int64 import compare_words
from .index import index
from .where import where_self

logger = logging.getLogger(__name__)


@libentry()
@triton.jit
def _clamp_coordinates(
    indices,
    mask,
    output,
    size,
    width: tl.constexpr,
    WIDE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    lanes = tl.arange(0, BLOCK)
    start = tl.program_id(0) * BLOCK
    positions = start + lanes
    valid = lanes < size - start
    active = tl.load(mask + positions, valid, other=0)
    if WIDE:
        low = tl.load(indices + 2 * positions, valid, other=0)
        high = tl.load(indices + 2 * positions + 1, valid, other=0)
    else:
        low = tl.load(indices + positions, valid, other=0)
        high = tl.where(low < 0, -1, 0)
    zero = tl.full((BLOCK,), 0, tl.uint32)
    lower_low = tl.full((BLOCK,), (-width) & 0xFFFFFFFF, tl.uint32)
    lower_high = tl.full((BLOCK,), -1, tl.int32)
    upper = tl.full((BLOCK,), width, tl.uint32)
    below = compare_words(low, high, lower_low, lower_high, "lt")
    above = compare_words(low, high, upper, zero, "ge")
    coordinate = tl.where(
        high.to(tl.int32) < 0, low.to(tl.uint32) + width, low.to(tl.uint32)
    ).to(tl.int32)
    coordinate = tl.where(below, 0, tl.where(above, width - 1, coordinate))
    tl.store(output + positions, tl.where(active, coordinate, 0), valid)


def _unsafe_masked_index(self, mask, indices, fill):
    logger.debug("GEMS_EVAS _UNSAFE_MASKED_INDEX")
    if not indices or indices[0] is None:
        raise ValueError("indices cannot be empty or None")
    if self.ndim != 1 or len(indices) != 1:
        raise NotImplementedError(
            "EVAS unsafe masked index currently supports 1D input"
        )
    if mask.dtype != torch.bool:
        raise RuntimeError("unsafe masked index expects a boolean mask")
    if mask.device != self.device or indices[0].device != self.device:
        raise RuntimeError("unsafe masked index tensors must share a device")
    if indices[0].dtype not in (torch.int32, torch.int64):
        raise RuntimeError("unsafe masked index expects int32 or int64 coordinates")
    if isinstance(fill, torch.Tensor):
        if fill.numel() != 1:
            raise RuntimeError("unsafe masked index expects a scalar fill")
        fill = fill.item()
    if not self.numel():
        shape = torch.broadcast_shapes(mask.shape, indices[0].shape)
        return torch.full(shape, fill, dtype=self.dtype, device=self.device)
    if self.numel() > 2**31:
        raise NotImplementedError("EVAS unsafe masked index dimensions must fit int32")
    mask, coordinate = (
        torch.broadcast_tensors(  # allow-torch-compute: pure view broadcast
            mask, indices[0]
        )
    )
    mask, coordinate = mask.contiguous(), coordinate.contiguous()
    safe = torch.empty_like(coordinate, dtype=torch.int32)
    if coordinate.numel():
        wide = coordinate.dtype == torch.int64
        pointer = (
            StridedBuffer(
                coordinate,
                shape=(2 * coordinate.numel(),),
                strides=(1,),
                dtype=torch.int32,
            )
            if wide
            else coordinate
        )
        _clamp_coordinates[(triton.cdiv(coordinate.numel(), 512),)](
            pointer,
            mask,
            safe,
            coordinate.numel(),
            self.numel(),
            WIDE=wide,
            BLOCK=512,
            num_warps=1,
        )
    selected = index(self, [safe])
    fill = torch.tensor(fill, dtype=self.dtype, device=self.device)
    return where_self(mask, selected, fill)
