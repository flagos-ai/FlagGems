"""EVAS index selection with validated indices and complete storage copies."""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.utils import libentry

from ..utils.indices import checked_indices
from .gather import _word_buffer

logger = logging.getLogger(__name__)


@libentry()
@triton.jit
def index_select_kernel(
    inp,
    out,
    index,
    shape: tl.constexpr,
    strides: tl.constexpr,
    dim: tl.constexpr,
    numel: tl.constexpr,
    WORDS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = offsets < numel
    remaining = offsets
    source = tl.full((BLOCK,), 0, tl.int32)
    index_offset = tl.full((BLOCK,), 0, tl.int32)
    for axis in tl.static_range(len(shape) - 1, -1, -1):
        coord = remaining % shape[axis]
        remaining = remaining // shape[axis]
        if axis == dim:
            index_offset = coord
        else:
            source += coord * strides[axis]
    selected = tl.load(index + tl.where(valid, index_offset, 0), valid, other=0)
    source = tl.where(valid, source + selected * strides[dim], 0)
    for word in tl.static_range(WORDS):
        value = tl.load(inp + source * WORDS + word, valid, other=0)
        tl.store(out + offsets * WORDS + word, value, valid)


def index_select(inp, dim, index):
    logger.debug("GEMS_EVAS INDEX_SELECT")
    rank = max(inp.ndim, 1)
    if not -rank <= dim < rank:
        raise IndexError("index_select dimension out of range")
    if index.ndim > 1:
        raise IndexError("index_select index must be a scalar or a vector")
    if inp.device != index.device:
        raise RuntimeError("index_select input and indices must be on the same device")
    dim %= rank
    shape = list(inp.shape) or [1]
    index = checked_indices(index, shape[dim], "index_select")
    shape[dim] = index.numel()
    if inp.ndim == 0 and index.numel() != 1:
        raise RuntimeError("index_select index to scalar can have only one value")
    out = torch.empty(
        tuple(shape) if inp.ndim else (), dtype=inp.dtype, device=inp.device
    )
    if out.numel():
        words = max(inp.element_size() // 4, 1)
        index_select_kernel[(triton.cdiv(out.numel(), 512),)](
            _word_buffer(inp, words),
            _word_buffer(out, words),
            index,
            tuple(shape),
            tuple(inp.stride()) or (1,),
            dim,
            out.numel(),
            WORDS=words,
            BLOCK=512,
            num_warps=1,
        )
    return out
