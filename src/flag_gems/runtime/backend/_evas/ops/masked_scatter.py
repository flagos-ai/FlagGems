"""EVAS masked scatter through the existing atomic-free integer scan.

The prefix is an exact Int32 count for the supported input-size range. Source
values are selected and copied without arithmetic; wider payloads use words.
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.utils import broadcastable, libentry

from ..utils.double_die import is_stream_capturing
from .cumsum import cumsum
from .gather import _word_buffer

logger = logging.getLogger(__name__)
__all__ = ["masked_scatter", "masked_scatter_"]


@libentry()
@triton.jit
def _masked_scatter_prefix_copy(
    inp_ptr,
    source_ptr,
    prefix_ptr,
    N,
    source_numel,
    WORDS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = offsets < N
    safe = tl.where(valid, offsets, 0)
    current = tl.load(prefix_ptr + safe, mask=valid, other=0)
    previous = tl.load(prefix_ptr + tl.maximum(safe - 1, 0), mask=valid, other=0)
    previous = tl.where(safe > 0, previous, 0)
    selected = valid & (current > previous) & (current <= source_numel)
    source_index = tl.where(selected, current - 1, 0).to(tl.int64)
    destination = safe.to(tl.int64)
    for word in tl.static_range(WORDS):
        old = tl.load(inp_ptr + destination * WORDS + word, mask=valid, other=0)
        value = tl.load(
            source_ptr + source_index * WORDS + word, mask=selected, other=0
        )
        tl.store(
            inp_ptr + destination * WORDS + word,
            tl.where(selected, value, old),
            mask=valid,
        )


def masked_scatter_impl(inp, mask, source, N):
    if mask.dtype != torch.bool:
        raise RuntimeError("masked_scatter expects a boolean mask")
    if inp.dtype != source.dtype:
        raise RuntimeError("masked_scatter input and source must have the same dtype")
    if inp.device != source.device or inp.device != mask.device:
        raise RuntimeError("masked_scatter tensors must share a device")
    if N == 0:
        return inp
    # The existing EVAS integer scan uses signed Int32 count storage.
    if N >= 2**31:
        raise NotImplementedError(
            "EVAS masked_scatter supports fewer than 2**31 elements"
        )
    prefix = cumsum(mask.reshape(-1), dim=0, dtype=torch.int32)
    source_limit = min(source.numel(), 2**31 - 1)
    if is_stream_capturing(inp.device):
        # Avoid D2H sync during graph capture; the kernel masks out any lane
        # whose prefix index exceeds source_limit.
        if source_limit > 0:
            words = max(inp.element_size() // 4, 1)
            _masked_scatter_prefix_copy[(triton.cdiv(N, 1024),)](
                _word_buffer(inp, words),
                _word_buffer(source, words),
                prefix,
                N,
                source_limit,
                WORDS=words,
                BLOCK=1024,
                num_warps=1,
                num_stages=1,
            )
        return inp
    # Same scalar metadata read used by the existing EVAS nonzero helper.
    count = int(prefix[N - 1].item())
    if source.numel() < count:
        raise RuntimeError("Number of elements of source < number of ones in mask")
    if count:
        words = max(inp.element_size() // 4, 1)
        _masked_scatter_prefix_copy[(triton.cdiv(N, 1024),)](
            _word_buffer(inp, words),
            _word_buffer(source, words),
            prefix,
            N,
            source_limit,
            WORDS=words,
            BLOCK=1024,
            num_warps=1,
            num_stages=1,
        )
    return inp


def masked_scatter(inp, mask, source):
    logger.debug("GEMS_EVAS MASKED_SCATTER")
    assert broadcastable(
        inp.shape, mask.shape
    ), "The shapes of the `mask` and the `input` tensor must be broadcastable"
    _, mask = torch.broadcast_tensors(  # allow-torch-compute: pure view broadcast
        inp, mask
    )
    out = inp.clone()
    if not out.is_contiguous():
        out = out.contiguous()
    if not mask.is_contiguous():
        mask = mask.contiguous()
    if not source.is_contiguous():
        source = source.contiguous()
    N = out.numel()
    masked_scatter_impl(out, mask, source, N)
    return out


def masked_scatter_(inp, mask, source):
    logger.debug("GEMS_EVAS MASKED_SCATTER_")
    assert broadcastable(inp.shape, mask.shape)
    _, mask = torch.broadcast_tensors(  # allow-torch-compute: pure view broadcast
        inp, mask
    )
    if not inp.is_contiguous():
        raise RuntimeError(
            "in-place operation currently requires contiguous input tensor. "
        )
    mask = mask if mask.is_contiguous() else mask.contiguous()
    source = source if source.is_contiguous() else source.contiguous()
    N = inp.numel()
    masked_scatter_impl(inp, mask, source, N)
    return inp
