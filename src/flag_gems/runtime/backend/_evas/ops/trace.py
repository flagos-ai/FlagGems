"""Trace with exact word-wise integer accumulation and output storage."""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils.tensor_wrapper import StridedBuffer

from ._trace_base import trace as _generic_trace

logger = logging.getLogger(__name__)


@triton.jit
def _sum_words(low, high):
    # The SDK implements integer reductions through FP32. Each byte sum of
    # a 1024-element tile is exact; propagate carries before packing words.
    s0 = tl.sum(low & 255, 0)
    s1 = tl.sum((low >> 8) & 255, 0) + (s0 >> 8)
    s2 = tl.sum((low >> 16) & 255, 0) + (s1 >> 8)
    s3 = tl.sum((low >> 24) & 255, 0) + (s2 >> 8)
    s4 = tl.sum(high & 255, 0) + (s3 >> 8)
    s5 = tl.sum((high >> 8) & 255, 0) + (s4 >> 8)
    s6 = tl.sum((high >> 16) & 255, 0) + (s5 >> 8)
    s7 = tl.sum(high >> 24, 0) + (s6 >> 8)
    result_low = (
        (s0 & 255) | ((s1 & 255) << 8) | ((s2 & 255) << 16) | ((s3 & 255) << 24)
    )
    result_high = (
        (s4 & 255) | ((s5 & 255) << 8) | ((s6 & 255) << 16) | ((s7 & 255) << 24)
    )
    return result_low, result_high


@triton.jit
def _trace_integer(
    source, out, n, stride: tl.constexpr, wide: tl.constexpr, BLOCK: tl.constexpr
):
    pid = tl.program_id(0)
    begin = pid * BLOCK
    offsets = tl.arange(0, BLOCK)
    mask = begin + offsets < n
    if wide:
        source_block = source + begin.to(tl.int64) * stride * 2
        low = tl.load(source_block + 2 * offsets * stride, mask, 0)
        high = tl.load(source_block + 2 * offsets * stride + 1, mask, 0)
    else:
        source_block = source + begin.to(tl.int64) * stride
        low = tl.load(source_block + offsets * stride, mask, 0).to(tl.int32)
        high = tl.where(low < 0, -1, 0)
    low, high = _sum_words(low, high)
    tl.store(out + 2 * pid, low)
    tl.store(out + 2 * pid + 1, high)


@triton.jit
def _reduce_words(source, out, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK + tl.arange(0, BLOCK)
    low = tl.load(source + 2 * offsets, offsets < n, 0)
    high = tl.load(source + 2 * offsets + 1, offsets < n, 0)
    low, high = _sum_words(low, high)
    tl.store(out + 2 * pid, low)
    tl.store(out + 2 * pid + 1, high)


def trace(self):
    logger.debug("GEMS_EVAS TRACE")
    if self.dtype.is_floating_point or self.dtype.is_complex:
        return _generic_trace(self)
    if self.ndim != 2:
        raise RuntimeError(
            f"trace: expected a 2D tensor, but got a {self.ndim}D tensor"
        )
    n = min(self.shape)
    if not n:
        return torch.tensor(0, dtype=torch.int64, device=self.device)
    result = torch.empty((), dtype=torch.int64, device=self.device)
    result_words = StridedBuffer(result, shape=(2,), strides=(1,), dtype=torch.int32)
    source = self
    wide = self.dtype == torch.int64
    if wide:
        source = StridedBuffer(
            self,
            shape=tuple(self.shape) + (2,),
            strides=tuple(2 * stride for stride in self.stride()) + (1,),
            dtype=torch.int32,
        )
    block = 1024
    count = triton.cdiv(n, block)
    partials = (
        result_words
        if count == 1
        else torch.empty(2 * count, dtype=torch.int32, device=self.device)
    )
    with torch_device_fn.device(self.device):
        _trace_integer[(count,)](
            source, partials, n, sum(self.stride()), wide, BLOCK=block
        )
        while count > 1:
            next_count = triton.cdiv(count, block)
            target = (
                result_words
                if next_count == 1
                else torch.empty(2 * next_count, dtype=torch.int32, device=self.device)
            )
            _reduce_words[(next_count,)](partials, target, count, BLOCK=block)
            partials, count = target, next_count
    return result
