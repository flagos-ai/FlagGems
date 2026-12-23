"""Fill int64 tensors on EVAS without narrowing storage words to int32."""

import logging
import math

import torch
import triton
import triton.language as tl

from flag_gems.ops.fill import fill_scalar as _generic_fill_scalar
from flag_gems.ops.fill import fill_scalar_ as _generic_fill_scalar_
from flag_gems.ops.fill import fill_scalar_out as _generic_fill_scalar_out
from flag_gems.ops.fill import fill_tensor as _generic_fill_tensor
from flag_gems.ops.fill import fill_tensor_ as _generic_fill_tensor_
from flag_gems.ops.fill import fill_tensor_out as _generic_fill_tensor_out
from flag_gems.ops.full import check_dtype
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils.tensor_wrapper import StridedBuffer

from ..utils.inference_views import _is_non_overlapping_and_dense_layout

logger = logging.getLogger(__name__)


@libentry()
@triton.jit
def _fill_int64_runtime_words(out, n, low, high, scalar_words, BLOCK: tl.constexpr):
    if scalar_words is not None:
        low = tl.load(scalar_words)
        high = tl.load(scalar_words + 1)
    offsets = (tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)).to(tl.int32)
    value = tl.where((offsets & 1) == 0, low, high)
    tl.store(out + offsets, value, offsets < n)


def _split_int64_words(value, device) -> tuple[int, int]:
    checked = check_dtype(value, torch.int64, device)
    if isinstance(checked, float) and not math.isfinite(checked):
        raise RuntimeError("value cannot be converted to type int64_t without overflow")
    val = int(checked)
    low, high = val & 0xFFFFFFFF, (val >> 32) & 0xFFFFFFFF
    low = low if low < 2**31 else low - 2**32
    high = high if high < 2**31 else high - 2**32
    return low, high


def _fill_int64_inplace(tensor: torch.Tensor, value) -> torch.Tensor:
    if not tensor.numel():
        return tensor
    scalar_words = None
    if isinstance(value, torch.Tensor) and value.device.type != "cpu":
        # Snapshot even an aliased scalar before any program writes the output.
        # The copy stays on device and is replayed on every graph invocation.
        scalar = value.to(device=tensor.device, dtype=torch.int64, copy=True)
        scalar_words = StridedBuffer(
            scalar, shape=(2,), strides=(1,), dtype=torch.int32
        )
        low = high = 0
    else:
        if isinstance(value, torch.Tensor):
            value = value.item()
        low, high = _split_int64_words(value, tensor.device)
    dense_zero_offset = (
        tensor.storage_offset() == 0
        and _is_non_overlapping_and_dense_layout(tensor.shape, tensor.stride())
        and not (
            tensor.is_inference()
            and getattr(tensor, "_base", None) is None
            and tensor.untyped_storage().nbytes()
            != tensor.numel() * tensor.element_size()
        )
    )
    target = (
        tensor
        if dense_zero_offset
        else torch.empty(tensor.shape, dtype=tensor.dtype, device=tensor.device)
    )
    n = 2 * target.numel()
    # Rebase the pointer on the host so each launch uses signed i32 word offsets.
    chunk_words = 1 << 30
    with torch_device_fn.device(tensor.device):
        for base in range(0, n, chunk_words):
            count = min(chunk_words, n - base)
            words = StridedBuffer(
                target, shape=(count,), strides=(1,), dtype=torch.int32, offset=base
            )
            _fill_int64_runtime_words[(triton.cdiv(count, 1024),)](
                words,
                count,
                low,
                high,
                scalar_words,
                BLOCK=1024,
                num_warps=1,
                num_stages=1,
            )
    if target is not tensor:
        tensor.copy_(target)
    return tensor


def _needs_int64_fill(tensor: torch.Tensor) -> bool:
    return tensor.dtype == torch.int64 and tensor.device.type == "lpu"


def fill_scalar(input, value):
    logger.debug("GEMS_EVAS FILL_SCALAR")
    if _needs_int64_fill(input):
        out = torch.empty_like(input)
        return _fill_int64_inplace(out, value)
    return _generic_fill_scalar(input, value)


def fill_scalar_out(input, value, *, out=None):
    logger.debug("GEMS_EVAS FILL_SCALAR_OUT")
    if out is None:
        return fill_scalar(input, value)
    if _needs_int64_fill(out):
        return _fill_int64_inplace(out, value)
    return _generic_fill_scalar_out(input, value, out=out)


def fill_scalar_(self, value):
    logger.debug("GEMS_EVAS FILL_SCALAR_")
    if _needs_int64_fill(self):
        _fill_int64_inplace(self, value)
        torch.autograd.graph.increment_version(self)
        return self
    return _generic_fill_scalar_(self, value)


def fill_tensor(input, value):
    logger.debug("GEMS_EVAS FILL_TENSOR")
    if value.ndim != 0:
        raise RuntimeError(
            f"fill_ only supports 0-dimension value tensor but got tensor with {value.ndim} dimensions."
        )
    if _needs_int64_fill(input):
        out = torch.empty_like(input)
        return _fill_int64_inplace(out, value)
    return _generic_fill_tensor(input, value)


def fill_tensor_out(input, value, *, out=None):
    logger.debug("GEMS_EVAS FILL_TENSOR_OUT")
    if out is None:
        return fill_tensor(input, value)
    if value.ndim != 0:
        raise RuntimeError(
            f"fill_ only supports 0-dimension value tensor but got tensor with {value.ndim} dimensions."
        )
    if _needs_int64_fill(out):
        return _fill_int64_inplace(out, value)
    return _generic_fill_tensor_out(input, value, out=out)


def fill_tensor_(self, value):
    logger.debug("GEMS_EVAS FILL_TENSOR_")
    if value.ndim != 0:
        raise RuntimeError(
            f"fill_ only supports 0-dimension value tensor but got tensor with {value.ndim} dimensions."
        )
    if _needs_int64_fill(self):
        _fill_int64_inplace(self, value)
        torch.autograd.graph.increment_version(self)
        return self
    return _generic_fill_tensor_(self, value)


__all__ = [
    "fill_scalar",
    "fill_scalar_",
    "fill_scalar_out",
    "fill_tensor",
    "fill_tensor_",
    "fill_tensor_out",
]
