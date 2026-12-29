"""Checked EVAS one-hot indices and Int64 output words."""

import logging
import operator

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils.tensor_wrapper import StridedBuffer

from ..utils.indices import checked_indices
from .cum_extrema import cummax

logger = logging.getLogger(__name__)


@libentry()
@triton.jit
def _last_value(Values, Summary, N: tl.constexpr):
    one = tl.arange(0, 1)
    value = tl.load(Values + (N - 1 + one))
    tl.store(Summary + one, value)


@libentry()
@triton.jit
def _one_hot_words(
    Indices, Output, N: tl.constexpr, CLASSES: tl.constexpr, BLOCK: tl.constexpr
):
    position = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = position < N * CLASSES
    row = position // CLASSES
    column = position - row * CLASSES
    target = tl.load(Indices + tl.where(valid, row, 0))
    value = (column == target).to(tl.int32)
    tl.store(Output + 2 * position, value, valid)
    tl.store(Output + 2 * position + 1, 0, valid)


def _infer_num_classes(indices):
    # Reuse the validated exact-int32 prefix maximum. Shape inference only
    # transfers its final scalar, never an input array or output calculation.
    values, positions = cummax(indices.reshape(-1), 0)
    summary = torch.empty((1,), dtype=torch.int32, device=indices.device)
    with torch_device_fn.device(indices.device):
        _last_value[(1,)](values, summary, indices.numel(), num_warps=1)
    classes = int(summary.cpu().item()) + 1
    del values, positions
    return classes


def one_hot(tensor, num_classes=-1):
    logger.debug("GEMS_EVAS ONE_HOT")
    if not isinstance(tensor, torch.Tensor):
        raise TypeError("one_hot requires a tensor")
    if tensor.device.type != "lpu":
        return torch.nn.functional.one_hot(  # allow-torch-compute: non-EVAS fallback
            tensor, num_classes
        )
    if tensor.dtype != torch.int64:
        raise RuntimeError(
            "one_hot is only applicable to index tensors of type LongTensor"
        )
    num_classes = operator.index(num_classes)
    size = tensor.numel()
    if not size:
        if num_classes <= 0:
            raise RuntimeError(
                "Can not infer total number of classes from empty tensor"
            )
        return torch.empty(
            (*tensor.shape, num_classes), dtype=torch.int64, device=tensor.device
        )
    if num_classes < -1 or num_classes == 0:
        raise RuntimeError("num_classes must be positive or -1 for inference")
    upper = 2**31 if num_classes == -1 else num_classes
    if upper > 2**31:
        raise RuntimeError("EVAS one_hot class indices exceed int32")
    indices = checked_indices(tensor, upper, "one_hot")
    if num_classes == -1:
        num_classes = _infer_num_classes(indices)
    if 2 * size * num_classes > 2147483647:
        raise RuntimeError("EVAS one_hot component offsets exceed int32")
    out = torch.empty(
        (*tensor.shape, num_classes), dtype=torch.int64, device=tensor.device
    )
    words = StridedBuffer(
        out, shape=(2 * out.numel(),), strides=(1,), dtype=torch.int32
    )
    with torch_device_fn.device(tensor.device):
        _one_hot_words[(triton.cdiv(size * num_classes, 512),)](
            indices, words, size, num_classes, 512, num_warps=1
        )
    return out
