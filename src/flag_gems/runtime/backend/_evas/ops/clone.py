"""EVAS strided bit-exact clone avoiding native copy_ -> clone recursion."""

import logging
from typing import Optional

import torch
from torch._prims_common import make_channels_last_strides_for

from flag_gems.ops.clone import _clone_meta, _is_fake_or_meta
from flag_gems.ops.to import _to_copy_func
from flag_gems.utils.tensor_wrapper import StridedBuffer

from .to_copy import _allocate_preserve_format, _allocate_strided_owner
from .wide_arithmetic import _launch
from .zeros import zero_

logger = logging.getLogger(__name__)

_WORD_SPECS = {
    1: (torch.uint8, 1),
    2: (torch.int16, 1),
    4: (torch.int32, 1),
    8: (torch.int32, 2),
    16: (torch.int32, 4),
}


class _CloneFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inp, memory_format):
        ctx.memory_format = memory_format
        return _clone_impl(inp, memory_format)

    @staticmethod
    def backward(ctx, grad_out):
        return grad_out, None


def _allocate_lpu_output(
    inp: torch.Tensor, memory_format: torch.memory_format
) -> torch.Tensor:
    kwargs = {"dtype": inp.dtype, "device": inp.device}
    if memory_format == torch.preserve_format:
        return _allocate_preserve_format(inp, kwargs)
    if memory_format == torch.contiguous_format:
        return torch.empty(inp.shape, **kwargs)
    if (memory_format == torch.channels_last and inp.ndim == 4) or (
        memory_format == torch.channels_last_3d and inp.ndim == 5
    ):
        return _allocate_strided_owner(
            inp.shape, make_channels_last_strides_for(inp.shape), kwargs
        )
    return torch.empty_like(inp, memory_format=memory_format)


def _word_buffers(tensor: torch.Tensor):
    word_dtype, factor = _WORD_SPECS[tensor.element_size()]
    strides = (
        tensor.stride()
        if factor == 1
        else tuple(factor * stride for stride in tensor.stride())
    )
    return tuple(
        StridedBuffer(
            tensor,
            shape=tensor.shape,
            strides=strides,
            dtype=word_dtype,
            offset=word,
        )
        for word in range(factor)
    )


def _clone_impl(inp: torch.Tensor, memory_format: torch.memory_format) -> torch.Tensor:
    if _is_fake_or_meta(inp):
        return _clone_meta(inp, memory_format)

    if inp.device.type != "lpu":
        out = _clone_meta(inp, memory_format)
        if inp.numel():
            out.copy_(inp)
        return out

    out = _allocate_lpu_output(inp, memory_format)
    if inp.numel() == 0:
        return out

    if inp._is_zerotensor():
        zero_(out)
        return out

    if inp.is_conj():
        inp = inp.resolve_conj()
    if inp.is_neg():
        inp = inp.resolve_neg()

    # Copy exact storage words via pointwise_dynamic so arbitrary strided and
    # zero-stride broadcast layouts stay on LPU without calling native copy_
    # (whose PrivateUse1 fallback calls aten::clone on strided inputs).
    for src_word, dst_word in zip(_word_buffers(inp), _word_buffers(out)):
        _launch(_to_copy_func, [src_word], (), [dst_word], inp.shape)
    return out


def clone(inp: torch.Tensor, memory_format: Optional[torch.memory_format] = None):
    logger.debug("GEMS_EVAS CLONE")
    if memory_format is None:
        memory_format = torch.preserve_format
    if inp.requires_grad and torch.is_grad_enabled():
        return _CloneFunction.apply(inp, memory_format)
    return _clone_impl(inp, memory_format)
