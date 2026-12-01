"""Word-preserving absolute value and negation for int64 tensors."""

import torch
import triton
import triton.language as tl

from flag_gems.ops.abs import abs as _abs
from flag_gems.ops.abs import abs_ as _abs_
from flag_gems.ops.absolute import absolute as _absolute
from flag_gems.ops.neg import neg as _neg
from flag_gems.ops.neg import neg_ as _neg_
from flag_gems.utils import pointwise_dynamic

from .negative import negative as _negative
from .wide_arithmetic import _launch, _word_config, _words


@pointwise_dynamic(
    is_tensor=[True, True, False],
    promotion_methods=[(0, "DEFAULT"), (0, "DEFAULT")],
    config=_word_config,
)
@triton.jit
def _unary_words(low, high, absolute: tl.constexpr):
    low, high = low.to(tl.uint32), high.to(tl.uint32)
    negative = high.to(tl.int32) < 0 if absolute else tl.full(low.shape, True, tl.int1)
    return tl.where(negative, ~low + 1, low), tl.where(
        negative, ~high + (low == 0).to(tl.uint32), high
    )


def _unary(tensor, absolute, out=None):
    source = tensor.contiguous()
    direct = out is not None and out.is_contiguous()
    result = (
        out
        if direct
        else torch.empty(tensor.shape, dtype=torch.int64, device=tensor.device)
    )
    if result.numel():
        shape = result.shape
        _launch(
            _unary_words,
            list(_words(source, shape)),
            (absolute,),
            list(_words(result, shape)),
            shape,
        )
    if out is not None and not direct:
        out.copy_(result)
        return out
    return result


def abs(tensor):
    return _unary(tensor, True) if tensor.dtype == torch.int64 else _abs(tensor)


def abs_(tensor):
    return (
        _unary(tensor, True, out=tensor)
        if tensor.dtype == torch.int64
        else _abs_(tensor)
    )


def absolute(tensor):
    return _unary(tensor, True) if tensor.dtype == torch.int64 else _absolute(tensor)


def neg(tensor):
    return _unary(tensor, False) if tensor.dtype == torch.int64 else _neg(tensor)


def neg_(tensor):
    return (
        _unary(tensor, False, out=tensor)
        if tensor.dtype == torch.int64
        else _neg_(tensor)
    )


def negative(tensor):
    return _unary(tensor, False) if tensor.dtype == torch.int64 else _negative(tensor)
