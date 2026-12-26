# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import logging

import torch
import triton
from triton import language as tl

import flag_gems
from flag_gems.utils import triton_lang_extension as ext
from flag_gems.utils.pointwise_dynamic import pointwise_dynamic
from flag_gems.utils.shape_utils import c_contiguous_stride
from flag_gems.utils.tensor_wrapper import StridedBuffer

logger = logging.getLogger(__name__)


@pointwise_dynamic(num_inputs=1, promotion_methods=[(0, "DEFAULT")])
@triton.jit
def copy_func(x):
    return x


class _NegatedAlias(torch.autograd.Function):
    """``-alias`` by the neg of the backend, with a node of its own: on some backends neg builds none."""

    @staticmethod
    def forward(alias):
        return flag_gems.neg(alias)

    @staticmethod
    def setup_context(ctx, inputs, output):
        pass

    @staticmethod
    def backward(ctx, grad):
        # The sign flip of the same kind: neg builds a graph on some backends
        # only, and this one can be differentiated again.
        if grad.is_neg():
            grad = _NegatedAlias.apply(grad._neg_view())
        return _NegatedAlias.apply(grad)

    @staticmethod
    def jvp(ctx, grad_input):
        if grad_input is None:
            return None
        if grad_input.is_neg():
            grad_input = _NegatedAlias.apply(grad_input._neg_view())
        return _NegatedAlias.apply(grad_input)


def materialise_lazy_view(inp):
    """The values that a view with a lazy negative or conjugate bit stands for, in a tensor of their own.

    ``copy_`` leaves the negative bit out on Ascend and on Kunlunxin, whose copy
    kernels read the storage as it is. A negative view of floating-point
    numbers is negated by ``neg`` of the backend instead, as ``resolve_neg`` of
    ATen does: its kernel reads the storage as it is, and it gets an alias
    without the bit, which a copy inside it would resolve first.
    ``_NegatedAlias`` keeps the gradient to the view. The other views are
    copied: ``neg`` is tested on the floating-point dtypes of 16 bits and more.
    """
    if inp.is_neg() and inp.is_floating_point() and torch.finfo(inp.dtype).bits > 8:
        # The negative view of a negative view is an alias of the storage without the bit.
        return _NegatedAlias.apply(inp._neg_view())
    materialised = torch.empty_like(inp)
    materialised.copy_(inp)
    return materialised


def repeat_interleave_self_int(inp, repeats, dim=None, *, output_size=None):
    logger.debug("GEMS REPEAT_INTERLEAVE_SELF_INT")
    if dim is None:
        inp = inp.flatten()
        dim = 0
    else:
        if (dim < -inp.ndim) or (dim >= inp.ndim):
            raise IndexError(
                "Dimension out of range (expected to be in range of [{}, {}], but got {})".format(
                    -inp.ndim, inp.ndim - 1, dim
                )
            )
    inp_shape = list(inp.shape)
    output_shape = list(inp.shape)

    if dim < 0:
        dim = dim + len(inp_shape)

    output_shape[dim] *= repeats

    if output_size is not None and output_size != output_shape[dim]:
        raise RuntimeError(
            "repeat_interleave: Invalid output_size, expected {} but got {}".format(
                output_shape[dim], output_size
            )
        )

    output = torch.empty(output_shape, dtype=inp.dtype, device=inp.device)

    if repeats == 0:
        return output

    # ``repeat_interleave`` is a fallthrough op at the Negative and Conjugate
    # dispatch keys of ATen, so a view with such a bit reaches this kernel as
    # its storage; materialise the values it stands for only now that the
    # kernel is certain to read them (#12721).
    if inp.is_neg() or inp.is_conj():
        inp = materialise_lazy_view(inp)

    inp_stride = list(inp.stride())

    in_view_stride = inp_stride[: dim + 1] + [0] + inp_stride[dim + 1 :]
    out_view_shape = inp_shape[: dim + 1] + [repeats] + inp_shape[dim + 1 :]
    out_view_stride = c_contiguous_stride(out_view_shape)

    in_view = StridedBuffer(inp, out_view_shape, in_view_stride)
    out_view = StridedBuffer(output, out_view_shape, out_view_stride)
    ndim = len(out_view_shape)
    copy_func.instantiate(ndim)(in_view, out0=out_view)
    return output


@triton.jit
def repeat_interleave_tensor_kernel(
    repeats_ptr, cumsum_ptr, out_ptr, size, BLOCK_SIZE: tl.constexpr
):
    pid = ext.program_id(0)
    mask = pid < size
    cumsum = tl.load(cumsum_ptr + pid, mask, other=0)
    repeats = tl.load(repeats_ptr + pid, mask, other=0)
    out_offset = cumsum - repeats

    tl.device_assert(repeats >= 0, "repeats can not be negative")

    out_ptr += out_offset
    for start_k in range(0, repeats, BLOCK_SIZE):
        offsets_k = start_k + tl.arange(0, BLOCK_SIZE)
        mask_k = offsets_k < repeats
        tl.store(out_ptr + offsets_k, pid, mask=mask_k)


def repeat_interleave_tensor(repeats, *, output_size=None):
    logger.debug("GEMS REPEAT_INTERLEAVE_TENSOR")

    assert repeats.ndim == 1, "repeat_interleave only accept 1D vector as repeat"
    repeats = repeats.contiguous()
    cumsum = repeats.cumsum(axis=0)
    result_size = cumsum[-1].item()

    assert result_size >= 0, "repeats can not be negative"

    out = torch.empty((result_size,), dtype=repeats.dtype, device=repeats.device)
    size = repeats.size(0)

    grid = (size,)
    BLOCK_SIZE = 32
    repeat_interleave_tensor_kernel[grid](
        repeats,
        cumsum,
        out,
        size,
        BLOCK_SIZE=BLOCK_SIZE,
        num_warps=1,
    )
    return out


def repeat_interleave_self_tensor(inp, repeats, dim=None, *, output_size=None):
    logger.debug("GEMS REPEAT_INTERLEAVE_SELF_TENSOR")
    # ``repeat_interleave`` is a fallthrough op at the Negative and Conjugate
    # dispatch keys of ATen, so a view with such a bit reaches this kernel as
    # its storage; materialise the values it stands for (#12721).
    if inp.is_neg() or inp.is_conj():
        inp = materialise_lazy_view(inp)

    if repeats.numel() == 0:
        return inp.clone()

    if dim is None:
        inp = inp.flatten()
        dim = 0
    else:
        if (dim < -inp.ndim) or (dim >= inp.ndim):
            raise IndexError(
                "Dimension out of range (expected to be in range of [{}, {}], but got {})".format(
                    -inp.ndim, inp.ndim - 1, dim
                )
            )

    if repeats.ndim == 0 or (repeats.ndim == 1 and repeats.size(0) == 1):
        return repeat_interleave_self_int(
            inp, repeats.item(), dim=dim, output_size=output_size
        )
    elif repeats.ndim > 1:
        raise RuntimeError("repeats must be 0-dim or 1-dim tensor")

    inp_shape = list(inp.shape)
    if dim < 0:
        dim = dim + len(inp_shape)

    if repeats.size(0) != inp_shape[dim]:
        raise RuntimeError(
            "repeats must have the same size as input along dim, but got \
                repeats.size(0) = {} and input.size({}) = {}".format(
                repeats.size(0), dim, inp_shape[dim]
            )
        )

    indices = repeat_interleave_tensor(repeats)
    res = torch.index_select(inp, dim, indices)

    return res
