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

from flag_gems.utils.pointwise_dynamic import pointwise_dynamic
from flag_gems.utils.shape_utils import c_contiguous_stride
from flag_gems.utils.tensor_wrapper import StridedBuffer

logger = logging.getLogger(__name__)


@pointwise_dynamic(num_inputs=1, promotion_methods=[(0, "DEFAULT")])
@triton.jit
def copy_func(x):
    return x


def repeat_interleave_self_int_forward(inp, repeats, dim=None, *, output_size=None):
    inp_shape = list(inp.shape)
    inp_stride = list(inp.stride())
    output_shape = list(inp.shape)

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

    in_view_stride = inp_stride[: dim + 1] + [0] + inp_stride[dim + 1 :]
    out_view_shape = inp_shape[: dim + 1] + [repeats] + inp_shape[dim + 1 :]
    out_view_stride = c_contiguous_stride(out_view_shape)

    in_view = StridedBuffer(inp, out_view_shape, in_view_stride)
    out_view = StridedBuffer(output, out_view_shape, out_view_stride)
    ndim = len(out_view_shape)
    copy_func.instantiate(ndim)(in_view, out0=out_view)
    return output


class RepeatInterleaveSelfIntFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inp, repeats, dim, output_size):
        logger.debug("GEMS_CAMBRICON REPEAT_INTERLEAVE_SELF_INT_FORWARD")
        ctx.inp_shape = inp.shape
        ctx.dim = dim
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
        if dim < 0:
            dim = dim + len(inp_shape)
        ctx.repeats = repeats
        ctx.output_size = output_size

        out = repeat_interleave_self_int_forward(
            inp, repeats, dim=dim, output_size=output_size
        )
        return out

    @staticmethod
    def backward(ctx, grad_out):
        logger.debug("GEMS_CAMBRICON REPEAT_INTERLEAVE_SELF_INT_BACKWARD")
        dim = ctx.dim
        k = ctx.repeats
        shape = ctx.inp_shape
        new_shape = list(shape)
        if ctx.dim is None:
            new_shape.insert(len(shape), k)
            grad_view = grad_out.view(*new_shape)
            grad_x = grad_view.sum(dim=len(shape))
        else:
            if dim < 0:
                dim = dim + len(shape)
            new_shape.insert(dim + 1, k)
            grad_view = grad_out.view(*new_shape)
            grad_x = grad_view.sum(dim=dim + 1)
        return grad_x, None, None, None


def repeat_interleave_self_int(inp, repeats, dim=None, *, output_size=None):
    # ``repeat_interleave`` is a fallthrough op at the Negative and Conjugate
    # dispatch keys of ATen, so a view with such a bit reaches this kernel as
    # its storage; materialise the values it stands for, unless the forward
    # answers an empty result without reading them (#12721).
    if (inp.is_neg() or inp.is_conj()) and repeats != 0:
        materialised = torch.empty_like(inp)
        materialised.copy_(inp)
        inp = materialised
    return RepeatInterleaveSelfIntFn.apply(inp, repeats, dim, output_size)


@triton.jit
def repeat_interleave_tensor_kernel(
    repeats_ptr, cumsum_ptr, out_ptr, size, BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(0)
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
    logger.debug("GEMS_CAMBRICON REPEAT_INTERLEAVE_TENSOR")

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
    logger.debug("GEMS_CAMBRICON REPEAT_INTERLEAVE_SELF_TENSOR")
    # ``repeat_interleave`` is a fallthrough op at the Negative and Conjugate
    # dispatch keys of ATen, so a view with such a bit reaches this kernel as
    # its storage; materialise the values it stands for (#12721).
    if inp.is_neg() or inp.is_conj():
        materialised = torch.empty_like(inp)
        materialised.copy_(inp)
        inp = materialised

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
