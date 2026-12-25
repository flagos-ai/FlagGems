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
import math

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn

logger = logging.getLogger(__name__)


def contiguous_strides(shape):
    out = []
    stride = 1
    for n in reversed(shape):
        out.append(stride)
        stride *= max(n, 1)
    return tuple(reversed(out))


@triton.jit
def offset(linear, SHAPE: tl.constexpr, STRIDES: tl.constexpr):
    result = tl.full(linear.shape, 0, tl.int64)
    for d in tl.static_range(len(SHAPE) - 1, -1, -1):
        result += linear % SHAPE[d] * STRIDES[d]
        linear = linear // SHAPE[d]
    return result


@triton.jit
def copy_kernel(
    G,
    O,
    N: tl.constexpr,
    SHAPE: tl.constexpr,
    STRIDES: tl.constexpr,
    ZERO: tl.constexpr,
    B: tl.constexpr,
):
    i = tl.program_id(0) * B + tl.arange(0, B)
    if ZERO:
        value = tl.full((B,), 0, O.dtype.element_ty)
    else:
        value = tl.load(G + offset(i, SHAPE, STRIDES), i < N, other=0)
    tl.store(O + i, value, i < N)


def copy_tensor(tensor, shape=None, zero=False, dtype=None):
    shape = tuple(tensor.shape) if shape is None else tuple(shape)
    if math.prod(shape) != tensor.numel():
        raise RuntimeError("incompatible gradient reshape")
    out = torch.empty(shape, dtype=dtype or tensor.dtype, device=tensor.device)
    if out.numel():
        copy_kernel[triton.cdiv(out.numel(), 256),](
            tensor, out, out.numel(), tuple(tensor.shape), tensor.stride(), zero, 256
        )
    return out


@triton.jit
def _sort_scatter_kernel(
    G,
    I,
    O,
    N: tl.constexpr,
    SHAPE: tl.constexpr,
    GS: tl.constexpr,
    IS: tl.constexpr,
    D: tl.constexpr,
    INNER: tl.constexpr,
    B: tl.constexpr,
    CONTIG: tl.constexpr,
):
    i = tl.program_id(0) * B + tl.arange(0, B)
    live = i < N
    if CONTIG:
        g = tl.load(G + i, live, other=0)
        index = tl.load(I + i, live, other=0).to(tl.int32)
    else:
        g = tl.load(G + offset(i, SHAPE, GS), live, other=0)
        index = tl.load(I + offset(i, SHAPE, IS), live, other=0).to(tl.int32)
    original = i // INNER % D
    dest = i + (index - original) * INNER
    tl.store(O + dest, g, live)


def sort_backward(grad_output, indices, dim=-1):
    logger.debug("GEMS_ENFLAME_GCU400 SORT_BACKWARD")
    if grad_output.shape != indices.shape:
        raise RuntimeError("sort gradient and indices shapes differ")
    if indices.dtype not in (torch.int64, torch.int32):
        raise RuntimeError("invalid sort indices dtype")
    if grad_output.ndim == 0:
        return copy_tensor(grad_output)
    if not -grad_output.ndim <= dim < grad_output.ndim:
        raise IndexError("sort dim out of range")
    dim %= grad_output.ndim
    out = torch.empty(
        grad_output.shape, dtype=grad_output.dtype, device=grad_output.device
    )
    n = out.numel()
    if n:
        inner = math.prod(grad_output.shape[dim + 1 :])
        _sort_scatter_kernel[triton.cdiv(n, 512),](
            grad_output,
            indices,
            out,
            n,
            tuple(out.shape),
            grad_output.stride(),
            indices.stride(),
            out.shape[dim],
            inner,
            512,
            grad_output.is_contiguous() and indices.is_contiguous(),
        )
    return out


_CODE = {}


def _invoke(op, raw, inputs, p):
    x = inputs[0]
    if p.get("stable") is not None:
        return raw(x, stable=p["stable"], dim=p["dim"], descending=p["descending"])
    return raw(x, p["dim"], p["descending"])


def _make_sort_gradient(shape, dtype, device, n, dim, index_dtype):
    dim = dim % len(shape) if shape else 0
    dimension = shape[dim] if shape else 1
    inner = math.prod(shape[dim + 1 :]) if shape else 1
    strides = contiguous_strides(shape)
    constants = (n, shape, strides, strides, dimension, inner, 512)
    grid = (triton.cdiv(n, 512), 1, 1)
    common_key = ("sort-gradient", device, dtype, index_dtype, constants, 0, 0)
    common = _CODE.get(common_key)

    def gradient(grad, index):
        nonlocal common
        if n and torch_device_fn.current_device() != device.index:
            with torch_device_fn.device(device):
                return gradient(grad, index)
        out = torch.empty_like(grad, memory_format=torch.contiguous_format)
        if n:
            ga, ia = grad.data_ptr() & 15, index.data_ptr() & 15
            dense = (
                grad.is_contiguous()
                and index.is_contiguous()
                and grad.dtype == dtype
                and index.dtype == index_dtype
                and ga == 0
                and ia == 0
            )
            if dense:
                selected, key, launch = constants, common_key, common
            else:
                selected = (
                    n,
                    shape,
                    grad.stride(),
                    index.stride(),
                    dimension,
                    inner,
                    512,
                )
                key = (
                    "sort-gradient",
                    device,
                    grad.dtype,
                    index.dtype,
                    selected,
                    ga,
                    ia,
                )
                launch = _CODE.get(key)
            args = (grad, index, out, *selected, dense)
            if launch is None:
                compiled = _sort_scatter_kernel[grid](*args, num_warps=4)
                launch = compiled[grid]
                if len(_CODE) >= 256:
                    _CODE.pop(next(iter(_CODE)))
                _CODE[key] = launch
            else:
                launch(*args)
            if dense:
                common = launch
        return out

    return gradient


class IndexBackwardFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, op, raw, p, *inputs):
        ctx.set_materialize_grads(False)
        result = _invoke("sort", raw, inputs, p)
        x = inputs[0]
        index = result[1]
        ctx.gradient_factory = _make_sort_gradient(
            tuple(x.shape), x.dtype, x.device, x.numel(), p["dim"], index.dtype
        )
        # Sort's Jacobian needs the permutation only, not the input values.
        ctx.save_for_backward(index)
        ctx.mark_non_differentiable(index)
        return result

    @staticmethod
    def backward(ctx, grad, *unused):
        if grad is None:
            return None, None, None, None
        if torch.is_grad_enabled():
            return _once_backward(ctx, grad, *unused)
        # Re-read saved_tensors each VJP for hooks and index version checks.
        value = ctx.gradient_factory(grad, ctx.saved_tensors[0])
        return None, None, None, value


def index_autograd(op, raw, inputs, p):
    if torch.is_grad_enabled() and any((t.requires_grad for t in inputs)):
        return IndexBackwardFunction.apply("sort", raw, p, *inputs)
    return _invoke("sort", raw, inputs, p)


@torch.autograd.function.once_differentiable
def _once_backward(ctx, grad, *unused):
    return IndexBackwardFunction.backward(ctx, grad, *unused)


__all__ = ["sort_backward"]
