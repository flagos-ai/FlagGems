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

"""First-order autograd rule for ``cat`` (cat_backward).

Ported from the shared implementation in ``src/flag_gems/ops/cat.py``
(``CatFunction``). The tuned GCU400 forward stays in ``cat.py``
(``_cat_forward``); this module only adds the autograd plumbing so the
output of ``cat`` carries a custom ``grad_fn`` and its gradient is produced
with zero-copy ``narrow`` views (or a Triton copy for mixed dtypes).
"""

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn


@triton.jit
def strided_offset(index, shape: tl.constexpr, strides: tl.constexpr):
    offset = tl.full(index.shape, 0, tl.int64)
    for axis in tl.static_range(len(shape) - 1, -1, -1):
        offset += index % shape[axis] * strides[axis]
        index //= shape[axis]
    return offset


@triton.jit
def _copy_kernel(
    X,
    Y,
    N,
    SHAPE: tl.constexpr,
    STRIDES: tl.constexpr,
    CONTIGUOUS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    if CONTIGUOUS:
        offset = i
    else:
        offset = strided_offset(i, SHAPE, STRIDES)
    value = tl.load(X + offset, i < N, other=0)
    tl.store(Y + i, value, i < N)


def copy_tensor(x, dtype=None):
    out = torch.empty(
        x.shape, dtype=x.dtype if dtype is None else dtype, device=x.device
    )
    if x.numel():
        with torch_device_fn.device(x.device):
            _copy_kernel[triton.cdiv(x.numel(), 512),](
                x,
                out,
                x.numel(),
                tuple(x.shape),
                tuple(x.stride()),
                x.is_contiguous(),
                512,
            )
    return out


class CatFunction(torch.autograd.Function):

    @staticmethod
    def forward(ctx, dim, *tensors):
        from .cat import _cat_forward

        output = _cat_forward(tensors, dim)
        ctx.dim = dim % output.ndim
        ctx.shapes = [x.shape for x in tensors]
        ctx.dtypes = [x.dtype for x in tensors]
        ctx.two_split = None
        if (
            len(tensors) == 2
            and tensors[0].dtype == tensors[1].dtype == output.dtype
            and (tensors[0].ndim == tensors[1].ndim)
            and (tensors[0].shape[ctx.dim] > 0)
            and (tensors[1].shape[ctx.dim] > 0)
        ):
            ctx.two_split = (
                ctx.dim,
                tensors[0].shape[ctx.dim],
                tensors[1].shape[ctx.dim],
            )
            ctx.two_dtype = output.dtype
        return output

    @staticmethod
    def backward(ctx, grad):
        if ctx.two_split is not None and grad.dtype == ctx.two_dtype:
            dim, size0, size1 = ctx.two_split
            needs = ctx.needs_input_grad
            return (
                None,
                grad.narrow(dim, 0, size0) if needs[1] else None,
                grad.narrow(dim, size0, size1) if needs[2] else None,
            )
        return CatFunction._backward_once(ctx, grad)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def _backward_once(ctx, grad):
        outputs = []
        start = 0
        for shape, dtype, needed in zip(
            ctx.shapes, ctx.dtypes, ctx.needs_input_grad[1:]
        ):
            if len(shape) == 1 and shape[0] == 0:
                result = (
                    torch.empty(shape, dtype=dtype, device=grad.device)
                    if needed
                    else None
                )
            else:
                size = shape[ctx.dim]
                result = grad.narrow(ctx.dim, start, size) if needed else None
                start += size
                if result is not None and result.dtype != dtype:
                    result = copy_tensor(result, dtype)
            outputs.append(result)
        return (None, *outputs)
