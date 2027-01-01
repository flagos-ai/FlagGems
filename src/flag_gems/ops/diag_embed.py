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

from flag_gems import runtime
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import pointwise_dynamic

logger = logging.getLogger(__name__)


@pointwise_dynamic(is_tensor=[True], promotion_methods=[(0, "DEFAULT")])
@triton.jit
def copy_func(x):
    return x


@triton.jit
def _diag_embed_dense(
    X,
    Y,
    COUNT,
    SHAPE: tl.constexpr,
    INPUT_STRIDES: tl.constexpr,
    D1: tl.constexpr,
    D2: tl.constexpr,
    OFFSET: tl.constexpr,
    WIDE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    if WIDE:
        pid = pid.to(tl.int64)
    pos = pid * BLOCK + tl.arange(0, BLOCK)
    remaining = pos
    source = tl.full((BLOCK,), 0, pos.dtype)
    row = tl.full((BLOCK,), 0, pos.dtype)
    col = tl.full((BLOCK,), 0, pos.dtype)
    for dim in tl.static_range(len(SHAPE) - 1, -1, -1):
        coord = remaining % SHAPE[dim]
        remaining = remaining // SHAPE[dim]
        if dim == D1:
            row = coord
        elif dim == D2:
            col = coord
        else:
            source += coord * INPUT_STRIDES[dim - (dim > D1) - (dim > D2)]
    diagonal = col - row == OFFSET
    source += tl.minimum(row, col) * INPUT_STRIDES[-1]
    value = tl.load(X + source, (pos < COUNT) & diagonal, 0)
    tl.store(Y + pos, value, pos < COUNT)


def diag_embed(x, offset=0, dim1=-2, dim2=-1):
    logger.debug("GEMS DIAG_EMBED")

    # Route differentiable inputs through the autograd bridge so the Triton
    # gather kernel is reachable from ``flag_gems.diag_embed``; ATen has no
    # ``aten::diag_embed_backward`` schema.
    if (
        torch.is_grad_enabled()
        and isinstance(x, torch.Tensor)
        and x.requires_grad
        and (x.is_floating_point() or x.is_complex())
    ):
        from flag_gems.ops.diag_embed_backward import DiagEmbedFunction

        return DiagEmbedFunction.apply(x, offset, dim1, dim2)

    rank = x.ndim + 1

    assert dim1 >= -rank and dim1 < rank, f"Invalid dim1: {dim1}"
    assert dim2 >= -rank and dim2 < rank, f"Invalid dim2: {dim2}"
    # convert from negative dims
    dim1 = dim1 % rank
    dim2 = dim2 % rank

    assert dim1 != dim2, "diagonal dimensions cannot be identical"

    # as per the docs, exchanging dims is equivalent to changing the sign of
    # offset
    if dim1 > dim2:
        offset = -offset
        dim1, dim2 = dim2, dim1

    # as per the docs, the size of last dim is placed at dim1 and dim2
    last_dim = x.size(-1) + abs(offset)

    y_shape = list(x.shape)
    y_shape.pop()
    y_shape.insert(dim1, last_dim)
    y_shape.insert(dim2, last_dim)

    if (
        runtime.device.vendor_name == "nvidia"
        and math.prod(y_shape) <= 2**22
        and not (x.is_complex() or x.is_conj() or x.is_neg())
    ):
        y = torch.empty(y_shape, dtype=x.dtype, device=x.device)
        count = y.numel()
        if count:
            # Strided source offsets are folded from the output coordinates.
            wide = (
                max(
                    count,
                    sum((n - 1) * stride for n, stride in zip(x.shape, x.stride())),
                )
                >= 2**31
            )
            block = 256 if count <= 65536 else 1024
            with torch_device_fn.device(x.device):
                _diag_embed_dense[(triton.cdiv(count, block),)](
                    x,
                    y,
                    count,
                    tuple(y_shape),
                    x.stride(),
                    dim1,
                    dim2,
                    offset,
                    wide,
                    block,
                    num_warps=4,
                )
        return y

    y = torch.zeros(y_shape, dtype=x.dtype, device=x.device)
    y_diagonal_view = torch.diagonal(y, offset, dim1, dim2)
    if x.dtype.is_complex:
        # Triton cannot canonicalize a complex pointer (KeyError: 'complex64'),
        # so copy the real and imaginary parts through separate real-dtype
        # launches. ``view_as_real`` views share the storage of ``x`` and the
        # diagonal view, so the two copies assemble the complex output.
        # ``resolve_conj`` first: ``view_as_real`` raises on an unresolved
        # conjugate view (e.g. the result of ``x.conj()`` or ``x.mH``), while
        # ATen accepts those inputs.
        x_real = torch.view_as_real(  # allow-torch-compute (storage view)
            x.resolve_conj()
        )
        out_real = torch.view_as_real(  # allow-torch-compute (storage view)
            y_diagonal_view
        )
        copy_func.instantiate(x.ndim)(x_real[..., 0], out0=out_real[..., 0])
        copy_func.instantiate(x.ndim)(x_real[..., 1], out0=out_real[..., 1])
    else:
        copy_func.instantiate(x.ndim)(x, out0=y_diagonal_view)

    return y
