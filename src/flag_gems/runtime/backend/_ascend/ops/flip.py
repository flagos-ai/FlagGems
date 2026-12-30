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
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)


@libentry()
@triton.jit(
    do_not_specialize=[
        "n_elements",
        "sh0",
        "sh1",
        "sh2",
        "sh3",
        "sh4",
        "sh5",
        "sh6",
        "sh7",
        "st0",
        "st1",
        "st2",
        "st3",
        "st4",
        "st5",
        "st6",
        "st7",
        "offset",
    ]
)
def _flip_kernel(
    in_ptr,
    out_ptr,
    n_elements,
    sh0,
    sh1,
    sh2,
    sh3,
    sh4,
    sh5,
    sh6,
    sh7,
    st0,
    st1,
    st2,
    st3,
    st4,
    st5,
    st6,
    st7,
    offset,
    NDIM: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    step = tl.num_programs(0) * BLOCK
    ar = tl.arange(0, BLOCK)
    base = pid * BLOCK
    while base < n_elements:
        offs = base + ar
        mask = offs < n_elements
        rem = offs.to(tl.int64)
        src = tl.zeros((BLOCK,), tl.int64) + offset
        if NDIM >= 8:
            idx = rem % sh7
            rem = rem // sh7
            src += idx * st7
        if NDIM >= 7:
            idx = rem % sh6
            rem = rem // sh6
            src += idx * st6
        if NDIM >= 6:
            idx = rem % sh5
            rem = rem // sh5
            src += idx * st5
        if NDIM >= 5:
            idx = rem % sh4
            rem = rem // sh4
            src += idx * st4
        if NDIM >= 4:
            idx = rem % sh3
            rem = rem // sh3
            src += idx * st3
        if NDIM >= 3:
            idx = rem % sh2
            rem = rem // sh2
            src += idx * st2
        if NDIM >= 2:
            idx = rem % sh1
            rem = rem // sh1
            src += idx * st1
        if NDIM >= 1:
            idx = rem % sh0
            src += idx * st0
        val = tl.load(in_ptr + src, mask=mask)
        tl.store(out_ptr + offs, val, mask=mask)
        base += step


@libentry()
@triton.jit(do_not_specialize=["n_elements", "offset"])
def _flip_high_rank_kernel(
    in_ptr,
    out_ptr,
    n_elements,
    offset,
    SHAPE: tl.constexpr,
    STRIDES: tl.constexpr,
    NDIM: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    step = tl.num_programs(0) * BLOCK
    ar = tl.arange(0, BLOCK)
    base = pid * BLOCK
    while base < n_elements:
        offs = base + ar
        mask = offs < n_elements
        rem = offs.to(tl.int64)
        src = tl.zeros((BLOCK,), tl.int64) + offset
        for axis in tl.static_range(NDIM - 1, -1, -1):
            idx = rem % SHAPE[axis]
            rem = rem // SHAPE[axis]
            src += idx * STRIDES[axis]
        val = tl.load(in_ptr + src, mask=mask)
        tl.store(out_ptr + offs, val, mask=mask)
        base += step


class FlipFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, A, dims):
        ctx.dims = dims
        return _flip_impl(A, dims)

    @staticmethod
    def backward(ctx, grad_output):
        return _flip_impl(grad_output, ctx.dims), None


class FlipFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, A, dims):
        ctx.dims = dims
        return _flip_impl(A, dims)

    @staticmethod
    def backward(ctx, grad_output):
        return _flip_impl(grad_output, ctx.dims), None


def flip(A: torch.Tensor, dims) -> torch.Tensor:
    logger.debug("GEMS_ASCEND FLIP")
    if torch.is_grad_enabled() and A.requires_grad:
        return FlipFunction.apply(A, tuple(dims))
    return _flip_impl(A, dims)


def _flip_impl(A: torch.Tensor, dims) -> torch.Tensor:
    strides = list(A.stride())
    flip_dims_b = [False for _ in A.stride()]
    for dim in dims:
        assert (
            dim >= -A.dim() and dim < A.dim()
        ), "Dimension out of range (expected to be in range of [{}, {}], but got {})".format(
            -A.dim(), A.dim() - 1, dim
        )
        d = dim % A.dim()
        assert not flip_dims_b[
            d
        ], "dim {} appears multiple times in the list of dims".format(dim)
        flip_dims_b[d] = True
    n = 0
    offset = 0
    for i in range(len(flip_dims_b)):
        if flip_dims_b[i] and A.size(i) > 1 and A.stride(i) != 0:
            offset += strides[i] * (A.shape[i] - 1)
            strides[i] = -strides[i]
            n += 1
    if n == 0 or A.numel() <= 1:
        return A.clone()
    out = torch.empty(A.shape, dtype=A.dtype, device=A.device)
    n_elements = out.numel()
    BLOCK = 1024
    grid = (min(triton.cdiv(n_elements, BLOCK), 65535),)
    with torch_device_fn.device(A.device):
        if A.ndim > 8:
            _flip_high_rank_kernel[grid](
                A,
                out,
                n_elements,
                offset,
                SHAPE=tuple(A.shape),
                STRIDES=tuple(strides),
                NDIM=A.ndim,
                BLOCK=BLOCK,
            )
        else:
            shapes = list(A.shape) + [1] * (8 - A.ndim)
            strides_p = strides + [0] * (8 - A.ndim)
            _flip_kernel[grid](
                A,
                out,
                n_elements,
                *shapes[:8],
                *strides_p[:8],
                offset,
                NDIM=A.ndim,
                BLOCK=BLOCK,
            )
    return out
