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

"""Ascend override for ``atan2`` (forward and autograd backward).

The forward pass already runs the generic ``atan2_kernel`` (a pointwise
``tl_extra_shim.atan2``), which is fast on Ascend.

The backward is the slow path: the generic ``Atan2Function.backward`` launches
``_atan2_backward`` with a 512-element tile and, more importantly, a
``tl.constexpr`` shape/stride offset decomposition that is recomputed for
every element of every tensor.  On a 4096x4096 tensor that kernel measures
~16.8 ms (0.075x of ATen) while a plain contiguous two-pointer kernel takes
~0.24 ms (~4.9x of ATen).  This override keeps the generic ``Atan2Function``
for the broadcast/non-contiguous cases and adds a flat persistent kernel for
the common same-shape contiguous case, plus the existing ``_atan2_sum_to_size``
handling for broadcast gradients.
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.ops.atan2 import Atan2Function
from flag_gems.utils import pointwise_dynamic, tl_extra_shim

from ..utils import get_vector_core_count

logger = logging.getLogger(__name__)

_BLOCK = 2048
_atan2 = tl_extra_shim.atan2


@pointwise_dynamic(promotion_methods=[(0, 1, "INT_TO_FLOAT")])
@triton.jit
def _atan2_forward_kernel(x, y):
    xf = x.to(tl.float32)
    yf = y.to(tl.float32)
    result = _atan2(xf, yf)
    # Ascend's atan2 loses the sign of a zero numerator: atan2(-0, +0) and
    # atan2(+-0, y >= 0) return +0, and atan2(+-0, y < 0) returns +pi.  Apply
    # the IEEE sign-of-zero quadrant rules on the host-known bit patterns.
    xb = xf.to(tl.int32, bitcast=True)
    yb = yf.to(tl.int32, bitcast=True)
    abs_x = xb & 0x7FFFFFFF
    abs_y = yb & 0x7FFFFFFF
    x_zero = abs_x == 0
    y_nan = abs_y > 0x7F800000
    x_neg = xb < 0
    y_neg = yb < 0
    magnitude = tl.where(y_neg, 3.141592653589793, 0.0)
    corrected = tl.where(x_neg, -magnitude, magnitude)
    return tl.where(x_zero & ~y_nan, corrected, result)


@triton.jit
def _atan2_backward_flat_kernel(
    X,
    Y,
    G,
    GX,
    GY,
    N,
    BLOCK: tl.constexpr,
    NEED_X: tl.constexpr,
    NEED_Y: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    lane = tl.arange(0, BLOCK)
    for blk in range(pid, tl.cdiv(N, BLOCK), nprog):
        i = blk.to(tl.int64) * BLOCK + lane
        m = i < N
        x0 = tl.load(X + i, m, other=0)
        y0 = tl.load(Y + i, m, other=0)
        g0 = tl.load(G + i, m, other=0)
        dtype: tl.constexpr = g0.dtype
        x, y, g = x0.to(tl.float32), y0.to(tl.float32), g0.to(tl.float32)
        xx = (x * x).to(x0.dtype).to(tl.float32)
        yy = (y * y).to(y0.dtype).to(tl.float32)
        den = (xx + yy).to(dtype).to(tl.float32)
        inv = (1.0 / den).to(dtype).to(tl.float32)
        if NEED_X:
            value = (g * y).to(dtype).to(tl.float32) * inv
            tl.store(GX + i, value, m)
        if NEED_Y:
            value = (g * -x).to(dtype).to(tl.float32) * inv
            tl.store(GY + i, value, m)


def _can_flat(x, y, grad):
    return (
        x.shape == grad.shape
        and y.shape == grad.shape
        and x.is_contiguous()
        and y.is_contiguous()
        and grad.is_contiguous()
        and x.dtype.is_floating_point
        and x.dtype == y.dtype == grad.dtype
    )


def _flat_backward(x, y, grad, need_x, need_y):
    n = grad.numel()
    gx = torch.empty_like(grad) if need_x else None
    gy = torch.empty_like(grad) if need_y else None
    if n == 0:
        return gx, gy
    blk = _BLOCK
    nblk = triton.cdiv(n, blk)
    cores = get_vector_core_count(grad.device, default=0) or 48
    grid = (min(nblk, cores),)
    _atan2_backward_flat_kernel[grid](
        x,
        y,
        grad,
        gx if need_x else grad,
        gy if need_y else grad,
        n,
        BLOCK=blk,
        NEED_X=need_x,
        NEED_Y=need_y,
    )
    return gx, gy


class _AscendAtan2Function(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, y):
        ctx.save_for_backward(x, y)
        return _atan2_forward_kernel(x, y)

    @staticmethod
    def backward(ctx, grad):
        x, y = ctx.saved_tensors
        need_x, need_y = ctx.needs_input_grad
        if not grad.numel():
            from flag_gems.ops.atan2 import unary_backward

            return (
                unary_backward(x, x, "zero") if need_x else None,
                unary_backward(y, y, "zero") if need_y else None,
            )
        if _can_flat(x, y, grad):
            gx, gy = _flat_backward(x, y, grad, need_x, need_y)
            return (gx if need_x else None, gy if need_y else None)
        return Atan2Function.backward(ctx, grad)


def atan2(input, other):
    logger.debug("GEMS_ASCEND ATAN2")
    if torch.is_grad_enabled() and (
        (isinstance(input, torch.Tensor) and input.requires_grad)
        or (isinstance(other, torch.Tensor) and other.requires_grad)
    ):
        return _AscendAtan2Function.apply(input, other)
    return _atan2_forward_kernel(input, other)
