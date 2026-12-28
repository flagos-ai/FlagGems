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

"""Kunlunxin (XPU) ``aten::minimum`` with its gradient.

``aten::minimum`` has no dedicated ``*_backward`` ATen schema; the gradient
comes from the autograd formula

    self:  where(self == other, grad / 2, grad).masked_fill(self > other, 0)
    other: where(self == other, grad / 2, grad).masked_fill(self < other, 0)

which ATen materialises as several elementwise kernels.  The XPU override owns
the differentiable path: same-shape contiguous operands run one fused kernel
that reads ``grad_output``/``x``/``y`` once and writes both gradients, and the
broadcast/strided case keeps the pointwise kernels that carry the XPU
small-tile guard for gather lowering.
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.runtime import device, torch_device_fn

from ..utils.pointwise_dynamic import pointwise_dynamic

logger = logging.getLogger(__name__)
device = device.name

_INT32_SAFE = 1 << 31


@pointwise_dynamic(is_tensor=[True, True], promotion_methods=[(0, 0, "DEFAULT")])
@triton.jit
def minimum_kernel(X, Y):
    if X.dtype == tl.bfloat16:
        X = X.to(tl.float32)
        Y = Y.to(tl.float32)
    return tl.minimum(X, Y)


# XPU's pointwise_dynamic quotes each jit function's source into the generated
# module, so the kernels below must not contain a docstring (its quotes would
# close the quoting string).  ``==`` is false for NaN, so a NaN pair is not a
# tie and neither side is strictly greater: both keep the full gradient, which
# is what the native formula does.
@pointwise_dynamic(
    is_tensor=[True, True, True], promotion_methods=[(0, 1, 2, "DEFAULT")]
)
@triton.jit
def minimum_backward_self_kernel(grad, X, Y):
    grad = grad.to(tl.float32)
    X = X.to(tl.float32)
    Y = Y.to(tl.float32)
    tie = X == Y
    return tl.where(X > Y, 0.0, tl.where(tie, grad * 0.5, grad))


@pointwise_dynamic(
    is_tensor=[True, True, True], promotion_methods=[(0, 1, 2, "DEFAULT")]
)
@triton.jit
def minimum_backward_other_kernel(grad, X, Y):
    grad = grad.to(tl.float32)
    X = X.to(tl.float32)
    Y = Y.to(tl.float32)
    tie = X == Y
    return tl.where(Y > X, 0.0, tl.where(tie, grad * 0.5, grad))


# Dense same-shape path: one streaming pass over the three inputs.  XPU sizes
# a grid by the CTA count, not by elements: launching one CTA per 1024-element
# tile measured 1.3-2.3 ms for 2^24 elements, while a bounded grid that walks
# several tiles per CTA reaches ~0.19 ms (fp16).  The grid is therefore capped
# and each CTA strides over its share of ``TILE``-element chunks.  ``TILE`` and
# the CTA cap were measured on P800 with the core benchmark shapes; a larger
# tile stops helping and the compiler rejects some warp counts at 32k.
# ``NEED_*`` are constexpr so a single-sided graph never touches the unused
# output pointer.
_MINIMUM_BACKWARD_TILE = 16384
_MINIMUM_BACKWARD_CTAS = 96
_MINIMUM_BACKWARD_WARPS = 16


@triton.jit
def _minimum_backward_kernel(
    grad_ptr,
    x_ptr,
    y_ptr,
    gx_ptr,
    gy_ptr,
    n,
    NEED_GX: tl.constexpr,
    NEED_GY: tl.constexpr,
    TILE: tl.constexpr,
    TPC,
    NCTA,
    LARGE: tl.constexpr,
):
    pid = tl.program_id(0)
    if LARGE:
        pid = pid.to(tl.int64)
    for j in range(0, TPC):
        offs = (pid + j * NCTA) * TILE + tl.arange(0, TILE)
        mask = offs < n
        grad = tl.load(grad_ptr + offs, mask=mask, other=0.0)
        xv = tl.load(x_ptr + offs, mask=mask, other=0.0)
        yv = tl.load(y_ptr + offs, mask=mask, other=0.0)
        # ``0.5`` is exact in every supported float dtype, so rounding the
        # halved gradient back keeps the tie value bit-identical to ATen's
        # ``grad / 2`` while the arithmetic stays in the operand width.
        gv = tl.where(xv == yv, (grad * 0.5).to(grad.dtype), grad)
        zero = tl.zeros_like(gv)
        if NEED_GX:
            tl.store(gx_ptr + offs, tl.where(xv > yv, zero, gv), mask=mask)
        if NEED_GY:
            tl.store(gy_ptr + offs, tl.where(yv > xv, zero, gv), mask=mask)


def _dense_backward_applicable(grad, x, y):
    return (
        grad.shape == x.shape
        and x.shape == y.shape
        and grad.dtype == x.dtype
        and x.dtype == y.dtype
        and grad.is_contiguous()
        and x.is_contiguous()
        and y.is_contiguous()
    )


def _dense_minimum_backward(grad, x, y, needs):
    need_gx, need_gy = needs
    gx = torch.empty_like(x) if need_gx else None
    gy = torch.empty_like(y) if need_gy else None
    n = x.numel()
    if n:
        # An unneeded output slot reuses the corresponding input pointer; the
        # constexpr guard keeps the kernel from ever storing through it.
        tile = _MINIMUM_BACKWARD_TILE
        num_tiles = triton.cdiv(n, tile)
        ncta = min(num_tiles, _MINIMUM_BACKWARD_CTAS)
        tpc = triton.cdiv(num_tiles, ncta)
        with torch_device_fn.device(x.device):
            _minimum_backward_kernel[(ncta,)](
                grad,
                x,
                y,
                gx if need_gx else x,
                gy if need_gy else y,
                n,
                NEED_GX=need_gx,
                NEED_GY=need_gy,
                TILE=tile,
                TPC=tpc,
                NCTA=ncta,
                LARGE=n > _INT32_SAFE,
                num_warps=_MINIMUM_BACKWARD_WARPS,
            )
    return gx, gy


def _sum_to(tensor, shape):
    """Sum a broadcasted gradient back down to ``shape`` (right-aligned).

    The reduction uses the ATen ``sum`` here: the FlagGems sum_dim lowering is
    not usable for these trailing-axis reductions on XPU (the XPU override
    faults with a kernel exception on the same shapes, and the generic one
    returns wrong values), while the native reduction was verified bit-exact
    against CPU for every broadcast layout the backward produces.  Other XPU
    backward kernels in this tree reduce gradients with ``.sum()`` as well.
    """
    shape = tuple(shape)
    while tensor.dim() > len(shape):
        tensor = tensor.sum(dim=0)
    for i, size in enumerate(shape):
        if size == 1 and tensor.shape[i] != 1:
            tensor = tensor.sum(dim=i, keepdim=True)
    return tensor.reshape(shape)


def _general_minimum_backward(grad, x, y, needs):
    """Broadcast / strided / mixed-dtype path.

    The reduction runs in float32 so a broadcast gradient is summed with the
    accumulation width ATen uses; summing the half-precision values directly
    drifts from the reference by more than the dtype tolerance.
    """
    need_gx, need_gy = needs
    gx = gy = None
    if need_gx:
        selected = minimum_backward_self_kernel(grad, x, y).to(torch.float32)
        gx = _sum_to(selected, x.shape).to(x.dtype)
    if need_gy:
        selected = minimum_backward_other_kernel(grad, x, y).to(torch.float32)
        gy = _sum_to(selected, y.shape).to(y.dtype)
    return gx, gy


def minimum_backward(grad_output, x, y, needs_input_grad=(True, True)):
    """Return first-order gradients for the requested minimum operands."""
    if not any(needs_input_grad):
        return None, None
    if _dense_backward_applicable(grad_output, x, y):
        return _dense_minimum_backward(grad_output, x, y, needs_input_grad)
    return _general_minimum_backward(grad_output, x, y, needs_input_grad)


class _Minimum(torch.autograd.Function):
    """Autograd wrapper for ``aten::minimum``.

    ATen derives the gradient from a formula instead of a ``*_backward`` op, so
    overriding the forward kernel alone would leave the generated
    ``MinimumBackward0`` node (and its several elementwise kernels) in place.
    The FlagGems entry owns the whole differentiable path instead.
    """

    @staticmethod
    def forward(ctx, x, y):
        ctx.save_for_backward(x, y)
        return minimum_kernel(x, y)

    @staticmethod
    def backward(ctx, grad_output):
        x, y = ctx.saved_tensors
        return minimum_backward(grad_output, x, y, ctx.needs_input_grad)


def minimum(X, Y):
    logger.debug("GEMS_KUNLUNXIN MINIMUM")
    assert X.device.type == device and Y.device.type == device
    if torch.is_grad_enabled() and (X.requires_grad or Y.requires_grad):
        return _Minimum.apply(X, Y)
    return minimum_kernel(X, Y)
