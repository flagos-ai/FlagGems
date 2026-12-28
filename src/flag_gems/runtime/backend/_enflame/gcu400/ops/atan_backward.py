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
#
# Ported from the common first-order autograd rule in
# src/flag_gems/ops/atan.py (KernelGen, GitHub PR #9411). The math body and
# public signature are kept identical to the shared reference; only the
# logger token and the module location are GCU400-specific. The optimized
# forward kernel stays in atan.py and is wrapped by unary_autograd here.

import logging

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry, tl_extra_shim

logger = logging.getLogger(__name__)


@triton.jit
def strided_offset(index, shape: tl.constexpr, strides: tl.constexpr):
    offset = tl.full(index.shape, 0, tl.int64)
    for axis in tl.static_range(len(shape) - 1, -1, -1):
        offset += index % shape[axis] * strides[axis]
        index //= shape[axis]
    return offset


@triton.jit
def unary_derivative(x, g, OP: tl.constexpr, ALPHA: tl.constexpr):
    dtype: tl.constexpr = x.dtype
    if dtype == tl.float32 or dtype == tl.float64:
        value = x
        grad = g.to(dtype)
        square = tl_extra_shim.mul_rn(value, value).to(dtype).to(value.dtype)
        denominator = (
            tl_extra_shim.add_rn(square, tl.full((), 1.0, value.dtype))
            .to(dtype)
            .to(value.dtype)
        )
        result = grad / denominator
    else:
        # 16-bit: native-width math matches ATen bitwise, no fp32 round-trip.
        result = g / ((x * x) + 1.0)
    return result


@libentry()
@triton.jit
def _unary_backward_kernel(
    X,
    G,
    O,
    N,
    SHAPE: tl.constexpr,
    XS: tl.constexpr,
    GS: tl.constexpr,
    XC: tl.constexpr,
    GC: tl.constexpr,
    OP: tl.constexpr,
    ALPHA: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    num_blocks = (N + BLOCK - 1) // BLOCK
    for block_id in tl.range(pid, num_blocks, num_progs):
        i = block_id * BLOCK + tl.arange(0, BLOCK)
        xo = i if XC else strided_offset(i, SHAPE, XS)
        go = i if GC else strided_offset(i, SHAPE, GS)
        x = tl.load(X + xo, i < N, other=0)
        g = tl.load(G + go, i < N, other=0)
        result = unary_derivative(x, g, OP, ALPHA)
        tl.store(O + i, result, i < N)


MAX_GRID = 48


def _choose_launch(n, itemsize):
    if n <= 8192:
        block = min(max(triton.next_power_of_2(n), 32), 2048)
        return block, (4 if block >= 2048 else 1)
    if itemsize <= 2:
        if n <= 16384:
            return 1024, 1
        if n <= 65536:
            return 4096, 4
        if n <= 262144:
            return 16384, 4
        if n <= 4194304:
            return 8192, 4
        return 32768, 2
    if n <= 16384:
        return 1024, 2
    if n <= 1048576:
        return 4096, 4
    return 32768, 2


def unary_backward(x, grad, op, alpha=1.0):
    out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    n = x.numel()
    if n:
        block, warps = _choose_launch(n, x.element_size())
        grid = (min(triton.cdiv(n, block), MAX_GRID),)
        with torch_device_fn.device(x.device):
            _unary_backward_kernel[grid](
                x,
                grad,
                out,
                n,
                tuple(x.shape),
                tuple(x.stride()),
                tuple(grad.stride()),
                x.is_contiguous(),
                grad.is_contiguous(),
                op,
                alpha,
                block,
                num_warps=warps,
            )
    return out


def atan_backward(x, grad):
    # First-order derivative of atan: grad / (1 + x ** 2). Same kernel and
    # dtype handling as the shared reference's unary_backward(x, grad, "atan").
    logger.debug("GEMS_ENFLAME_GCU400 ATAN_BACKWARD")
    return unary_backward(x, grad, "atan")


class UnaryAutograd(torch.autograd.Function):

    @staticmethod
    def forward(ctx, x, op, forward, alpha, inplace):
        ctx.gradient_factory = _make_atan_gradient(
            x.shape, x.dtype, x.device, x.numel(), op, alpha
        )
        ctx.op, ctx.alpha = (op, alpha)
        saved = x
        result = forward(x)
        ctx.save_for_backward(saved)
        return result

    @staticmethod
    def backward(ctx, grad):
        if torch.is_grad_enabled():
            return UnaryAutograd._backward_once(ctx, grad)
        x = ctx.saved_tensors[0]
        return (ctx.gradient_factory(x, grad), None, None, None, None)

    @staticmethod
    @once_differentiable
    def _backward_once(ctx, grad):
        return UnaryAutograd.backward(ctx, grad)


def unary_autograd(x, op, forward, alpha=1.0, inplace=False):
    if torch.is_grad_enabled() and x.requires_grad:
        return UnaryAutograd.apply(x, op, forward, alpha, inplace)
    result = forward(x)
    return result


# Cache executable launch metadata only. Saved tensors, incoming gradients,
# output allocation and the current stream are resolved on every backward.
_ATAN_GRAD_LAUNCHERS = {}


def _make_atan_gradient(shape, dtype, device, n, operation, alpha):
    block, warps = _choose_launch(n, dtype.itemsize)
    grid = (min(triton.cdiv(n, block), MAX_GRID), 1, 1)
    prefix = (device, dtype, n, operation, alpha)
    common = _ATAN_GRAD_LAUNCHERS.get((*prefix, True, True))

    def gradient(x, grad):
        nonlocal common
        if (
            (n and torch_device_fn.current_device() != device.index)
            or not x.is_contiguous()
            or not grad.is_contiguous()
        ):
            return unary_backward(x, grad, operation, alpha)
        out = torch.empty(shape, dtype=dtype, device=device)
        if n:
            xa, ga = x.data_ptr() % 16 == 0, grad.data_ptr() % 16 == 0
            aligned = xa and ga
            launch = common if aligned else _ATAN_GRAD_LAUNCHERS.get((*prefix, xa, ga))
            args = (x, grad, out, n, (), (), (), True, True, operation, alpha, block)
            if launch is None:
                kernel = _unary_backward_kernel.fn[grid](*args, num_warps=warps)
                launch = kernel[grid]
                if len(_ATAN_GRAD_LAUNCHERS) >= 256:
                    _ATAN_GRAD_LAUNCHERS.pop(next(iter(_ATAN_GRAD_LAUNCHERS)))
                _ATAN_GRAD_LAUNCHERS[(*prefix, xa, ga)] = launch
            else:
                launch(*args)
            if aligned:
                common = launch
        return out

    return gradient
