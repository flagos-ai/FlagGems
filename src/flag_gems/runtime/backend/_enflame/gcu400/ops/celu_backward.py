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
    if dtype == tl.float64:
        value = x
        grad = g.to(tl.float64)
    else:
        value = x.to(tl.float32)
        grad = g.to(tl.float32)
    if OP == "celu_result":
        result = tl.where(value > 0, grad, grad * ((value + ALPHA) / ALPHA))
    elif OP == "celu":
        result = tl.where(value > 0, grad, grad * tl.exp(value / ALPHA))
    else:
        result = tl.full(value.shape, 0, value.dtype)
    return result


@triton.jit
def _celu_backward_contiguous_kernel(
    X,
    G,
    output_ptr,
    N,
    ALPHA: tl.constexpr,
    RESULT: tl.constexpr,
    BLOCK: tl.constexpr,
    MASKED: tl.constexpr,
    SINGLE: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pids = tl.num_programs(0)
    arange = tl.arange(0, BLOCK)
    num_blocks = (N + BLOCK - 1) // BLOCK
    if SINGLE:
        i = pid * BLOCK + arange
        if MASKED:
            x = tl.load(X + i, mask=i < N, other=0.0)
            g = tl.load(G + i, mask=i < N, other=0.0)
        else:
            x = tl.load(X + i)
            g = tl.load(G + i)
        dtype: tl.constexpr = x.dtype
        if dtype == tl.float64:
            value = x
            grad = g
        else:
            value = x.to(tl.float32)
            grad = g.to(tl.float32)
        if RESULT:
            result = grad + grad * (tl.minimum(value, 0.0) / ALPHA)
        else:
            result = tl.where(value > 0, grad, grad * tl.exp(value / ALPHA))
        if MASKED:
            tl.store(output_ptr + i, result, mask=i < N)
        else:
            tl.store(output_ptr + i, result)
    else:
        for block_id in tl.range(pid, num_blocks, num_pids, num_stages=2):
            i = block_id * BLOCK + arange
            if MASKED:
                x = tl.load(X + i, mask=i < N, other=0.0)
                g = tl.load(G + i, mask=i < N, other=0.0)
            else:
                x = tl.load(X + i)
                g = tl.load(G + i)
            dtype: tl.constexpr = x.dtype
            if dtype == tl.float64:
                value = x
                grad = g
            else:
                value = x.to(tl.float32)
                grad = g.to(tl.float32)
            if RESULT:
                result = grad + grad * (tl.minimum(value, 0.0) / ALPHA)
            else:
                result = tl.where(value > 0, grad, grad * tl.exp(value / ALPHA))
            if MASKED:
                tl.store(output_ptr + i, result, mask=i < N)
            else:
                tl.store(output_ptr + i, result)


@triton.jit
def _unary_backward_kernel(
    X,
    G,
    output_ptr,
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
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    xo = i if XC else strided_offset(i, SHAPE, XS)
    go = i if GC else strided_offset(i, SHAPE, GS)
    x = tl.load(X + xo, i < N, other=0)
    g = tl.load(G + go, i < N, other=0)
    result = unary_derivative(x, g, OP, ALPHA)
    tl.store(output_ptr + i, result, i < N)


def _contiguous_launch_args(n, dtype):
    if n <= 16384:
        block = min(max(256, triton.next_power_of_2(n)), 2048)
        return block, triton.cdiv(n, block), n > 256
    block = 32768
    grid_cap = 40 if dtype == torch.float32 else 48
    num_blocks = triton.cdiv(n, block)
    return block, min(num_blocks, grid_cap), num_blocks <= grid_cap


def _launch_celu_backward_contiguous(x, grad, out, n, alpha, use_result):
    block, grid, single = _contiguous_launch_args(n, x.dtype)
    _celu_backward_contiguous_kernel[(grid,)](
        x, grad, out, n, alpha, use_result, block, n % block != 0, single, num_warps=2
    )
    return out


def unary_backward(x, grad, op, alpha=1.0):
    out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    n = x.numel()
    if n:
        with torch_device_fn.device(x.device):
            if (
                (op == "celu" or op == "celu_result")
                and x.is_contiguous()
                and grad.is_contiguous()
            ):
                _launch_celu_backward_contiguous(
                    x, grad, out, n, alpha, op == "celu_result"
                )
            else:
                _unary_backward_kernel[triton.cdiv(n, 512),](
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
                    512,
                )
    return out


def _make_celu_gradient(shape, dtype, device, n, alpha, use_result):
    operation = "celu_result" if use_result else "celu"
    if n:
        block, grid, single = _contiguous_launch_args(n, dtype)
        masked = n % block != 0

    def gradient(x, grad):
        if (
            (n and torch_device_fn.current_device() != device.index)
            or not x.is_contiguous()
            or not grad.is_contiguous()
        ):
            return unary_backward(x, grad, operation, alpha)
        out = torch.empty_like(x, memory_format=torch.contiguous_format)
        if n:
            _celu_backward_contiguous_kernel[(grid,)](
                x, grad, out, n, alpha, use_result, block, masked, single, num_warps=2
            )
        return out

    return gradient


def celu_backward(grad_output, self, alpha=1.0):
    """Gradient of celu w.r.t. its input: grad_output * (x > 0 ? 1 : exp(x / alpha))."""
    logger.debug("GEMS_ENFLAME_GCU400 CELU_BACKWARD")
    return unary_backward(self, grad_output, "celu", alpha)
