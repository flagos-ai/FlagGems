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
from functools import lru_cache

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from torch.autograd.graph import increment_version

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry, pointwise_dynamic, tl_extra_shim
from flag_gems.utils.kernel_utils import PreparedLaunch, strided_offset

logger = logging.getLogger(__name__)

# Resident CTA count matches GCU400 SIP topology; the stride loop keeps large inputs under the grid.x hardware limit.
# BLOCK 8192 is the measured optimum: a larger BLOCK lowers fp16 large-shape bandwidth utilization.
_GRID_SIZE = 48
_BLOCK_SIZE = 8192
_NUM_WARPS = 4
_NUM_STAGES = 4


@libentry()
@triton.jit
def asinh_kernel(
    x_ptr,
    y_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
    GRID_SIZE: tl.constexpr,
    NUM_STAGES: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    num_tile = (n_elements + BLOCK_SIZE - 1) // BLOCK_SIZE
    for tile_id in tl.range(pid, num_tile, GRID_SIZE, num_stages=NUM_STAGES):
        offsets = tile_id * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements
        x = tl.load(x_ptr + offsets, mask=mask, other=0.0)
        # Uniformly promote to fp32 computation so 16-bit inputs lose no precision in intermediates.
        value = x.to(tl.float32)
        abs_value = tl.abs(value)
        # Numerically stable asinh: select the log input with where first, then do a single log.
        # The large-value branch does not depend on x*x; the discarded branch may overflow without affecting the result,
        # and nan / inf propagate naturally to the final output.
        sqrt_term = tl.sqrt(abs_value * abs_value + 1.0)
        log_input = tl.where(abs_value > 1e18, 2.0 * abs_value, abs_value + sqrt_term)
        magnitude = tl.log(log_input)
        # Bit operations restore the sign: keep -0.0 while avoiding one tl.where branch.
        sign_bits = value.to(tl.int32, bitcast=True) & -2147483648
        magnitude_bits = tl.abs(magnitude).to(tl.int32, bitcast=True)
        result = (magnitude_bits | sign_bits).to(tl.float32, bitcast=True)
        tl.store(y_ptr + offsets, result, mask=mask)


def _launch(x_contig: torch.Tensor, out_contig: torch.Tensor):
    n_elements = out_contig.numel()
    if n_elements == 0:
        return
    num_tile = triton.cdiv(n_elements, _BLOCK_SIZE)
    active_cta_count = min(_GRID_SIZE, num_tile)
    grid = (active_cta_count, 1, 1)
    with torch_device_fn.device(out_contig.device.index):
        asinh_kernel[grid](
            x_contig,
            out_contig,
            n_elements,
            BLOCK_SIZE=_BLOCK_SIZE,
            GRID_SIZE=active_cta_count,
            NUM_STAGES=_NUM_STAGES,
            num_warps=_NUM_WARPS,
        )


@triton.jit
def _asinh_derivative(x, g):
    dtype: tl.constexpr = x.dtype
    if dtype == tl.float64:
        value = x
        grad = g.to(tl.float64)
        square = tl_extra_shim.mul_rn(value, value).to(dtype).to(value.dtype)
        denominator = (
            tl_extra_shim.add_rn(square, tl.full((), 1.0, value.dtype))
            .to(dtype)
            .to(value.dtype)
        )
        return grad * tl_extra_shim.rsqrt(denominator)
    if dtype == tl.float32:
        square = tl_extra_shim.mul_rn(x, x)
        denominator = tl_extra_shim.add_rn(square, tl.full((), 1.0, dtype))
        return g * tl.rsqrt(denominator)
    square = x * x
    denominator = square + 1.0
    scale = tl.rsqrt(denominator.to(tl.float32)).to(dtype)
    return g * scale


@triton.jit
def _asinh_backward_kernel(
    X,
    G,
    O,
    N,
    SHAPE: tl.constexpr,
    XS: tl.constexpr,
    GS: tl.constexpr,
    XC: tl.constexpr,
    GC: tl.constexpr,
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
        result = _asinh_derivative(x, g)
        tl.store(O + i, result, i < N)


def _asinh_backward_launch(x_or_n):
    n = x_or_n if isinstance(x_or_n, int) else x_or_n.numel()
    if n <= 4096:
        block, num_warps = 1024, 2
    elif n <= 2097152:
        block, num_warps = 4096, 4
    else:
        block, num_warps = 32768, 2
    grid = (min(triton.cdiv(n, block), _GRID_SIZE), 1, 1)
    return grid, block, num_warps


def _asinh_backward(x, grad):
    out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    if x.numel():
        grid, block, num_warps = _asinh_backward_launch(x.numel())
        with torch_device_fn.device(x.device):
            _asinh_backward_kernel[grid](
                x,
                grad,
                out,
                x.numel(),
                tuple(x.shape),
                tuple(x.stride()),
                tuple(grad.stride()),
                x.is_contiguous(),
                grad.is_contiguous(),
                block,
                num_warps=num_warps,
            )
    return out


@lru_cache(maxsize=128)
def _cached_asinh_launch(shape, strides, dtype, device, n):
    grid, block, num_warps = _asinh_backward_launch(n)
    return PreparedLaunch(
        _asinh_backward_kernel,
        grid,
        (n, shape, strides, strides, True, True, block),
        {"num_warps": num_warps},
    )


def _make_asinh_plan(x):
    shape, strides, dtype, device, n = (
        tuple(x.shape),
        tuple(x.stride()),
        x.dtype,
        x.device,
        x.numel(),
    )
    launch = _cached_asinh_launch(shape, strides, dtype, device, n)

    def backward(saved, grad):
        # Hooks can unpack a tensor with another layout. Consume the current
        # saved tensor and incoming gradient, never a cached pointer or value.
        if (
            not saved.is_contiguous()
            or not grad.is_contiguous()
            or saved.data_ptr() & 15
            or grad.data_ptr() & 15
            or tuple(saved.shape) != shape
            or tuple(grad.shape) != shape
            or saved.dtype != dtype
            or grad.dtype != dtype
            or saved.device != device
            or grad.device != device
        ):
            return _asinh_backward(saved, grad)
        out = torch.empty(shape, dtype=dtype, device=device)
        if n:
            if torch_device_fn.current_device() == device.index:
                launch(saved, grad, out)
            else:
                with torch_device_fn.device(device):
                    launch(saved, grad, out)
        return out

    return backward


@pointwise_dynamic(promotion_methods=[(0, 1, "DEFAULT")])
@triton.jit
def _higher_product_kernel(a, b):
    return a * b


class _HigherProduct(torch.autograd.Function):
    """A Triton product whose VJP remains differentiable at higher orders."""

    @staticmethod
    def forward(ctx, a, b):
        ctx.save_for_backward(a, b)
        return _higher_product_kernel(a, b)

    @staticmethod
    def backward(ctx, grad):
        grad = grad.resolve_neg()
        a, b = ctx.saved_tensors
        return (
            _HigherProduct.apply(grad, b) if ctx.needs_input_grad[0] else None,
            _HigherProduct.apply(grad, a) if ctx.needs_input_grad[1] else None,
        )


@triton.jit
def _asinh_ad_flat(
    X,
    O,
    N: tl.constexpr,
    SH: tl.constexpr,
    ST: tl.constexpr,
    OP: tl.constexpr,
    C: tl.constexpr,
    B: tl.constexpr,
):
    i = tl.program_id(0) * B + tl.arange(0, B)
    x = tl.load(X + strided_offset(i, SH, ST), i < N, other=0)
    value = x if x.dtype == tl.float64 else x.to(tl.float32)
    if OP == "power":
        # Higher derivatives use only integer powers 0..3.
        tl.static_assert(C >= 0 and C <= 3)
        if C == 0:
            result = tl.full((B,), 1.0, value.dtype)
        elif C == 1:
            result = value
        elif C == 2:
            result = value * value
        else:
            result = value * value * value
    elif OP == "add":
        result = value + C
    elif OP == "scale":
        result = value * C
    else:
        if x.dtype == tl.float64:
            result = tl_extra_shim.rsqrt(value)
        else:
            result = tl.rsqrt(value)
    tl.store(O + i, result, i < N)


class _AsinhAD(torch.autograd.Function):
    # Reproduce the native pow/add/rsqrt graph, including rounding after each
    # operation, instead of replacing higher derivatives by a real-valued polynomial.
    @staticmethod
    def forward(ctx, x, op, constant):
        out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
        if x.numel():
            with torch_device_fn.device(x.device):
                _asinh_ad_flat[(triton.cdiv(x.numel(), 256),)](
                    x,
                    out,
                    x.numel(),
                    tuple(x.shape),
                    tuple(x.stride()),
                    op,
                    constant,
                    256,
                )
        ctx.save_for_backward(x, out)
        ctx.op, ctx.constant = op, constant
        return out

    @staticmethod
    def backward(ctx, grad):
        grad = grad.resolve_neg()
        x, result = ctx.saved_tensors
        if ctx.op == "add":
            value = grad
        elif ctx.op == "scale":
            value = _AsinhAD.apply(grad, "scale", ctx.constant)
        elif ctx.op == "power":
            if ctx.constant == 0:
                value = _AsinhAD.apply(grad, "scale", 0)
            else:
                derivative = _AsinhAD.apply(x, "power", ctx.constant - 1)
                value = _HigherProduct.apply(
                    grad, _AsinhAD.apply(derivative, "scale", ctx.constant)
                )
        else:
            value = _HigherProduct.apply(
                _AsinhAD.apply(grad, "scale", -0.5),
                _AsinhAD.apply(result, "power", 3),
            )
        return value, None, None


def _asinh_graph_backward(saved, grad):
    square = _AsinhAD.apply(saved, "power", 2)
    denominator = _AsinhAD.apply(square, "add", 1)
    return _HigherProduct.apply(grad, _AsinhAD.apply(denominator, "rsqrt", 0))


def check_inplace(x):
    if torch.is_grad_enabled() and x.requires_grad:
        if x.is_leaf:
            raise RuntimeError(
                "a leaf Variable that requires grad is being used in an in-place operation."
            )
        if x._base is not None and x._base.is_leaf and x._base.requires_grad:
            raise RuntimeError(
                "a view of a leaf Variable that requires grad is being used in an in-place operation."
            )
    if any((size > 1 and stride == 0 for (size, stride) in zip(x.shape, x.stride()))):
        raise RuntimeError(
            "unsupported operation: more than one element of the written-to tensor refers to a single memory location"
        )


@triton.jit
def _saved_copy_kernel(
    X,
    O,
    N,
    SHAPE: tl.constexpr,
    ST: tl.constexpr,
    C: tl.constexpr,
    BLOCK: tl.constexpr,
    GRID: tl.constexpr,
):
    pid = tl.program_id(0)
    num_tile = (N + BLOCK - 1) // BLOCK
    for tile_id in tl.range(pid, num_tile, GRID):
        i = tile_id * BLOCK + tl.arange(0, BLOCK)
        off = i if C else strided_offset(i, SHAPE, ST)
        value = tl.load(X + off, i < N, other=0)
        tl.store(O + i, value, i < N)


def _saved_copy(x):
    out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    n = x.numel()
    if n:
        active = min(triton.cdiv(n, 512), _GRID_SIZE)
        with torch_device_fn.device(x.device):
            _saved_copy_kernel[(active,)](
                x,
                out,
                n,
                tuple(x.shape),
                tuple(x.stride()),
                x.is_contiguous(),
                512,
                active,
            )
    return out


class _AsinhInplaceFunction(torch.autograd.Function):
    """First-order in-place extension with explicit saved-output validation."""

    @staticmethod
    def forward(ctx, x, forward):
        saved = _saved_copy(x)
        ctx.prepared = _make_asinh_plan(saved)
        result = forward(x)
        # The result is saved for its version counter, not derivative values.
        ctx.save_for_backward(saved, result)
        ctx.mark_dirty(x)
        return result

    @staticmethod
    def backward(ctx, grad):
        grad = grad.resolve_neg()
        if torch.is_grad_enabled():
            return _asinh_inplace_once_backward(ctx, grad)
        return ctx.prepared(ctx.saved_tensors[0], grad), None


@once_differentiable
def _asinh_inplace_once_backward(ctx, grad):
    return _AsinhInplaceFunction.backward(ctx, grad)


def _asinh_inplace_autograd(x, forward):
    check_inplace(x)
    if torch.is_grad_enabled() and x.requires_grad:
        return _AsinhInplaceFunction.apply(x, forward)
    result = forward(x)
    increment_version(x)
    return result


def asinh_backward_func(x, grad_output, prepared=None):
    if prepared is not None:
        return prepared(x, grad_output)
    return _asinh_backward(x, grad_output)


def _asinh_forward(x: torch.Tensor):
    if x.is_floating_point():
        result_dtype = x.dtype
    else:
        result_dtype = torch.float32

    x_contig = x.to(result_dtype).contiguous()
    out = torch.empty_like(x_contig)
    _launch(x_contig.view(-1), out.view(-1))
    return out.view_as(x)


def _asinh_inplace_forward(x: torch.Tensor):
    if not x.is_floating_point():
        x.copy_(asinh(x))
        return x

    if x.is_contiguous():
        _launch(x.view(-1), x.view(-1))
    else:
        x_contig = x.contiguous()
        _launch(x_contig.view(-1), x_contig.view(-1))
        x.copy_(x_contig)
    return x


class AsinhFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, A):
        ctx.save_for_backward(A)
        ctx.prepared = _make_asinh_plan(A)
        return _asinh_forward(A)

    @staticmethod
    def backward(ctx, grad_output):
        grad_output = grad_output.resolve_neg()
        if torch.is_grad_enabled():
            (saved,) = ctx.saved_tensors
            return _asinh_graph_backward(saved, grad_output)
        (saved,) = ctx.saved_tensors
        return asinh_backward_func(saved, grad_output, ctx.prepared)


def asinh(A: torch.Tensor):
    logger.debug("GEMS_ENFLAME_GCU400 ASINH")
    if torch.is_grad_enabled() and A.requires_grad:
        return AsinhFunction.apply(A)
    return _asinh_forward(A)


def asinh_(x: torch.Tensor):
    logger.debug("GEMS_ENFLAME_GCU400 ASINH_")
    return _asinh_inplace_autograd(x, _asinh_inplace_forward)


def asinh_out(x: torch.Tensor, out: torch.Tensor):
    logger.debug("GEMS_ENFLAME_GCU400 ASINH_OUT")
    # Compute at x's original precision and let Triton convert to out.dtype on write:
    # this avoids premature precision loss and an extra dtype conversion copy.
    x_contig = x.contiguous()

    if out.is_contiguous():
        _launch(x_contig.view(-1), out.view(-1))
    else:
        out_contig = torch.empty_like(out, memory_format=torch.contiguous_format)
        _launch(x_contig.view(-1), out_contig.view(-1))
        out.copy_(out_contig)
    return out
