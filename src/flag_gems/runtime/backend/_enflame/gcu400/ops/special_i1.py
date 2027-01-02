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

import flag_gems
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry, tl_extra_shim

from .resolve_neg import resolve_neg

logger = logging.getLogger(__name__)

NUM_SIPS = 24


@libentry()
@triton.jit(do_not_specialize=["N_total"])
def special_i1_kernel(x_ptr, out_ptr, N_total, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_pids = tl.num_programs(0)
    arange = tl.arange(0, BLOCK)
    for block_id in tl.range(pid, (N_total + BLOCK - 1) // BLOCK, num_pids):
        off = block_id * BLOCK + arange
        mask = off < N_total
        x = tl.load(x_ptr + off, mask=mask).to(tl.float32)
        ax = tl.abs(x)

        y = x / 3.75
        y2 = y * y
        p = 0.00032411
        p = 0.00301532 + y2 * p
        p = 0.02658733 + y2 * p
        p = 0.15084934 + y2 * p
        p = 0.51498869 + y2 * p
        p = 0.87890594 + y2 * p
        p = 0.5 + y2 * p
        ans_small = x * p

        t = 3.75 / tl.maximum(ax, 1e-20)
        q = -0.00420059
        q = 0.01787654 + t * q
        q = -0.02895312 + t * q
        q = 0.02282967 + t * q
        q = -0.01031555 + t * q
        q = 0.00163801 + t * q
        q = -0.00362018 + t * q
        q = -0.03988024 + t * q
        q = 0.39894228 + t * q
        pref = tl.exp(ax) / tl.sqrt(tl.maximum(ax, 1e-20))
        ans_large = pref * q
        ans_large = tl.where(x < 0, -ans_large, ans_large)

        ans = tl.where(ax <= 3.75, ans_small, ans_large)
        tl.store(out_ptr + off, ans, mask=mask)


def _launch_special_i1(x: torch.Tensor, out: torch.Tensor):
    if x.device.type != flag_gems.device or out.device.type != flag_gems.device:
        raise ValueError(f"Tensors must be {flag_gems.device} tensors")
    N_total = x.numel()
    if N_total == 0:
        return

    BLOCK = 8192
    grid_size = min((N_total + BLOCK - 1) // BLOCK, NUM_SIPS * 2)
    with torch_device_fn.device(x.device):
        special_i1_kernel[(grid_size,)](
            x.contiguous(), out.contiguous(), N_total, BLOCK=BLOCK, num_warps=4
        )


@triton.jit
def _strided_offset(index, SHAPE: tl.constexpr, STRIDES: tl.constexpr):
    offset = tl.full(index.shape, 0, tl.int64)
    remaining = index
    for axis in tl.static_range(len(SHAPE) - 1, -1, -1):
        offset += remaining % SHAPE[axis] * STRIDES[axis]
        remaining //= SHAPE[axis]
    return offset


@triton.jit
def _i1_value(x):
    x_f32 = x.to(tl.float32)
    ax = tl.abs(x_f32)

    y = x_f32 / 3.75
    y2 = y * y
    p = 0.00032411
    p = 0.00301532 + y2 * p
    p = 0.02658733 + y2 * p
    p = 0.15084934 + y2 * p
    p = 0.51498869 + y2 * p
    p = 0.87890594 + y2 * p
    p = 0.5 + y2 * p
    ans_small = x_f32 * p

    t = 3.75 / tl.maximum(ax, 1e-20)
    q = -0.00420059
    q = 0.01787654 + t * q
    q = -0.02895312 + t * q
    q = 0.02282967 + t * q
    q = -0.01031555 + t * q
    q = 0.00163801 + t * q
    q = -0.00362018 + t * q
    q = -0.03988024 + t * q
    q = 0.39894228 + t * q
    pref = tl_extra_shim.exp(ax) / tl.sqrt(tl.maximum(ax, 1e-20))
    ans_large = pref * q
    ans_large = tl.where(x_f32 < 0, -ans_large, ans_large)
    return tl.where(ax <= 3.75, ans_small, ans_large)


@triton.jit
def _special_i1_derivative(grad, x):
    """Fused d/dx I1(x) = I0(x) - I1(x) / x."""
    x_f32 = x.to(tl.float32)
    grad_f32 = grad.to(tl.float32)
    ax = tl.abs(x_f32)
    safe_ax = tl.maximum(ax, 1e-20)

    # Folded I0(x) - I1(x)/x polynomials: small in x/3.75, large in 3.75/|x|.
    z = x_f32 / 3.75
    z2 = z * z
    d_small = 0.00425719
    d_small = 0.03306148 + z2 * d_small
    d_small = 0.23938587 + z2 * d_small
    d_small = 1.05589986 + z2 * d_small
    d_small = 2.57495371 + z2 * d_small
    d_small = 2.63671696 + z2 * d_small
    d_small = 0.5 + z2 * d_small

    zb = 3.75 / safe_ax
    d_big = 0.0011201573333333333
    d_big = -0.0008433073333333329 + zb * d_big
    d_big = -0.008755498 + zb * d_big
    d_big = 0.020267458 + zb * d_big
    d_big = -0.017826246666666667 + zb * d_big
    d_big = 0.008726007333333334 + zb * d_big
    d_big = -0.0006102686666666667 + zb * d_big
    d_big = 0.012887920666666667 + zb * d_big
    d_big = -0.09309868799999999 + zb * d_big
    d_big = 0.39894228 + zb * d_big

    d_large = tl_extra_shim.exp(safe_ax) * d_big * tl.rsqrt(safe_ax)
    derivative = tl.where(ax <= 3.75, d_small, d_large)

    regular = ax > 1.1920928955078125e-7
    return grad_f32 * tl.where(regular, derivative, 0.5)


@triton.jit
def _special_i1_backward_kernel(
    grad_ptr,
    x_ptr,
    out_ptr,
    N_total,
    SHAPE: tl.constexpr,
    GRAD_STRIDE: tl.constexpr,
    X_STRIDE: tl.constexpr,
    EVEN: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pids = tl.num_programs(0)
    arange = tl.arange(0, BLOCK)
    for block_id in tl.range(pid, (N_total + BLOCK - 1) // BLOCK, num_pids):
        off = block_id * BLOCK + arange
        grad_off = (
            off if GRAD_STRIDE is None else _strided_offset(off, SHAPE, GRAD_STRIDE)
        )
        x_off = off if X_STRIDE is None else _strided_offset(off, SHAPE, X_STRIDE)
        if EVEN:
            grad = tl.load(grad_ptr + grad_off)
            x = tl.load(x_ptr + x_off)
            tl.store(out_ptr + off, _special_i1_derivative(grad, x))
        else:
            mask = off < N_total
            grad = tl.load(grad_ptr + grad_off, mask=mask, other=0.0)
            x = tl.load(x_ptr + x_off, mask=mask, other=0.0)
            tl.store(out_ptr + off, _special_i1_derivative(grad, x), mask=mask)


def _special_i1_backward(grad, x):
    out = torch.empty(grad.shape, device=grad.device, dtype=grad.dtype)
    n = grad.numel()
    if n:
        if n <= 4096:
            BLOCK = 1024
        else:
            BLOCK = min(16384, max(1024, triton.next_power_of_2(n)))
        grid_size = min(triton.cdiv(n, BLOCK), NUM_SIPS * 2)
        with torch_device_fn.device(grad.device):
            _special_i1_backward_kernel[(grid_size,)](
                grad,
                x,
                out,
                n,
                tuple(grad.shape),
                None if grad.is_contiguous() else grad.stride(),
                None if x.is_contiguous() else x.stride(),
                EVEN=(n % BLOCK == 0),
                BLOCK=BLOCK,
                num_warps=1,
            )
    return out


@triton.jit
def _special_i1_double_backward_value(gg, grad, x):
    xf = x.to(tl.float32)
    ggf = gg.to(tl.float32)
    gradf = grad.to(tl.float32)
    a = tl.abs(xf)
    z = xf * xf
    small = xf * (0.375 + z * (5.0 / 96.0 + z * (7.0 / 3072.0)))
    safe = tl.where(a > 0.25, xf, 1.0)
    i1 = _i1_value(safe)
    d = _special_i1_derivative(tl.full(xf.shape, 1.0, tl.float32), safe)
    regular = i1 + (i1 / safe - d) / safe
    dd = tl.where(a > 0.25, regular, small)
    return ggf * gradf * tl.where(a > 0.0, dd, 0.0)


@triton.jit
def _special_i1_double_backward_kernel(
    gg_ptr,
    grad_ptr,
    x_ptr,
    out_ptr,
    N_total,
    SHAPE: tl.constexpr,
    GG_STRIDE: tl.constexpr,
    GRAD_STRIDE: tl.constexpr,
    X_STRIDE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pids = tl.num_programs(0)
    arange = tl.arange(0, BLOCK)
    for block_id in tl.range(pid, (N_total + BLOCK - 1) // BLOCK, num_pids):
        off = block_id * BLOCK + arange
        mask = off < N_total
        gg_off = off if GG_STRIDE is None else _strided_offset(off, SHAPE, GG_STRIDE)
        gg = tl.load(gg_ptr + gg_off, mask=mask, other=0.0)
        grad_off = (
            off if GRAD_STRIDE is None else _strided_offset(off, SHAPE, GRAD_STRIDE)
        )
        grad = tl.load(grad_ptr + grad_off, mask=mask, other=0.0)
        x_off = off if X_STRIDE is None else _strided_offset(off, SHAPE, X_STRIDE)
        x = tl.load(x_ptr + x_off, mask=mask, other=0.0)
        tl.store(
            out_ptr + off, _special_i1_double_backward_value(gg, grad, x), mask=mask
        )


def _special_i1_double_backward(gg, grad, x):
    shape = torch.broadcast_shapes(gg.shape, grad.shape, x.shape)
    dtype = torch.promote_types(torch.promote_types(gg.dtype, grad.dtype), x.dtype)
    gg_b = gg.expand(shape)
    grad_b = grad.expand(shape)
    x_b = x.expand(shape)
    out = torch.empty(shape, device=x.device, dtype=dtype)
    n = out.numel()
    if n:
        BLOCK = 8192
        grid_size = min(triton.cdiv(n, BLOCK), NUM_SIPS * 2)
        with torch_device_fn.device(x.device):
            _special_i1_double_backward_kernel[(grid_size,)](
                gg_b,
                grad_b,
                x_b,
                out,
                n,
                tuple(shape),
                None if gg_b.is_contiguous() else gg_b.stride(),
                None if grad_b.is_contiguous() else grad_b.stride(),
                None if x_b.is_contiguous() else x_b.stride(),
                BLOCK=BLOCK,
                num_warps=4,
            )
    return out


class _SpecialI1Backward(torch.autograd.Function):
    @staticmethod
    def forward(ctx, grad, x):
        grad = resolve_neg(grad)
        x = resolve_neg(x)
        ctx.save_for_backward(grad, x)
        return _special_i1_backward(grad, x)

    @staticmethod
    def backward(ctx, gg):
        grad, x = ctx.saved_tensors
        gg = resolve_neg(gg)
        dg = _special_i1_backward(gg, x) if ctx.needs_input_grad[0] else None
        dx = _special_i1_double_backward(gg, grad, x)
        return dg, dx


class _SpecialI1Function(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor):
        x = resolve_neg(x)
        ctx.save_for_backward(x)
        return _special_i1_forward(x)

    @staticmethod
    def backward(ctx, grad):
        (x,) = ctx.saved_tensors
        grad = resolve_neg(grad)
        if torch.is_grad_enabled():
            return _SpecialI1Backward.apply(grad, x)
        return _special_i1_backward(grad, x)


def _special_i1_forward(self: torch.Tensor):
    x_c = self.contiguous()
    out = torch.empty_like(x_c)
    _launch_special_i1(x_c, out)
    if self.layout == torch.strided and self.is_contiguous():
        return out
    return out.view_as(self)


def special_i1(self: torch.Tensor):
    logger.debug("GEMS_ENFLAME_GCU400 SPECIAL_I1")
    if self.requires_grad and torch.is_grad_enabled():
        return _SpecialI1Function.apply(self)
    return _special_i1_forward(resolve_neg(self))


special_i1.attaches_autograd = True


def special_i1_out(self: torch.Tensor, out: torch.Tensor):
    logger.debug("GEMS_ENFLAME_GCU400 SPECIAL_I1_OUT")
    if out.dtype != self.dtype:
        raise TypeError("out dtype must match input dtype")
    if out.device != self.device:
        raise TypeError("out device must match input device")
    x_c = self.contiguous()
    out_c = out.contiguous()
    _launch_special_i1(x_c, out_c)
    if out_c.data_ptr() != out.data_ptr():
        out.copy_(out_c)
    return out
