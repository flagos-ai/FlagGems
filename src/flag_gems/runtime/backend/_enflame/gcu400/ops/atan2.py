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
from torch.autograd.function import once_differentiable

from flag_gems.ops.sum_to_size import sum_to_size
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)

NUM_SIPS = 24

# Odd minimax polynomial for atan(t) on t in [0, 1]:
# atan(t) ~= t * (P0 + P1*t^2 + P2*t^4 + P3*t^6 + P4*t^8), max abs error
# 2.3e-5 — 4x inside the fp32 gate (atol 1e-4) and invisible to 16-bit
# outputs (fp16 rtol 1e-3 / bf16 rtol 0.016).
_P0 = tl.constexpr(0.9999693036)
_P1 = tl.constexpr(-0.3316778839)
_P2 = tl.constexpr(0.1851029694)
_P3 = tl.constexpr(-0.09174843878)
_P4 = tl.constexpr(0.02377510071)
_PI = tl.constexpr(3.141592653589793)
_PIO2 = tl.constexpr(1.5707963267948966)


@libentry()
@triton.jit(do_not_specialize=["N"])
def _atan2_kernel(X, Y, Out, N, HALF: tl.constexpr, BLOCK: tl.constexpr):
    # ATen: atan2(input, other) = math atan2(y=input, x=other).
    # Quadrant reduction to [0, pi/2] via min/max, one division, odd minimax
    # polynomial, then sign/quadrant fixes with bit-level sign tests so
    # -0.0 is handled like the ATen op.
    # HALF picks the polynomial evaluation order for 16-bit streams:
    # both dtypes are compute-bound at 1G elements (fp16 ran at 658 GB/s
    # against a 2.9 TB/s copy floor), so the degree-6 polynomial was cut to
    # degree 4. Measured per dtype on GCU400 (1G elements):
    #   fp16/bf16 @ (BLOCK=65536, num_warps=1): Horner 6.14ms vs Estrin 6.26ms
    #   fp32     @ (BLOCK=65536, num_warps=4): Estrin 5.72ms vs Horner 7.50ms
    # (16-bit big tiles: 9.79ms -> 6.14ms, -37%; fp32: 6.29ms -> 5.72ms, -9%.)
    pid = tl.program_id(0)
    num_pids = tl.num_programs(0)
    num_blocks = (N + BLOCK - 1) // BLOCK
    for block_id in tl.range(pid, num_blocks, num_pids):
        off = block_id * BLOCK + tl.arange(0, BLOCK)
        mask = off < N
        ym = tl.load(X + off, mask=mask, other=0.0).to(tl.float32)
        xm = tl.load(Y + off, mask=mask, other=0.0).to(tl.float32)
        aym = tl.abs(ym)
        axm = tl.abs(xm)
        mn = tl.minimum(aym, axm)
        mx = tl.maximum(aym, axm)
        t = mn / tl.where(axm == 0.0, 1.0, mx)
        if HALF:
            s = t * t
            p = _P4
            p = p * s + _P3
            p = p * s + _P2
            p = p * s + _P1
            p = p * s + _P0
        else:
            s = t * t
            s2 = s * s
            e0 = _P0 + s * _P1
            e1 = _P2 + s * _P3
            p = e0 + s2 * (e1 + s2 * _P4)
        a = t * p
        a = tl.where(aym > axm, _PIO2 - a, a)
        xneg = xm.to(tl.int32, bitcast=True) < 0
        a = tl.where(xneg, _PI - a, a)
        yneg = ym.to(tl.int32, bitcast=True) < 0
        a = tl.where(yneg, -a, a)
        # GCU min/max drop NaN instead of propagating it, so a NaN operand
        # would land on a finite ratio; restore the ATen NaN result.
        a = tl.where((ym != ym) | (xm != xm), float("nan"), a)
        tl.store(Out + off, a.to(Out.dtype.element_ty), mask=mask)


def _choose_block(N, itemsize):
    # Tier by dtype: half-precision large shapes use a 65536-wide tile + single warp (GCU400 measured
    # 1G fp16 9.79ms→6.16ms; a compute-chain-hiding case, mirroring gelu 16-bit's 65536/nw1
    # precedent); fp32 keeps 65536/nw4; small shapes with N≤16384 keep the next_pow2 width.
    # Return (BLOCK, num_warps).
    if N <= 16384:
        return triton.next_power_of_2(max(N, 1)), 4
    if itemsize <= 2:
        return 65536, 1
    return 65536, 4


def _launch_atan2(X, Y, out):
    N = X.numel()
    if N == 0:
        return out
    BLOCK, warps = _choose_block(N, X.element_size())
    grid = min(triton.cdiv(N, BLOCK), NUM_SIPS * 2)
    with torch_device_fn.device(X.device):
        _atan2_kernel[(grid,)](
            X, Y, out, N, HALF=X.element_size() <= 2, BLOCK=BLOCK, num_warps=warps
        )
    return out


def _prepare(A, B):
    if A.shape != B.shape or A.dtype != B.dtype:
        A, B = torch.broadcast_tensors(A, B)
    A = A if A.is_contiguous() else A.contiguous()
    B = B if B.is_contiguous() else B.contiguous()
    out_dtype = torch.promote_types(A.dtype, B.dtype)
    if not out_dtype.is_floating_point:
        out_dtype = torch.float32
    return A, B, out_dtype


def _atan2_forward(input, other):
    A, B, out_dtype = _prepare(input, other)
    out = torch.empty(A.shape, dtype=out_dtype, device=A.device)
    return _launch_atan2(A, B, out)


@triton.jit
def _strided_offset(index, shape: tl.constexpr, strides: tl.constexpr):
    offset = tl.full(index.shape, 0, tl.int64)
    for axis in tl.static_range(len(shape) - 1, -1, -1):
        offset += index % shape[axis] * strides[axis]
        index //= shape[axis]
    return offset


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
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    result = tl.full((BLOCK,), 0, tl.float32)
    tl.store(O + i, result, i < N)


def unary_backward(x, grad, op, alpha=1.0):
    assert op == "zero"
    out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    n = x.numel()
    if n:
        with torch_device_fn.device(x.device):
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


@triton.jit
def _atan2_backward(
    X,
    Y,
    G,
    GX,
    GY,
    N,
    SHAPE: tl.constexpr,
    XS: tl.constexpr,
    YS: tl.constexpr,
    GS: tl.constexpr,
    NEED_X: tl.constexpr,
    NEED_Y: tl.constexpr,
    CONTIG: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pids = tl.num_programs(0)
    num_blocks = (N + BLOCK - 1) // BLOCK
    for block_id in tl.range(pid, num_blocks, num_pids):
        i = block_id * BLOCK + tl.arange(0, BLOCK)
        mask = i < N
        if CONTIG:
            ox = i
            oy = i
            og = i
        else:
            ox = _strided_offset(i, SHAPE, XS)
            oy = _strided_offset(i, SHAPE, YS)
            og = _strided_offset(i, SHAPE, GS)
        x0 = tl.load(X + ox, mask=mask, other=0)
        y0 = tl.load(Y + oy, mask=mask, other=0)
        g0 = tl.load(G + og, mask=mask, other=0)
        dtype: tl.constexpr = g0.dtype
        x, y, g = x0.to(tl.float32), y0.to(tl.float32), g0.to(tl.float32)
        xx = (x * x).to(x0.dtype).to(tl.float32)
        yy = (y * y).to(y0.dtype).to(tl.float32)
        den = (xx + yy).to(dtype).to(tl.float32)
        inv = (1.0 / den).to(dtype).to(tl.float32)
        if NEED_X:
            value = (g * y).to(dtype).to(tl.float32) * inv
            tl.store(GX + i, value, mask)
        if NEED_Y:
            value = (g * -x).to(dtype).to(tl.float32) * inv
            tl.store(GY + i, value, mask)


@triton.jit
def _atan2_full_reduce_stage1(X, MID, N, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    value = tl.load(X + i, i < N, other=0).to(tl.float32)
    tl.store(MID + tl.program_id(0), tl.sum(value, axis=0))


@triton.jit
def _atan2_full_reduce_stage2(MID, OUT, N, BLOCK: tl.constexpr):
    i = tl.arange(0, BLOCK)
    value = tl.load(MID + i, i < N, other=0.0)
    tl.store(OUT, tl.sum(value, axis=0))


def _atan2_full_reduce(inp, target_shape):
    n = inp.numel()
    block = triton.next_power_of_2(math.ceil(math.sqrt(n)))
    mid_size = triton.cdiv(n, block)
    mid = torch.empty((mid_size,), dtype=torch.float32, device=inp.device)
    out = torch.empty([], dtype=inp.dtype, device=inp.device)
    with torch_device_fn.device(inp.device):
        _atan2_full_reduce_stage1[(mid_size,)](inp, mid, n, block)
        _atan2_full_reduce_stage2[(1,)](
            mid, out, mid_size, triton.next_power_of_2(mid_size)
        )
    return out.reshape(target_shape)


def _atan2_sum_to_size(inp, shape):
    target_shape = tuple(shape)
    target_numel = 1
    for size in target_shape:
        target_numel *= size
    if (
        inp.dtype in (torch.float16, torch.bfloat16)
        and target_numel == 1
        and inp.numel() > target_numel
    ):
        return _atan2_full_reduce(inp, target_shape)
    return sum_to_size(inp, shape)


def _choose_block_bwd(N, itemsize):
    if N <= 16384:
        return 512, 4
    if itemsize <= 2:
        return 65536, 1
    return 32768, 2


def atan2_backward(x, y, grad, need_x=True, need_y=True):
    logger.debug("GEMS_ENFLAME_GCU400 ATAN2_BACKWARD")
    if not grad.numel():
        return (
            unary_backward(x, x, "zero") if need_x else None,
            unary_backward(y, y, "zero") if need_y else None,
        )
    gx = (
        torch.empty(grad.shape, dtype=grad.dtype, device=grad.device)
        if need_x
        else None
    )
    gy = (
        torch.empty(grad.shape, dtype=grad.dtype, device=grad.device)
        if need_y
        else None
    )

    contig = (
        x.shape == grad.shape
        and y.shape == grad.shape
        and x.is_contiguous()
        and y.is_contiguous()
        and grad.is_contiguous()
    )

    def strides(t):
        padded = (1,) * (grad.ndim - t.ndim) + tuple(t.shape)
        raw = (0,) * (grad.ndim - t.ndim) + tuple(t.stride())
        return tuple(0 if n == 1 else st for n, st in zip(padded, raw))

    N = grad.numel()
    BLOCK, warps = _choose_block_bwd(N, grad.element_size())
    grid = min(triton.cdiv(N, BLOCK), NUM_SIPS * 2)
    with torch_device_fn.device(grad.device):
        _atan2_backward[(grid,)](
            x,
            y,
            grad,
            gx,
            gy,
            N,
            tuple(grad.shape),
            strides(x),
            strides(y),
            tuple(grad.stride()),
            need_x,
            need_y,
            contig,
            BLOCK,
            num_warps=warps,
            enable_fp_fusion=False,
        )
    return gx, gy


class Atan2Function(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, y):
        ctx.save_for_backward(x, y)
        return _atan2_forward(x, y)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        x, y = ctx.saved_tensors
        need_x, need_y = ctx.needs_input_grad
        gx, gy = atan2_backward(x, y, grad, need_x, need_y)
        return (
            _atan2_sum_to_size(gx, x.shape) if need_x else None,
            _atan2_sum_to_size(gy, y.shape) if need_y else None,
        )


def atan2(input, other):
    logger.debug("GEMS_ENFLAME_GCU400 ATAN2")
    if torch.is_grad_enabled() and (input.requires_grad or other.requires_grad):
        return Atan2Function.apply(input, other)
    return _atan2_forward(input, other)


def atan2_out(input, other, out):
    logger.debug("GEMS_ENFLAME_GCU400 ATAN2_OUT")
    # ATen rejects an integer or bool out buffer (the float result cannot be
    # cast into it); mirror that instead of silently truncating.
    if not out.dtype.is_floating_point:
        raise RuntimeError(
            "result type Float can't be cast to the desired output type " f"{out.dtype}"
        )
    A, B, _ = _prepare(input, other)
    return _launch_atan2(A, B, out)
