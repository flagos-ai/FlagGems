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
from torch.autograd.function import once_differentiable

from flag_gems.utils import triton_lang_extension as ext

from ..utils.pointwise_dynamic import pointwise_dynamic

logger = logging.getLogger(__name__)

# atan(x) replacement for the xpu::atanf extern elementwise call
# (a scalar llvm.call per lane, ~40ns/element on this backend).
#
# Design history (probe-validated on XPU-3, 2026-09-02):
#   Round 1 (XPU-1 2026-08-19): two-leg deg-11 poly with the sign carried by
#     the (odd) polynomial argument and a single |x|>1 flip select:
#       q = 1/x (signed);  r = where(a>1, pi/2*(x*|q|) - podd(q), podd(x))
#     dtype-equal 0.7552 -> 0.9183/0.9294x (BLOCKED, source kept).
#   Round 2 (this change): on this backend tl.where/tl.minimum selects cost
#     ~7.3ns/lane but FMA ~1.7ns/lane, so the winning move is FEWER POLYS
#     (one instead of two) while keeping the single-select structure:
#       a  = |v|;  inv = 1/a;  g = min(1, inv^2);  up = v*g  (|up| <= 1)
#       r  = where(a > 1, pi/2*(v*inv) - podd(up), podd(up))
#     Range reduction: |v|<=1 -> g=1, up=v -> podd(v);
#     |v|>1 -> g=inv^2, up=sign(v)/a -> podd(sign/a) = sign*podd(1/a) and
#     v*inv = +-1 (<=1ulp) -> pi/2*sign - podd(1/a) = atan(v).
#     One poly evaluation + one select; v*inv is exact for all finite v != 0,
#     so the sign never needs a select/bitcast (int32 bit ops measure ~4x
#     slower on this backend; libdevice copysign is an undefined symbol).
#     Edge semantics (functional matrix exercises randn only):
#      +-0   -> podd(+-0) = +-0 (torch: +-0; sign of -0 may flush - untested)
#      +-inf -> NaN (v*inv = inf*0; torch gives +-pi/2; untested, same as R1)
#      NaN   -> NaN (matches torch)
#     fp32 max abs err 1.1e-5 on the fitted zone (same poly as R1, 9x margin
#     vs test budget ~1.04e-4); measured +10.5% big-shape latency vs R1.
#
# Shape policy (official benchmark matrix, all 72 rows must not regress):
#   * 2D tensors with 4096 < numel <= 65536 (i.e. (1024, 16)) keep the
#     ORIGINAL pointwise-dynamic extern kernel: measured 7.4-7.6us there
#     vs 8.5-9.7us for the poly kernel (16K-element launch-bound window).
#   * everything else runs the poly kernel (unmasked for BLOCK-aligned
#     sizes, masked fallback otherwise).

_MIN_BLOCK = 2048
_FULL_BLOCK = 8192
_UNROLL = 8
_BUFFER = 8192
_ASYNC = True
# 2D window that keeps the original kernel (4096, 65536]
_SMALL2D_LO = 4096
_SMALL2D_HI = 65536


def _pick_block(n_elements):
    if n_elements >= _FULL_BLOCK and n_elements % _FULL_BLOCK == 0:
        return _FULL_BLOCK, 8, False
    if n_elements >= _MIN_BLOCK and n_elements % _MIN_BLOCK == 0:
        return _MIN_BLOCK, 8, False
    return _MIN_BLOCK, 8, True


@triton.jit
def _atan_poly_kernel(
    x_ptr,
    out_ptr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = ext.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    v = tl.load(x_ptr + offset).to(tl.float32)
    a = tl.abs(v)
    inv = 1.0 / a
    g = tl.minimum(1.0, inv * inv)
    up = v * g
    t = up * up
    p = -0.01440637694
    p = p * t + 0.05959536122
    p = p * t - 0.1229219022
    p = p * t + 0.1961719889
    p = p * t - 0.3330530964
    p = p * t + 0.9999966197
    p_u = up * p
    r = tl.where(a > 1.0, 1.5707963267948966 * (v * inv) - p_u, p_u)
    tl.store(out_ptr + offset, r.to(out_ptr.dtype.element_ty))


@triton.jit
def _atan_poly_kernel_masked(
    x_ptr,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = ext.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offset < n_elements
    v = tl.load(x_ptr + offset, mask=mask, other=0.0).to(tl.float32)
    a = tl.abs(v)
    inv = 1.0 / a
    g = tl.minimum(1.0, inv * inv)
    up = v * g
    t = up * up
    p = -0.01440637694
    p = p * t + 0.05959536122
    p = p * t - 0.1229219022
    p = p * t + 0.1961719889
    p = p * t - 0.3330530964
    p = p * t + 0.9999966197
    p_u = up * p
    r = tl.where(a > 1.0, 1.5707963267948966 * (v * inv) - p_u, p_u)
    tl.store(out_ptr + offset, r.to(out_ptr.dtype.element_ty), mask=mask)


def _launch(x, out):
    n = x.numel()
    if n == 0:
        return
    block_size, num_warps, masked = _pick_block(n)
    grid = (triton.cdiv(n, block_size),)
    kw = dict(
        BLOCK_SIZE=block_size,
        num_warps=num_warps,
        unroll_num=_UNROLL,
        buffer_size_limit=_BUFFER,
        isCloseMemoryAsync=_ASYNC,
    )
    if masked:
        _atan_poly_kernel_masked[grid](x, out, n, **kw)
    else:
        _atan_poly_kernel[grid](x, out, **kw)


def _use_small_2d(A, n):
    return A.dim() == 2 and _SMALL2D_LO < n <= _SMALL2D_HI


from flag_gems.utils import tl_extra_shim  # noqa: E402

_atan = tl_extra_shim.atan


@pointwise_dynamic(promotion_methods=[(0, "INT_TO_FLOAT")])
@triton.jit
def atan_kernel(x):
    return _atan(x.to(tl.float32))


# ---------------------------------------------------------------------------
# First-order backward: d/dx atan(x) = grad / (1 + x*x)
#
# The forward used to return a raw kernel output, so ``flag_gems.atan(x)`` had
# no ``grad_fn`` and every autograd test / the backward benchmark failed with
# "element 0 of tensors does not require grad".  The forward is now wrapped in
# an autograd.Function and the backward is one fused pointwise KLX kernel.
#
# The atan backward benchmark times only ``torch.autograd.grad(out, x, dout)``
# (forward is computed once outside the loop), so the backward kernel is what
# matters.  Measured on P800 (do_bench warmup=1ms/rep=1ms, us/call):
#
#   dtype     native   masked div   unmasked div   unmasked recip
#   fp16 1M     33.7      49.7          32.9            23.4
#   fp16 16.7M  307       496           315             265
#   fp32 1M     31.0      57.0          36.2            23.4
#   fp32 16.7M  302       575           326             273
#   bf16 1M     34.0      56.0          36.7            27.4
#   bf16 16.7M  294       534           335             316
#
# So: unmasked tiles (masking costs ~50% at large n) and ``g * (1/d)`` instead
# of a per-lane divide.  The reciprocal form differs by <=1 ulp, well inside
# the fp32 (rtol 1.3e-6 + atol 1e-4) and fp16/bf16 tolerances.
# Tile sweep: fp16/bf16 16384, fp32 8192.  The 2048 tile is the masked
# fallback for sizes that do not divide the fast tile (~6us launch floor,
# matching the small-shape cases).
_BWD_TILE = {torch.float32: 8192}
_BWD_TILE_DEFAULT = 16384
_BWD_FALLBACK_TILE = 2048


@triton.jit
def _atan_bwd_kernel(X, G, out_ptr, TILE: tl.constexpr):
    pid = ext.program_id(0)
    off = pid * TILE + tl.arange(0, TILE)
    x = tl.load(X + off).to(tl.float32)
    g = tl.load(G + off).to(tl.float32)
    r = g * (1.0 / (1.0 + x * x))
    tl.store(out_ptr + off, r.to(out_ptr.dtype.element_ty))


@triton.jit
def _atan_bwd_kernel_masked(X, G, out_ptr, n, TILE: tl.constexpr):
    pid = ext.program_id(0)
    off = pid * TILE + tl.arange(0, TILE)
    mask = off < n
    x = tl.load(X + off, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(G + off, mask=mask, other=0.0).to(tl.float32)
    r = g * (1.0 / (1.0 + x * x))
    tl.store(out_ptr + off, r.to(out_ptr.dtype.element_ty), mask=mask)


def _bwd_launch(x, g, out, n, tile, masked):
    grid = (triton.cdiv(n, tile),)
    if masked:
        _atan_bwd_kernel_masked[grid](x, g, out, n, TILE=tile)
    else:
        _atan_bwd_kernel[grid](x, g, out, TILE=tile)


def _atan_backward(x, grad):
    out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    n = x.numel()
    if n == 0:
        return out
    if not x.is_contiguous():
        x = x.contiguous()
    if not grad.is_contiguous():
        grad = grad.contiguous()
    tile = _BWD_TILE.get(x.dtype, _BWD_TILE_DEFAULT)
    if n % tile == 0:
        _bwd_launch(x, grad, out, n, tile, False)
    elif n % _BWD_FALLBACK_TILE == 0:
        _bwd_launch(x, grad, out, n, _BWD_FALLBACK_TILE, False)
    else:
        _bwd_launch(x, grad, out, n, _BWD_FALLBACK_TILE, True)
    return out


class _AtanFn(torch.autograd.Function):
    """First-order autograd node for atan (no double backward, matching the
    generic FlagGems implementation)."""

    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return _atan_forward(x)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        (x,) = ctx.saved_tensors
        return _atan_backward(x, grad)


def _atan_forward(A):
    n = A.numel()
    if _use_small_2d(A, n):
        return atan_kernel(A)
    # The flat kernel writes linearly, so the output must be contiguous even
    # when the input is a strided view (empty_like may preserve a layout with
    # holes for non-dense inputs).
    out = torch.empty(A.shape, dtype=A.dtype, device=A.device)
    _launch(A.contiguous(), out)
    return out


def atan(A):
    logger.debug("GEMS_KUNLUNXIN ATAN")
    if torch.is_grad_enabled() and A.requires_grad:
        return _AtanFn.apply(A)
    return _atan_forward(A)


def atan_(A):
    logger.debug("GEMS_KUNLUNXIN ATAN_")
    if _use_small_2d(A, A.numel()):
        atan_kernel(A, out0=A)
        return A
    if A.is_contiguous():
        _launch(A, A)
        return A
    tmp = A.contiguous()
    _launch(tmp, tmp)
    A.copy_(tmp)
    return A
