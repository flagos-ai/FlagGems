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
import triton.language.extra.xpu.libdevice as xpu
from _kunlunxin.utils.bf16_fast_store import bf16_fast_store

from flag_gems.utils import triton_lang_extension as ext

logger = logging.getLogger(__name__)

# atan2(y, x) computed branch-free as
#     a  = atan2(|y|,|x|) = pi/4 + atan((|y|-|x|)/(|y|+|x|))     [0, pi/2]
#     res = sign(y)*pi/2 + sign(y)*sign(x)*(a - pi/2)            [-pi, pi]
# with an odd deg-11 atan polynomial (max abs err ~3e-6, inside the test
# tolerance atol 1e-4 + rtol 1.3e-6 * fp32) and a zero-safe sign/ratio via
# `1 - 2*max(-x,0)/max(|x|,EPS)` (gives +-1, and +1 for +0 like torch).
# Replaces the previous xpu::atan2f extern elementwise call (scalar llvm.call
# per lane) and the generic pointwise_dynamic path (one tiny program per tile),
# and later a deg-7 poly + quadrant-select version.
#
# XPU-specific constraints (measured on this backend, not assumed):
#  * tl.where (vselect) and bool->float casts SCALARIZE into per-lane branches +
#    register spills: ~0.23ms per select @16.7M elements. The old deg-7 kernel's
#    4 selects (~0.9ms) dominated the 1.29ms total, NOT the division.
#  * fp32 division vvdivf also scalarizes lane-wise (~0.14ms per div @16.7M),
#    but reciprocal-multiply `a * (1.0/b)` lowers ~13% faster than `a/b`.
#  * A scalar fp32 constant below the normal range (e.g. 1e-38, a denormal)
#    promotes the division to fp64 soft __divdf3 (~40x slower); eps >= 1e-37
#    stays on the fp32 vector path.
#  * NO unordered (NaN) float compares (`a != a` crashes xpu3 LLVM selection),
#    NO int32 bitcasts (fp32<->int32 roundtrip ~5x slower).
#
# Edge semantics vs torch: all of +-0 (including -0, which torch.randn emits at
# ~2e-7/element), NaN and +-inf match torch, including (0,0) -> 0,
# (-0,-0) -> -pi, (+-0, -x) -> +-pi, the inf-only quadrants and the (inf,inf)
# diagonals (pi/4, 3pi/4, ...).  Known limit: |x|, |y| > 1e37 are clamped for
# the ratio (they saturate to +-1 / 0 like inf does).
MIN_BLOCK = 2048
MAX_BLOCK = 131072
UNROLL_NUM = 16
BUFFER_SIZE_LIMIT = 8192
IS_CLOSE_MEMORY_ASYNC = False

# Branch-free atan2 coefficients.
# atan2(|y|,|x|) = pi/4 + atan((|y|-|x|)/(|y|+|x|)), ratio in [-1,1], then the
# full-circle angle is assembled with sign arithmetic (no tl.where). On this XPU
# backend both tl.where and bool->float casts scalarize into per-lane branches
# (~0.23ms per select @16.7M), so the select-based quadrant assembly dominated the
# kernel; the branch-free form keeps everything vectorized except the (scalarized)
# fp32 divisions.
PIO2 = tl.constexpr(1.5707963267948966)
PIO4 = tl.constexpr(0.7853981633974483)
# odd deg-11 atan coefficients (r, r^3, ..., r^11), LSQ on Chebyshev nodes,
# max abs err ~2.5e-6 on [-1,1]
C1 = tl.constexpr(0.9999669843)
C3 = tl.constexpr(-0.3324110021)
C5 = tl.constexpr(0.1923194550)
C7 = tl.constexpr(-0.1135658260)
C9 = tl.constexpr(0.0497241849)
C11 = tl.constexpr(-0.0106356572)
# Zero-guard epsilon: normal fp32 range (1e-38 is a denormal and the backend promotes
# the division to fp64 soft __divdf3, ~40x slower; 1e-37 stays fp32/vectorized).
EPS = tl.constexpr(1.0e-37)
# Reciprocal-safe clamp: 1/1e37 = 1e-37 is still normal fp32, whereas
# 1/FMAX = 2.9e-39 is a denormal and gets flushed to 0 by the backend (measured).
FMAX = tl.constexpr(1.0e37)


def _pick_block(n_elements):
    # Bucket the tile into one of 3 unmasked sizes + 1 masked fallback so the
    # kernel compiles at most ~4 times total. Unmasked runs when the shape
    # divides the tile exactly (masked memory path on XPU costs ~2x).
    if n_elements >= 1_048_576 and n_elements % MAX_BLOCK == 0:
        return MAX_BLOCK, 32, False
    if n_elements >= 262_144 and n_elements % 32768 == 0:
        return 32768, 8, False
    if n_elements >= 16384 and n_elements % 16384 == 0:
        return 16384, 8, False
    if n_elements <= 65536:
        return 2048, 4, True
    return 16384, 8, True


@triton.jit
def _atan2_poly(yc, xc):
    # Branch-free atan2(y, x) (first arg = y-coordinate, second = x-coordinate).
    #   a = atan2(|y|,|x|) = pi/4 + atan((|y|-|x|)/(|y|+|x|))      [0, pi/2]
    #   result = sign(y)*pi/2 + sign(y)*sign(x)*(a - pi/2)          [-pi, pi]
    # The 3 fp32 divisions are reciprocal-multiply (vvdivf scalarizes
    # lane-wise; reciprocal form is ~13% faster). No int32 bitcasts.
    #
    # IEEE edge cases (required by tests/test_atan2.py::test_atan2_special_values
    # and by the exact +-0 that torch.randn does produce, P ~ 2e-7/element):
    #  * sign via  min(1, max(0,-v*S) + max(0,-1/v))  with S = 2^126.  The first
    #    term is the old 0/1 sign mask; the second recovers the sign bit of -0
    #    (S* -0 flushes to +0, but 1/-0 = -inf) and also covers subnormals.
    #    +-inf and NaN come out as +-1 (NaN is propagated by `a` instead).
    #  * inf operands: ay+ax overflows to +inf and (ay-ax)*inv becomes NaN.  The
    #    test wants +-pi/2 / 0 / +-pi there, so the ratio is taken from operands
    #    clamped to FMAX (exact for every finite input) and NaN is re-injected
    #    with the rsqrt trick below.  No compare/select: tl.where corrupts bf16
    #    vectors in this kernel (measured), so the whole path must stay
    #    arithmetic-only.
    #  * (0,0) -> 0: r = 0 makes a = pi/4, then k = min(1,(|y|+|x|)*S) = 0 kills
    #    it, so both-zero lanes land on 0 / +-pi exactly.
    ay = tl.abs(yc)
    ax = tl.abs(xc)
    s = ay + ax
    # Clamped operands keep the ratio finite for +-inf inputs (FMAX-ax == FMAX,
    # so the ratio saturates at +-1 and (inf,inf) gives 0 = torch's pi/4).
    # Finite inputs are unchanged: min(x, FMAX) is exact for |x| <= FMAX.
    s_clamped = tl.minimum(s, FMAX)
    r = (tl.minimum(ay, FMAX) - tl.minimum(ax, FMAX)) * (
        1.0 / tl.maximum(s_clamped, EPS)
    )  # in [-1, 1]
    # NaN inputs must stay NaN, but min() drops NaN.  Re-inject it without a
    # select (tl.where corrupts bf16 vectors on this backend): f = s - clamped
    # is +inf for inf inputs and NaN for NaN inputs, and rsqrt maps that to 0
    # (inf) / NaN (NaN), so `+ (1 - rsqrt(f+1)) * 0` is a bit-exact +0 for
    # every finite and inf lane while poisoning NaN lanes.
    r = r + (1.0 - xpu.rsqrt(s - s_clamped + 1.0)) * 0.0
    r2 = r * r
    p = C11 * r2 + C9
    p = p * r2 + C7
    p = p * r2 + C5
    p = p * r2 + C3
    p = p * r2 + C1
    q = r * p
    a = (PIO4 + q) * tl.minimum(1.0, s * 8.50705917e37)  # (0,0) -> a = 0
    sy = 1.0 - 2.0 * _sign(yc)
    sx = 1.0 - 2.0 * _sign(xc)
    return sy * PIO2 + sy * sx * (a - PIO2)


@triton.jit
def _sign(v):
    # 1 for v < 0 or v == -0, else 0.  The -1/v term is what sees the sign bit
    # of -0; without it the S* -0 product flushes to +0 (min/max cannot recover
    # it, copysign/signbit are unavailable or wrong for -0 on this backend).
    return tl.minimum(
        1.0,
        tl.maximum(0.0, -v * 8.50705917e37) + tl.maximum(0.0, -1.0 / v),
    )


@triton.jit
def atan2_kernel(
    x_ptr,
    y_ptr,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = ext.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offset < n_elements
    yc = tl.load(x_ptr + offset, mask=mask, other=0).to(tl.float32)
    xc = tl.load(y_ptr + offset, mask=mask, other=0).to(tl.float32)
    res = _atan2_poly(yc, xc)
    tl.store(out_ptr + offset, res.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def atan2_kernel_unmasked(
    x_ptr,
    y_ptr,
    out_ptr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = ext.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    yc = tl.load(x_ptr + offset).to(tl.float32)
    xc = tl.load(y_ptr + offset).to(tl.float32)
    res = _atan2_poly(yc, xc)
    tl.store(out_ptr + offset, res.to(out_ptr.dtype.element_ty))


def _launch(x, y, out):
    # bf16 outputs take the fast f32->bf16 store lowering for this launch only;
    # see _kunlunxin.utils.bf16_fast_store for why it is scoped rather than set
    # globally, and for the one-ULP tie-bias difference from the default path.
    with bf16_fast_store(out.dtype):
        return _launch_impl(x, y, out)


def _launch_impl(x, y, out):
    n_elements = x.numel()
    if n_elements == 0:
        return
    block_size, num_warps, masked = _pick_block(n_elements)
    if masked:
        grid = (triton.cdiv(n_elements, block_size),)
        atan2_kernel[grid](
            x,
            y,
            out,
            n_elements,
            BLOCK_SIZE=block_size,
            num_warps=num_warps,
            unroll_num=UNROLL_NUM,
            buffer_size_limit=BUFFER_SIZE_LIMIT,
            isCloseMemoryAsync=IS_CLOSE_MEMORY_ASYNC,
        )
    else:
        grid = (n_elements // block_size,)
        atan2_kernel_unmasked[grid](
            x,
            y,
            out,
            BLOCK_SIZE=block_size,
            num_warps=num_warps,
            unroll_num=UNROLL_NUM,
            buffer_size_limit=BUFFER_SIZE_LIMIT,
            isCloseMemoryAsync=IS_CLOSE_MEMORY_ASYNC,
        )


def atan2(input, other):
    logger.debug("GEMS_KUNLUNXIN ATAN2")
    # The fast single-pass poly kernel assumes equal-shape, equal-dtype float
    # operands. Broadcast, mixed-dtype (e.g. fp16/fp32) and integer/bool inputs
    # fall back to the generic pointwise_dynamic kernel in arctan2.py, which
    # handles promotion and broadcasting. This deliberately gives up the fast
    # kernel for those cases (correctness over speed).
    if (
        input.shape != other.shape
        or input.dtype != other.dtype
        or not input.dtype.is_floating_point
    ):
        from .arctan2 import _arctan2_kernel

        return _arctan2_kernel(input, other)
    input = input.contiguous()
    other = other.contiguous()
    out = torch.empty_like(input)
    _launch(input, other, out)
    return out


def atan2_(input, other):
    # In-place sibling sharing the same poly kernel. The kernel loads both
    # operands per element before storing, so out aliasing input is safe
    # (including the degenerate x.atan2_(x) case). Non-contiguous inputs
    # compute into a contiguous copy then write back, preserving in-place
    # semantics (mirror of arcsin_/acos_ wiring).
    logger.debug("GEMS_KUNLUNXIN ATAN2_")
    # ATen rejects in-place atan2 on integer/bool inputs (the float result
    # cannot be cast back into the output buffer); mirror that instead of
    # silently truncating it in the kernel store. Mixed float dtypes are
    # allowed by ATen (e.g. fp16.atan2_(fp32)) and keep the fast kernel.
    if not input.dtype.is_floating_point:
        raise RuntimeError(
            "result type Float can't be cast to the desired output type "
            f"{input.dtype}"
        )
    if input.shape != other.shape:
        # ATen allows in-place broadcasting only when the broadcast result keeps
        # the input's shape (the result must fit back into the input buffer).
        # The linear fast kernel would read `other` past its storage otherwise,
        # so route this case through the generic broadcasting kernel.
        broadcast_shape = torch.broadcast_shapes(input.shape, other.shape)
        if broadcast_shape != input.shape:
            raise RuntimeError(
                f"output with shape {list(input.shape)} doesn't match the "
                f"broadcast shape {list(broadcast_shape)}"
            )
        from .arctan2 import _arctan2_kernel

        _arctan2_kernel(input, other, out0=input)
        return input
    xc = input.contiguous()
    yc = other.contiguous()
    _launch(xc, yc, xc)
    if xc.data_ptr() != input.data_ptr():
        input.copy_(xc.view(input.shape))
    return input


def atan2_out(input, other, out):
    logger.debug("GEMS_KUNLUNXIN ATAN2_OUT")
    if not out.dtype.is_floating_point:
        raise RuntimeError("atan2 requires a floating-point output tensor")
    if out.device != input.device or other.device != input.device:
        raise RuntimeError("inputs and output must be on the same device")
    # ATen resizes the out buffer to the broadcast result shape before running,
    # so do it before the generic fallback (a wrongly shaped out combined with
    # broadcast/mixed-dtype inputs must not be handed to the kernel as-is).
    target_shape = (
        input.shape
        if input.shape == other.shape
        else torch.broadcast_shapes(input.shape, other.shape)
    )
    if out.shape != target_shape:
        out.resize_(target_shape)
    if (
        input.shape != other.shape
        or input.dtype != other.dtype
        or not input.dtype.is_floating_point
    ):
        from .arctan2 import _arctan2_kernel

        _arctan2_kernel(input, other, out0=out)
        return out
    input = input.contiguous()
    other = other.contiguous()
    if out.is_contiguous() and out.dtype == input.dtype and out.shape == input.shape:
        _launch(input, other, out)
        return out
    tmp = torch.empty_like(input)
    _launch(input, other, tmp)
    out.copy_(tmp)
    return out
