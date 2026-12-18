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

from ..utils.pointwise_dynamic import pointwise_dynamic

logger = logging.getLogger(__name__)


@triton.jit
def _frexp_decompose(x):
    # Decompose every input into (mantissa, exponent) with
    #     x = mantissa * 2 ** exponent,  |mantissa| in [0.5, 1.0)
    # Special values: frexp(+-0/+-inf/nan) == (x, 0).
    #
    # Everything below works on the IEEE-754 bit pattern with integer ops.
    # Floating-point transcendentals are unusable here: in a loop-free
    # micro-kernel this backend lowers tl.log2 / tl.exp2 to natural log / exp
    # (KERNEL_OPT_EXPERIENCE 2.2 #20), and FP arithmetic flushes subnormal
    # inputs to zero (DAZ/FTZ), so x * 2**24 cannot be used to normalize them.
    x_fp32 = x.to(tl.float32)
    bits = x_fp32.to(tl.int32, bitcast=True)

    exp_field = (bits >> 23) & 0xFF
    frac = bits & 0x7FFFFF
    sign = (bits >> 31) << 31

    # Zero / infinity / NaN keep their original bits and get exponent 0.
    # NOTE: the obvious integer idioms (bits & 0x7FFFFFFF) == 0 and
    # (bits << 1) == 0 are rewritten by the compiler into a floating-point
    # zero test on this backend, which flushes subnormals to zero (DAZ), so a
    # nonzero subnormal would be misclassified as zero. Checking the exponent
    # and fraction fields separately survives.
    is_zero = (exp_field == 0) & (frac == 0)
    is_nonfinite = exp_field == 0xFF
    is_special = is_zero | is_nonfinite

    # Normal values: only the biased exponent changes (to 126, unbiased -1).
    norm_bits = frac | 0x3F000000 | sign
    norm_exp = exp_field - 126

    # Subnormals: x = frac * 2**-149. Locate L = floor(log2(frac)) with a
    # branchless integer binary search, then build the normalized mantissa
    # x * 2**-exponent = frac * 2**-(L + 1) in [0.5, 1).
    sh = frac
    lg = frac - frac
    c = sh >= 65536
    lg += tl.where(c, 16, 0)
    sh = tl.where(c, sh >> 16, sh)
    c = sh >= 256
    lg += tl.where(c, 8, 0)
    sh = tl.where(c, sh >> 8, sh)
    c = sh >= 16
    lg += tl.where(c, 4, 0)
    sh = tl.where(c, sh >> 4, sh)
    c = sh >= 4
    lg += tl.where(c, 2, 0)
    sh = tl.where(c, sh >> 2, sh)
    c = sh >= 2
    lg += tl.where(c, 1, 0)

    sub_bits = ((frac << (23 - lg)) & 0x7FFFFF) | 0x3F000000 | sign
    sub_exp = lg - 148

    is_subnormal = exp_field == 0
    out_bits = tl.where(is_subnormal, sub_bits, norm_bits)
    out_e = tl.where(is_subnormal, sub_exp, norm_exp)
    out_bits = tl.where(is_special, bits, out_bits)
    out_e = tl.where(is_special, 0, out_e)

    # mantissa keeps the input dtype, exponent is always int32.
    mantissa = out_bits.to(tl.float32, bitcast=True)
    return mantissa.to(x.dtype), out_e.to(tl.int32)


@pointwise_dynamic(
    promotion_methods=[
        (0, "DEFAULT"),
        # The actual dtype of the second output is determined by the
        # preallocated int32 output tensor passed through out1.
        (0, "DEFAULT"),
    ],
    num_outputs=2,
)
@triton.jit
def _frexp_kernel(x):
    return _frexp_decompose(x)


@triton.jit
def _pow2_neg(exponent):
    # 2 ** (-exponent) as float32, built from IEEE-754 bits. The exponent is
    # integral and within [-148, 128] for every float32-representable input,
    # so the scale is a power of two, a subnormal power of two, zero or
    # infinity. tl.exp2 must not be used: this backend lowers it to natural
    # exp in a loop-free micro-kernel (verified: 2**e instead of 2**-e).
    k = -exponent
    normal = ((tl.minimum(tl.maximum(k, -126), 127) + 127) << 23).to(
        tl.float32, bitcast=True
    )
    # Subnormal 2**k == 1 << (k + 149) as a fraction field.
    sh = tl.minimum(tl.maximum(k + 149, 0), 22)
    one = sh * 0 + 1
    subnormal = (one << sh).to(tl.float32, bitcast=True)
    return tl.where(
        k < -126,
        tl.where(k >= -149, subnormal, 0.0),
        tl.where(k <= 127, normal, float("inf")),
    )


@pointwise_dynamic(
    promotion_methods=[
        (0, "DEFAULT"),
        (0, "DEFAULT"),
        # The third output is a preallocated float32 scale tensor.
        (0, "DEFAULT"),
    ],
    num_outputs=3,
)
@triton.jit
def _frexp_kernel_scaled(x):
    # Same decomposition, but also emit the backward multiplier 2**(-exponent)
    # in the forward pass. Computing it while the exponent is still in
    # registers (instead of re-deriving it per element in the backward) keeps
    # the measured backward to a single multiply: the integer bit assembly is
    # ~2x the cost of the multiply on this backend.
    mantissa, exponent = _frexp_decompose(x)
    return mantissa, exponent, _pow2_neg(exponent)


@triton.jit
def _frexp_bwd_mul_flat(g_ptr, s_ptr, o_ptr, N: tl.constexpr, TILE: tl.constexpr):
    tid = tl.program_id(0) * TILE + tl.arange(0, TILE)
    mask = tid < N
    g = tl.load(g_ptr + tid, mask=mask, other=0.0).to(tl.float32)
    s = tl.load(s_ptr + tid, mask=mask, other=0.0)
    tl.store(o_ptr + tid, (g * s).to(o_ptr.dtype.element_ty), mask=mask)


@pointwise_dynamic(promotion_methods=[(0, "DEFAULT")])
@triton.jit
def _frexp_bwd_mul_kernel(grad_output, scale):
    # Broadcast / non-contiguous fallback (e.g. an expanded upstream grad).
    return grad_output.to(tl.float32) * scale


# Match the pointwise 1D-tile geometry: one CTA for tiny tensors, and exactly
# (12, 1, 1) for the rest. The XPU backend only enables its interleave pass
# when the launch grid is exactly (12, 1, 1), and that pass is worth ~2x on
# this elementwise kernel.
_NCTAS = 12
_SMALL_NUMEL = 2048 * 64


def _bwd_geometry(n):
    nctas = 1 if n <= _SMALL_NUMEL else _NCTAS
    tile = triton.next_power_of_2(triton.cdiv(n, nctas))
    if tile < 2048:
        warps = 4
    elif tile < 4096:
        warps = 8
    else:
        warps = 16
    return tile, (nctas, 1, 1), warps


def _frexp_backward(grad_output, scale):
    if (
        grad_output.is_contiguous()
        and scale.is_contiguous()
        and grad_output.shape == scale.shape
    ):
        out = torch.empty_like(grad_output)
        n = out.numel()
        if n == 0:
            return out
        tile, grid, warps = _bwd_geometry(n)
        _frexp_bwd_mul_flat[grid](
            grad_output,
            scale,
            out,
            N=n,
            TILE=tile,
            num_warps=warps,
            buffer_size_limit=2048,
        )
        return out
    out = torch.empty_like(grad_output)
    _frexp_bwd_mul_kernel(grad_output, scale, out0=out)
    return out


def _frexp_forward(A):
    # Preallocate outputs: the mantissa uses the input dtype and the exponent
    # is always int32.
    mantissa = torch.empty_like(A)
    exponent = torch.empty_like(A, dtype=torch.int32)
    return _frexp_kernel(A, out0=mantissa, out1=exponent)


def _frexp_forward_scaled(A):
    mantissa = torch.empty_like(A)
    exponent = torch.empty_like(A, dtype=torch.int32)
    scale = torch.empty(A.shape, dtype=torch.float32, device=A.device)
    return _frexp_kernel_scaled(A, out0=mantissa, out1=exponent, out2=scale)


class FrexpFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, A):
        mantissa, exponent, scale = _frexp_forward_scaled(A)
        ctx.save_for_backward(scale)
        ctx.mark_non_differentiable(exponent)
        return mantissa, exponent

    @staticmethod
    def backward(ctx, grad_mantissa, grad_exponent):
        (scale,) = ctx.saved_tensors
        if grad_mantissa is None:
            return None
        # d/dx (mantissa) passes the upstream grad through scaled by
        # 2 ** (-exponent); the exponent is integer-valued and
        # nondifferentiable.
        return _frexp_backward(grad_mantissa, scale)


def frexp(A):
    logger.debug("GEMS_KUNLUNXIN FREXP")

    if not A.is_floating_point():
        raise RuntimeError(
            f"frexp(): expected a floating-point tensor, but got {A.dtype}"
        )

    # The decomposition is carried out in float32; float64 cannot be
    # represented exactly on this backend in any case.
    if A.dtype == torch.float64:
        raise RuntimeError("FlagGems frexp currently does not support float64")

    if torch.is_grad_enabled() and A.requires_grad:
        return FrexpFunction.apply(A)
    return _frexp_forward(A)
