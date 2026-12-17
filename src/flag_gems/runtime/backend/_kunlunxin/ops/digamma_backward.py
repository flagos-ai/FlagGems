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
# Kunlunxin (XPU) override of digamma_backward.
#
# The generic kernel evaluates the reflected trigamma term with tl.sin(pi*x).
# On XPU tl.sin carries ~2.5e-7 absolute error; near the integer poles in the
# negative domain the squared sine is small, so the resulting trigamma error
# reaches ~3e-5 relative and exceeds the fp32 rtol (1.3e-6) for a sizeable
# fraction of lanes. The helpers below are the exact fp32-argument Taylor
# sin^2 and compensated recurrence already used by the vendor polygamma
# override, which match the ATen/CPU reference bit-closely. The generic
# per-dtype rounding contract is preserved: fp32 compute (with a dtype cast
# for fp16/bf16 before the multiply), fp64 compute in fp64.
import logging

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)

_BLOCK = 512
_NUM_WARPS = 4


@triton.jit
def _sin2_pi_x(x_f32):
    # sin^2(pi x) reproducing the float32 argument the CPU reference's
    # sinf(c10::pi<float> * x) uses, evaluated to ~1e-7 relative accuracy in
    # fp32-only arithmetic (XPU has no fp64 and its tl.sin carries ~2.5e-7
    # absolute error, both probed).
    #
    # p = fl32(pi*x) is the reference-identical quantized argument; theta is
    # p - n*pi recovered exactly to ~1e-13 through an fma chain with a split
    # pi = 3.1415927410125732421875 + (-8.742278e-8) (the fma rounds only
    # once per step, at the magnitude of the shrunken result). Then
    # sin^2(pi x) = sin^2(theta) via a 10th-order Taylor in theta^2
    # (|theta| <= 0.9, remainder < 1e-14), or = cos^2(pi/2 - theta) with the
    # pi/2-split for the remaining arc (probed: worst rel err 8.2e-7 over
    # 350k lanes of [-5,5] with pole concentrations, 0 lanes above 1e-6).
    p = x_f32 * 3.1415926535897932384626433832795028841971
    nv = tl.floor(p * 0.31830988618379067154 + 0.5)
    h1 = tl.math.fma(-nv, 3.1415927410125732421875, p)
    theta = tl.math.fma(-nv, -8.742278012618954e-8, h1)
    # fold into [-pi/2, pi/2] exactly (the fma rounding above is at
    # |theta| magnitude -- up to pi -- and would be an absolute ~1e-7 error
    # on the phase; folding keeps |theta| <= pi/2 so rounding stays ~1e-7
    # absolute, i.e. ~1e-7 relative on sin).
    sigma = tl.where(
        theta > 1.5707963267948966,
        1.0,
        tl.where(theta < -1.5707963267948966, -1.0, 0.0),
    )
    a1 = tl.math.fma(-sigma, 3.1415927410125732421875, theta)
    theta = tl.math.fma(-sigma, -8.742278012618954e-8, a1)
    s = tl.abs(theta)
    s2 = s * s
    poly = (
        1.0
        - s2 / 6.0
        + s2 * s2 / 120.0
        - s2 * s2 * s2 / 5040.0
        + s2 * s2 * s2 * s2 / 362880.0
        - s2 * s2 * s2 * s2 * s2 / 39916800.0
    )
    taylor = s2 * poly * poly
    # sin(s) = cos(pi/2 - s) for s in (0.9, pi/2]; pi/2 = 1.5707963267948966,
    # split pi2 = 1.5707963705062866 + 4.3711483e-8 (sub rounded at |u| scale).
    u = 1.5707963705062866 - s
    u2 = u * u
    cospol = (
        1.0
        - u2 / 2.0
        + u2 * u2 / 24.0
        - u2 * u2 * u2 / 720.0
        + u2 * u2 * u2 * u2 / 40320.0
    )
    return tl.where(s < 0.9, taylor, cospol * cospol)


@triton.jit
def _trigamma_body(x_f32):
    pi = 3.1415926535897932384626433832795028841971
    reflect_mask = x_f32 < 0.5
    # The reflection term pi^2/sin^2(pi x) must reproduce the fp32 CPU
    # reference bit-closely: near an integer pole the reference's sinf of the
    # quantized float32 pi*x product differs from the true value by O(1), so
    # the kernel has to evaluate the *same* quantized argument (see
    # _sin2_pi_x). tl.sin alone would fail there (absolute error ~4e-8 vs
    # pole phases below 1e-6).
    csc_sq = (pi * pi) / _sin2_pi_x(x_f32)
    result = tl.where(reflect_mask, -csc_sq, 0.0)
    y = tl.where(reflect_mask, 1.0 - x_f32, x_f32)
    # Kahan-style compensated accumulation (the 6 recurrence terms plus the
    # asymptotic tail all round at the running sum's magnitude).
    comp = tl.zeros_like(x_f32)
    for _ in range(6):
        term = 1.0 / (y * y)
        z = term - comp
        t = result + z
        comp = (t - result) - z
        result = t
        y += 1.0
    iyy = 1.0 / (y * y)
    term = (
        1.0
        + 1.0 / (2.0 * y)
        + iyy * (1.0 / 6.0 - iyy * (1.0 / 30.0 - iyy * (1.0 / 42.0)))
    ) / y
    z = term - comp
    t = result + z
    result = t
    sign = tl.where(reflect_mask, -1.0, 1.0)
    return sign * result


@triton.jit
def _trigamma_f64(x):
    """fp64 trigamma, bit-exact with ATen's ``calc_trigamma<double>``."""
    pi = tl.full([], 3.1415926535897932384626433832795028841971, tl.float64)
    c6 = tl.full([], 1.0 / 6.0, tl.float64)
    c30 = tl.full([], 1.0 / 30.0, tl.float64)
    c42 = tl.full([], 1.0 / 42.0, tl.float64)

    reflect = x < 0.5
    s = tl.sin(pi * x)
    result = tl.where(reflect, -(pi * pi) / (s * s), 0.0)
    y = tl.where(reflect, 1.0 - x, x)

    for _ in range(6):
        result += 1.0 / (y * y)
        y += 1.0

    iyy = 1.0 / (y * y)
    result += (1.0 + 1.0 / (2.0 * y) + iyy * (c6 - iyy * (c30 - iyy * c42))) / y

    sign = tl.where(reflect, -1.0, 1.0)
    return sign * result


@libentry()
@triton.jit
def digamma_backward_kernel(
    g_ptr,
    x_ptr,
    o_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
    IS64: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    g = tl.load(g_ptr + offsets, mask=mask)
    x = tl.load(x_ptr + offsets, mask=mask)

    if IS64:
        grad_input = g * _trigamma_f64(x)
    else:
        poly = _trigamma_body(x.to(tl.float32))
        poly = poly.to(o_ptr.dtype.element_ty)
        grad_input = g * poly

    tl.store(o_ptr + offsets, grad_input, mask=mask)


class DigammaFunction(torch.autograd.Function):
    """``digamma`` forward paired with this backend's trigamma backward."""

    @staticmethod
    def forward(ctx, x):
        from .digamma import digamma_func

        ctx.save_for_backward(x)
        return digamma_func(x)

    @staticmethod
    def backward(ctx, grad_output):
        (x,) = ctx.saved_tensors
        if not ctx.needs_input_grad[0]:
            return None
        return digamma_backward(grad_output, x)


def digamma_backward(grad_output: torch.Tensor, x: torch.Tensor):
    """``grad_output * polygamma(1, x)`` for the first-order digamma gradient."""
    logger.debug("GEMS_KUNLUNXIN DIGAMMA_BACKWARD")
    if not isinstance(grad_output, torch.Tensor) or not isinstance(x, torch.Tensor):
        raise TypeError("digamma_backward expects two torch.Tensor arguments")

    if grad_output.numel() == 0:
        return torch.empty(x.shape, dtype=x.dtype, device=x.device)

    if grad_output.shape != x.shape:
        grad_output = grad_output.expand(x.shape)
    grad_contig = grad_output.contiguous()
    x_contig = x.contiguous()

    grad_input = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    n_elements = x_contig.numel()
    grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
    with torch_device_fn.device(x.device):
        digamma_backward_kernel[grid](
            grad_contig,
            x_contig,
            grad_input,
            n_elements,
            BLOCK_SIZE=_BLOCK,
            IS64=x.dtype == torch.float64,
            num_warps=_NUM_WARPS,
        )
    return grad_input
