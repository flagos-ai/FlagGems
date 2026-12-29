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

"""Kunlunxin erfinv_backward vendor override.

The generic kernel recomputes ``erfinv`` inside the backward with
``libdevice.erfinv``.  On XPU that entry point alone costs ~2.9 ms per
16.7M elements, and its LOWP path uses ``tl.math.exp2`` -- which the XPU
lowering aliases to ``exp`` (``exp(s * log2(e))`` instead of ``exp(s)``) --
while ``.to(tl.bfloat16).to(tl.float32)`` is folded away as a no-op.  The
fused generic kernel therefore runs at ~5.3 ms (0.16x native) and the
fp16/bf16 gradients are wrong.

This override reproduces the exact arithmetic of the xdnn
``erfinv_high_precision`` kernel that PyTorch's on-device autograd chain
uses (so the result is bit-exact against the eager chain) and fuses
ATen's per-op rounding boundaries into one (small tensors) or two (large
tensors) Triton launches.

Exact fp32 formula (``ln2`` is the fp32 rounding of :math:`\\ln 2`)::

    q = fma(x, -x, 1)                # 1 - x^2, single rounding
    z = -log(q) / ln2                # -log2(1 - x^2)
    if z <= 8.1:
        p = P(z)                     # degree-9 Horner, FMA
    else:
        a = 1 / sqrt(z)
        s = 1 / a                    # native reciprocal-of-reciprocal
        p = s * Q(a)                 # Q degree-5 Horner, FMA
    y = x * p

The branch threshold is ``z > 8.1`` (native compares ``log2(q) < -8.1``).
For fp16/bf16 the storage-dtype rounding absorbs the low-bit differences,
so the large-tensor lowp path uses the vectorized non-contracted form:
``q = (1 - x) * (1 + x)``, ``P(z)`` with separate mul/add (Triton's
``tl.fma`` scalarizes the whole kernel on XPU) and no tail branch.  The
sign of ``y`` is dropped: the backward only uses ``y * y``, and RNE
rounding plus squaring are symmetric, so rounding ``|y|`` first gives
the same bits as rounding ``y`` and squaring.  The final bf16 gradient
is explicitly rounded with ``_bf16_rne`` because the vectorized bf16
store lowering does not round ties to even.

Kernel layout.  The XPU vectorizing compiler is very sensitive to kernel
size: putting the log, a polynomial chain and ``exp`` in one kernel makes
it fall back to a ~5x slower lowering.  For large tensors the work is
therefore split in two launches:

* ``_erfinv_log_kernel``: ``z = -log(q) / ln2``.  For bf16 it widens
  the int16 bit views of ``x`` and ``grad_output`` and writes their fp32
  copies so the gradient kernel never mixes integer widening with its
  math.
* ``_erfinv_grad_kernel``: the ``P``/``Q`` evaluation, the exponential
  and the storage-dtype rounding chain.

Small tensors are launch-bound, so a single fused kernel is used there.

XPU notes: ``tl.log``/``tl.exp`` are bit-identical to the native XPU
math routines (``exp(fma(...))`` also matches ATen's ``exp``).  bf16
rounding is expressed as a clamped float add/sub magic (see
``_bf16_rne``) because Triton folds ``.to(tl.bfloat16)``; the final bf16
store performs the correctly rounded conversion on its own.  A bf16
*load* feeding ``.to(tl.float32)`` miscompiles (or fails
``TritonXPUDtypeConvert``) for ``BLOCK >= 1024``, so bf16 buffers are
passed as an int16 view and widened in the log kernel / small fused
kernel; the large gradient kernel reads the fp32 copy instead.
"""

import logging
import math
import sys

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)

_C = tl.constexpr(math.sqrt(math.pi) / 2.0)
_LN2 = tl.constexpr(0.6931471824645996)
_ERFINV_SWITCH = tl.constexpr(8.1)

# Tile sizes from an on-device sweep; small tensors are launch bound.
# A 4096-element tile gave the small path a single CTA (~24 us of serial
# polynomial work); 512 spreads it over 8 CTAs (~7.4 us).
_SMALL_NUMEL = 1 << 16
_SMALL_BLOCK = 512
_LARGE_BLOCK = 16384
_NUM_WARPS = 4


@triton.jit
def _bf16_rne(v):
    """Round a non-negative fp32 value to bf16 with round-to-nearest-even.

    Triton folds ``.to(tl.bfloat16)`` into nothing on this backend, so the
    rounding uses the classic add-magic identity: adding ``v * 2**16``
    forces the fp32 adder to round ``v`` to a ``2**(exp(v)-7)`` grid, and
    subtracting the exact addend recovers the rounded fp32 value.  The
    ``min`` clamp on the addend is what keeps the compiler from
    reassociating ``(v + c) - c`` back to ``v`` (a bare float magic is
    silently folded away inside the larger kernel).  All inputs to this
    helper are non-negative magnitudes (the sign is dropped before the
    rounding chain), so only the upper bound is needed; it also keeps
    ``c`` finite for ``+inf``/NaN inputs.
    """
    c = tl.maximum(tl.minimum(v * 65536.0, 3.0e38), -3.0e38)
    return (v + c) - c


@triton.jit
def _widen_bf16(bits):
    """int16 bit pattern of a bf16 value -> fp32 (bf16 is fp32's high half)."""
    return (bits.to(tl.uint16, bitcast=True).to(tl.uint32) << 16).to(
        tl.float32, bitcast=True
    )


@triton.jit
def _erfinv_poly(z):
    """Small/mid-range branch: degree-9 Horner polynomial in FMA order."""
    p = tl.fma(-2.5172708362219964e-10, z, 9.427428615538247e-09)
    p = tl.fma(z, p, -1.2054752573931182e-07)
    p = tl.fma(z, p, 2.1697005081477982e-07)
    p = tl.fma(z, p, 8.062148481258191e-06)
    p = tl.fma(z, p, -3.1675492209615186e-05)
    p = tl.fma(z, p, -0.0007743631140328944)
    p = tl.fma(z, p, 0.005546587985008955)
    p = tl.fma(z, p, 0.16082023084163666)
    p = tl.fma(z, p, 0.8862268924713135)
    return p


@triton.jit
def _erfinv_poly_plain(z):
    """Vectorized (non-contracted) P for lowp paths where rounding absorbs the
    single-ulp difference between fused and separate mul/add."""
    p = -2.5172708362219964e-10 * z + 9.427428615538247e-09
    p = p * z + -1.2054752573931182e-07
    p = p * z + 2.1697005081477982e-07
    p = p * z + 8.062148481258191e-06
    p = p * z + -3.1675492209615186e-05
    p = p * z + -0.0007743631140328944
    p = p * z + 0.005546587985008955
    p = p * z + 0.16082023084163666
    p = p * z + 0.8862268924713135
    return p


@triton.jit
def _erfinv_tail_poly(a):
    """Tail branch (z > 8.1): Q(1/sqrt(z)) multiplied by sqrt(z)."""
    q = tl.fma(-0.5899143815040588, a, -0.6630042195320129)
    q = tl.fma(q, a, 1.5970110893249512)
    q = tl.fma(q, a, -0.6752155423164368)
    q = tl.fma(q, a, -0.0952247902750969)
    q = tl.fma(q, a, 0.835353434085846)
    return q


@triton.jit
def _erfinv_mag(xf, z, LOWP: tl.constexpr):
    """|erfinv(x)| from the fp32 input and ``z = -log2(1 - x^2)``."""
    if LOWP == 0:
        p = _erfinv_poly(z)
        small = tl.abs(xf * p)
        s0 = tl.sqrt(z)
        a = 1.0 / s0
        s = 1.0 / a
        large = s * _erfinv_tail_poly(a)
        return tl.where(z > _ERFINV_SWITCH, large, small)
    p = _erfinv_poly_plain(z)
    return tl.abs(xf * p)


@triton.jit
def _grad_from_mag(y, gf, LOWP: tl.constexpr):
    """ATen's autograd formula, rounding each step to the storage dtype."""
    if LOWP == 1:
        y = y.to(tl.float16).to(tl.float32)
    elif LOWP == 2:
        y = _bf16_rne(y)

    squared = y * y
    if LOWP == 1:
        squared = squared.to(tl.float16).to(tl.float32)
    elif LOWP == 2:
        squared = _bf16_rne(squared)

    exponential = tl.exp(squared)
    if LOWP == 1:
        exponential = exponential.to(tl.float16).to(tl.float32)
    elif LOWP == 2:
        exponential = _bf16_rne(exponential)

    tmp = _C * exponential
    if LOWP == 1:
        tmp = tmp.to(tl.float16).to(tl.float32)
    elif LOWP == 2:
        tmp = _bf16_rne(tmp)

    out = tmp * gf
    if LOWP == 1:
        out = out.to(tl.float16)
    elif LOWP == 2:
        # The vectorized bf16 store conversion does not round ties to even on
        # this backend; round explicitly so the stored value is already on the
        # bf16 grid.
        out = _bf16_rne(out)
    return out


@libentry()
@triton.jit
def _erfinv_log_kernel(
    x_ptr,
    grad_ptr,
    z_ptr,
    xf_ptr,
    gf_ptr,
    n_elements,
    BLOCK: tl.constexpr,
    NEED_MASK: tl.constexpr,
    BF16: tl.constexpr,
    STORE_XF: tl.constexpr,
    LOWP: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK + tl.arange(0, BLOCK)
    if NEED_MASK:
        mask = offsets < n_elements
        x = tl.load(x_ptr + offsets, mask=mask, other=0)
    else:
        x = tl.load(x_ptr + offsets)
    if BF16:
        xf = _widen_bf16(x)
    else:
        xf = x.to(tl.float32)
    if LOWP == 0:
        q = tl.fma(xf, -xf, 1.0)
    else:
        q = (1.0 - xf) * (1.0 + xf)
    z = -tl.log(q) / _LN2
    if STORE_XF:
        if NEED_MASK:
            mask2 = offsets < n_elements
            gbits = tl.load(grad_ptr + offsets, mask=mask2, other=0)
            gf = _widen_bf16(gbits)
            tl.store(xf_ptr + offsets, xf, mask=mask2)
            tl.store(gf_ptr + offsets, gf, mask=mask2)
        else:
            gbits = tl.load(grad_ptr + offsets)
            gf = _widen_bf16(gbits)
            tl.store(xf_ptr + offsets, xf)
            tl.store(gf_ptr + offsets, gf)
    if NEED_MASK:
        tl.store(z_ptr + offsets, z, mask=mask)
    else:
        tl.store(z_ptr + offsets, z)


@libentry()
@triton.jit
def _erfinv_grad_kernel(
    grad_output_ptr,
    x_ptr,
    z_ptr,
    grad_input_ptr,
    n_elements,
    BLOCK: tl.constexpr,
    NEED_MASK: tl.constexpr,
    LOWP: tl.constexpr,  # 0 = fp32, 1 = fp16, 2 = bf16 (x_ptr fp32)
):
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK + tl.arange(0, BLOCK)
    if NEED_MASK:
        mask = offsets < n_elements
        grad = tl.load(grad_output_ptr + offsets, mask=mask, other=0.0)
        x = tl.load(x_ptr + offsets, mask=mask, other=0.0)
        z = tl.load(z_ptr + offsets, mask=mask, other=1.0)
    else:
        grad = tl.load(grad_output_ptr + offsets)
        x = tl.load(x_ptr + offsets)
        z = tl.load(z_ptr + offsets)

    if LOWP == 1:
        xf = x.to(tl.float32)
    else:
        xf = x
    if LOWP == 2:
        gf = grad
    else:
        gf = grad.to(tl.float32)
    y = _erfinv_mag(xf, z, LOWP)
    out = _grad_from_mag(y, gf, LOWP)

    if NEED_MASK:
        tl.store(grad_input_ptr + offsets, out, mask=mask)
    else:
        tl.store(grad_input_ptr + offsets, out)


@libentry()
@triton.jit
def _erfinv_backward_fused_kernel(
    grad_output_ptr,
    x_ptr,
    grad_input_ptr,
    n_elements,
    BLOCK: tl.constexpr,
    NEED_MASK: tl.constexpr,
    LOWP: tl.constexpr,
    BF16: tl.constexpr,
):
    """Launch-bound small-size path: one kernel, log computed inline."""
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK + tl.arange(0, BLOCK)
    if NEED_MASK:
        mask = offsets < n_elements
        grad = tl.load(grad_output_ptr + offsets, mask=mask, other=0.0)
        x = tl.load(x_ptr + offsets, mask=mask, other=0)
    else:
        grad = tl.load(grad_output_ptr + offsets)
        x = tl.load(x_ptr + offsets)

    if BF16:
        xf = _widen_bf16(x)
    else:
        xf = x.to(tl.float32)
    gf = grad.to(tl.float32)
    q = tl.fma(xf, -xf, 1.0)
    z = -tl.log(q) / _LN2
    y = _erfinv_mag(xf, z, LOWP)
    out = _grad_from_mag(y, gf, LOWP)

    if NEED_MASK:
        tl.store(grad_input_ptr + offsets, out, mask=mask)
    else:
        tl.store(grad_input_ptr + offsets, out)


def _lowp_code(dtype: torch.dtype) -> int:
    if dtype == torch.float16:
        return 1
    if dtype == torch.bfloat16:
        return 2
    return 0


# Compiled-kernel launch cache.  Going through LibEntry on every call costs
# ~25 us of Python host time on XPU, which is comparable to the launch-bound
# small-shape device time and spills into the benchmark's event window.  The
# compiled binary is selected by the constexprs, dtype, grid (XPU bakes the
# grid into the compiled kernel) and pointer alignment specialization, so
# those form the cache key and the stable runtime arguments are passed on
# each call.
_RUNNER_CACHE = {}


def _launch_cached(kernel, key, grid, runtime_args, const_args, const_kwargs):
    runner = _RUNNER_CACHE.get(key)
    if runner is None:
        # ``warmup=True`` compiles the binary without launching it; the
        # runner call below is the only launch for a cold entry.
        compiled = kernel.jit_function.run(
            *runtime_args,
            grid=grid,
            warmup=True,
            num_warps=_NUM_WARPS,
            **const_kwargs,
        )
        runner = compiled[(grid[0], 1, 1)]
        _RUNNER_CACHE[key] = runner
    runner(*runtime_args, *const_args)


def erfinv_backward(grad_output: torch.Tensor, x: torch.Tensor):
    """Gradient of ``erfinv``: ``grad_output * sqrt(pi)/2 * exp(erfinv(x)^2)``.

    Args:
        grad_output: Gradient w.r.t. the ``erfinv`` output.
        x: Original input tensor of ``erfinv`` (used to recompute the output).

    Returns:
        Gradient w.r.t. the input, with the same dtype as ``x``.
    """
    logger.debug("GEMS_KUNLUNXIN ERFINV_BACKWARD")
    if grad_output.numel() == 0:
        return torch.empty(grad_output.shape, dtype=x.dtype, device=x.device)

    grad_contig = grad_output.contiguous()
    x_contig = x.contiguous()
    grad_input = torch.empty(
        grad_contig.shape, dtype=x.dtype, device=grad_contig.device
    )

    n_elements = grad_contig.numel()
    small = n_elements <= _SMALL_NUMEL
    is_bf16 = x.dtype == torch.bfloat16
    block = _SMALL_BLOCK if small else _LARGE_BLOCK
    grid = ((n_elements + block - 1) // block,)
    need_mask = (n_elements % block) != 0
    lowp = _lowp_code(x.dtype)
    # bf16 is passed as an int16 view: a bf16 load feeding an fp32 cast into
    # the log miscompiles on this toolchain (see _widen_bf16).
    x_bits = x_contig.view(torch.int16) if is_bf16 else x_contig

    align_g = (grad_contig.data_ptr() & 15) == 0
    align_x = (x_bits.data_ptr() & 15) == 0
    dev = grad_output.device
    with torch_device_fn.device(dev):
        if small:
            const_args = (block, need_mask, lowp, is_bf16)
            const_kwargs = {
                "BLOCK": block,
                "NEED_MASK": need_mask,
                "LOWP": lowp,
                "BF16": is_bf16,
            }
            key = (
                "fused",
                dev,
                x.dtype,
                n_elements,
                block,
                need_mask,
                lowp,
                is_bf16,
                align_g,
                align_x,
            )
            _launch_cached(
                _erfinv_backward_fused_kernel,
                key,
                grid,
                (grad_contig, x_bits, grad_input, n_elements),
                const_args,
                const_kwargs,
            )
        else:
            # fp32 scratch for z = -log2(1 - x^2); kept out of the small path.
            z = torch.empty(grad_contig.shape, dtype=torch.float32, device=x.device)
            if is_bf16:
                # Store the widened fp32 input and grad_output so the gradient
                # kernel avoids bf16 load/cast and int16-widening inside its
                # math chain (both are slow/miscompiled at large BLOCK).
                xf_f32 = torch.empty(
                    grad_contig.shape, dtype=torch.float32, device=x.device
                )
                gf_f32 = torch.empty(
                    grad_contig.shape, dtype=torch.float32, device=x.device
                )
                store_xf = True
                xf_ptr = xf_f32
                gf_ptr = gf_f32
                x_for_grad = xf_f32
                grad_for_kernel = gf_f32
                grad_bits = grad_contig.view(torch.int16)
                align_xf = (xf_f32.data_ptr() & 15) == 0
                align_gf = (gf_f32.data_ptr() & 15) == 0
            else:
                store_xf = False
                xf_ptr = z
                gf_ptr = z
                x_for_grad = x_contig
                grad_for_kernel = grad_contig
                grad_bits = grad_contig
                align_xf = True
                align_gf = True
            # Key each stage on the pointer alignments it actually reads: the
            # log stage reads ``x_bits`` and (for bf16) ``grad_bits``; the grad
            # stage reads ``grad_for_kernel`` (``grad_contig`` for fp16/fp32,
            # ``gf_f32`` for bf16) and ``x_for_grad``.
            align_xg = (x_for_grad.data_ptr() & 15) == 0
            align_gg = (grad_for_kernel.data_ptr() & 15) == 0
            log_key = (
                "log",
                dev,
                x.dtype,
                n_elements,
                block,
                need_mask,
                is_bf16,
                store_xf,
                lowp,
                align_x,
                align_g,
                align_xf,
                align_gf,
            )
            _launch_cached(
                _erfinv_log_kernel,
                log_key,
                grid,
                (x_bits, grad_bits, z, xf_ptr, gf_ptr, n_elements),
                (block, need_mask, is_bf16, store_xf, lowp),
                {
                    "BLOCK": block,
                    "NEED_MASK": need_mask,
                    "BF16": is_bf16,
                    "STORE_XF": store_xf,
                    "LOWP": lowp,
                },
            )
            grad_key = (
                "grad",
                dev,
                x.dtype,
                n_elements,
                block,
                need_mask,
                lowp,
                align_gg,
                align_xg,
            )
            _launch_cached(
                _erfinv_grad_kernel,
                grad_key,
                grid,
                (grad_for_kernel, x_for_grad, z, grad_input, n_elements),
                (block, need_mask, lowp),
                {
                    "BLOCK": block,
                    "NEED_MASK": need_mask,
                    "LOWP": lowp,
                },
            )
    return grad_input


# The shared ``ErfinvFunction`` autograd bridge resolves ``erfinv_backward``
# from its own module globals, so bind this backend kernel there.  Same
# process-global, idempotent pattern as the other vendor autograd bridges
# (see _kunlunxin ``div_backward`` / ``cumsum_backward`` and the enflame
# gcu400 erfinv_backward override).
_shared_module = sys.modules.get("flag_gems.ops.erfinv_backward")
_this_module = sys.modules.get(__name__)
if _shared_module is not None and _shared_module is not _this_module:
    _shared_module.erfinv_backward = erfinv_backward
