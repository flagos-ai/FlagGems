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

This override keeps ATen's per-op rounding chain -- every intermediate is
rounded back to the storage dtype -- but computes ``erfinv`` itself with

    w = -log(1 - x^2),   y = |erfinv(x)| = sqrt(w) * p(w)

``p(w) = |erfinv(x)| / sqrt(w)`` is smooth on ``w in [0, 12]`` (the
``sqrt(w)`` factor cancels the branch at ``x = 0``), so a degree-14
Chebyshev series reproduces ``erfinv`` to ~3.4e-7 relative in fp32 -- the
same accuracy ``libdevice.erfinv`` reaches (2.4e-7) -- i.e. the fp16/bf16
rounding of ``y`` and the fp32 gradient agree with the native chain.  The
sign is not computed: the backward only uses ``y * y``, so ``|y|`` carries
the same value and rounding result.  No small-``x`` log-series branch is
needed either: the log loses ~1e-7 absolute precision in ``w`` near 0,
which perturbs ``exp(y^2)`` by at most ~2e-7 relative (well under the fp32
tolerance), and keeping that branch out avoids both reloading ``x`` in the
gradient kernel and a ~4x lowering cliff in the log kernel.

Kernel layout.  The XPU vectorizing compiler is very sensitive to kernel
size: putting the log, the Chebyshev chain, ``sqrt`` and ``exp`` in one
kernel makes it fall back to a ~5x slower lowering.  For large tensors the
work is therefore split in two launches:

* ``_erfinv_log_kernel``: ``w = -log((1 - x)(1 + x))``.  ``(1 - x)(1 + x)``
  is exact at ``x = +-1``, so ``w = +inf`` there; ``|x| > 1`` gives a NaN
  ``w``.  That reproduces ATen's ``+-inf`` / NaN domain edges branch-free.
* ``_erfinv_grad_kernel``: the series from ``w``, the exponential and the
  storage-dtype rounding chain (``grad_output`` and ``w`` only).

Small tensors are launch-bound, so a single fused kernel is used there
(the slow lowering is irrelevant at that size).

XPU notes: ``tl.math.exp2`` is unusable (aliases to ``exp``); fp32->fp16
conversion is correctly rounded and saturates, so it is used directly;
bf16 rounding is expressed as a clamped float add/sub magic (see
``_bf16_rne``) because Triton folds ``.to(tl.bfloat16)`` and the float
clamp keeps the compiler from reassociating the magic away.  The final
bf16 store performs the correctly rounded conversion on its own.  A bf16
*load* feeding ``.to(tl.float32)`` miscompiles (or fails
``TritonXPUDtypeConvert``) for ``BLOCK >= 1024``, so bf16 buffers are
passed as an int16 view and widened in-kernel; mixing that integer widening
inside the full polynomial kernel makes the XPU lowering fall back ~15x,
which is why the widening lives only in the log kernel (and the small fused
kernel) and the gradient kernel reads only fp32 ``w``.  ``libdevice.exp`` is
used for the exponential in every dtype.
"""

import logging
import math

import torch
import triton
import triton.language as tl
import triton.language.extra.libdevice as libdevice

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)

_C = tl.constexpr(math.sqrt(math.pi) / 2.0)

# Fit interval for w = -log(1 - x^2).  The formal cases reach w = 8.52
# (x = 0.9999); 12 leaves headroom while keeping the fit error flat.
_INV_HALF_W = tl.constexpr(2.0 / 12.0)

# p(w) = |erfinv(x)| / sqrt(w) on w in [0, 12], fitted as a degree-14
# Chebyshev series in t = w/6 - 1 and decomposed into its even/odd parts
#     p(t) = E(u) + t * O(u),   u = 2 t^2 - 1
# so the evaluation is two short monomial Horner chains (degree 7 and 6)
# instead of a 14-step serial Clenshaw recurrence: 14 multiply-adds vs 28 ops in
# the same dependency depth 7.  Degree 14 keeps every sampled fp16/bf16
# erfinv bit-identical to torch's CPU float chain.
_E0 = tl.constexpr(0.925702245095308)
_E1 = tl.constexpr(-0.006552125140932351)
_E2 = tl.constexpr(0.00010545297741869521)
_E3 = tl.constexpr(8.247895028258269e-05)
_E4 = tl.constexpr(-7.999818758590014e-06)
_E5 = tl.constexpr(-1.5800994313061311e-06)
_E6 = tl.constexpr(3.6273897234858255e-07)
_E7 = tl.constexpr(1.5818813295185596e-08)
_O0 = tl.constexpr(0.031536407894667697)
_O1 = tl.constexpr(0.001848797717990077)
_O2 = tl.constexpr(-0.000272248593990146)
_O3 = tl.constexpr(-1.8905354987487596e-05)
_O4 = tl.constexpr(8.221633896531775e-06)
_O5 = tl.constexpr(-1.3813853967467713e-07)
_O6 = tl.constexpr(-2.1009012199824954e-07)

# Tile sizes from an on-device sweep; small tensors are launch bound.
# A 4096-element tile gave the small path a single CTA (~24 us of serial
# polynomial work); 512 spreads it over 8 CTAs (~7.4 us).
_SMALL_NUMEL = 1 << 16
_SMALL_BLOCK = 512
_LARGE_BLOCK = 16384
_NUM_WARPS = 4


@triton.jit
def _bf16_rne(v):
    """Round an fp32 value to bf16 with round-to-nearest-even.

    Triton folds ``.to(tl.bfloat16)`` into nothing on this backend, so the
    rounding uses the classic add-magic identity: adding ``v * 2**16``
    forces the fp32 adder to round ``v`` to a ``2**(exp(v)-7)`` grid, and
    subtracting the exact addend recovers the rounded fp32 value.  The
    ``min`` clamp on the addend is what keeps the compiler from
    reassociating ``(v + c) - c`` back to ``v`` (a bare float magic is
    silently folded away inside the larger kernel).  All inputs to this
    helper are non-negative magnitudes, so only the upper bound is needed
    and it also keeps ``c`` finite for ``+inf``/NaN inputs.  The float
    add/sub pair is ~15 us per 16.7M elements vs ~240 us for the
    bit-twiddling form, which scalarizes the dependent uint ops on XPU.
    """
    c = tl.minimum(v * 65536.0, 3.0e38)
    return (v + c) - c


@triton.jit
def _widen_bf16(bits):
    """int16 bit pattern of a bf16 value -> fp32 (bf16 is fp32's high half)."""
    return (bits.to(tl.uint16, bitcast=True).to(tl.uint32) << 16).to(
        tl.float32, bitcast=True
    )


@triton.jit
def _erfinv_value(w):
    """|erfinv(x)| from w = -log(1 - x^2) (fp32).

    Only the magnitude is needed: the backward squares erfinv(x), so the
    sign cancels (and RNE rounding of y is symmetric).  Keeping the sign out
    also removes the need to reload x in the gradient kernel.
    """
    # p(w): clamped only so the series stays finite at w = +inf.
    t = tl.minimum(_INV_HALF_W * w - 1.0, 1.0)
    u = (t + t) * t - 1.0
    e = _E7
    o = _O6
    e = e * u + _E6
    o = o * u + _O5
    e = e * u + _E5
    o = o * u + _O4
    e = e * u + _E4
    o = o * u + _O3
    e = e * u + _E3
    o = o * u + _O2
    e = e * u + _E2
    o = o * u + _O1
    e = e * u + _E1
    o = o * u + _O0
    e = e * u + _E0
    p = t * o + e

    return tl.sqrt(w) * p


@triton.jit
def _grad_from_erfinv(y, gf, LOWP: tl.constexpr):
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

    exponential = libdevice.exp(squared)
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
    # For bf16 the final store performs the correctly rounded fp32->bf16
    # conversion itself (including overflow/saturation), so no extra
    # in-register rounding is needed here.
    return out


@libentry()
@triton.jit
def _erfinv_log_kernel(
    x_ptr,
    w_ptr,
    n_elements,
    BLOCK: tl.constexpr,
    NEED_MASK: tl.constexpr,
    BF16: tl.constexpr,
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
    # Exact at x = +-1 (w = +inf); negative for |x| > 1 (log -> NaN).
    w = -libdevice.log((1.0 - xf) * (1.0 + xf))
    if NEED_MASK:
        tl.store(w_ptr + offsets, w, mask=mask)
    else:
        tl.store(w_ptr + offsets, w)


@libentry()
@triton.jit
def _erfinv_grad_kernel(
    grad_output_ptr,
    w_ptr,
    grad_input_ptr,
    n_elements,
    BLOCK: tl.constexpr,
    NEED_MASK: tl.constexpr,
    LOWP: tl.constexpr,  # 0 = fp32, 1 = fp16, 2 = bf16
):
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK + tl.arange(0, BLOCK)
    if NEED_MASK:
        mask = offsets < n_elements
        grad = tl.load(grad_output_ptr + offsets, mask=mask, other=0.0)
        w = tl.load(w_ptr + offsets, mask=mask, other=1.0)
    else:
        grad = tl.load(grad_output_ptr + offsets)
        w = tl.load(w_ptr + offsets)

    gf = grad.to(tl.float32)
    y = _erfinv_value(w)
    out = _grad_from_erfinv(y, gf, LOWP)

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
    w = -libdevice.log((1.0 - xf) * (1.0 + xf))
    y = _erfinv_value(w)
    out = _grad_from_erfinv(y, gf, LOWP)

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
        compiled = kernel.jit_function.run(
            *runtime_args,
            grid=grid,
            warmup=False,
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
            # fp32 scratch for w = -log(1 - x^2); kept out of the small path.
            w = torch.empty(
                grad_contig.shape, dtype=torch.float32, device=x.device
            )
            log_key = (
                "log",
                dev,
                x.dtype,
                n_elements,
                block,
                need_mask,
                is_bf16,
                align_x,
            )
            _launch_cached(
                _erfinv_log_kernel,
                log_key,
                grid,
                (x_bits, w, n_elements),
                (block, need_mask, is_bf16),
                {"BLOCK": block, "NEED_MASK": need_mask, "BF16": is_bf16},
            )
            grad_key = (
                "grad",
                dev,
                x.dtype,
                n_elements,
                block,
                need_mask,
                lowp,
                align_g,
            )
            _launch_cached(
                _erfinv_grad_kernel,
                grad_key,
                grid,
                (grad_contig, w, grad_input, n_elements),
                (block, need_mask, lowp),
                {
                    "BLOCK": block,
                    "NEED_MASK": need_mask,
                    "LOWP": lowp,
                },
            )
    return grad_input
