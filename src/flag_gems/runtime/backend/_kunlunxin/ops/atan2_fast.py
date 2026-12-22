"""Elementwise atan2(y, x) for the Kunlunxin P800 (KL3) Triton backend.

Fast path for equal-shape operands, integrated from the frozen generation
candidate and repaired for the latest master domain matrix (signed zeros,
infinities, NaN, non-contiguous inputs and integer promotion).

    a  = atan2(|y|, |x|) = pi/4 + atan((|y| - |x|) / (|y| + |x|))   in [0, pi/2]
    res = sy*pi/2 + sy*sx*(a - pi/2)                                in [-pi, pi]

The quadrant is assembled branch-free from exact +-1 signs, and the odd
polynomial keeps the whole computation off the per-lane xpu::atan2f call.
"""

import logging

import torch
import triton
import triton.language as tl
from _kunlunxin.utils.bf16_fast_store import bf16_fast_store

logger = logging.getLogger(__name__)

_PIO2 = tl.constexpr(1.5707963267948966)
_PIO4 = tl.constexpr(0.7853981633974483)
# Odd degree-9 atan minimax fit on [-1, 1]: max abs error ~2.7e-5, i.e. 3.7x
# inside the suite's absolute tolerance of 1e-4.
_C1 = tl.constexpr(0.9999732140289024)
_C3 = tl.constexpr(-0.3318031531012693)
_C5 = tl.constexpr(0.1857287602991574)
_C7 = tl.constexpr(-0.09274907271658983)
_C9 = tl.constexpr(0.02427519882754724)
# Origin guard that keeps the ratio finite at (0, 0): it must stay in the fp32
# normal range, because a denormal scalar constant promotes the division to the
# fp64 soft path on this backend.
_EPS = tl.constexpr(1.0e-37)
# Largest finite fp32. min(|v|, FLT_MAX) only changes infinities: every finite
# operand is untouched, while the ratio below stays finite for inf inputs.
_FMAX = tl.constexpr(3.4028234663852886e38)
# Both operands are pre-scaled by this factor before the reciprocal product.
# The ratio is scale invariant, but 1 / (0.5 * FLT_MAX) is a subnormal that this
# backend flushes to zero, which would turn r == +-1 into r == 0 and map an
# infinite operand to pi/4. With 0.05 * (|y| + |x|) <= 0.1 * FLT_MAX the
# reciprocal (>= ~2.9e-38) stays normal for every magnitude, including inf.
_SC = tl.constexpr(0.05)


@triton.jit
def _sign(v):
    """Exact sign in {-1.0, +1.0}, including -0.0 and infinities, no select.

    1 / +-0.0 is +-inf, and 1 / v + v saturates through the clamp for every
    other magnitude (including subnormals and infinities), so this is exact for
    the whole fp32 domain.  NaN is intentionally not propagated here; the
    kernel restores it from the saturated-magnitude delta.
    """
    return tl.minimum(tl.maximum(1.0 / v + v, -1.0), 1.0)


@triton.jit
def _atan2_core(y, x):
    ay_raw = tl.abs(y)
    ax_raw = tl.abs(x)
    # Saturating to FLT_MAX only rewrites infinities (every finite operand is
    # unchanged), so the scaled ratio below stays finite instead of inf/inf.
    ay = tl.minimum(ay_raw, _FMAX) * _SC
    ax = tl.minimum(ax_raw, _FMAX) * _SC
    r = ((ay - ax) - _EPS) * (1.0 / (ay + ax + _EPS))
    r2 = r * r
    p = _C9 * r2 + _C7
    p = p * r2 + _C5
    p = p * r2 + _C3
    p = p * r2 + _C1
    a = _PIO4 + r * p
    sy = _sign(y)
    sx = _sign(x)
    return sy * _PIO2 + sy * sx * (a - _PIO2)


@triton.jit
def _nan_delta(y, x):
    """+0 for finite operands, +inf for infinities, NaN for a NaN operand.

    The saturation above is a plain minimum, which discards NaN, so the raw
    minus saturated delta is the NaN marker.  A compare/select restores NaN in
    the unmasked path; the masked path uses the arithmetic blend below because
    a select inside the masked production kernel was observed to fault on xpu3.
    """
    return (tl.abs(y) - tl.minimum(tl.abs(y), _FMAX)) + (
        tl.abs(x) - tl.minimum(tl.abs(x), _FMAX)
    )


@triton.jit
def _atan2_kernel(
    y_ptr,
    x_ptr,
    o_ptr,
    n,
    BLOCK: tl.constexpr,
    EVEN: tl.constexpr,
    I64: tl.constexpr,
    NAN_WHERE: tl.constexpr,
):
    pid = tl.program_id(0)
    if I64:
        off = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    else:
        off = pid * BLOCK + tl.arange(0, BLOCK)
    if EVEN:
        y = tl.load(y_ptr + off).to(tl.float32)
        x = tl.load(x_ptr + off).to(tl.float32)
        res = _atan2_core(y, x)
        if NAN_WHERE:
            # delta >= 0 holds for finite values (+0) and infinities (+inf) and
            # is false only for the NaN delta, whose ordered compare is false.
            res = tl.where(_nan_delta(y, x) >= 0.0, res, float("nan"))
        else:
            # bf16 output: the select mis-lowers together with the fast bf16
            # store on xpu3, so use the arithmetic blend for bf16 as well.
            q = 1.0 / (1.0 + y * y + x * x)
            res = res + (q - q)
        tl.store(o_ptr + off, res.to(o_ptr.dtype.element_ty))
    else:
        mask = off < n
        y = tl.load(y_ptr + off, mask=mask, other=0.0).to(tl.float32)
        x = tl.load(x_ptr + off, mask=mask, other=0.0).to(tl.float32)
        res = _atan2_core(y, x)
        # Arithmetic-only NaN blend: q is NaN for a NaN operand, 0 for an
        # infinity (y*y overflows) and in (0, 1] for finite operands, so
        # res + (q - q) preserves res for finite/inf inputs and yields NaN.
        q = 1.0 / (1.0 + y * y + x * x)
        res = res + (q - q)
        tl.store(o_ptr + off, res.to(o_ptr.dtype.element_ty), mask=mask)


def _pick_block(n):
    """Tile shape + warps for the streaming (memory-bound) element-wise kernel."""
    if n >= 1048576 and n % 32768 == 0:
        return 32768, 32, True
    if n >= 262144 and n % 32768 == 0:
        return 32768, 8, True
    if n >= 16384 and n % 16384 == 0:
        return 16384, 8, True
    if n <= 65536:
        return 2048, 4, False
    return 16384, 8, False


def _launch(y, x, out):
    n = out.numel()
    if n == 0:
        return
    block, warps, divides = _pick_block(n)
    grid = (triton.cdiv(n, block),)
    # bf16 outputs take the fast f32->bf16 store lowering for this launch only;
    # see _kunlunxin.utils.bf16_fast_store for the scoping rationale.
    with bf16_fast_store(out.dtype):
        _atan2_kernel[grid](
            y,
            x,
            out,
            n,
            BLOCK=block,
            EVEN=divides,
            I64=n >= 2**31,
            NAN_WHERE=out.dtype != torch.bfloat16,
            num_warps=warps,
            buffer_size_limit=16384 if n >= (1 << 20) else 512,
        )


def _promote(y, x):
    """ATen atan2 result dtype and host-side integer/bool promotion."""
    out_dtype = torch.result_type(y, x)
    if not out_dtype.is_floating_point:
        out_dtype = torch.get_default_dtype()
    # ATen's INT_TO_FLOAT rule. Promoting on the host also avoids the XPU
    # i16 -> fp32 conversion lowering assertion (only i8/i32 -> fp32 work).
    if not y.dtype.is_floating_point and y.dtype != out_dtype:
        y = y.to(out_dtype)
    if not x.dtype.is_floating_point and x.dtype != out_dtype:
        x = x.to(out_dtype)
    return y, x, out_dtype


def run(y, x):
    """atan2(y, x) with the ATen promotion rule and output dtype."""
    # Hot path: identical float dtype, same contiguous shape. Only C-level
    # metadata calls here because tiny launches are host-overhead sensitive.
    if (
        y.dtype == x.dtype
        and y.dtype.is_floating_point
        and y.shape == x.shape
        and y.is_contiguous()
        and x.is_contiguous()
    ):
        out = torch.empty_like(y)
        _launch(y, x, out)
        return out

    y, x, out_dtype = _promote(y, x)

    if tuple(y.shape) != tuple(x.shape):
        # The generic pointwise broadcast kernel aborts inside the XPU
        # compiler's make_elf stage; materialize the broadcast locally and
        # keep using the flat kernel instead.
        shape = torch.broadcast_shapes(tuple(y.shape), tuple(x.shape))
        y = y.expand(shape)
        x = x.expand(shape)

    # Flat offsets are only valid on contiguous storage; copy when needed so
    # non-contiguous same-shape inputs keep identical values.
    if not y.is_contiguous():
        y = y.contiguous()
    if not x.is_contiguous():
        x = x.contiguous()

    if y.dtype == out_dtype:
        out = torch.empty_like(y)
    else:
        out = torch.empty(y.shape, dtype=out_dtype, device=y.device)
    _launch(y, x, out)
    return out
