import logging
import math

import numpy as np
import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry, tl_extra_shim

exp2 = tl_extra_shim.exp2
log2 = tl_extra_shim.log2
pow = tl_extra_shim.pow
logger = logging.getLogger(__name__)

_P_KIND_GENERAL = 0
_P_KIND_HALF = 1  # p == 0.5:  term |d| ** 0.5,      final total ** 2
_P_KIND_THREE_HALVES = 2  # p == 1.5:  term |d| * sqrt(|d|)
_P_KIND_THREE = 3  # p == 3:    term |d| ** 3
_P_KIND_NEG_HALF = 4  # p == -0.5: term 1 / sqrt(|d|), final (1 / total) ** 2
_P_KIND_NEG_ONE = 5  # p == -1:   term 1 / |d|,        final 1 / total

_FP32_MAX = 3.4028234663852886e38


def _classify_p(p):
    """Return the exact algebraic form of ``p``, or ``_P_KIND_GENERAL``."""
    if p == 0.5:
        return _P_KIND_HALF
    if p == 1.5:
        return _P_KIND_THREE_HALVES
    if p == 3.0:
        return _P_KIND_THREE
    if p == -0.5:
        return _P_KIND_NEG_HALF
    if p == -1.0:
        return _P_KIND_NEG_ONE
    return _P_KIND_GENERAL


def _pow_exp_parts(p):
    """Split ``|1 / p|`` into an integer power and an fp32 (hi, lo) fraction.

    Ascend has no fp64 path. Evaluating ``pow(total, 1 / p)`` directly
    amplifies the fp32 exponent rounding by ``ln(total)``; instead the kernel
    applies the integer part with exact multiplications and only evaluates
    ``pow`` on the fractional part, refining it with the ``lo`` residual.
    Negative exponents are computed as the reciprocal of the positive
    magnitude power, which keeps zero/infinite totals well defined.
    """
    inv_p = 1.0 / p
    if not math.isfinite(inv_p) or abs(inv_p) > _FP32_MAX:
        return float(inv_p), 0.0, 0, 0
    mag = abs(inv_p)
    n = math.floor(mag)
    if n > (1 << 31) - 1:
        return float(np.float32(inv_p)), 0.0, 0, 0
    frac = mag - n
    frac_hi = float(np.float32(frac))
    return (
        frac_hi,
        float(np.float32(frac - frac_hi)),
        int(n),
        int(inv_p < 0),
    )


@triton.jit
def _load_abs_diff(X, Y, idx, mask):
    a = tl.load(X + idx, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(Y + idx, mask=mask, other=0.0).to(tl.float32)
    # Select form instead of tl.abs: the Ascend backend cannot select a
    # scalar fabs on half types (bisheng: "Cannot select: f16 = fabs").
    d = a - b
    return tl.where(d < 0, -d, d)


@triton.jit
def _sqrt(diff):
    # Scale subnormal inputs into the normal range before sqrt (some backends
    # flush denormals or lose precision in log2/exp2), then undo the 2^12
    # factor exactly.
    is_subnormal = diff < 1.1754943508222875e-38
    scale = tl.where(is_subnormal, 16777216.0, 1.0)
    inv_sqrt_scale = tl.where(is_subnormal, 0.000244140625, 1.0)
    return tl_extra_shim.sqrt(diff * scale) * inv_sqrt_scale


@triton.jit
def _pow_term(diff, p, P_KIND: tl.constexpr):
    if P_KIND == 1:
        term = _sqrt(diff)
    elif P_KIND == 2:
        term = diff * _sqrt(diff)
    elif P_KIND == 3:
        term = diff * diff * diff
    elif P_KIND == 4:
        term = 1.0 / _sqrt(diff)
    elif P_KIND == 5:
        term = 1.0 / diff
    else:
        term = exp2(p * log2(diff))
    return term


@triton.jit
def _pow_1_over_p(total, frac_hi, frac_lo, n_abs, n_neg, P_KIND: tl.constexpr):
    if P_KIND == 1:
        out = total * total
    elif P_KIND == 4:
        # (1 / total) ** 2: square the reciprocal to avoid overflow.
        r = 1.0 / total
        out = r * r
    elif P_KIND == 5:
        out = 1.0 / total
    else:
        finite = (total > 0.0) & (total < float("inf"))
        corr = exp2(tl.where(finite, frac_lo * log2(total), 0.0))
        frac = pow(total, frac_hi) * corr
        ip = tl.full((), 1.0, dtype=tl.float32)
        if n_abs != 0:
            b = total
            for i in range(0, 31):
                if (n_abs >> i) & 1:
                    ip = ip * b
                b = b * b
        pos = ip * frac
        out = tl.where(n_neg != 0, 1.0 / pos, pos)
    return out


# UB is 192KB per core, but the compiler double-buffers loads and needs
# several f32 intermediate tiles; measured headroom fits a 4096-element tile
# (8192 overflows UB at ~224KB).
BLOCK_SIZE = 4096

# Large inputs use a persistent two-stage reduction: stage-1 launches at most
# MAX_GRID programs, each looping over BLOCK_SIZE tiles with a grid stride, and
# stage-2 reduces the <= MAX_GRID partials.  48 measured faster than 40 on a
# 16M-element reduction; more than that only serialises on the vector cores.
MAX_GRID = 48

# Below this many elements a single program with an internal loop produces
# the scalar in one launch (measured on 910b; one extra launch costs ~0.1ms).
SINGLE_KERNEL_THRESHOLD = 16384


# Single-launch path for small inputs: one program loops over the whole
# flattened tensor and writes the final scalar directly.
@libentry()
@triton.jit
def dist_p2_kernel(X, Y, Out, N, BLOCK_SIZE: tl.constexpr):
    offsets = tl.arange(0, BLOCK_SIZE)
    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for start in range(0, N, BLOCK_SIZE):
        idx = start + offsets
        mask = idx < N
        diff = _load_abs_diff(X, Y, idx, mask)
        acc += tl.where(mask, diff * diff, 0.0)
    tl.store(Out, tl.sqrt(tl.sum(acc)))


@libentry()
@triton.jit
def dist_p1_kernel(X, Y, Out, N, BLOCK_SIZE: tl.constexpr):
    offsets = tl.arange(0, BLOCK_SIZE)
    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for start in range(0, N, BLOCK_SIZE):
        idx = start + offsets
        mask = idx < N
        diff = _load_abs_diff(X, Y, idx, mask)
        acc += tl.where(mask, diff, 0.0)
    tl.store(Out, tl.sum(acc))


@libentry()
@triton.jit
def dist_p0_kernel(X, Y, Out, N, BLOCK_SIZE: tl.constexpr):
    offsets = tl.arange(0, BLOCK_SIZE)
    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for start in range(0, N, BLOCK_SIZE):
        idx = start + offsets
        mask = idx < N
        diff = _load_abs_diff(X, Y, idx, mask)
        acc += tl.where(mask, (diff != 0).to(tl.float32), 0.0)
    tl.store(Out, tl.sum(acc))


@libentry()
@triton.jit
def dist_general_kernel(
    X,
    Y,
    Out,
    N,
    p,
    frac_hi,
    frac_lo,
    n_abs,
    n_neg,
    P_KIND: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    p = p.to(tl.float32)
    offsets = tl.arange(0, BLOCK_SIZE)
    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for start in range(0, N, BLOCK_SIZE):
        idx = start + offsets
        mask = idx < N
        diff = _load_abs_diff(X, Y, idx, mask)
        acc += tl.where(mask, _pow_term(diff, p, P_KIND), 0.0)
    tl.store(
        Out,
        _pow_1_over_p(tl.sum(acc), frac_hi, frac_lo, n_abs, n_neg, P_KIND),
    )


@libentry()
@triton.jit
def dist_max_kernel(X, Y, Out, N, BLOCK_SIZE: tl.constexpr):
    offsets = tl.arange(0, BLOCK_SIZE)
    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for start in range(0, N, BLOCK_SIZE):
        idx = start + offsets
        mask = idx < N
        diff = _load_abs_diff(X, Y, idx, mask)
        acc = tl.maximum(acc, tl.where(mask, diff, -float("inf")))
    tl.store(Out, tl.max(acc))


@libentry()
@triton.jit
def dist_min_kernel(X, Y, Out, N, BLOCK_SIZE: tl.constexpr):
    offsets = tl.arange(0, BLOCK_SIZE)
    acc = tl.full((BLOCK_SIZE,), float("inf"), dtype=tl.float32)
    for start in range(0, N, BLOCK_SIZE):
        idx = start + offsets
        mask = idx < N
        diff = _load_abs_diff(X, Y, idx, mask)
        acc = tl.minimum(acc, tl.where(mask, diff, float("inf")))
    tl.store(Out, tl.min(acc))


# Persistent stage-1 kernels: grid is capped at MAX_GRID, each program loops
# over BLOCK_SIZE tiles with a grid stride and writes one partial to Mid.
@libentry()
@triton.jit
def dist_p2_kernel_1(X, Y, Mid, N, GRID, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = tl.arange(0, BLOCK_SIZE)
    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for start in range(pid * BLOCK_SIZE, N, GRID * BLOCK_SIZE):
        idx = start + offsets
        mask = idx < N
        diff = _load_abs_diff(X, Y, idx, mask)
        acc += tl.where(mask, diff * diff, 0.0)
    tl.store(Mid + pid, tl.sum(acc))


@libentry()
@triton.jit
def dist_p1_kernel_1(X, Y, Mid, N, GRID, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = tl.arange(0, BLOCK_SIZE)
    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for start in range(pid * BLOCK_SIZE, N, GRID * BLOCK_SIZE):
        idx = start + offsets
        mask = idx < N
        diff = _load_abs_diff(X, Y, idx, mask)
        acc += tl.where(mask, diff, 0.0)
    tl.store(Mid + pid, tl.sum(acc))


@libentry()
@triton.jit
def dist_p0_kernel_1(X, Y, Mid, N, GRID, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    offsets = tl.arange(0, BLOCK_SIZE)
    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for start in range(pid * BLOCK_SIZE, N, GRID * BLOCK_SIZE):
        idx = start + offsets
        mask = idx < N
        diff = _load_abs_diff(X, Y, idx, mask)
        acc += tl.where(mask, (diff != 0).to(tl.float32), 0.0)
    tl.store(Mid + pid, tl.sum(acc))


@libentry()
@triton.jit
def dist_general_kernel_1(
    X, Y, Mid, N, p, GRID, P_KIND: tl.constexpr, BLOCK_SIZE: tl.constexpr
):
    p = p.to(tl.float32)
    pid = tl.program_id(0)
    offsets = tl.arange(0, BLOCK_SIZE)
    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for start in range(pid * BLOCK_SIZE, N, GRID * BLOCK_SIZE):
        idx = start + offsets
        mask = idx < N
        diff = _load_abs_diff(X, Y, idx, mask)
        acc += tl.where(mask, _pow_term(diff, p, P_KIND), 0.0)
    tl.store(Mid + pid, tl.sum(acc))


@libentry()
@triton.jit
def dist_max_kernel_1(X, Y, Mid, N, GRID, BLOCK_SIZE: tl.constexpr):
    # A masked lane loads 0 from both operands, so its |diff| is 0 and cannot
    # win the maximum (|diff| >= 0 everywhere); the per-tile select is
    # unnecessary, and dropping it measures ~20% faster on a 16M input.
    pid = tl.program_id(0)
    offsets = tl.arange(0, BLOCK_SIZE)
    acc = tl.full((BLOCK_SIZE,), -float("inf"), dtype=tl.float32)
    for start in range(pid * BLOCK_SIZE, N, GRID * BLOCK_SIZE):
        idx = start + offsets
        mask = idx < N
        a = tl.load(X + idx, mask=mask, other=0.0).to(tl.float32)
        b = tl.load(Y + idx, mask=mask, other=0.0).to(tl.float32)
        diff = a - b
        acc = tl.maximum(acc, tl.where(diff < 0, -diff, diff))
    tl.store(Mid + pid, tl.max(acc))


@libentry()
@triton.jit
def dist_min_kernel_1(X, Y, Mid, N, GRID, BLOCK_SIZE: tl.constexpr):
    # Masked lanes must never win the minimum, and there is no |diff| value
    # that is always larger, so this one keeps the mask select; the loads
    # still avoid _load_abs_diff's extra select.
    pid = tl.program_id(0)
    offsets = tl.arange(0, BLOCK_SIZE)
    acc = tl.full((BLOCK_SIZE,), float("inf"), dtype=tl.float32)
    for start in range(pid * BLOCK_SIZE, N, GRID * BLOCK_SIZE):
        idx = start + offsets
        mask = idx < N
        a = tl.load(X + idx, mask=mask, other=0.0).to(tl.float32)
        b = tl.load(Y + idx, mask=mask, other=0.0).to(tl.float32)
        diff = a - b
        ad = tl.where(diff < 0, -diff, diff)
        acc = tl.minimum(acc, tl.where(mask, ad, float("inf")))
    tl.store(Mid + pid, tl.min(acc))


# Stage-2 reduces the <= MAX_GRID partials to the final scalar.
@libentry()
@triton.jit
def dist_p2_kernel_2(Mid, Out, MID_SIZE, BLOCK_SIZE: tl.constexpr):
    offsets = tl.arange(0, BLOCK_SIZE)
    mask = offsets < MID_SIZE
    acc = tl.load(Mid + offsets, mask=mask, other=0.0)
    tl.store(Out, tl.sqrt(tl.sum(acc)))


@libentry()
@triton.jit
def dist_sum_kernel_2(Mid, Out, MID_SIZE, BLOCK_SIZE: tl.constexpr):
    offsets = tl.arange(0, BLOCK_SIZE)
    mask = offsets < MID_SIZE
    acc = tl.load(Mid + offsets, mask=mask, other=0.0)
    tl.store(Out, tl.sum(acc))


@libentry()
@triton.jit
def dist_general_kernel_2(
    Mid,
    Out,
    frac_hi,
    frac_lo,
    n_abs,
    n_neg,
    MID_SIZE,
    P_KIND: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    offsets = tl.arange(0, BLOCK_SIZE)
    mask = offsets < MID_SIZE
    acc = tl.load(Mid + offsets, mask=mask, other=0.0)
    tl.store(
        Out,
        _pow_1_over_p(tl.sum(acc), frac_hi, frac_lo, n_abs, n_neg, P_KIND),
    )


@libentry()
@triton.jit
def dist_max_kernel_2(Mid, Out, MID_SIZE, BLOCK_SIZE: tl.constexpr):
    offsets = tl.arange(0, BLOCK_SIZE)
    mask = offsets < MID_SIZE
    acc = tl.load(Mid + offsets, mask=mask, other=-float("inf"))
    tl.store(Out, tl.max(acc))


@libentry()
@triton.jit
def dist_min_kernel_2(Mid, Out, MID_SIZE, BLOCK_SIZE: tl.constexpr):
    offsets = tl.arange(0, BLOCK_SIZE)
    mask = offsets < MID_SIZE
    acc = tl.load(Mid + offsets, mask=mask, other=float("inf"))
    tl.store(Out, tl.min(acc))


def dist(input, other, p=2):
    logger.debug("GEMS_ASCEND DIST")
    if input.shape != other.shape:
        input, other = torch.broadcast_tensors(input, other)
    if not input.is_contiguous():
        input = input.contiguous()
    if not other.is_contiguous():
        other = other.contiguous()

    n = input.numel()

    # torch returns 0 for finite non-negative p on an empty reduction; for
    # inf / -inf / negative p there is no identity element and torch raises.
    if n == 0:
        if p == float("inf") or p == float("-inf") or p < 0:
            raise RuntimeError(
                f"dist cannot compute the {p} norm on an empty tensor "
                "(no identity element over an empty reduction)"
            )
        return torch.zeros([], dtype=input.dtype, device=input.device)

    out = torch.empty([], dtype=input.dtype, device=input.device)
    p = float(p)
    p_kind = _classify_p(p)

    with torch_device_fn.device(input.device):
        if n <= SINGLE_KERNEL_THRESHOLD:
            block = triton.next_power_of_2(min(n, BLOCK_SIZE))
            if p == 2:
                dist_p2_kernel[(1,)](input, other, out, n, BLOCK_SIZE=block)
            elif p == 1:
                dist_p1_kernel[(1,)](input, other, out, n, BLOCK_SIZE=block)
            elif p == 0:
                dist_p0_kernel[(1,)](input, other, out, n, BLOCK_SIZE=block)
            elif p == float("inf"):
                dist_max_kernel[(1,)](input, other, out, n, BLOCK_SIZE=block)
            elif p == float("-inf"):
                dist_min_kernel[(1,)](input, other, out, n, BLOCK_SIZE=block)
            else:
                frac_hi, frac_lo, n_abs, n_neg = _pow_exp_parts(p)
                dist_general_kernel[(1,)](
                    input,
                    other,
                    out,
                    n,
                    p,
                    frac_hi,
                    frac_lo,
                    n_abs,
                    n_neg,
                    P_KIND=p_kind,
                    BLOCK_SIZE=block,
                )
            return out

        grid = min(MAX_GRID, triton.cdiv(n, BLOCK_SIZE))
        mid = torch.empty(grid, dtype=torch.float32, device=input.device)
        MID_BLOCK = triton.next_power_of_2(grid)

        if p == 2:
            dist_p2_kernel_1[(grid,)](input, other, mid, n, grid, BLOCK_SIZE=BLOCK_SIZE)
            dist_p2_kernel_2[(1,)](mid, out, grid, BLOCK_SIZE=MID_BLOCK)
        elif p == 1:
            dist_p1_kernel_1[(grid,)](input, other, mid, n, grid, BLOCK_SIZE=BLOCK_SIZE)
            dist_sum_kernel_2[(1,)](mid, out, grid, BLOCK_SIZE=MID_BLOCK)
        elif p == 0:
            dist_p0_kernel_1[(grid,)](input, other, mid, n, grid, BLOCK_SIZE=BLOCK_SIZE)
            dist_sum_kernel_2[(1,)](mid, out, grid, BLOCK_SIZE=MID_BLOCK)
        elif p == float("inf"):
            dist_max_kernel_1[(grid,)](
                input, other, mid, n, grid, BLOCK_SIZE=BLOCK_SIZE
            )
            dist_max_kernel_2[(1,)](mid, out, grid, BLOCK_SIZE=MID_BLOCK)
        elif p == float("-inf"):
            dist_min_kernel_1[(grid,)](
                input, other, mid, n, grid, BLOCK_SIZE=BLOCK_SIZE
            )
            dist_min_kernel_2[(1,)](mid, out, grid, BLOCK_SIZE=MID_BLOCK)
        else:
            frac_hi, frac_lo, n_abs, n_neg = _pow_exp_parts(p)
            dist_general_kernel_1[(grid,)](
                input,
                other,
                mid,
                n,
                p,
                grid,
                P_KIND=p_kind,
                BLOCK_SIZE=BLOCK_SIZE,
            )
            dist_general_kernel_2[(1,)](
                mid,
                out,
                frac_hi,
                frac_lo,
                n_abs,
                n_neg,
                grid,
                P_KIND=p_kind,
                BLOCK_SIZE=MID_BLOCK,
            )

    return out
