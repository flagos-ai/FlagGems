import logging
import math

import numpy as np
import torch
import triton
import triton.language as tl

from flag_gems.runtime import device as runtime_device
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry, tl_extra_shim

# x ** p is decomposed as exp2(p * log2(x)): tl_extra_shim.pow is too heavy
exp2 = tl_extra_shim.exp2
log2 = tl_extra_shim.log2
lib_pow = tl_extra_shim.pow
logger = logging.getLogger(__name__)

BLOCK_SIZE = 4096

# Below this many elements a single program with an internal loop produces
# the scalar in one launch; above it a two-stage reduction is used instead.
# (Crossover measured on H20: a single CTA looping over >= 32k elements is
# slower than paying the extra kernel launch.)
SINGLE_KERNEL_THRESHOLD = 16384

# Common exponents with an exact algebraic term and final power. The
# exp2(p * log2(x)) decomposition lowers to approximate math on some backends
# (e.g. hardware v_log_f32 / v_exp_f32 on Hygon, whose per-term error reaches
# several ulp), which is enough to cross the float32 tolerance for p < 1,
# where the final power amplifies the sum's error by 1 / p. These forms use
# sqrt / multiply / divide, which are correctly rounded.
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


def _inv_p_parts(p):
    """Split ``1 / p`` into (fp32 hi, fp32 lo) so the kernel can refine it.

    Triton types a Python-float kernel argument as fp32, and the final
    ``total ** (1 / p)`` amplifies the exponent's rounding by ``ln(total)``,
    which turns an fp32-rounded exponent into a ~1e-6 relative error on
    large sums. ``hi = fp32(1 / p)`` and ``lo = fp32(1 / p - hi)`` recover
    ~48 bits: the fp64 path widens them to a double exponent, and the fp32
    path applies ``lo`` as a multiplicative ``2 ** (lo * log2(total))``
    correction.
    """
    inv_p = 1.0 / p
    if not math.isfinite(inv_p) or abs(inv_p) > _FP32_MAX:
        return float(inv_p), 0.0
    hi = float(np.float32(inv_p))
    return hi, float(np.float32(inv_p - hi))


@triton.jit
def _load_abs_diff(X, Y, idx, mask):
    acc_dtype = tl.float64 if X.type.element_ty == tl.float64 else tl.float32
    a = tl.load(X + idx, mask=mask, other=0.0).to(acc_dtype)
    b = tl.load(Y + idx, mask=mask, other=0.0).to(acc_dtype)
    return tl.abs(a - b)


@triton.jit
def _sqrt(diff):
    # ``tl.sqrt`` / libdevice sqrt can lower to a denormal-flushing
    # instruction (seen on Hygon and NVIDIA/FlagTree), turning subnormal
    # differences into zero. Scale subnormal inputs into the normal range by
    # 2^24, take the square root, then undo the 2^12 factor exactly. Values
    # already in the normal range keep a scale of 1 to avoid overflow at the
    # top of the fp32 range.
    is_subnormal = diff < 1.1754943508222875e-38
    scale = tl.where(is_subnormal, 16777216.0, 1.0).to(diff.dtype)
    inv_sqrt_scale = tl.where(is_subnormal, 0.000244140625, 1.0).to(diff.dtype)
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
def _pow_1_over_p(
    total, inv_hi, inv_lo, P_KIND: tl.constexpr, FINAL_FP64: tl.constexpr
):
    if FINAL_FP64:
        t = total.to(tl.float64)
        inv = inv_hi.to(tl.float64) + inv_lo.to(tl.float64)
    else:
        t = total
        inv = inv_hi
    if P_KIND == 1:
        out = t * t
    elif P_KIND == 4:
        # (1 / total) ** 2: squaring first overflows for total > sqrt(max)
        # even when the result itself is representable.
        r = 1.0 / t
        out = r * r
    elif P_KIND == 5:
        out = 1.0 / t
    elif FINAL_FP64:
        out = lib_pow(t, inv)
    else:
        # No fp64: lib_pow takes the fp32 inv_hi, whose rounding would be
        # amplified by ln(total). Apply the residual as a multiplicative
        # correction instead: total ** (hi + lo) = total ** hi * 2 ** (lo * log2(total)).
        base = lib_pow(t, inv)
        finite = (t > 0.0) & (t < float("inf"))
        corr = exp2(tl.where(finite, inv_lo * log2(t), 0.0))
        out = base * corr
    return out


# Single-launch path for small inputs: one program loops over the whole
# flattened tensor and writes the final scalar directly.
@libentry()
@triton.jit
def dist_p2_kernel(X, Y, Out, N, BLOCK_SIZE: tl.constexpr):
    acc_dtype = tl.float64 if X.type.element_ty == tl.float64 else tl.float32
    offsets = tl.arange(0, BLOCK_SIZE)
    acc = tl.zeros((BLOCK_SIZE,), dtype=acc_dtype)
    for start in range(0, N, BLOCK_SIZE):
        idx = start + offsets
        mask = idx < N
        diff = _load_abs_diff(X, Y, idx, mask)
        acc += tl.where(mask, diff * diff, 0.0)
    tl.store(Out, tl.sqrt(tl.sum(acc)))


@libentry()
@triton.jit
def dist_p1_kernel(X, Y, Out, N, BLOCK_SIZE: tl.constexpr):
    acc_dtype = tl.float64 if X.type.element_ty == tl.float64 else tl.float32
    offsets = tl.arange(0, BLOCK_SIZE)
    acc = tl.zeros((BLOCK_SIZE,), dtype=acc_dtype)
    for start in range(0, N, BLOCK_SIZE):
        idx = start + offsets
        mask = idx < N
        diff = _load_abs_diff(X, Y, idx, mask)
        acc += tl.where(mask, diff, 0.0)
    tl.store(Out, tl.sum(acc))


@libentry()
@triton.jit
def dist_p0_kernel(X, Y, Out, N, BLOCK_SIZE: tl.constexpr):
    acc_dtype = tl.float64 if X.type.element_ty == tl.float64 else tl.float32
    offsets = tl.arange(0, BLOCK_SIZE)
    acc = tl.zeros((BLOCK_SIZE,), dtype=acc_dtype)
    for start in range(0, N, BLOCK_SIZE):
        idx = start + offsets
        mask = idx < N
        diff = _load_abs_diff(X, Y, idx, mask)
        acc += tl.where(mask, (diff != 0).to(acc_dtype), 0.0)
    tl.store(Out, tl.sum(acc))


@libentry()
@triton.jit
def dist_general_kernel(
    X,
    Y,
    Out,
    N,
    p,
    inv_hi,
    inv_lo,
    P_KIND: tl.constexpr,
    FINAL_FP64: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    acc_dtype = tl.float64 if X.type.element_ty == tl.float64 else tl.float32
    p = p.to(acc_dtype)
    offsets = tl.arange(0, BLOCK_SIZE)
    acc = tl.zeros((BLOCK_SIZE,), dtype=acc_dtype)
    for start in range(0, N, BLOCK_SIZE):
        idx = start + offsets
        mask = idx < N
        diff = _load_abs_diff(X, Y, idx, mask)
        acc += tl.where(mask, _pow_term(diff, p, P_KIND), 0.0)
    tl.store(
        Out,
        _pow_1_over_p(tl.sum(acc), inv_hi, inv_lo, P_KIND, FINAL_FP64).to(
            Out.type.element_ty
        ),
    )


@libentry()
@triton.jit
def dist_max_kernel(X, Y, Out, N, BLOCK_SIZE: tl.constexpr):
    acc_dtype = tl.float64 if X.type.element_ty == tl.float64 else tl.float32
    offsets = tl.arange(0, BLOCK_SIZE)
    acc = tl.zeros((BLOCK_SIZE,), dtype=acc_dtype)
    for start in range(0, N, BLOCK_SIZE):
        idx = start + offsets
        mask = idx < N
        diff = _load_abs_diff(X, Y, idx, mask)
        acc = tl.maximum(acc, tl.where(mask, diff, -float("inf")))
    tl.store(Out, tl.max(acc))


@libentry()
@triton.jit
def dist_min_kernel(X, Y, Out, N, BLOCK_SIZE: tl.constexpr):
    acc_dtype = tl.float64 if X.type.element_ty == tl.float64 else tl.float32
    offsets = tl.arange(0, BLOCK_SIZE)
    acc = tl.full((BLOCK_SIZE,), float("inf"), dtype=acc_dtype)
    for start in range(0, N, BLOCK_SIZE):
        idx = start + offsets
        mask = idx < N
        diff = _load_abs_diff(X, Y, idx, mask)
        acc = tl.minimum(acc, tl.where(mask, diff, float("inf")))
    tl.store(Out, tl.min(acc))


# Two-stage path for large inputs: kernel_1 maps each BLOCK_SIZE chunk to one
# partial aggregate in Mid, kernel_2 reduces Mid to the final scalar.
@libentry()
@triton.jit
def dist_p2_kernel_1(X, Y, Mid, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    idx = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = idx < N
    diff = _load_abs_diff(X, Y, idx, mask)
    tl.store(
        Mid + pid, tl.sum(tl.where(mask, diff * diff, 0.0)).to(Mid.type.element_ty)
    )


@libentry()
@triton.jit
def dist_p2_kernel_2(Mid, Out, MID_SIZE, BLOCK_SIZE: tl.constexpr):
    acc_dtype = tl.float64 if Mid.type.element_ty == tl.float64 else tl.float32
    offsets = tl.arange(0, BLOCK_SIZE)
    acc = tl.zeros((BLOCK_SIZE,), dtype=acc_dtype)
    for start in range(0, MID_SIZE, BLOCK_SIZE):
        idx = start + offsets
        mask = idx < MID_SIZE
        acc += tl.where(mask, tl.load(Mid + idx, mask=mask, other=0.0), 0.0)
    tl.store(Out, tl.sqrt(tl.sum(acc)).to(Out.type.element_ty))


@libentry()
@triton.jit
def dist_p1_kernel_1(X, Y, Mid, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    idx = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = idx < N
    diff = _load_abs_diff(X, Y, idx, mask)
    tl.store(Mid + pid, tl.sum(tl.where(mask, diff, 0.0)).to(Mid.type.element_ty))


@libentry()
@triton.jit
def dist_p0_kernel_1(X, Y, Mid, N, BLOCK_SIZE: tl.constexpr):
    acc_dtype = tl.float64 if X.type.element_ty == tl.float64 else tl.float32
    pid = tl.program_id(0)
    idx = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = idx < N
    diff = _load_abs_diff(X, Y, idx, mask)
    tl.store(
        Mid + pid,
        tl.sum(tl.where(mask, (diff != 0).to(acc_dtype), 0.0)).to(Mid.type.element_ty),
    )


# Shared final reduction for p = 1 and p = 0 (plain sum, no transform).
@libentry()
@triton.jit
def dist_sum_kernel_2(Mid, Out, MID_SIZE, BLOCK_SIZE: tl.constexpr):
    acc_dtype = tl.float64 if Mid.type.element_ty == tl.float64 else tl.float32
    offsets = tl.arange(0, BLOCK_SIZE)
    acc = tl.zeros((BLOCK_SIZE,), dtype=acc_dtype)
    for start in range(0, MID_SIZE, BLOCK_SIZE):
        idx = start + offsets
        mask = idx < MID_SIZE
        acc += tl.where(mask, tl.load(Mid + idx, mask=mask, other=0.0), 0.0)
    tl.store(Out, tl.sum(acc).to(Out.type.element_ty))


@libentry()
@triton.jit
def dist_general_kernel_1(
    X,
    Y,
    Mid,
    N,
    p,
    P_KIND: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    acc_dtype = tl.float64 if X.type.element_ty == tl.float64 else tl.float32
    p = p.to(acc_dtype)
    pid = tl.program_id(0)
    idx = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = idx < N
    diff = _load_abs_diff(X, Y, idx, mask)
    tl.store(
        Mid + pid,
        tl.sum(tl.where(mask, _pow_term(diff, p, P_KIND), 0.0)).to(Mid.type.element_ty),
    )


@libentry()
@triton.jit
def dist_general_kernel_2(
    Mid,
    Out,
    inv_hi,
    inv_lo,
    MID_SIZE,
    P_KIND: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    acc_dtype = tl.float64 if Mid.type.element_ty == tl.float64 else tl.float32
    offsets = tl.arange(0, BLOCK_SIZE)
    acc = tl.zeros((BLOCK_SIZE,), dtype=acc_dtype)
    for start in range(0, MID_SIZE, BLOCK_SIZE):
        idx = start + offsets
        mask = idx < MID_SIZE
        acc += tl.where(mask, tl.load(Mid + idx, mask=mask, other=0.0), 0.0)
    tl.store(
        Out,
        _pow_1_over_p(
            tl.sum(acc), inv_hi, inv_lo, P_KIND, Mid.type.element_ty == tl.float64
        ).to(Out.type.element_ty),
    )


@libentry()
@triton.jit
def dist_max_kernel_1(X, Y, Mid, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    idx = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = idx < N
    diff = _load_abs_diff(X, Y, idx, mask)
    tl.store(
        Mid + pid,
        tl.max(tl.where(mask, diff, -float("inf"))).to(Mid.type.element_ty),
    )


@libentry()
@triton.jit
def dist_max_kernel_2(Mid, Out, MID_SIZE, BLOCK_SIZE: tl.constexpr):
    acc_dtype = tl.float64 if Mid.type.element_ty == tl.float64 else tl.float32
    offsets = tl.arange(0, BLOCK_SIZE)
    acc = tl.full((BLOCK_SIZE,), -float("inf"), dtype=acc_dtype)
    for start in range(0, MID_SIZE, BLOCK_SIZE):
        idx = start + offsets
        mask = idx < MID_SIZE
        m = tl.load(Mid + idx, mask=mask, other=0.0)
        acc = tl.maximum(acc, tl.where(mask, m, -float("inf")))
    tl.store(Out, tl.max(acc).to(Out.type.element_ty))


@libentry()
@triton.jit
def dist_min_kernel_1(X, Y, Mid, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    idx = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = idx < N
    diff = _load_abs_diff(X, Y, idx, mask)
    tl.store(
        Mid + pid,
        tl.min(tl.where(mask, diff, float("inf"))).to(Mid.type.element_ty),
    )


@libentry()
@triton.jit
def dist_min_kernel_2(Mid, Out, MID_SIZE, BLOCK_SIZE: tl.constexpr):
    acc_dtype = tl.float64 if Mid.type.element_ty == tl.float64 else tl.float32
    offsets = tl.arange(0, BLOCK_SIZE)
    acc = tl.full((BLOCK_SIZE,), float("inf"), dtype=acc_dtype)
    for start in range(0, MID_SIZE, BLOCK_SIZE):
        idx = start + offsets
        mask = idx < MID_SIZE
        m = tl.load(Mid + idx, mask=mask, other=0.0)
        acc = tl.minimum(acc, tl.where(mask, m, float("inf")))
    tl.store(Out, tl.min(acc).to(Out.type.element_ty))


def dist(input, other, p=2):
    logger.debug("GEMS DIST")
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
    # Evaluation of the final power in fp64 is only taken for float32/float64
    # outputs: narrow outputs have loose tolerances, and some backends (e.g.
    # Hygon) cannot lower an fp64 -> bfloat16 conversion.
    final_fp64 = runtime_device.support_fp64 and input.dtype in (
        torch.float32,
        torch.float64,
    )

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
                inv_hi, inv_lo = _inv_p_parts(p)
                dist_general_kernel[(1,)](
                    input,
                    other,
                    out,
                    n,
                    p,
                    inv_hi,
                    inv_lo,
                    P_KIND=p_kind,
                    FINAL_FP64=final_fp64,
                    BLOCK_SIZE=block,
                )
            return out

        # Stage 2 reduces only one value per block, so accumulating it and
        # evaluating the final power in fp64 costs almost nothing yet keeps
        # the sum's ordering and the 1/p power from consuming the float32
        # tolerance. Float32 inputs take it only where support_fp64 holds:
        # narrow outputs have loose tolerances, and some backends (e.g.
        # Hygon) cannot lower an fp64 -> bfloat16 conversion. Float64 inputs
        # already carry an fp64 Mid buffer.
        use_fp64_mid = input.dtype == torch.float64 or (
            input.dtype == torch.float32 and runtime_device.support_fp64
        )
        mid_dtype = torch.float64 if use_fp64_mid else torch.float32
        mid_size = triton.cdiv(n, BLOCK_SIZE)
        mid = torch.empty(mid_size, dtype=mid_dtype, device=input.device)
        grid_1 = (mid_size,)
        grid_2 = (1,)

        if p == 2:
            dist_p2_kernel_1[grid_1](
                input, other, mid, n, BLOCK_SIZE=BLOCK_SIZE, num_warps=8
            )
            dist_p2_kernel_2[grid_2](mid, out, mid_size, BLOCK_SIZE=BLOCK_SIZE)
        elif p == 1:
            dist_p1_kernel_1[grid_1](
                input, other, mid, n, BLOCK_SIZE=BLOCK_SIZE, num_warps=8
            )
            dist_sum_kernel_2[grid_2](mid, out, mid_size, BLOCK_SIZE=BLOCK_SIZE)
        elif p == 0:
            dist_p0_kernel_1[grid_1](
                input, other, mid, n, BLOCK_SIZE=BLOCK_SIZE, num_warps=8
            )
            dist_sum_kernel_2[grid_2](mid, out, mid_size, BLOCK_SIZE=BLOCK_SIZE)
        elif p == float("inf"):
            dist_max_kernel_1[grid_1](
                input, other, mid, n, BLOCK_SIZE=BLOCK_SIZE, num_warps=8
            )
            dist_max_kernel_2[grid_2](mid, out, mid_size, BLOCK_SIZE=BLOCK_SIZE)
        elif p == float("-inf"):
            dist_min_kernel_1[grid_1](
                input, other, mid, n, BLOCK_SIZE=BLOCK_SIZE, num_warps=8
            )
            dist_min_kernel_2[grid_2](mid, out, mid_size, BLOCK_SIZE=BLOCK_SIZE)
        else:
            inv_hi, inv_lo = _inv_p_parts(p)
            dist_general_kernel_1[grid_1](
                input,
                other,
                mid,
                n,
                p,
                P_KIND=p_kind,
                BLOCK_SIZE=BLOCK_SIZE,
                num_warps=8,
            )
            dist_general_kernel_2[grid_2](
                mid,
                out,
                inv_hi,
                inv_lo,
                mid_size,
                P_KIND=p_kind,
                BLOCK_SIZE=BLOCK_SIZE,
            )

    return out
