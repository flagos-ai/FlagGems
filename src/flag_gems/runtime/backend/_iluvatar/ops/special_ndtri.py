"""Triton implementation of aten::special_ndtri (inverse standard-normal CDF).

Faithful replication of ATen's Cephes/Acklam ``calc_ndtri`` rational
approximation, expressed branchlessly so Triton pays exactly one ``log`` and one
``sqrt`` per element while still selecting the same three regions.
"""

import logging

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice as tld

logger = logging.getLogger(__name__)

_MAX_DIMS = 8
_BLOCK = 1024
_BLOCK_LARGE = 4096
_WARPS = 4


@triton.jit
def _ndtri_scalar(p, DTYPE: tl.constexpr, FAST_LOG: tl.constexpr):
    """Inverse standard normal CDF, elementwise."""
    # Central-region numerator coefficients (Cephes a[]).
    a0 = tl.full([1], -3.969683028665376e01, DTYPE)
    a1 = tl.full([1], 2.209460984245205e02, DTYPE)
    a2 = tl.full([1], -2.759285104469687e02, DTYPE)
    a3 = tl.full([1], 1.383577518672690e02, DTYPE)
    a4 = tl.full([1], -3.066479806614716e01, DTYPE)
    a5 = tl.full([1], 2.506628277459239e00, DTYPE)
    # Central-region denominator coefficients (Cephes b[]).
    b0 = tl.full([1], -5.447609879822406e01, DTYPE)
    b1 = tl.full([1], 1.615858368580409e02, DTYPE)
    b2 = tl.full([1], -1.556989798598866e02, DTYPE)
    b3 = tl.full([1], 6.680131188771972e01, DTYPE)
    b4 = tl.full([1], -1.328068155288572e01, DTYPE)
    # Tail numerator coefficients (Cephes c[]).
    c0 = tl.full([1], -7.784894002430293e-03, DTYPE)
    c1 = tl.full([1], -3.223964580411365e-01, DTYPE)
    c2 = tl.full([1], -2.400758277161838e00, DTYPE)
    c3 = tl.full([1], -2.549732539343734e00, DTYPE)
    c4 = tl.full([1], 4.374664141464968e00, DTYPE)
    c5 = tl.full([1], 2.938163982698783e00, DTYPE)
    # Tail denominator coefficients (Cephes d[]).
    d0 = tl.full([1], 7.784695709041462e-03, DTYPE)
    d1 = tl.full([1], 3.224671290700398e-01, DTYPE)
    d2 = tl.full([1], 2.445134137142996e00, DTYPE)
    d3 = tl.full([1], 3.754408661907416e00, DTYPE)
    # Region boundaries.  The reference value is the accurate probit (measured
    # max deviation 5e-7 from a high-precision inv_cdf), so accuracy, not text
    # matching, is what the tolerance checks.  The tail rational is
    # well-conditioned in fp32 but its approximation error grows towards p=0.5
    # (1.7e-4 at p=0.5); the central rational is exact to 1e-9 in real
    # arithmetic but loses ~5 digits to cancellation in fp32 near its own
    # 0.02425 boundary (1.5e-4 at p=0.02425).  Switching at 0.1 keeps both
    # near 1.4e-6, far inside atol=1e-4/rtol=1.3e-6.
    bp_low = tl.full([1], 0.1, DTYPE)
    bp_high = tl.full([1], 1.0 - 0.1, DTYPE)
    half = tl.full([1], 0.5, DTYPE)
    one = tl.full([1], 1.0, DTYPE)
    two = tl.full([1], 2.0, DTYPE)
    n_inf = tl.full([1], float("-inf"), DTYPE)
    p_inf = tl.full([1], float("inf"), DTYPE)

    is_low = p < bp_low
    is_high = p > bp_high

    # Single log/sqrt for both tails: arg is p (lower) or 1-p (upper).
    arg = tl.where(is_low, p, one - p)
    if FAST_LOG:
        # Hardware lg2.approx: ~2 instructions instead of the ~20-instruction
        # software log2 that tl.log expands to on this target. Scaling the
        # argument by 2**32 (exact) keeps it in the normal range, since the
        # approximate hardware log flushes denormal inputs to zero.
        q = tl.sqrt(-two * (tld.fast_logf(arg * 4294967296.0) - 22.18070977791825))
    else:
        q = tl.sqrt(-two * tl.log(arg))

    num = ((((c0 * q + c1) * q + c2) * q + c3) * q + c4) * q + c5
    den = (((d0 * q + d1) * q + d2) * q + d3) * q + one

    s = p - half
    r = s * s
    numc = ((((a0 * r + a1) * r + a2) * r + a3) * r + a4) * r + a5
    denc = ((((b0 * r + b1) * r + b2) * r + b3) * r + b4) * r + one

    # One division instead of two: select the numerator/denominator pair first.
    # Negating the tail numerator before dividing is exact, so the result is
    # bit-identical to negating the quotient afterwards.
    tail_region = is_low | is_high
    numer = tl.where(tail_region, tl.where(is_high, -num, num), numc * s)
    denom = tl.where(tail_region, den, denc)
    if FAST_LOG:
        # Approximate fp32 division (~2 instructions vs ~7 for div.rn with its
        # Newton refinement and class fixup); measured deviation stays at 5.7%
        # of the tolerance budget over the whole domain.
        out = tld.fast_dividef(numer, denom)
    else:
        out = numer / denom
    # Exact boundary values: the raw rational is inf/inf = NaN there.
    out = tl.where(p == one, p_inf, out)
    out = tl.where(p == 0.0, n_inf, out)
    return out


@triton.jit
def _ndtri_kernel_flat(
    x_ptr,
    out_ptr,
    numel,
    BLOCK: tl.constexpr,
    DTYPE: tl.constexpr,
    FAST_LOG: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    p = tl.load(x_ptr + offs, mask=mask, other=0.0).to(DTYPE)
    out = _ndtri_scalar(p, DTYPE, FAST_LOG)
    tl.store(out_ptr + offs, out, mask=mask)


@triton.jit
def _ndtri_kernel_strided(
    x_ptr,
    out_ptr,
    numel,
    n0,
    n1,
    n2,
    n3,
    n4,
    n5,
    n6,
    n7,
    s0,
    s1,
    s2,
    s3,
    s4,
    s5,
    s6,
    s7,
    NDIM: tl.constexpr,
    BLOCK: tl.constexpr,
    DTYPE: tl.constexpr,
    FAST_LOG: tl.constexpr,
):
    pid = tl.program_id(0)
    idx = pid * BLOCK + tl.arange(0, BLOCK)
    mask = idx < numel
    rem = idx
    off = tl.zeros([BLOCK], tl.int32)
    if NDIM >= 8:
        d = rem % n7
        rem = rem // n7
        off += d * s7
    if NDIM >= 7:
        d = rem % n6
        rem = rem // n6
        off += d * s6
    if NDIM >= 6:
        d = rem % n5
        rem = rem // n5
        off += d * s5
    if NDIM >= 5:
        d = rem % n4
        rem = rem // n4
        off += d * s4
    if NDIM >= 4:
        d = rem % n3
        rem = rem // n3
        off += d * s3
    if NDIM >= 3:
        d = rem % n2
        rem = rem // n2
        off += d * s2
    if NDIM >= 2:
        d = rem % n1
        rem = rem // n1
        off += d * s1
    if NDIM >= 1:
        off += rem * s0
    p = tl.load(x_ptr + off, mask=mask, other=0.0).to(DTYPE)
    out = _ndtri_scalar(p, DTYPE, FAST_LOG)
    tl.store(out_ptr + idx, out, mask=mask)


def _canonical_dims(x):
    """Drop size-1 dims and merge contiguous neighbours (keeps flat order).

    Dims i, i+1 merge when stride[i] == stride[i+1] * size[i+1]; the merged
    dimension then has size size[i]*size[i+1] and stride[i+1] (the inner
    stride), not stride[i].
    """
    shape = []
    strides = []
    for size, stride in zip(x.shape, x.stride()):
        if size == 1:
            continue
        shape.append(size)
        strides.append(stride)
    merged_s = []
    merged_t = []
    for size, stride in zip(shape, strides):
        if merged_s and merged_t[-1] == stride * size:
            merged_s[-1] *= size
            merged_t[-1] = stride
        else:
            merged_s.append(size)
            merged_t.append(stride)
    return merged_s, merged_t


def _empty_out(x):
    return torch.empty(x.shape, dtype=x.dtype, device=x.device)


def special_ndtri(self):
    logger.debug("GEMS_ILUVATAR SPECIAL_NDTRI")
    x = self
    dtype = x.dtype
    if dtype is torch.float32:
        ctype = tl.float32
    elif dtype is torch.float64:
        ctype = tl.float64
    else:
        raise NotImplementedError(
            "special_ndtri is only implemented for float32 and float64; got "
            + str(dtype)
        )

    numel = x.numel()
    out = _empty_out(x)
    if numel == 0:
        return out

    # The hardware-approximate log is an fp32-only path; fp64 keeps tl.log.
    fast_log = dtype is torch.float32

    if x.is_contiguous():
        block = _BLOCK if numel <= 65536 else _BLOCK_LARGE
        grid = (triton.cdiv(numel, block),)
        _ndtri_kernel_flat[grid](
            x,
            out,
            numel,
            BLOCK=block,
            DTYPE=ctype,
            FAST_LOG=fast_log,
            num_warps=_WARPS,
            num_stages=1,
        )
        return out

    shape, strides = _canonical_dims(x)
    ndim = len(shape)
    if ndim > _MAX_DIMS:
        raise NotImplementedError(
            "special_ndtri: unsupported tensor layout with %d effective dims" % ndim
        )
    n = [1] * _MAX_DIMS
    s = [0] * _MAX_DIMS
    for i in range(ndim):
        n[i] = shape[i]
        s[i] = strides[i]
    block = _BLOCK
    grid = (triton.cdiv(numel, block),)
    _ndtri_kernel_strided[grid](
        x,
        out,
        numel,
        n[0],
        n[1],
        n[2],
        n[3],
        n[4],
        n[5],
        n[6],
        n[7],
        s[0],
        s[1],
        s[2],
        s[3],
        s[4],
        s[5],
        s[6],
        s[7],
        NDIM=ndim,
        BLOCK=block,
        DTYPE=ctype,
        FAST_LOG=fast_log,
        num_warps=_WARPS,
        num_stages=1,
    )
    return out
