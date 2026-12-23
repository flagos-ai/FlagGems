"""Triton implementation of torch.special.ndtri (inverse standard normal CDF).

Elementwise map: out = Phi^{-1}(p).

Algorithm: both bands share q = sqrt(-2 ln y) for the reflected argument
y = min(p, 1-p) in (0, 0.5], so the kernel needs a single log, a single sqrt and
a single division: the central band y >= 0.02425 uses a degree-12 Chebyshev fit
in q, the far tail a Cephes/Acklam rational in q.  The sign is restored by a
reflection select, and the domain boundaries are applied last so NaN inputs
propagate and p == 0 / p == 1 map to -inf / +inf like the ATen reference.
"""

import logging

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

_BLOCK = 1024
_NUM_WARPS = 4
_MAXDIMS = 8
# Tiny inputs are launch-latency bound, so they keep the lean fixed launch (a
# per-call autotune key lookup would cost more than it can win).  Larger inputs
# use a bounded autotuned launch, keyed per dtype, size class and device family.
_TUNE_MIN_NUMEL = 1 << 18
_TUNE_BIG_NUMEL = 1 << 22

_CFG_LIST = [
    triton.Config({"BLOCK": 256}, num_warps=2),
    triton.Config({"BLOCK": 512}, num_warps=4),
    triton.Config({"BLOCK": 1024}, num_warps=4),
    triton.Config({"BLOCK": 1024}, num_warps=8),
    triton.Config({"BLOCK": 2048}, num_warps=8),
]

_DEV_TAG = None


def _dev_tag():
    """Device-family tag for the autotune key (a C550 winner must not be reused on C500)."""
    global _DEV_TAG
    if _DEV_TAG is None:
        try:
            props = torch.cuda.get_device_properties(torch.cuda.current_device())
            _DEV_TAG = (
                props.multi_processor_count * 1009 + sum(map(ord, props.name)) % 1009
            )
        except Exception:  # device query is best effort
            _DEV_TAG = 0
    return _DEV_TAG


# Scaling of the central-band fit variable u = (q - _QC) / _HW, where
# q = sqrt(-2 ln y).  Band endpoints: q = sqrt(-2 ln 0.5) = 1.1774100225154747
# and q = sqrt(-2 ln 0.02425) * 1.002 = 2.732848...; the fit was generated on
# that (slightly overlapped) interval.
_QC = 1.955129340227272
_HW = 0.7777193177117973
_IHW = tl.constexpr(1.0 / _HW)
# Folded affine offset so the band variable costs one FMA: u = q * _IHW - _QCS.
_QCS = tl.constexpr(_QC * (1.0 / _HW))


@triton.jit
def _ndtri_calc(p, IS64: tl.constexpr):
    # Reflect into (0, 0.5] so only one tail branch is required.
    flip = p > 0.5
    y = tl.where(flip, 1.0 - p, p)

    if IS64:
        # The float64 logarithm handles subnormals correctly on this target
        # (verified down to 1e-320), so no rescale is needed and its six
        # elementwise fp64 ops are dropped from the issue-bound fp64 path.
        lny = tl.log(y)
    else:
        # tl.log flushes fp32 subnormals to zero on this target (verified), while
        # the ATen reference returns finite values there, so rescale by 2^24.
        sub = y < 1.1754943508222875e-38
        ys = tl.where(sub, y * 16777216.0, y)
        lny = tl.log(ys) - tl.where(sub, 1.6635532333438687e01, 0.0)
    q = tl.sqrt(-2.0 * lny)

    # --- central band y in [0.02425, 0.5] (q in [1.1774, 2.7328]): degree-12
    # Chebyshev fit in u = (q - QC) / HW.  An Acklam-style rational is
    # catastrophically ill-conditioned here in fp32 (denominator 2.8e-3 built
    # from terms ~150 -> 1.3e-4 relative error, above the pytest tolerance),
    # whereas this form is stable and shares one division with the far tail.
    u = q * _IHW - _QCS
    xb = 1.2791892023343542e-06 * u - 3.4053228756198256e-06
    xb = xb * u + 5.482550134569756e-06
    xb = xb * u - 1.597487004802529e-05
    xb = xb * u + 5.0939173922684524e-05
    xb = xb * u - 1.4869466646946975e-04
    xb = xb * u + 4.423016144823365e-04
    xb = xb * u - 1.3623562567846549e-03
    xb = xb * u + 4.345463169482784e-03
    xb = xb * u - 1.4474322687849000e-02
    xb = xb * u + 5.1020563303182950e-02
    xb = xb * u - 9.7364151913379290e-01
    xb = xb * u - 1.0455123024132669e00

    # --- far tail y < 0.02425 (q > 2.7328): Cephes/Acklam rational in q,
    # fp32 error ~2.5e-6 over the whole remaining range.
    numt = -7.784894002430293e-03 * q - 3.223964580411365e-01
    numt = numt * q - 2.400758277161838e00
    numt = numt * q - 2.549732539343734e00
    numt = numt * q + 4.374664141464968e00
    numt = numt * q + 2.938163982698783e00
    dent = 7.784695709041462e-03 * q + 3.224671290700398e-01
    dent = dent * q + 2.445134137142996e00
    dent = dent * q + 3.754408661907416e00
    dent = dent * q + 1.0
    x = tl.where(y >= 0.02425, xb, tl.fdiv(numt, dent, ieee_rounding=False))
    # ndtri(0.5) is exactly 0 and the pytest compares edge values exactly, so pin
    # the midpoint instead of returning the fit's endpoint residue.
    x = tl.where(y == 0.5, 0.0, x)
    # y == 0 (p == 0, -0.0 or 1) is -inf before reflection: the reflection select
    # below then supplies +inf for p == 1, so one select covers both ends.
    # Out-of-domain input keeps the NaN produced by the log of a negative y, and
    # NaN input satisfies no comparison.
    x = tl.where(y == 0.0, float("-inf"), x)

    x = tl.where(flip, -x, x)
    return x


@triton.jit
def _ndtri_flat(
    x_ptr, out_ptr, numel, IS64: tl.constexpr, NOMASK: tl.constexpr, BLOCK: tl.constexpr
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    # Pure stream: the input is read once and the output written once, so keep
    # both out of L1 and mark the store streaming (no L2 write-allocate reuse).
    if NOMASK:
        p = tl.load(x_ptr + offs, cache_modifier=".cg")
        out = _ndtri_calc(p, IS64)
        tl.store(out_ptr + offs, out, cache_modifier=".cs")
    else:
        mask = offs < numel
        p = tl.load(x_ptr + offs, mask=mask, other=0.5, cache_modifier=".cg")
        out = _ndtri_calc(p, IS64)
        tl.store(out_ptr + offs, out, mask=mask, cache_modifier=".cs")


@triton.autotune(configs=_CFG_LIST, key=["DTAG", "NBUCK", "DEVTAG"], warmup=10, rep=20)
@triton.jit
def _ndtri_flat_tuned(
    x_ptr,
    out_ptr,
    numel,
    DTAG,
    NBUCK,
    DEVTAG,
    IS64: tl.constexpr,
    NOMASK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    if NOMASK:
        p = tl.load(x_ptr + offs, cache_modifier=".cg")
        out = _ndtri_calc(p, IS64)
        tl.store(out_ptr + offs, out, cache_modifier=".cs")
    else:
        mask = offs < numel
        p = tl.load(x_ptr + offs, mask=mask, other=0.5, cache_modifier=".cg")
        out = _ndtri_calc(p, IS64)
        tl.store(out_ptr + offs, out, mask=mask, cache_modifier=".cs")


@triton.jit
def _ndtri_strided(
    x_ptr,
    out_ptr,
    numel,
    d0,
    d1,
    d2,
    d3,
    d4,
    d5,
    d6,
    d7,
    s0,
    s1,
    s2,
    s3,
    s4,
    s5,
    s6,
    s7,
    IS64: tl.constexpr,
    NDIM: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    idx = offs
    xoff = tl.zeros((BLOCK,), tl.int32)
    if NDIM > 0:
        xoff += (idx % d0) * s0
        idx = idx // d0
    if NDIM > 1:
        xoff += (idx % d1) * s1
        idx = idx // d1
    if NDIM > 2:
        xoff += (idx % d2) * s2
        idx = idx // d2
    if NDIM > 3:
        xoff += (idx % d3) * s3
        idx = idx // d3
    if NDIM > 4:
        xoff += (idx % d4) * s4
        idx = idx // d4
    if NDIM > 5:
        xoff += (idx % d5) * s5
        idx = idx // d5
    if NDIM > 6:
        xoff += (idx % d6) * s6
        idx = idx // d6
    if NDIM > 7:
        xoff += (idx % d7) * s7
        idx = idx // d7
    p = tl.load(x_ptr + xoff, mask=mask, other=0.5)
    out = _ndtri_calc(p, IS64)
    tl.store(out_ptr + offs, out, mask=mask)


def _collapse_dims(shape, strides):
    """Merge adjacent dimensions that form one dense block.

    Dimensions (i, i+1) merge when stride[i] == stride[i+1] * size[i+1]; the
    merged dimension then advances by stride[i+1], NOT by stride[i] (an outer
    stride only equals the inner span, e.g. a [:, ::2] view merges to stride 2).
    """
    dims = []
    sts = []
    for d, s in zip(shape, strides):
        if d == 1:
            continue
        if dims and sts[-1] == s * d:
            dims[-1] *= d
            sts[-1] = s
        else:
            dims.append(d)
            sts.append(s)
    return dims, sts


def _launch_strided(x, out, numel, is64):
    dims, sts = _collapse_dims(x.shape, x.stride())
    if len(dims) > _MAXDIMS:
        # Rare: walk the outermost dimension with zero-copy views.
        for i in range(x.shape[0]):
            _launch_strided(
                x.select(0, i), out.select(0, i), out.select(0, i).numel(), is64
            )
        return
    if numel == 0:
        return
    ndim = len(dims)
    if ndim == 0:
        ndim = 1
        dims = [1]
        sts = [0]
    # Kernel consumes the innermost dimension first (logical row-major order).
    dims = dims[::-1] + [1] * (_MAXDIMS - len(dims))
    sts = sts[::-1] + [0] * (_MAXDIMS - len(sts))
    grid = (triton.cdiv(numel, _BLOCK),)
    _ndtri_strided[grid](
        x,
        out,
        numel,
        dims[0],
        dims[1],
        dims[2],
        dims[3],
        dims[4],
        dims[5],
        dims[6],
        dims[7],
        sts[0],
        sts[1],
        sts[2],
        sts[3],
        sts[4],
        sts[5],
        sts[6],
        sts[7],
        IS64=is64,
        NDIM=ndim,
        BLOCK=_BLOCK,
        num_warps=_NUM_WARPS,
    )


def special_ndtri(x, *args, **kwargs):
    logger.debug("GEMS_METAX SPECIAL_NDTRI")
    out = kwargs.pop("out", None)
    if out is None and args:
        out = args[0]
    if not isinstance(x, torch.Tensor):
        raise TypeError("special_ndtri expects a Tensor")
    if x.dtype not in (torch.float32, torch.float64):
        raise NotImplementedError("special_ndtri: unsupported dtype %s" % (x.dtype,))
    contig = x.is_contiguous()
    if out is None:
        if contig:
            out = torch.empty_like(x)
        else:
            out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    numel = out.numel()
    if numel == 0:
        return out
    is64 = x.dtype == torch.float64
    if contig:
        if numel >= _TUNE_MIN_NUMEL:
            dtag = 1 if is64 else 0
            nbuck = 1 if numel >= _TUNE_BIG_NUMEL else 0
            # Divisible by the largest candidate BLOCK, so every config is exact
            # and the unmasked load/store can never touch a tail element.
            nomask = (numel & 2047) == 0
            grid = lambda meta: (triton.cdiv(numel, meta["BLOCK"]),)
            _ndtri_flat_tuned[grid](
                x, out, numel, dtag, nbuck, _dev_tag(), is64, nomask
            )
        else:
            nomask = (numel & (_BLOCK - 1)) == 0
            grid = ((numel + (_BLOCK - 1)) // _BLOCK,)
            _ndtri_flat[grid](x, out, numel, is64, nomask, _BLOCK, num_warps=_NUM_WARPS)
    else:
        _launch_strided(x, out, numel, is64)
    return out
