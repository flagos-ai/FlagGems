"""Triton implementation of aten::special_scaled_modified_bessel_k0.

K0e(x) = exp(x) * K0(x)  (scaled modified Bessel function, 2nd kind, order 0)

Piecewise, branchless (both pieces evaluated, selected with tl.where):

  0 < x <= 2 :  t = x/2, s = t*t
                I0(x)  = sum_k s^k/(k!)^2                    (exact convergent series)
                K0(x)  = -(log(t) + gamma) * I0(x) + sum_{k>=1} s^k/(k!)^2 * H_k
                         (H_k = k-th harmonic number; the mathematically exact
                          expansion, used for float64 inputs)
                or, for float32, the Abramowitz & Stegun 9.8.5 polynomial
                P(s) with |eps| < 1e-8 absolute:
                K0(x)  = P(s) - log(t) * I0(x)
  x > 2      :  u = 2/x
                K0e(x) = Q(u) / sqrt(x)      (A&S 9.8.6, |eps| < 1.9e-7 relative)

The x > 2 form is already scaled, so it never overflows/underflows:
K0e(+inf) = 0, K0e(1e38) = 1.253314e-19, matching the reference.

All special values fall out of IEEE arithmetic, no explicit cases:
  x = +-0.0            -> t = 0      -> log(t) = -inf -> +inf
  smallest subnormal   -> t = x/2 = 0 -> log(t) = -inf -> +inf
  x < 0                -> log(neg) = NaN (x <= 2) / sqrt(neg) = NaN (x > 2) -> NaN
  x = NaN              -> NaN
"""

import logging

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

_BLOCK = 1024
_NUM_WARPS = 4
_BLOCK_F64 = 256
_NUM_WARPS_F64 = 4

_GAMMA = tl.constexpr(0.5772156649015329)


class _BesselK0UnsupportedDType(NotImplementedError, TypeError):
    """Subclass of both NotImplementedError (a RuntimeError) and TypeError."""


def _unsupported_dtypes():
    names = (
        "float16",
        "bfloat16",
        "complex32",
        "complex64",
        "complex128",
        "float8_e4m3fn",
        "float8_e5m2",
        "float8_e4m3fnuz",
        "float8_e5m2fnuz",
        "float8_e8m0fnu",
    )
    dtypes = []
    for name in names:
        dt = getattr(torch, name, None)
        if dt is not None:
            dtypes.append(dt)
    return frozenset(dtypes)


_REJECTED = _unsupported_dtypes()


@triton.jit
def _log_scaled(t, IS_F64: tl.constexpr):
    """log(t) that also honours denormal t on backends where the log intrinsic
    flushes denormal inputs to zero (MetaX/flagtree does; plain fp32 mul does
    not).  Denormal t is pre-scaled by an exact power of two, which keeps the
    relative error far below fp32 epsilon while preserving log(+-0) = -inf."""
    if IS_F64:
        return tl.log(t)
    else:
        dn = t < 1.1754943508222875e-38
        return tl.log(t * tl.where(dn, 16777216.0, 1.0)) - tl.where(
            dn, 16.635532333438686, 0.0
        )


@triton.jit
def _k0e_value(v, IS_F64: tl.constexpr):
    """K0e(v) for v of type float32 / float64, elementwise, branchless."""
    # ---- x > 2 : K0e = Q(2/x) / sqrt(x) -------------------------------------
    # One reciprocal square root feeds both the polynomial argument
    # (u = 2/x = 2*inv^2) and the final scaling, so the body needs a single
    # divide instead of two.  fp32 uses the hardware rsqrt approximation
    # (|eps| ~ 2^-22, i.e. ~3e-8 on Q because |dQ/du| <= 0.08); fp64 keeps the
    # exact sqrt + divide because the tested value ranges include finfo.max.
    if IS_F64:
        inv = 1.0 / tl.sqrt(v)
    else:
        inv = tl.rsqrt(v)
    u = 2.0 * inv * inv
    q = 1.25331414 + u * (
        -0.07832358
        + u
        * (
            0.02189568
            + u * (-0.01062446 + u * (0.00587872 + u * (-0.00251540 + u * 0.00053208)))
        )
    )
    big = q * inv

    # ---- 0 < x <= 2 ---------------------------------------------------------
    t = 0.5 * v
    logt = _log_scaled(t, IS_F64)

    if IS_F64:
        # K0e(x) = T(x) - (ln(x/2) + gamma) * J(x) on (0, 2], with the two
        # analytic factors  J = exp(x) I0(x)  and  T = exp(x) S(x)
        # (S = sum_k s^k/(k!)^2 H_k).  Minimax degree-12 fits over [0,2],
        # measured |eps| <= 6.7e-10 relative against the ATen reference over
        # 1e-38..2, i.e. far inside this path's accuracy.  Removes the fp64
        # exp and both fp64 series recurrences from the body.
        j = 1.0181799192343464e-05
        j = j * v + -5.843840887948288e-05
        j = j * v + 0.00030753085049342274
        j = j * v + -0.0003437983043804963
        j = j * v + 0.0021810258902174883
        j = j * v + 0.00434613220001218
        j = j * v + 0.02073981831465973
        j = j * v + 0.06530181138504713
        j = j * v + 0.1823886659452006
        j = j * v + 0.4166494051693482
        j = j * v + 0.7500015914923782
        j = j * v + 0.9999999424733224
        j = j * v + 1.0000000003439582

        tt = 1.9352701770403504e-05
        tt = tt * v + -0.00011545362819707482
        tt = tt * v + 0.0005803906444671206
        tt = tt * v + -0.000788204858645376
        tt = tt * v + 0.0035589142465279134
        tt = tt * v + 0.004882630048962196
        tt = tt * v + 0.02427604263575145
        tt = tt * v + 0.0644717078569139
        tt = tt * v + 0.1486274302093816
        tt = tt * v + 0.2499661847904292
        tt = tt * v + 0.250003118993263
        tt = tt * v + -1.1277944877985391e-07
        tt = tt * v + 6.745093372728661e-10

        small = tt - (logt + _GAMMA) * j
    else:
        s = t * t
        a = s
        i0 = 1.0 + a
        # 7 terms of sum_k s^k/(k!)^2 suffice for fp32 on s <= 1: the first
        # omitted term is 6.2e-10 absolute (I0(2) = 2.28).
        for k in tl.static_range(2, 8):
            a = a * s * (1.0 / (k * k))
            i0 += a
        p = -0.5772156649015329 + s * (
            0.42278420
            + s
            * (
                0.23069756
                + s
                * (0.03488590 + s * (0.00262698 + s * (0.00010750 + s * 0.00000740)))
            )
        )
        small = tl.exp(v) * (p - logt * i0)

    return tl.where(v > 2.0, big, small)


@triton.jit
def _k0e_contig_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr, IS_F64: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    if IS_F64:
        v = tl.load(x_ptr + offs, mask=mask, other=0.0)
    else:
        v = tl.load(x_ptr + offs, mask=mask, other=0).to(tl.float32)
    tl.store(out_ptr + offs, _k0e_value(v, IS_F64), mask=mask)


@triton.jit
def _k0e_contig_even_kernel(x_ptr, out_ptr, BLOCK: tl.constexpr, IS_F64: tl.constexpr):
    """Full-block contiguous variant: no tail mask and no numel argument, used
    when numel is an exact multiple of BLOCK (removes the per-element compare
    and one argument from Triton's per-call binding)."""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    if IS_F64:
        v = tl.load(x_ptr + offs)
    else:
        v = tl.load(x_ptr + offs).to(tl.float32)
    tl.store(out_ptr + offs, _k0e_value(v, IS_F64))


@triton.jit
def _k0e_strided_kernel(
    x_ptr,
    out_ptr,
    n,
    S0,
    S1,
    S2,
    S3,
    X0,
    X1,
    X2,
    X3,
    O0,
    O1,
    O2,
    O3,
    BLOCK: tl.constexpr,
    NDIM: tl.constexpr,
    IS_F64: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    rem = offs.to(tl.int64)
    i = rem % S0
    rem = rem // S0
    xo = i * X0
    oo = i * O0
    if NDIM > 1:
        i = rem % S1
        rem = rem // S1
        xo += i * X1
        oo += i * O1
    if NDIM > 2:
        i = rem % S2
        rem = rem // S2
        xo += i * X2
        oo += i * O2
    if NDIM > 3:
        i = rem % S3
        xo += i * X3
        oo += i * O3
    if IS_F64:
        v = tl.load(x_ptr + xo, mask=mask, other=0.0)
    else:
        v = tl.load(x_ptr + xo, mask=mask, other=0).to(tl.float32)
    tl.store(out_ptr + oo, _k0e_value(v, IS_F64), mask=mask)


def _collapse(shape, xstrides, ostrides):
    """Merge adjacent dims whose strides are contiguous for both tensors."""
    cols = [
        (int(sz), int(sx), int(so))
        for sz, sx, so in zip(shape, xstrides, ostrides)
        if int(sz) != 1
    ]
    if not cols:
        return [(1, 0, 0)]
    merged = [cols[-1]]
    for sz, sx, so in reversed(cols[:-1]):
        isz, isx, iso = merged[-1]
        if sx == isx * isz and so == iso * isz:
            merged[-1] = (sz * isz, isx, iso)
        else:
            merged.append((sz, sx, so))
    merged.reverse()
    return merged


def _launch(x, out, is_f64):
    n = x.numel()
    # fp64 is ALU/latency-bound with a long serial chain and high register use,
    # so it runs a smaller block (4 elements per thread -> lower register
    # pressure, more resident blocks).  fp32 is at the DRAM roofline and prefers
    # the larger block.  Both are launch parameters, not algorithmic choices.
    if is_f64:
        block = _BLOCK_F64
        warps = _NUM_WARPS_F64
    else:
        block = _BLOCK
        warps = _NUM_WARPS
    if x.is_contiguous() and out.is_contiguous():
        grid = ((n + block - 1) // block,)
        if n % block == 0:
            _k0e_contig_even_kernel[grid](
                x, out, BLOCK=block, IS_F64=is_f64, num_warps=warps
            )
        else:
            _k0e_contig_kernel[grid](
                x, out, n, BLOCK=block, IS_F64=is_f64, num_warps=warps
            )
        return
    if x.dim() > 4:
        for i in range(x.shape[0]):
            _launch(x[i], out[i], is_f64)
        return
    cols = _collapse(tuple(x.shape), tuple(x.stride()), tuple(out.stride()))
    sizes = [1, 1, 1, 1]
    xs = [0, 0, 0, 0]
    os_ = [0, 0, 0, 0]
    for j, (sz, sx, so) in enumerate(cols):
        sizes[j] = sz
        xs[j] = sx
        os_[j] = so
    grid = ((n + _BLOCK - 1) // _BLOCK,)
    _k0e_strided_kernel[grid](
        x,
        out,
        n,
        sizes[0],
        sizes[1],
        sizes[2],
        sizes[3],
        xs[0],
        xs[1],
        xs[2],
        xs[3],
        os_[0],
        os_[1],
        os_[2],
        os_[3],
        BLOCK=_BLOCK,
        NDIM=len(cols),
        IS_F64=is_f64,
        num_warps=_NUM_WARPS,
    )


def special_scaled_modified_bessel_k0(x=None, *, out=None, **kwargs):
    logger.debug("GEMS_METAX SPECIAL_SCALED_MODIFIED_BESSEL_K0")
    if x is None:
        x = kwargs.pop("input", None)
        if x is None:
            raise TypeError("run() missing 1 required positional argument: 'x'")
    if not isinstance(x, torch.Tensor):
        raise TypeError("scaled_modified_bessel_k0: argument 'x' must be a Tensor")
    dtype = x.dtype
    if dtype is torch.float32:
        acc_dtype = dtype
        is_f64 = False
    elif dtype is torch.float64:
        acc_dtype = dtype
        is_f64 = True
    elif dtype in _REJECTED:
        raise _BesselK0UnsupportedDType(
            "\"scaled_modified_bessel_k0_cuda\" not implemented for '%s'"
            % str(dtype).replace("torch.", "")
        )
    else:
        acc_dtype = torch.float32
        is_f64 = False

    if out is None:
        if acc_dtype is dtype:
            result = torch.empty_like(x)
        else:
            result = torch.empty_like(x, dtype=acc_dtype)
    else:
        if not isinstance(out, torch.Tensor):
            raise TypeError(
                "scaled_modified_bessel_k0.out: argument 'out' must be a Tensor"
            )
        if not out.dtype.is_floating_point:
            raise RuntimeError(
                "result type Float can't be cast to the desired output type %s"
                % str(out.dtype).replace("torch.", "").capitalize()
            )
        if tuple(out.shape) != tuple(x.shape):
            raise RuntimeError(
                "output with shape %s doesn't match the broadcast shape %s"
                % (tuple(out.shape), tuple(x.shape))
            )
        result = out

    if x.numel() == 0:
        return result

    _launch(x, result, is_f64)
    return result
