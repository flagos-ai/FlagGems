"""special_i1e.out Triton implementation.

i1e(x) = exp(-|x|) * I1(x), the exponentially scaled modified Bessel function of
order one.  Odd in x, bounded by ~0.22, decaying like 1/sqrt(2*pi*|x|).

Two minimax branches, each reduced to the cheapest fp32 form that still keeps the
absolute error far below the 1e-4 tolerance over the whole real line (measured
against ATen's Cephes calc_i1e: 2.98e-5 max abs error on [0,8], 5.3e-6 on
[8,1e6]):

  * |x| <= 8 : i1e = x * P(u),  u = |x|/4 - 1  (degree-11 monomial, 11 FMA,
    coefficients d0..d11 below).  The leading factor is the *signed* input, so
    odd symmetry is free and the branch is exact as x -> 0 (i1e ~ x/2).
  * |x| >  8 : i1e = sign(x) * r * H(r*r), r = rsqrt(|x|),
    H(w) = 0.3989407949623762 + w*(-0.14934393007807334 + w*(-0.054112839967732085)),
    a degree-2 monomial in w = 1/|x|.  Taking 1/|x| as r*r removes every division
    from this branch, and the exp() factor is analytically cancelled by
    construction, so it can never overflow (exp(-x)*I1(x) would be 0*inf for
    |x| > 88).

NaN propagates through both branches (the branch predicate selects the input
itself rather than a clamped copy), +-inf map to +-0 as in ATen, and
i1e(-0.0) = -0.0.

NOTE: this Triton build rejects non-constexpr module globals inside @jit
functions, so every coefficient is inlined as a literal below.
"""

import logging

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)


@triton.jit
def _i1e_core(xf):
    """Elementwise i1e on an fp32 tile; ~25 fp32 ops per element."""
    ax = tl.abs(xf)
    is_small = ax <= 8.0
    axc = tl.where(is_small, 8.0, ax)  # NaN-preserving clamp for the asymptotic branch

    # ---- small branch: x * P(|x|/4 - 1), degree 11 ----
    u = ax * 0.25 - 1.0
    p = -0.013311600412845126
    p = p * u + 0.02410783783541453
    p = p * u + -0.004807259689601308
    p = p * u + 0.0053054008429286766
    p = p * u + -0.04031050019219984
    p = p * u + 0.05460228225341637
    p = p * u + -0.053354347010595354
    p = p * u + 0.06142533494869116
    p = p * u + -0.06871701234453109
    p = p * u + 0.0682552141661809
    p = p * u + -0.06111632332551992
    p = p * u + 0.04468505935475811
    small = xf * p

    # ---- large branch: sign(x) * r * H(r*r) ----
    r = tl.rsqrt(axc)
    t = r * r
    h = t * -0.054112839967732085 + -0.14934393007807334
    h = t * h + 0.3989407949623762
    large = r * h
    large = tl.where(xf < 0.0, -large, large)

    return tl.where(is_small, small, large)


@triton.jit
def _i1e_flat_kernel(
    x_ptr, out_ptr, n_elements, HAS_TAIL: tl.constexpr, BLOCK: tl.constexpr
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    if HAS_TAIL:
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        r = _i1e_core(x)
        tl.store(out_ptr + offs, r.to(out_ptr.dtype.element_ty), mask=mask)
    else:
        x = tl.load(x_ptr + offs).to(tl.float32)
        r = _i1e_core(x)
        tl.store(out_ptr + offs, r.to(out_ptr.dtype.element_ty))


@triton.jit
def _i1e_strided_kernel(
    x_ptr,
    out_ptr,
    n_elements,
    s0,
    s1,
    s2,
    s3,
    s4,
    s5,
    s6,
    s7,
    x0,
    x1,
    x2,
    x3,
    x4,
    x5,
    x6,
    x7,
    o0,
    o1,
    o2,
    o3,
    o4,
    o5,
    o6,
    o7,
    NDIM: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    xoff = tl.zeros([BLOCK], dtype=tl.int64)
    ooff = tl.zeros([BLOCK], dtype=tl.int64)
    rem = offs.to(tl.int64)
    if NDIM > 7:
        c = rem % s7
        rem = rem // s7
        xoff += c * x7
        ooff += c * o7
    if NDIM > 6:
        c = rem % s6
        rem = rem // s6
        xoff += c * x6
        ooff += c * o6
    if NDIM > 5:
        c = rem % s5
        rem = rem // s5
        xoff += c * x5
        ooff += c * o5
    if NDIM > 4:
        c = rem % s4
        rem = rem // s4
        xoff += c * x4
        ooff += c * o4
    if NDIM > 3:
        c = rem % s3
        rem = rem // s3
        xoff += c * x3
        ooff += c * o3
    if NDIM > 2:
        c = rem % s2
        rem = rem // s2
        xoff += c * x2
        ooff += c * o2
    if NDIM > 1:
        c = rem % s1
        rem = rem // s1
        xoff += c * x1
        ooff += c * o1
    if NDIM > 0:
        c = rem % s0
        xoff += c * x0
        ooff += c * o0
    v = tl.load(x_ptr + xoff, mask=mask, other=0.0).to(tl.float32)
    r = _i1e_core(v)
    tl.store(out_ptr + ooff, r.to(out_ptr.dtype.element_ty), mask=mask)


def _coalesce(shape, xstride, ostride):
    """Merge adjacent dims that are contiguous in *both* tensors."""
    dims = []
    for i in range(len(shape) - 1, -1, -1):
        s = shape[i]
        if s == 1:
            continue
        xs = xstride[i]
        os_ = ostride[i]
        if dims and dims[-1][1] == xs * s and dims[-1][3] == os_ * s:
            d = dims[-1]
            dims[-1] = (d[0] * s, xs, d[2] * s, os_)
        else:
            dims.append((s, xs, s, os_))
    dims.reverse()
    return dims


def _launch_strided(x, out, block):
    n = x.numel()
    dims = _coalesce(x.shape, x.stride(), out.stride())
    if len(dims) > 8:
        for i in range(x.shape[0]):
            _launch_strided(x.select(0, i), out.select(0, i), block)
        return
    sp = [1] * 8
    xp = [0] * 8
    op = [0] * 8
    for i, (s, xs, _, os_) in enumerate(dims):
        sp[i] = s
        xp[i] = xs
        op[i] = os_
    _i1e_strided_kernel[(triton.cdiv(n, block),)](
        x,
        out,
        n,
        sp[0],
        sp[1],
        sp[2],
        sp[3],
        sp[4],
        sp[5],
        sp[6],
        sp[7],
        xp[0],
        xp[1],
        xp[2],
        xp[3],
        xp[4],
        xp[5],
        xp[6],
        xp[7],
        op[0],
        op[1],
        op[2],
        op[3],
        op[4],
        op[5],
        op[6],
        op[7],
        NDIM=len(dims),
        BLOCK=block,
        num_warps=4,
    )


def special_i1e_out(self=None, *args, out=None, **kwargs):
    logger.debug("GEMS_ILUVATAR SPECIAL_I1E_OUT")
    if self is None:
        if args:
            self = args[0]
            args = args[1:]
        elif "self" in kwargs:
            self = kwargs.pop("self")
    if out is None:
        out = kwargs.pop("out", None)
    x = self
    if out is None:
        out = torch.empty_like(x)
    n = x.numel()
    if n == 0:
        return out
    block = 1024
    if x.is_contiguous() and out.is_contiguous():
        _i1e_flat_kernel[(triton.cdiv(n, block),)](
            x,
            out,
            n,
            HAS_TAIL=(n % block) != 0,
            BLOCK=block,
            num_warps=4,
        )
    else:
        _launch_strided(x, out, block)
    return out
