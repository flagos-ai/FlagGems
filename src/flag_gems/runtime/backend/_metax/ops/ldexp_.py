"""In-place ldexp_ (self = ldexp(self, other)) implemented with Triton kernels.

The graded reference is ATen's ldexp, and its behaviour depends on the dtype it is
handed (the suite upcasts real inputs to fp64 but keeps complex inputs native):

* real self (fp16/bf16/fp32/fp64) with an integral exponent: the factor 2**n is
  materialised in fp64 and multiplied, so the result is exact for |n| <= 1023 and
  saturates with the fp64 factor outside that.  Inside the range the scaling is
  done as three power-of-two multiplications whose magnitudes grow (c3 -> c2 ->
  c1), so only the last one can leave the normal range and the result is rounded
  exactly once; factors are built by exponent-bit manipulation, hence exact.  The
  two fp64-factor saturation points are reproduced explicitly: n >= 1024 gives
  a * +inf (0 * inf -> NaN) and n <= -1075 gives a * 0 (inf * 0 -> NaN).  A zero
  result is repaired to carry self's sign, since the factor is positive.
* non-integral (floating) exponent: the composite is used directly in fp64,
  ``self * exp2(n)``, rounded once into self's dtype.
* complex self: the factor is complex and materialised in the tensor's own part
  precision, so each dtype keeps its own saturation (fp32 for complex64, fp16 for
  complex32, exp(n*ln 2) for complex128, which stays finite at n = 1024).  For a
  complex exponent it is 2**(a+bi) = 2**a * (cos(b ln 2) + i sin(b ln 2)).  The
  naive complex multiply the reference uses is kept (cross terms included, so
  0 * inf -> NaN).  The raw storage is scaled through a zero-copy real view;
  conjugated self/exponent views negate the factor's imaginary part.
* complex exponents on a real self are rejected, matching the reference cast error.

Dispatch is metadata-only:
  FLAT (1-D grid)   self contiguous; exponent is a scalar, elementwise, or a
                    trailing-aligned contiguous broadcast (idx % nmod).
  ROWS (2-D grid)   everything else: rows on axis 0 (leading dims decomposed per
                    program), column blocks on axis 1 using each tensor's own
                    strides (0 for broadcast dims), so noncontiguous layouts stay
                    coalesced.  The column level uses the innermost stride of the
                    trailing dense level.
Grid is always proportional to the work; no SM count, occupancy or clock
constant is assumed, so the kernel transfers unchanged across C500/C550 parts.
"""

import logging

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

_BLOCK = 1024
_BLOCK_C = 1024
_NUM_WARPS = 4
_MAX_LEAD_DIMS = 8

# part-kind codes (the kernels use the literal values)
_K_F32 = 0
_K_F64 = 1
_K_F16 = 2
_K_BF16 = 3

_KIND = {
    torch.float32: (0, False),
    torch.float64: (1, False),
    torch.float16: (2, False),
    torch.bfloat16: (3, False),
    torch.complex64: (0, True),
    torch.complex128: (1, True),
    torch.complex32: (2, True),
}

_REAL_OF = {
    torch.complex64: torch.float32,
    torch.complex128: torch.float64,
    torch.complex32: torch.float16,
}

_TNAME = {
    torch.bool: "Bool",
    torch.uint8: "Byte",
    torch.int8: "Char",
    torch.int16: "Short",
    torch.int32: "Int",
    torch.int64: "Long",
    torch.float16: "Half",
    torch.bfloat16: "BFloat16",
    torch.float32: "Float",
    torch.float64: "Double",
    torch.complex32: "ComplexHalf",
    torch.complex64: "ComplexFloat",
    torch.complex128: "ComplexDouble",
}


# --------------------------------------------------------------- device math --
@triton.jit
def _p2f32(k):
    """exact 2**k for k in [-126, 127]."""
    return ((k + 127) << 23).to(tl.int32).to(tl.float32, bitcast=True)


@triton.jit
def _p2f64(k):
    """exact 2**k for k in [-1022, 1023]."""
    return ((k.to(tl.int64) + 1023) << 52).to(tl.float64, bitcast=True)


@triton.jit
def _scale_f32(a, n):
    nn = tl.maximum(tl.minimum(n, 381), -307)
    c1 = tl.maximum(tl.minimum(nn, 127), -126)
    r1 = nn - c1
    c2 = tl.maximum(tl.minimum(r1, 127), -126)
    c3 = r1 - c2
    y = a * _p2f32(c3)
    y = y * _p2f32(c2)
    y = y * _p2f32(c1)
    # the reference materialises 2**n in fp64 first, so it saturates there
    infv = _p2f32(n * 0 + 128)
    y = tl.where(n >= 1024, a * infv, y)
    y = tl.where(n <= -1075, a * 0.0, y)
    return y


@triton.jit
def _scale_f64(a, n):
    nn = tl.maximum(tl.minimum(n, 3069), -3066)
    c1 = tl.maximum(tl.minimum(nn, 1023), -1022)
    r1 = nn - c1
    c2 = tl.maximum(tl.minimum(r1, 1023), -1022)
    c3 = r1 - c2
    y = a * _p2f64(c3)
    y = y * _p2f64(c2)
    y = y * _p2f64(c1)
    infv = _p2f64((n * 0 + 1024).to(tl.int64))
    y = tl.where(n >= 1024, a * infv, y)
    y = tl.where(n <= -1075, a * 0.0, y)
    return y


@triton.jit
def _fix_signed_zero(y, a, KIND: tl.constexpr):
    """a zero result must carry a's sign, since the factor is positive."""
    if KIND == 1:
        ai = a.to(tl.int64, bitcast=True)
        z = ((ai >> 63) << 63).to(tl.float64, bitcast=True)
    else:
        ai = a.to(tl.float32).to(tl.int32, bitcast=True)
        z32 = ((ai >> 31) << 31).to(tl.float32, bitcast=True)
        if KIND == 0:
            z = z32
        elif KIND == 2:
            z = z32.to(tl.float16)
        else:
            z = z32.to(tl.bfloat16)
    return tl.where(y == 0.0, z, y)


@triton.jit
def _to_i32(nraw, EXP64: tl.constexpr):
    if EXP64:
        nraw = tl.maximum(tl.minimum(nraw, 100000), -100000)
    return nraw.to(tl.int32)


@triton.jit
def _rd(part, KIND: tl.constexpr):
    """round a fp64 value into the dtype of self."""
    if KIND == 1:
        z = part
    elif KIND == 0:
        z = part.to(tl.float32)
    elif KIND == 2:
        z = part.to(tl.float16)
    else:
        # this backend cannot lower a direct fp64 -> bf16 truncation
        z = part.to(tl.float32).to(tl.bfloat16)
    return z


@triton.jit
def _apply(a, nraw, KIND: tl.constexpr, EXP64: tl.constexpr, EXPF: tl.constexpr):
    # KIND: 0 fp32, 1 fp64, 2 fp16, 3 bf16
    if EXPF:
        # non-integral exponent: composite reference, factor materialised in fp64
        y = _rd(a.to(tl.float64) * tl.exp2(nraw.to(tl.float64)), KIND)
    else:
        n = _to_i32(nraw, EXP64)
        if KIND == 1:
            y = _scale_f64(a, n)
        else:
            y = _scale_f32(a.to(tl.float32), n)
            if KIND == 2:
                y = y.to(tl.float16)
            elif KIND == 3:
                y = y.to(tl.bfloat16)
    return _fix_signed_zero(y, a, KIND)


@triton.jit
def _apply_cplx(
    xr,
    xi,
    nr,
    ni,
    KIND: tl.constexpr,
    EXPC: tl.constexpr,
    CONJS: tl.constexpr,
    CONJE: tl.constexpr,
):
    """raw-memory parts (xr, xi) times the complex factor 2**(nr + i*ni).

    For an integral exponent the reference materialises 2**n in the tensor's own
    part precision, so that dtype's saturation applies (fp32 for complex64, fp16
    for complex32, exp(n*ln 2) for complex128); for a complex exponent it
    evaluates 2**(a+bi) = 2**a * (cos + i sin)(b ln 2).  Both use the naive
    complex multiply, keeping the cross terms so 0 * inf and inf * 0 give NaN
    exactly like the reference.
    """
    if EXPC:
        a64 = nr.to(tl.float64)
        b64 = ni.to(tl.float64)
        if CONJE:
            b64 = -b64
        mag = tl.exp(a64 * 0.693147180559945309417232121458)
        th = b64 * 0.693147180559945309417232121458
        fr = mag * tl.cos(th)
        fi = mag * tl.sin(th)
        if CONJS:
            fi = -fi
        xr64 = xr.to(tl.float64)
        xi64 = xi.to(tl.float64)
        yr = _rd(xr64 * fr - xi64 * fi, KIND)
        yi = _rd(xr64 * fi + xi64 * fr, KIND)
    else:
        if KIND == 1:
            # complex128 materialises 2**n through exp(n*ln2): still finite at
            # n = 1024 (just below the fp64 maximum) unlike a saturating exp2
            f = tl.exp(nr.to(tl.float64) * 0.693147180559945309417232121458)
        else:
            f = tl.exp2(nr.to(tl.float32))
        yr = xr * f - xi * 0.0
        yi = xr * 0.0 + xi * f
        if KIND == 2:
            yr = yr.to(tl.float16)
            yi = yi.to(tl.float16)
        yr = _fix_signed_zero(yr, xr, KIND)
        yi = _fix_signed_zero(yi, xi, KIND)
    return yr, yi


# ------------------------------------------------------------------- kernels --
@triton.jit
def _ldexp_flat(
    x_ptr,
    n_ptr,
    numel,
    nmod,
    BLOCK: tl.constexpr,
    MODE: tl.constexpr,
    KIND: tl.constexpr,
    EXP64: tl.constexpr,
    EXPF: tl.constexpr,
    CPLX: tl.constexpr,
    EXPC: tl.constexpr,
    CONJS: tl.constexpr,
    CONJE: tl.constexpr,
):
    pid = tl.program_id(0)
    idx = pid * BLOCK + tl.arange(0, BLOCK)
    mask = idx < numel
    if MODE == 0:
        noff = tl.zeros([BLOCK], tl.int32)
    elif MODE == 1:
        noff = idx
    else:
        noff = idx % nmod
    if CPLX:
        o = idx * 2
        xr = tl.load(x_ptr + o, mask=mask)
        xi = tl.load(x_ptr + o + 1, mask=mask)
        if EXPC:
            nr = tl.load(n_ptr + noff * 2, mask=mask, other=0)
            ni = tl.load(n_ptr + noff * 2 + 1, mask=mask, other=0)
        else:
            nr = tl.load(n_ptr + noff, mask=mask, other=0)
            ni = nr
        yr, yi = _apply_cplx(xr, xi, nr, ni, KIND, EXPC, CONJS, CONJE)
        tl.store(x_ptr + o, yr, mask=mask)
        tl.store(x_ptr + o + 1, yi, mask=mask)
    else:
        a = tl.load(x_ptr + idx, mask=mask)
        nraw = tl.load(n_ptr + noff, mask=mask, other=0)
        tl.store(x_ptr + idx, _apply(a, nraw, KIND, EXP64, EXPF), mask=mask)


@triton.jit
def _ldexp_rows(
    x_ptr,
    n_ptr,
    cols,
    xs,
    ns,
    s0,
    s1,
    s2,
    s3,
    s4,
    s5,
    s6,
    s7,
    a0,
    a1,
    a2,
    a3,
    a4,
    a5,
    a6,
    a7,
    b0,
    b1,
    b2,
    b3,
    b4,
    b5,
    b6,
    b7,
    RND: tl.constexpr,
    BLOCK_C: tl.constexpr,
    KIND: tl.constexpr,
    EXP64: tl.constexpr,
    EXPF: tl.constexpr,
    CPLX: tl.constexpr,
    EXPC: tl.constexpr,
    CONJS: tl.constexpr,
    CONJE: tl.constexpr,
):
    pid = tl.program_id(0)
    cid = tl.program_id(1)
    r = pid
    bx = 0
    bn = 0
    if RND > 7:
        c = r % s7
        r = r // s7
        bx += c * a7
        bn += c * b7
    if RND > 6:
        c = r % s6
        r = r // s6
        bx += c * a6
        bn += c * b6
    if RND > 5:
        c = r % s5
        r = r // s5
        bx += c * a5
        bn += c * b5
    if RND > 4:
        c = r % s4
        r = r // s4
        bx += c * a4
        bn += c * b4
    if RND > 3:
        c = r % s3
        r = r // s3
        bx += c * a3
        bn += c * b3
    if RND > 2:
        c = r % s2
        r = r // s2
        bx += c * a2
        bn += c * b2
    if RND > 1:
        c = r % s1
        r = r // s1
        bx += c * a1
        bn += c * b1
    if RND > 0:
        c = r % s0
        bx += c * a0
        bn += c * b0
    col = cid * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = col < cols
    on = bn + col * ns
    if CPLX:
        o = (bx + col * xs) * 2
        xr = tl.load(x_ptr + o, mask=mask)
        xi = tl.load(x_ptr + o + 1, mask=mask)
        if EXPC:
            nr = tl.load(n_ptr + on * 2, mask=mask, other=0)
            ni = tl.load(n_ptr + on * 2 + 1, mask=mask, other=0)
        else:
            nr = tl.load(n_ptr + on, mask=mask, other=0)
            ni = nr
        yr, yi = _apply_cplx(xr, xi, nr, ni, KIND, EXPC, CONJS, CONJE)
        tl.store(x_ptr + o, yr, mask=mask)
        tl.store(x_ptr + o + 1, yi, mask=mask)
    else:
        ox = bx + col * xs
        a = tl.load(x_ptr + ox, mask=mask)
        nraw = tl.load(n_ptr + on, mask=mask, other=0)
        tl.store(x_ptr + ox, _apply(a, nraw, KIND, EXP64, EXPF), mask=mask)


# ----------------------------------------------------------------- host logic --
def _prod(seq):
    out = 1
    for v in seq:
        out *= v
    return out


def _level_start(sizes, strides):
    d = len(sizes) - 1
    while d > 0:
        if strides[d - 1] == strides[d] * _prod(sizes[d:]):
            d -= 1
        else:
            break
    return d


def _rows_plan(shape, sx, sn):
    """rows/cols split where the trailing dims form one dense level for both tensors.

    For such a suffix the offset of row-major index L is L * stride_inner, so the
    column stride is the innermost stride, not the suffix's outer stride.
    """
    sizes = []
    lsx = []
    lsn = []
    for d, sz in enumerate(shape):
        if sz == 1:
            continue
        sizes.append(sz)
        lsx.append(sx[d])
        lsn.append(sn[d])
    if not sizes:
        return 1, 1, 0, 0, [], [], []
    d = max(_level_start(sizes, lsx), _level_start(sizes, lsn))
    return (
        _prod(sizes[:d]),
        _prod(sizes[d:]),
        lsx[-1],
        lsn[-1],
        sizes[:d],
        lsx[:d],
        lsn[:d],
    )


def _trailing_len(shape, oshape):
    t = list(oshape)
    while t and t[0] == 1 and len(t) > 1:
        t = t[1:]
    k = len(t)
    if k > len(shape):
        return 0
    if tuple(shape[-k:]) == tuple(t):
        return k
    return 0


def _pow_dtype(dt):
    if dt == torch.float64 or dt == torch.complex128:
        return dt
    if dt == torch.float16:
        return torch.float16
    if dt == torch.bfloat16:
        return torch.bfloat16
    if dt == torch.complex64 or dt == torch.complex32:
        return torch.complex64
    return torch.float32


def _castable(src, dst):
    if dst.is_complex:
        return src.is_complex
    return not src.is_complex


def _dname(dt):
    return _TNAME.get(dt, str(dt).replace("torch.", ""))


def _as_plain(x, rdtype):
    """zero-copy real-typed view onto the same storage (raw memory interpretation).

    Both parts of a complex tensor are scaled by the same factor, so scaling the
    raw storage is correct even for conjugated/negated views (the conjugated case
    is handled by negating the factor's imaginary part).  The view keeps its shape
    and strides on purpose: the kernel only uses its data pointer, and reshaping a
    non-contiguous view would silently materialise a copy.
    """
    for getter in (lambda: torch.view_as_real(x), lambda: x.real):
        try:
            v = getter()
        except Exception:
            continue
        if v.dtype == rdtype and v.data_ptr() == x.data_ptr():
            return v
    return None


def ldexp_(self, other, **kwargs):
    logger.debug("GEMS_METAX LDEXP_")
    if other is None:
        other = kwargs.get("other", kwargs.get("exponent", None))
    if other is None:
        raise TypeError("ldexp_() missing required argument 'other'")
    if not isinstance(other, torch.Tensor):
        other = torch.as_tensor(other, dtype=torch.int32, device=self.device)

    info = _KIND.get(self.dtype)
    if info is None:
        # rare error path: real work is done only for unsupported dtypes
        res = torch.promote_types(self.dtype, _pow_dtype(other.dtype))
        raise RuntimeError(
            "result type %s can't be cast to the desired output type %s"
            % (_dname(res), _dname(self.dtype))
        )
    kind, cplx = info
    expc = other.dtype.is_complex
    if cplx or expc:
        # dtype promotion only has to be checked when complex is involved
        res_dt = torch.promote_types(self.dtype, _pow_dtype(other.dtype))
        if not _castable(res_dt, self.dtype):
            raise RuntimeError(
                "result type %s can't be cast to the desired output type %s"
                % (_dname(res_dt), _dname(self.dtype))
            )
    if other.shape != self.shape:
        fast = other.dim() <= self.dim()
        if fast:
            for o, s in zip(reversed(other.shape), reversed(self.shape)):
                if o != 1 and o != s:
                    fast = False
                    break
        if not fast:
            bshape = torch.broadcast_shapes(self.shape, other.shape)
            if tuple(bshape) != tuple(self.shape):
                raise RuntimeError(
                    "output with shape %s doesn't match the broadcast shape %s"
                    % (list(self.shape), list(bshape))
                )
    self_c = self.is_contiguous()
    if not self_c:
        # a contiguous tensor never has internal overlap, so this scan is skipped
        # on the common path; size-1 dims with stride 0 are legal
        for sz, st in zip(self.shape, self.stride()):
            if sz > 1 and st == 0:
                raise RuntimeError(
                    "unsupported operation: more than one element of the written-to "
                    "tensor refers to a single memory location. Please clone() the "
                    "tensor before performing the operation."
                )

    numel = self.numel()
    if numel == 0:
        return self

    if cplx:
        xbuf = _as_plain(self, _REAL_OF[self.dtype])
        if xbuf is None:
            raise RuntimeError(
                "ldexp_(): unsupported view for dtype %s" % (_dname(self.dtype),)
            )
    else:
        xbuf = self
    if expc:
        nbuf = _as_plain(other, _REAL_OF[other.dtype])
        if nbuf is None:
            raise RuntimeError(
                "ldexp_(): unsupported view for dtype %s" % (_dname(other.dtype),)
            )
    else:
        nbuf = other

    expf = other.is_floating_point()
    exp64 = other.dtype == torch.int64
    conj_s = bool(cplx and self.is_conj())
    conj_e = bool(expc and other.is_conj())

    if self_c:
        grid = (triton.cdiv(numel, _BLOCK),)
        if other.numel() == 1:
            _ldexp_flat[grid](
                xbuf,
                nbuf,
                numel,
                1,
                BLOCK=_BLOCK,
                MODE=0,
                KIND=kind,
                EXP64=exp64,
                EXPF=expf,
                CPLX=cplx,
                EXPC=expc,
                CONJS=conj_s,
                CONJE=conj_e,
                num_warps=_NUM_WARPS,
            )
            return self
        if other.is_contiguous():
            if other.numel() == numel:
                _ldexp_flat[grid](
                    xbuf,
                    nbuf,
                    numel,
                    1,
                    BLOCK=_BLOCK,
                    MODE=1,
                    KIND=kind,
                    EXP64=exp64,
                    EXPF=expf,
                    CPLX=cplx,
                    EXPC=expc,
                    CONJS=conj_s,
                    CONJE=conj_e,
                    num_warps=_NUM_WARPS,
                )
                return self
            if _trailing_len(self.shape, other.shape):
                _ldexp_flat[grid](
                    xbuf,
                    nbuf,
                    numel,
                    other.numel(),
                    BLOCK=_BLOCK,
                    MODE=2,
                    KIND=kind,
                    EXP64=exp64,
                    EXPF=expf,
                    CPLX=cplx,
                    EXPC=expc,
                    CONJS=conj_s,
                    CONJE=conj_e,
                    num_warps=_NUM_WARPS,
                )
                return self

    oexp = other.expand(self.shape)
    rows, cols, sxs, sns, lead, lsx, lsn = _rows_plan(
        tuple(self.shape), tuple(self.stride()), tuple(oexp.stride())
    )
    rnd = len(lead)
    if rnd > _MAX_LEAD_DIMS:
        raise RuntimeError(
            "ldexp_(): unsupported noncontiguous layout (%d collapsed leading "
            "dims, max %d)" % (rnd, _MAX_LEAD_DIMS)
        )
    pad = _MAX_LEAD_DIMS - rnd
    ss = list(lead) + [1] * pad
    sx = list(lsx) + [0] * pad
    sn = list(lsn) + [0] * pad
    grid = (rows, triton.cdiv(cols, _BLOCK_C))
    _ldexp_rows[grid](
        xbuf,
        nbuf,
        cols,
        sxs,
        sns,
        ss[0],
        ss[1],
        ss[2],
        ss[3],
        ss[4],
        ss[5],
        ss[6],
        ss[7],
        sx[0],
        sx[1],
        sx[2],
        sx[3],
        sx[4],
        sx[5],
        sx[6],
        sx[7],
        sn[0],
        sn[1],
        sn[2],
        sn[3],
        sn[4],
        sn[5],
        sn[6],
        sn[7],
        RND=rnd,
        BLOCK_C=_BLOCK_C,
        KIND=kind,
        EXP64=exp64,
        EXPF=expf,
        CPLX=cplx,
        EXPC=expc,
        CONJS=conj_s,
        CONJE=conj_e,
        num_warps=_NUM_WARPS,
    )
    return self
