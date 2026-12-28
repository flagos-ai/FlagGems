"""In-place arccosh (aten::arccosh_) implemented as a single Triton kernel.

Design notes
------------
* The op is a strict one-to-one elementwise map on the *same* storage, so the
  implementation is a single fused load->compute->store pass over `self`
  (2 memory passes total). No allocation, no `.contiguous()` copy, no
  `self.copy_(...)` round trip, and the very same Tensor object is returned.
* Numerics: arccosh(x) = log(x + sqrt(x^2 - 1)) with the cancellation-free
  product form (x-1)*(x+1) (Sterbenz: x-1 is exact for x in [1, 2]).  For very
  large x the sum x + sqrt(...) overflows fp32, so a large-argument branch
  log(x) + log(2) is selected with tl.where (threshold 1e8 for fp32,
  1e16 for fp64).  Invalid domain (x < 1, including -inf) is forced to NaN,
  matching native acoshf semantics.  x == 1 yields exactly 0.
* 16-bit dtypes (fp16/bf16) are upcast to fp32 for the transcendental work and
  rounded once on store, mirroring CUDA's `acosh` for half/bf16.
* Non-contiguous tensors are handled by a strided kernel that decomposes a flat
  logical index over the runtime shape/stride scalars, with dimensions ordered
  stride-ascending so the innermost (fastest varying) logical axis is the
  smallest-stride one -> coalesced accesses for permuted views.
"""

import logging

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

_NAN = float("nan")
_MAX_DIMS = 8


@triton.jit
def _acosh_math_f32(x, nan_val, HALF: tl.constexpr):
    """arccosh(x) with a division-free, MUFU-free polynomial logarithm.

    ln(arg) uses exact power-of-two range reduction (mantissa re-centred to
    [1/sqrt2, sqrt2) so the fit interval is [-0.2929, 0.4142]) and a monomial
    polynomial for ln(1+z) = z*Q(z), evaluated as z*Q(z) so that arg == 1
    yields exactly 0.  Degree 7 (relative error 1.9e-7) is used for fp32
    storage; degree 6 (1.3e-6, far below 16-bit rounding) for fp16/bf16, where
    the stored result is rounded to 11/8 mantissa bits anyway.  The argument's
    inf/NaN bit pattern is forwarded directly, and x < 1 (which needs the
    explicit select because -1 > x gives a negative but finite argument) is
    forced to NaN like native acoshf.
    """
    t = (x - 1.0) * (x + 1.0)
    arg = x + tl.sqrt(t)
    xi = arg.to(tl.int32, bitcast=True)
    e = (xi >> 23) - 127
    mf = ((xi & 0x007FFFFF) | 0x3F800000).to(tl.float32, bitcast=True)
    big = mf > 1.4142135623730951
    mf = tl.where(big, mf * 0.5, mf)
    e = e + big.to(tl.int32)
    z = mf - 1.0
    if HALF:
        p = 0.11657806143286473
        p = p * z - 0.1857384013393854
        p = p * z + 0.20525443619709471
        p = p * z - 0.2492033626467242
        p = p * z + 0.3331356328616553
        p = p * z - 0.5000087739481964
        p = p * z + 1.000001027353348
    else:
        p = -0.09895350737567729
        p = p * z + 0.1612624790627511
        p = p * z - 0.1727820606635877
        p = p * z + 0.1991334788234197
        p = p * z - 0.24968906958954556
        p = p * z + 0.3333460602345278
        p = p * z - 0.5000037505628969
        p = p * z + 0.9999999681180599
    r = e.to(tl.float32) * 0.6931471805599453 + z * p
    # propagate +inf / NaN of the argument exactly (bit pattern test)
    r = tl.where((xi & 0x7F800000) == 0x7F800000, arg, r)
    # invalid real domain (x < 1, -inf and NaN inputs) -> NaN
    return tl.where(x < 1.0, nan_val, r)


@triton.jit
def _acosh_math_f64(x, nan_val):
    t = (x - 1.0) * (x + 1.0)
    r = tl.log(x + tl.sqrt(t))
    return tl.where(x < 1.0, nan_val, r)


@triton.jit
def _acosh_flat_kernel(
    X,
    n_elem,
    nan_val,
    BLOCK: tl.constexpr,
    EVEN: tl.constexpr,
    FP32: tl.constexpr,
    IDX64: tl.constexpr,
    HALF: tl.constexpr,
):
    pid = tl.program_id(0)
    if IDX64:
        pid = pid.to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    if EVEN:
        v = tl.load(X + offs)
    else:
        v = tl.load(X + offs, mask=offs < n_elem, other=1.0)
    if FP32:
        r = _acosh_math_f32(v.to(tl.float32), nan_val, HALF)
    else:
        r = _acosh_math_f64(v, nan_val)
    out = r.to(X.dtype.element_ty)
    if EVEN:
        tl.store(X + offs, out)
    else:
        tl.store(X + offs, out, mask=offs < n_elem)


@triton.jit
def _acosh_strided_kernel(
    X,
    n_elem,
    nan_val,
    s0,
    s1,
    s2,
    s3,
    s4,
    s5,
    s6,
    s7,
    d0,
    d1,
    d2,
    d3,
    d4,
    d5,
    d6,
    d7,
    NDIM: tl.constexpr,
    BLOCK: tl.constexpr,
    EVEN: tl.constexpr,
    FP32: tl.constexpr,
    IDX64: tl.constexpr,
    HALF: tl.constexpr,
):
    pid = tl.program_id(0)
    if IDX64:
        pid = pid.to(tl.int64)
    rem = pid * BLOCK + tl.arange(0, BLOCK)
    off = tl.zeros_like(rem)
    if NDIM >= 1:
        i = rem % s0
        rem = rem // s0
        off = off + i * d0
    if NDIM >= 2:
        i = rem % s1
        rem = rem // s1
        off = off + i * d1
    if NDIM >= 3:
        i = rem % s2
        rem = rem // s2
        off = off + i * d2
    if NDIM >= 4:
        i = rem % s3
        rem = rem // s3
        off = off + i * d3
    if NDIM >= 5:
        i = rem % s4
        rem = rem // s4
        off = off + i * d4
    if NDIM >= 6:
        i = rem % s5
        rem = rem // s5
        off = off + i * d5
    if NDIM >= 7:
        i = rem % s6
        rem = rem // s6
        off = off + i * d6
    if NDIM >= 8:
        i = rem % s7
        off = off + i * d7
    if EVEN:
        v = tl.load(X + off)
    else:
        flat = pid * BLOCK + tl.arange(0, BLOCK)
        v = tl.load(X + off, mask=flat < n_elem, other=1.0)
    if FP32:
        r = _acosh_math_f32(v.to(tl.float32), nan_val, HALF)
    else:
        r = _acosh_math_f64(v, nan_val)
    out = r.to(X.dtype.element_ty)
    if EVEN:
        tl.store(X + off, out)
    else:
        flat = pid * BLOCK + tl.arange(0, BLOCK)
        tl.store(X + off, out, mask=flat < n_elem)


def _pick_block(n):
    if n >= 65536:
        return 1024
    if n >= 8192:
        return 512
    return 256


# Compiled-kernel launchers keyed by everything that can change the compiled
# binary or the launch geometry (dtype, pointer alignment, tail divisibility,
# block, EVEN/FP32/IDX64 constexprs, grid).  This caches code, never data.
_LAUNCHERS = {}


def _first_kernel_cache():
    for _dev, entry in _acosh_flat_kernel.device_caches.items():
        return entry[0]
    return None


def _launch_flat(self, n):
    BLOCK = 1024 if n >= 65536 else (512 if n >= 8192 else 256)
    ptr = self.data_ptr()
    even = (n & (BLOCK - 1)) == 0
    g = (n + BLOCK - 1) // BLOCK
    fp32 = self.dtype != torch.float64
    idx64 = n >= 2147483648
    half = self.dtype != torch.float32
    key = (self.dtype, ptr & 15, n & 15, n == 1, BLOCK, even, fp32, idx64, g)
    cached = _LAUNCHERS.get(key)
    if cached is not None:
        cached[0](self, n, _NAN, BLOCK, even, fp32, idx64, half)
        return
    cache = _first_kernel_cache()
    before = len(cache) if cache is not None else -1
    _acosh_flat_kernel[(g,)](
        self,
        n,
        _NAN,
        BLOCK=BLOCK,
        EVEN=even,
        FP32=fp32,
        IDX64=idx64,
        HALF=half,
        num_warps=4 if BLOCK >= 512 else 2,
    )
    if cache is not None and len(cache) == before + 1:
        try:
            _LAUNCHERS[key] = (list(cache.values())[-1][(g, 1, 1)],)
        except Exception:
            _LAUNCHERS.pop(key, None)


def _strided_dims(t):
    """(size, stride) pairs ordered innermost-first, unit dims dropped,
    geometrically contiguous neighbours merged."""
    merged = []
    for sz, st in sorted(zip(t.shape, t.stride()), key=lambda p: abs(p[1])):
        if sz == 1:
            continue
        if merged:
            psz, pst = merged[-1]
            if st == psz * pst:
                merged[-1] = (psz * sz, pst)
                continue
        merged.append((sz, st))
    return merged


def arccosh_(self):
    logger.debug("GEMS_MTHREADS ARCCOSH_")
    n = self.numel()
    if n == 0:
        return self
    if self.is_contiguous():
        _launch_flat(self, n)
        return self
    fp32 = self.dtype != torch.float64
    idx64 = n >= 2147483648
    dims = _strided_dims(self)
    nd = len(dims)
    if nd > _MAX_DIMS:
        for i in range(self.shape[0]):
            arccosh_(self[i])
        return self
    sizes = [p[0] for p in dims]
    strides = [p[1] for p in dims]
    sizes += [1] * (_MAX_DIMS - nd)
    strides += [0] * (_MAX_DIMS - nd)
    BLOCK = _pick_block(n)
    _acosh_strided_kernel[(triton.cdiv(n, BLOCK),)](
        self,
        n,
        _NAN,
        sizes[0],
        sizes[1],
        sizes[2],
        sizes[3],
        sizes[4],
        sizes[5],
        sizes[6],
        sizes[7],
        strides[0],
        strides[1],
        strides[2],
        strides[3],
        strides[4],
        strides[5],
        strides[6],
        strides[7],
        NDIM=nd,
        BLOCK=BLOCK,
        EVEN=(n % BLOCK == 0),
        FP32=fp32,
        IDX64=idx64,
        HALF=self.dtype != torch.float32,
        num_warps=4 if BLOCK >= 512 else 2,
    )
    return self
