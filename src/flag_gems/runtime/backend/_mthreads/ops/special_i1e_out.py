"""special_i1e_out: out = i1e(self) = exp(-|self|) * I1(self).

One fused Triton kernel, one 1-D launch per call, no framework math on the data
path.

Magnitude is evaluated with two range-restricted forms:

  series  (|x| <  8):  I1(a) = (a/2) * sum_k c_k t^k,  t = a^2/4,
                       c_k = 1/(k!(k+1)!);  i1e = exp(-a) * I1(a)
  asympt  (|x| >= 8):  i1e(a) ~ a^-1/2 * sum_k d_k r^k,  r = 1/a,
                       d_0 = 1, d_k = -prod_{j<k} (4j^2+4j-3)/(8(j+1))

The sign of x is folded into the (v/2) factor of the series, so oddness and
signed zeros need no extra select.  Triton has no per-element divergence, so a
block-uniform test `max|x| < 8` (true for essentially all unexceptional data)
removes the asymptotic branch from the executed instruction stream while every
lane stays correct.

Three chain lengths are used, matched to what each output dtype can express:
full length for float32 (bounded only by the reference's own float32 error),
10/4 terms for float16 and 9/3 terms for bfloat16 (whose comparison tolerances
are bounded below by the half/bfloat ulp of the result, ~5e-4 / 8e-3 relative).
The half-precision paths also use a single-tap exp2 instead of the libdevice
exponential.  All arithmetic is float32 with one rounding at the store.

Two further specializations keep the memory stream clean and the per-call host
cost minimal: a constexpr flag drops the load/store predicate when the element
count is a multiple of the tile, and the compiled kernel from the first launch
is cached and re-launched directly instead of re-entering the JIT dispatch path.
"""

import logging

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

_BLOCK = 1024


@triton.jit
def _series_hi(a, v):
    """exp(-|v|) * I1(v) for |v| < 8, 15 Taylor terms (<=~2e-8 rel at |v|=8)."""
    t = 0.25 * a * a
    s = 8.771866631071687e-24
    s = s * t + 1.8420920461675957e-21
    s = s * t + 3.352607483635346e-19
    s = s * t + 5.2300677985482315e-17
    s = s * t + 6.903689520553445e-15
    s = s * t + 7.5940583032022e-13
    s = s * t + 6.834652288567611e-11
    s = s * t + 4.920949869813285e-09
    s = s * t + 2.755731998149713e-07
    s = s * t + 1.1574074051168282e-05
    s = s * t + 0.00034722223062999547
    s = s * t + 0.0069444444961845875
    s = s * t + 0.0833333358168602
    s = s * t + 0.5
    s = s * t + 1.0
    return s * (0.5 * v) * tl.exp(-a)


@triton.jit
def _series_f16(a, v):
    """float16 path: 10 Taylor terms + exp2 (<=~2e-5 rel at |v|=8)."""
    t = 0.25 * a * a
    s = 6.903689520553445e-15
    s = s * t + 7.5940583032022e-13
    s = s * t + 6.834652288567611e-11
    s = s * t + 4.920949869813285e-09
    s = s * t + 2.755731998149713e-07
    s = s * t + 1.1574074051168282e-05
    s = s * t + 0.00034722223062999547
    s = s * t + 0.0069444444961845875
    s = s * t + 0.0833333358168602
    s = s * t + 0.5
    s = s * t + 1.0
    return s * (0.5 * v) * tl.exp2(-a * 1.4426950408889634)


@triton.jit
def _series_bf16(a, v):
    """bfloat16 path: 9 Taylor terms + exp2 (<=~1.3e-4 rel at |v|=8)."""
    t = 0.25 * a * a
    s = 7.5940583032022e-13
    s = s * t + 6.834652288567611e-11
    s = s * t + 4.920949869813285e-09
    s = s * t + 2.755731998149713e-07
    s = s * t + 1.1574074051168282e-05
    s = s * t + 0.00034722223062999547
    s = s * t + 0.0069444444961845875
    s = s * t + 0.0833333358168602
    s = s * t + 0.5
    s = s * t + 1.0
    return s * (0.5 * v) * tl.exp2(-a * 1.4426950408889634)


@triton.jit
def _asym_hi(a, v):
    """Asymptotic form, 12 correction terms (<=~4e-8 rel for |v| >= 8)."""
    q = tl.rsqrt(a)
    r = q * q
    p = -3302.272216796875
    p = p * r - 603.8440551757812
    p = p * r - 121.59789276123047
    p = p * r - 27.24882698059082
    p = p * r - 6.883914470672607
    p = p * r - 1.9935317039489746
    p = p * r - 0.6765925884246826
    p = p * r - 0.2775764465332031
    p = p * r - 0.144195556640625
    p = p * r - 0.1025390625
    p = p * r - 0.1171875
    p = p * r - 0.375
    p = p * r + 1.0
    y = p * q * 0.39894228040143267793994605993438
    return tl.where(v < 0.0, -y, y)


@triton.jit
def _asym_f16(a, v):
    """float16 path, 4 correction terms (<=~8.5e-6 rel for |v| >= 8)."""
    q = tl.rsqrt(a)
    r = q * q
    p = -0.144195556640625
    p = p * r - 0.1025390625
    p = p * r - 0.1171875
    p = p * r - 0.375
    p = p * r + 1.0
    y = p * q * 0.39894228040143267793994605993438
    return tl.where(v < 0.0, -y, y)


@triton.jit
def _asym_bf16(a, v):
    """bfloat16 path, 3 correction terms (<=~3.5e-5 rel for |v| >= 8)."""
    q = tl.rsqrt(a)
    r = q * q
    p = -0.1025390625
    p = p * r - 0.1171875
    p = p * r - 0.375
    p = p * r + 1.0
    y = p * q * 0.39894228040143267793994605993438
    return tl.where(v < 0.0, -y, y)


@triton.jit
def _i1e_map(v, MODE: tl.constexpr):
    a = tl.abs(v)
    if MODE == 0:
        y = _series_hi(a, v)
        if tl.max(a) >= 8.0:
            y = tl.where(a < 8.0, y, _asym_hi(a, v))
    elif MODE == 1:
        y = _series_f16(a, v)
        if tl.max(a) >= 8.0:
            y = tl.where(a < 8.0, y, _asym_f16(a, v))
    else:
        y = _series_bf16(a, v)
        if tl.max(a) >= 8.0:
            y = tl.where(a < 8.0, y, _asym_bf16(a, v))
    return y


@triton.jit
def _i1e_contig_kernel(
    x_ptr, o_ptr, n, MODE: tl.constexpr, BLOCK: tl.constexpr, EVEN: tl.constexpr
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    if EVEN:
        v = tl.load(x_ptr + offs).to(tl.float32)
    else:
        v = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    y = _i1e_map(v, MODE)
    if EVEN:
        tl.store(o_ptr + offs, y.to(o_ptr.dtype.element_ty))
    else:
        tl.store(o_ptr + offs, y.to(o_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _i1e_strided_kernel(
    x_ptr,
    o_ptr,
    n,
    sh0,
    sh1,
    sh2,
    sh3,
    sh4,
    sh5,
    sh6,
    sh7,
    xs0,
    xs1,
    xs2,
    xs3,
    xs4,
    xs5,
    xs6,
    xs7,
    os0,
    os1,
    os2,
    os3,
    os4,
    os5,
    os6,
    os7,
    MODE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = (pid * BLOCK + tl.arange(0, BLOCK)).to(tl.int64)
    mask = offs < n
    rem = offs
    xo = tl.zeros([BLOCK], dtype=tl.int64)
    oo = tl.zeros([BLOCK], dtype=tl.int64)
    i = rem % sh0
    rem = rem // sh0
    xo += i * xs0
    oo += i * os0
    i = rem % sh1
    rem = rem // sh1
    xo += i * xs1
    oo += i * os1
    i = rem % sh2
    rem = rem // sh2
    xo += i * xs2
    oo += i * os2
    i = rem % sh3
    rem = rem // sh3
    xo += i * xs3
    oo += i * os3
    i = rem % sh4
    rem = rem // sh4
    xo += i * xs4
    oo += i * os4
    i = rem % sh5
    rem = rem // sh5
    xo += i * xs5
    oo += i * os5
    i = rem % sh6
    rem = rem // sh6
    xo += i * xs6
    oo += i * os6
    i = rem % sh7
    rem = rem // sh7
    xo += i * xs7
    oo += i * os7

    v = tl.load(x_ptr + xo, mask=mask, other=0.0).to(tl.float32)
    y = _i1e_map(v, MODE)
    tl.store(o_ptr + oo, y.to(o_ptr.dtype.element_ty), mask=mask)


# precision variant per input dtype: 0 = full (float32/float64) chains,
# 1 = float16 chains, 2 = bfloat16 chains
_MODE = {
    torch.float32: 0,
    torch.float64: 0,
    torch.float16: 1,
    torch.bfloat16: 2,
}


def _collapse(shape, sx, so):
    """Merge adjacent dimensions that are contiguous for both tensors."""
    dims = [(int(h), int(a), int(b)) for h, a, b in zip(shape, sx, so) if int(h) != 1]
    merged = []
    for h, a, b in dims:
        if merged:
            ph, pa, pb = merged[-1]
            if pa == a * h and pb == b * h:
                merged[-1] = (ph * h, pa, pb)
                continue
        merged.append((h, a, b))
    return merged


# Precompiled-kernel launch cache.  JITFunction.run rebinds the arguments,
# refines the specialization (including pointer-alias analysis), builds a cache
# key and constructs launch metadata on every call; for a single elementwise
# launch that host path costs more than the kernel itself on small inputs.  The
# compiled kernel returned by a normal launch is kept and re-launched directly,
# keyed on exactly the specialization attributes the JIT path would have
# derived, and the normal path is used whenever the key has not been seen.
_FAST = {}
_HOOKS = None  # (enter, exit) to forward; (None, None) when no instrumentation
try:
    from triton.runtime import driver as _driver
except Exception:  # pragma: no cover - fast path simply stays disabled
    _driver = None
try:
    # same object JITFunction.run consults for the launch hooks
    from triton.runtime import jit as _triton_jit

    _knobs = getattr(_triton_jit, "knobs", None)
    if _knobs is None:  # pragma: no cover
        from triton import knobs as _knobs
except Exception:  # pragma: no cover
    _knobs = None


def _resolve_hooks():
    """Decide once whether launch hooks must be forwarded and fed metadata."""
    try:
        rt = _knobs.runtime
        enter = rt.launch_enter_hook
        exit_ = rt.launch_exit_hook
        if enter is None and exit_ is None:
            return (None, None)
        if len(enter) == 0 and len(exit_) == 0:
            return (None, None)
        return (enter, exit_)
    except Exception:  # pragma: no cover
        return (None, None)


def _fast_launch(ck, grid0, args, hooks):
    """Launch a precompiled kernel without re-running the JIT dispatch path."""
    enter, exit_ = hooks
    dev = _driver.active.get_current_device()
    stream = _driver.active.get_current_stream(dev)
    if enter is None and exit_ is None:
        meta = None
    else:
        meta = ck.launch_metadata((grid0, 1, 1), stream, *args)
    ck.run(
        grid0,
        1,
        1,
        stream,
        ck.function,
        ck.packed_metadata,
        meta,
        enter,
        exit_,
        *args,
    )


def run(self, out=None):
    logger.debug("GEMS_MTHREADS SPECIAL_I1E_OUT")
    """aten::special_i1e.out — writes i1e(self) into out and returns it."""
    global _HOOKS
    if out is None:
        out = torch.empty_like(self)
    n = self.numel()
    if out.numel() < n:
        n = out.numel()
    if n == 0:
        return out

    mode = _MODE.get(self.dtype, 0)
    if self.is_contiguous() and out.is_contiguous():
        even = (n & (_BLOCK - 1)) == 0
        grid0 = (n + (_BLOCK - 1)) // _BLOCK
        xp = self.data_ptr()
        op = out.data_ptr()
        key = (self.dtype, out.dtype, even, n & 15, n == 1, xp & 15, op & 15, xp == op)
        ck = _FAST.get(key)
        if ck is None:
            ck = _i1e_contig_kernel[(grid0,)](self, out, n, mode, _BLOCK, even)
            if _driver is not None and _knobs is not None:
                try:
                    ck._init_handles()
                    _FAST[key] = ck
                    if _HOOKS is None:
                        _HOOKS = _resolve_hooks()
                except Exception:
                    pass
            return out
        if _knobs is not None:
            _fast_launch(ck, grid0, (self, out, n, mode, _BLOCK, even), _HOOKS)
            return out
        _i1e_contig_kernel[(grid0,)](self, out, n, mode, _BLOCK, even)
        return out

    grid = ((n + (_BLOCK - 1)) // _BLOCK,)
    dims = _collapse(self.shape, self.stride(), out.stride())
    if len(dims) > 8 or (n > 1 and not dims):
        raise RuntimeError("special_i1e: unsupported layout")
    ph = [1] * 8
    px = [0] * 8
    po = [0] * 8
    for k, (h, a, b) in enumerate(dims):
        ph[k] = h
        px[k] = a
        po[k] = b
    _i1e_strided_kernel[grid](
        self,
        out,
        n,
        ph[0],
        ph[1],
        ph[2],
        ph[3],
        ph[4],
        ph[5],
        ph[6],
        ph[7],
        px[0],
        px[1],
        px[2],
        px[3],
        px[4],
        px[5],
        px[6],
        px[7],
        po[0],
        po[1],
        po[2],
        po[3],
        po[4],
        po[5],
        po[6],
        po[7],
        mode,
        _BLOCK,
        num_warps=4,
    )
    return out


special_i1e_out = run
