"""In-place inverse hyperbolic cosine: self[i] = acosh(self[i]).

A single flat logical index space over numel covers contiguous and strided
layouts.  Arithmetic follows ATen opmath semantics: 16-bit inputs are upcast to
fp32, fp32 computes in fp32, fp64 computes in fp64, and the result is cast back
with round-to-nearest.

Numerical form (stable, no cancellation, no overflow):
    xm1 = x - 1                      (exact for 1 <= x <= 2 by Sterbenz)
    t   = sqrt(xm1) * sqrt(x + 1)    == sqrt(x^2 - 1) without x^2 overflowing
    u   = xm1 + t
    res = log1p(u)  evaluated with y = fl(1+u) and the exact residual
          d = u - (y-1) (exact, since y-1 is exact for y in [1,2] by Sterbenz),
          giving log(y) + d/y because |d/y| <= eps/2 makes the first-order term
          sufficient.  This keeps full accuracy while using only the hardware
          logarithm instead of the inlined multi-instruction library log1p.
    res = log(x) + ln2  where u would overflow
No separate invalid-domain select is needed: for every x < 1 (including -inf and
-0.0) xm1 is negative, so sqrt(xm1) is already NaN and the result is NaN, while
x == 1 gives exactly +0.0 and NaN input stays NaN because the overflow select is
false for NaN.  No step depends on the value distribution of the data.

Tiles grow with tensor size (4, 8 or 16 elements per thread): streaming shapes
reward more independent memory operations per thread.  When numel is a multiple
of the tile the tile is fully in range, so a separate kernel without bounds mask
-- and without the element count among its launch arguments -- is used.

Elementwise in-place work is tiny per element, so per-call host cost matters as
much as the kernel.  The contiguous path keeps a per-specialization handle on the
backend C launcher and submits through it directly, with a single-entry memo in
front of the specialization key.  Any doubt about those paths falls back to the
compiled kernel's own runner and then to an ordinary JIT launch.
"""

import logging

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

logger = logging.getLogger(__name__)

_HI_F32 = 1.7e38
_HI_F64 = 1.34e308

_BLOCK = 1024
_WARPS = 4

# Large tensors are pure streaming work, so a wider tile (more elements per
# thread) amortises per-element index arithmetic and gives more independent
# memory operations per thread; the optimum grows with tensor size.  Small
# tensors keep the narrow tile so the grid still spreads over the machine.
_BLOCK_BIG = 2048
_WARPS_BIG = 4
_BIG_THRESHOLD = 1 << 16
_BLOCK_HUGE = 4096
_WARPS_HUGE = 4
_HUGE_THRESHOLD = 1 << 24


@triton.jit
def _acosh_tile(xf, HI: tl.constexpr):
    xm1 = xf - 1.0
    t = tl.sqrt(xm1) * tl.sqrt(xf + 1.0)
    u = xm1 + t
    y = u + 1.0
    d = u - (y - 1.0)
    r = tl.log(y) + d / y
    return tl.where(xf > HI, libdevice.log(xf) + 0.6931471805599453, r)


@triton.jit
def _acosh_flat_kernel(
    x_ptr,
    n,
    HI: tl.constexpr,
    IS64: tl.constexpr,
    BIG: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    if BIG:
        offs = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    else:
        offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    x = tl.load(x_ptr + offs, mask=m)
    if IS64:
        r = _acosh_tile(x, HI)
    else:
        r = _acosh_tile(x.to(tl.float32), HI)
    tl.store(x_ptr + offs, r.to(x_ptr.dtype.element_ty), mask=m)


@triton.jit
def _acosh_flat_nomask_kernel(
    x_ptr,
    HI: tl.constexpr,
    IS64: tl.constexpr,
    BIG: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    if BIG:
        offs = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    else:
        offs = pid * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs)
    if IS64:
        r = _acosh_tile(x, HI)
    else:
        r = _acosh_tile(x.to(tl.float32), HI)
    tl.store(x_ptr + offs, r.to(x_ptr.dtype.element_ty))


@triton.jit
def _acosh_strided_kernel(
    x_ptr,
    n,
    SHAPE: tl.constexpr,
    STRIDE: tl.constexpr,
    HI: tl.constexpr,
    IS64: tl.constexpr,
    BIG: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    if BIG:
        idx = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        off = tl.zeros((BLOCK,), dtype=tl.int64)
    else:
        idx = pid * BLOCK + tl.arange(0, BLOCK)
        off = tl.zeros((BLOCK,), dtype=tl.int32)
    m = idx < n
    step: tl.constexpr = 1
    for d in tl.static_range(len(SHAPE)):
        off += ((idx // step) % SHAPE[d]) * STRIDE[d]
        step *= SHAPE[d]
    x = tl.load(x_ptr + off, mask=m)
    if IS64:
        r = _acosh_tile(x, HI)
    else:
        r = _acosh_tile(x.to(tl.float32), HI)
    tl.store(x_ptr + off, r.to(x_ptr.dtype.element_ty), mask=m)


# constexpr argument sets, precomputed so the hot path never builds a dict
_CEXPR = {}
for _dt, _is64 in (
    (torch.float16, False),
    (torch.bfloat16, False),
    (torch.float32, False),
    (torch.float64, True),
):
    for _big in (False, True):
        for _blk in (_BLOCK, _BLOCK_BIG, _BLOCK_HUGE):
            _CEXPR[(_dt, _big, _blk)] = {
                "HI": _HI_F64 if _is64 else _HI_F32,
                "IS64": _is64,
                "BIG": _big,
                "BLOCK": _blk,
            }
del _dt, _is64, _big, _blk

# key -> [grid, callable, compiled_kernel, passthrough constants, masked] for the
# cheapest launch path available for that specialization, or False when no fast
# path could be built and ordinary JIT launches must be used.
_FAST = {}

# Single-entry memo in front of the key: (numel, dtype, pointer alignment, grid,
# callable).  It only short-circuits with all three classification inputs equal,
# so it can never select a specialization that differs from the keyed one.
_MEMO = None

# Launch hooks are kept so tracing/observability that registers into Triton's
# hook chain still fires.
try:
    from triton import knobs as _knobs

    _ENTER_HOOK = _knobs.runtime.launch_enter_hook
    _EXIT_HOOK = _knobs.runtime.launch_exit_hook
except Exception:
    _ENTER_HOOK = None
    _EXIT_HOOK = None

try:
    _RAW_STREAM = torch._C._cuda_getCurrentRawStream
except Exception:
    _RAW_STREAM = None

_current_stream = torch.cuda.current_stream


def _stream_getter(x):
    """Cheapest way to obtain the current stream handle, resolved per entry."""
    if _RAW_STREAM is not None:
        idx = x.device.index
        if idx is None:
            idx = torch.cuda.current_device()
        raw = _RAW_STREAM
        return lambda: raw(idx)
    cur = _current_stream
    return lambda: cur().cuda_stream


def _layout_plan(x):
    """Metadata-only dim collapse + ascending-stride order.

    Returns (sizes, element_strides) with the smallest-stride (fastest
    varying) axis first, so the flat logical index maps to coalesced memory.
    """
    dims = []
    for size, stride in zip(x.shape, x.stride()):
        if size != 1:
            dims.append((stride, size))
    dims.sort()
    merged = []
    for stride, size in dims:
        if merged and stride == merged[-1][0] * merged[-1][1]:
            merged[-1][1] *= size
        else:
            merged.append([stride, size])
    return tuple(d[1] for d in merged), tuple(d[0] for d in merged)


def _kernel_for(masked):
    return _acosh_flat_kernel if masked else _acosh_flat_nomask_kernel


def _cexpr_for(dt, big, blk):
    cexpr = _CEXPR.get((dt, big, blk))
    if cexpr is None:
        cexpr = {
            "HI": _HI_F32,
            "IS64": dt == torch.float64,
            "BIG": big,
            "BLOCK": blk,
        }
    return cexpr


def _launch_strided(x, n, dt, big):
    shape, stride = _layout_plan(x)
    _acosh_strided_kernel[((n + _BLOCK - 1) // _BLOCK,)](
        x,
        n,
        SHAPE=shape,
        STRIDE=stride,
        num_warps=_WARPS,
        **_cexpr_for(dt, big, _BLOCK),
    )


def _launch_flat(x, n, dt, big, masked, blk, wrp):
    cexpr = _cexpr_for(dt, big, blk)
    g = ((n + blk - 1) // blk,)
    if masked:
        _acosh_flat_kernel[g](x, n, num_warps=wrp, **cexpr)
    else:
        _acosh_flat_nomask_kernel[g](x, num_warps=wrp, **cexpr)


def _passthrough(compiled):
    """Constant values this backend's C launcher still expects positionally.

    Read purely from the compiled kernel's own signature/constant table, so it
    adapts instead of hard-coding one fork's argument list.  An empty tuple
    means the launcher takes kernel arguments only.
    """
    src = compiled.src
    constants = getattr(src, "constants", None)
    if not constants:
        return ()
    names = getattr(getattr(src, "fn", None), "arg_names", ()) or ()
    return tuple(constants[(i,)] for i in range(len(names)) if (i,) in constants)


def _make_entry(compiled, g, masked, x):
    """Build the cheapest per-call launcher, falling back as far as needed."""
    launcher = getattr(compiled, "run", None)
    if (
        launcher is not None
        and hasattr(launcher, "launch")
        and getattr(launcher, "profile_scratch_size", 1) == 0
    ):
        try:
            launch_fn = launcher.launch
            coop = launcher.launch_cooperative_grid
            function = compiled.function
            packed = compiled.packed_metadata
            extras = _passthrough(compiled)
            get_stream = _stream_getter(x)
            if masked:

                def go(
                    x,
                    n,
                    gx,
                    _l=launch_fn,
                    _c=coop,
                    _f=function,
                    _p=packed,
                    _e=extras,
                    _s=get_stream,
                ):
                    _l(
                        _c,
                        gx,
                        1,
                        1,
                        _s(),
                        _f,
                        None,
                        _p,
                        None,
                        _ENTER_HOOK,
                        _EXIT_HOOK,
                        x,
                        n,
                        *_e,
                    )

            else:

                def go(
                    x,
                    n,
                    gx,
                    _l=launch_fn,
                    _c=coop,
                    _f=function,
                    _p=packed,
                    _e=extras,
                    _s=get_stream,
                ):
                    _l(
                        _c,
                        gx,
                        1,
                        1,
                        _s(),
                        _f,
                        None,
                        _p,
                        None,
                        _ENTER_HOOK,
                        _EXIT_HOOK,
                        x,
                        *_e,
                    )

            return [g, go, compiled, extras, masked]
        except Exception:
            pass
    try:
        runner = compiled[(g, 1, 1)]
        extras = _passthrough(compiled)
        if masked:

            def go(x, n, gx, _r=runner, _e=extras):
                _r(x, n, *_e)

        else:

            def go(x, n, gx, _r=runner, _e=extras):
                _r(x, *_e)

        return [g, go, compiled, extras, masked]
    except Exception:
        return False


def _build(key, x, n, dt, big, masked, blk, wrp):
    cexpr = _CEXPR.get((dt, big, blk))
    if cexpr is None:
        _FAST[key] = False
        return False
    g = (n + blk - 1) // blk
    try:
        kern = _kernel_for(masked)
        if masked:
            compiled = kern.warmup(x, n, grid=(1,), num_warps=wrp, **cexpr)
        else:
            compiled = kern.warmup(x, grid=(1,), num_warps=wrp, **cexpr)
        ent = _make_entry(compiled, g, masked, x)
    except Exception:
        ent = False
    _FAST[key] = ent
    return ent


def _slow(x, n, dt, al):
    global _MEMO
    if n > _HUGE_THRESHOLD:
        blk = _BLOCK_HUGE
        wrp = _WARPS_HUGE
    elif n > _BIG_THRESHOLD:
        blk = _BLOCK_BIG
        wrp = _WARPS_BIG
    else:
        blk = _BLOCK
        wrp = _WARPS
    big = n > 2147483647
    masked = (n & (blk - 1)) != 0
    # JIT specialization classes: dtype, int divisibility-by-16 / equal-to-1,
    # and 16-byte pointer alignment.
    key = (dt, big, blk, masked, (n & 15) == 0, n == 1, al == 0)
    ent = _FAST.get(key)
    if ent is None:
        ent = _build(key, x, n, dt, big, masked, blk, wrp)
    g = (n + blk - 1) // blk
    if ent is False:
        _launch_flat(x, n, dt, big, masked, blk, wrp)
        return
    if ent[0] != g:
        ent = _make_entry(ent[2], g, masked, x)
        _FAST[key] = ent
        if ent is False:
            _launch_flat(x, n, dt, big, masked, blk, wrp)
            return
    _MEMO = (n, dt, al, g, ent[1])
    try:
        ent[1](x, n, g)
    except Exception:
        _FAST[key] = False
        _launch_flat(x, n, dt, big, masked, blk, wrp)


def arccosh_(self):
    logger.debug("GEMS_HYGON ARCCOSH_")
    x = self
    if not x.is_contiguous():
        n = x.numel()
        if n == 0:
            return x
        _launch_strided(x, n, x.dtype, n > 2147483647)
        return x
    n = x.numel()
    if n == 0:
        return x
    m = _MEMO
    if m is not None and m[0] == n and m[1] is x.dtype and m[2] == (x.data_ptr() & 15):
        try:
            m[4](x, n, m[3])
        except Exception:
            _slow(x, n, x.dtype, x.data_ptr() & 15)
        return x
    _slow(x, n, x.dtype, x.data_ptr() & 15)
    return x
