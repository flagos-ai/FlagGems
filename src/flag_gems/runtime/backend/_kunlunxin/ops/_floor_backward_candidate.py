"""Triton implementation of aten::floor (forward) with an autograd zeros backward.

Design
------
floor is a pure elementwise map: out[i] = floor(self[i]) with out.dtype ==
self.dtype and out.shape == self.shape.  It is purely DRAM-bandwidth bound
(read + write numel*itemsize, no reuse, no reduction), so the whole design is
about (a) issuing exactly one fully coalesced load and store per element and
(b) keeping host-side per-call overhead small.

Dispatch (metadata only, nothing cached across calls):

  1. ``out`` supplied by the caller -> write into it verbatim.
  2. both ``self`` and the output contiguous -> flat 1-D grid over
     ``[0, numel)``; the output is allocated with ``torch.empty_like``
     (preserve_format) so a dense *permuted* view also lands here, because then
     the two buffers share one physical ordering and Triton addresses the raw
     ``data_ptr()`` as a flat buffer.
  3. otherwise a general strided kernel: the logical row-major linear index is
     decomposed into the (right aligned, at most 6) dimensions and both the
     input and output offsets are rebuilt with constexpr-unrolled div/mod.
  4. rank > 6 with a non-dense layout is handled by slicing on the host and
     recursing (zero-copy views only), which keeps the kernel rank bounded.

Precision: ``tl.floor`` on this backend accepts only fp32/fp64, so fp16/bf16 are
upcast to fp32, floored and cast back -- exact for both, because the floor of
any representable half/bfloat16 value is an integer that is representable in
that dtype.  Output dtype is never changed.  Integer dtypes are a bitwise copy
(the reference rejects them anyway).

Autograd: floor is locally constant, so the reference backward is
``zeros_like(grad_output)`` with no dependence on grad_output values.  It is
produced by the same Triton kernel in zero-fill mode rather than by a framework
fill.
"""

import torch
import triton
import triton.language as tl

_BLOCK = 16384
_BLOCK_NT = 32768
_BLOCK_F32 = 16384
_WARPS = 32
_BF16_MIN = 1 << 20
_MAXRANK = 6
_INT32_MAX = 2147483647

# dtype codes (constexpr kernel argument)
_DT_F32 = 0
_DT_F64 = 1
_DT_HALF = 2
_DT_COPY = 4

_MODE_FLOOR = 0
_MODE_ZERO = 1


@triton.jit
def _k_flat(
    x_ptr,
    o_ptr,
    n,
    BLOCK: tl.constexpr,
    MODE: tl.constexpr,
    DT: tl.constexpr,
    LONG: tl.constexpr,
):
    pid = tl.program_id(0)
    if LONG:
        offs = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    else:
        offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    if MODE == 1:
        tl.store(
            o_ptr + offs, tl.zeros([BLOCK], dtype=o_ptr.dtype.element_ty), mask=mask
        )
    else:
        v = tl.load(x_ptr + offs, mask=mask)
        if DT == 2:
            v = tl.floor(v.to(tl.float32)).to(o_ptr.dtype.element_ty)
        elif DT == 4:
            pass
        else:
            v = tl.floor(v)
        tl.store(o_ptr + offs, v, mask=mask)


@triton.jit
def _k_flat_nt(x_ptr, o_ptr, BLOCK: tl.constexpr, MODE: tl.constexpr, DT: tl.constexpr):
    """Tail-free variant for fp32/fp16: no predicate, no numel argument."""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    if MODE == 1:
        tl.store(o_ptr + offs, tl.zeros([BLOCK], dtype=o_ptr.dtype.element_ty))
    else:
        v = tl.load(x_ptr + offs)
        if DT == 2:
            v = tl.floor(v.to(tl.float32)).to(o_ptr.dtype.element_ty)
        elif DT == 4:
            pass
        else:
            v = tl.floor(v)
        tl.store(o_ptr + offs, v)


@triton.jit
def _k_flat_nt_bits(
    x_ptr, o_ptr, BLOCK: tl.constexpr, MODE: tl.constexpr, DT: tl.constexpr
):
    """Tail-free bulk path with integer-typed pointers plus same-width bitcasts.

    The buffers are passed as int32 (float32 data) or int16 (float16 data) views,
    so the load/store instructions carry an integer element type and the value is
    reinterpreted with a free bitcast instead of a typed access.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    if MODE == 1:
        tl.store(o_ptr + offs, tl.zeros([BLOCK], dtype=o_ptr.dtype.element_ty))
    else:
        v = tl.load(x_ptr + offs)
        if DT == 0:
            f = tl.floor(v.to(tl.float32, bitcast=True))
            tl.store(o_ptr + offs, f.to(tl.int32, bitcast=True))
        else:
            h = v.to(tl.float16, bitcast=True)
            f = tl.floor(h.to(tl.float32)).to(tl.float16)
            tl.store(o_ptr + offs, f.to(tl.int16, bitcast=True))


@triton.jit
def _k_flat_bf16(x16_ptr, o16_ptr, BLOCK: tl.constexpr, MODE: tl.constexpr):
    """bfloat16 elementwise floor carried as raw int16 words.

    bfloat16 -> fp32 is a 16-bit left shift of the pattern and fp32 -> bfloat16
    is the arithmetic 16-bit right shift, so no bf16 convert instructions are
    needed.  floor is exact in fp32 and every floor of a representable bfloat16
    value is exactly representable again, so the truncating downcast is
    bit-exact.  Tail-free: callers guarantee numel % BLOCK == 0.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    if MODE == 1:
        tl.store(o16_ptr + offs, tl.zeros([BLOCK], dtype=tl.int16))
    else:
        raw = tl.load(x16_ptr + offs).to(tl.int32) << 16
        f = tl.floor(raw.to(tl.float32, bitcast=True))
        tl.store(o16_ptr + offs, (f.to(tl.int32, bitcast=True) >> 16).to(tl.int16))


@triton.jit
def _k_strided(
    x_ptr,
    o_ptr,
    n,
    d0,
    d1,
    d2,
    d3,
    d4,
    d5,
    si0,
    si1,
    si2,
    si3,
    si4,
    si5,
    so0,
    so1,
    so2,
    so3,
    so4,
    so5,
    RANK: tl.constexpr,
    BLOCK: tl.constexpr,
    MODE: tl.constexpr,
    DT: tl.constexpr,
    LONG: tl.constexpr,
):
    pid = tl.program_id(0)
    if LONG:
        lin = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        oi = tl.zeros([BLOCK], dtype=tl.int64)
        oo = tl.zeros([BLOCK], dtype=tl.int64)
    else:
        lin = pid * BLOCK + tl.arange(0, BLOCK)
        oi = tl.zeros([BLOCK], dtype=tl.int32)
        oo = tl.zeros([BLOCK], dtype=tl.int32)
    mask = lin < n
    rem = lin
    if RANK >= 1:
        r = rem % d5
        oi += r * si5
        oo += r * so5
        rem = rem // d5
    if RANK >= 2:
        r = rem % d4
        oi += r * si4
        oo += r * so4
        rem = rem // d4
    if RANK >= 3:
        r = rem % d3
        oi += r * si3
        oo += r * so3
        rem = rem // d3
    if RANK >= 4:
        r = rem % d2
        oi += r * si2
        oo += r * so2
        rem = rem // d2
    if RANK >= 5:
        r = rem % d1
        oi += r * si1
        oo += r * so1
        rem = rem // d1
    if RANK >= 6:
        r = rem % d0
        oi += r * si0
        oo += r * so0
        rem = rem // d0
    if MODE == 1:
        tl.store(o_ptr + oo, tl.zeros([BLOCK], dtype=o_ptr.dtype.element_ty), mask=mask)
    else:
        v = tl.load(x_ptr + oi, mask=mask)
        if DT == 2:
            v = tl.floor(v.to(tl.float32)).to(o_ptr.dtype.element_ty)
        elif DT == 4:
            pass
        else:
            v = tl.floor(v)
        tl.store(o_ptr + oo, v, mask=mask)


def _dt_of(dtype):
    if dtype is torch.float32:
        return _DT_F32
    if dtype is torch.float64:
        return _DT_F64
    if dtype is torch.float16 or dtype is torch.bfloat16:
        return _DT_HALF
    return _DT_COPY


def _is_dense_stride(stride, shape):
    """True when ``stride``/``shape`` cover exactly ``numel`` contiguous words."""
    r = 1
    # Ascending order walks from the innermost (stride 1) dimension outwards;
    # the running product must equal each next stride for a dense layout.
    for st, sz in sorted(zip(stride, shape)):
        if sz != 1:
            if st != r:
                return False
            r *= sz
    return True


def _pad6(seq, fill):
    seq = list(seq)
    return [fill] * (_MAXRANK - len(seq)) + seq


def _launch_flat(x, out, n, mode):
    dt = _dt_of(out.dtype)
    if n >= _BF16_MIN and n <= _INT32_MAX and x.is_contiguous() and out.is_contiguous():
        # the bulk grid optimum is dtype dependent: float32 wants 1024
        # programmes of 16 elements per lane, the 16-bit dtypes want 512
        # programmes of 32
        if dt == _DT_F32:
            if not n % _BLOCK_F32:
                _k_flat_nt_bits[(n // _BLOCK_F32,)](
                    x.view(torch.int32),
                    out.view(torch.int32),
                    BLOCK=_BLOCK_F32,
                    MODE=mode,
                    DT=_DT_F32,
                    num_warps=_WARPS,
                )
                return
        elif dt == _DT_HALF and not n % _BLOCK_NT:
            nb = n // _BLOCK_NT
            if out.dtype is torch.bfloat16:
                # bfloat16 traffic carried as raw int16: the shift up/down
                # replaces both bf16 conversions and floor is exact in fp32.
                _k_flat_bf16[(nb,)](
                    x.view(torch.int16),
                    out.view(torch.int16),
                    BLOCK=_BLOCK_NT,
                    MODE=mode,
                    num_warps=_WARPS,
                )
            else:
                _k_flat_nt_bits[(nb,)](
                    x.view(torch.int16),
                    out.view(torch.int16),
                    BLOCK=_BLOCK_NT,
                    MODE=mode,
                    DT=_DT_HALF,
                    num_warps=_WARPS,
                )
            return
        elif not n % _BLOCK_NT:
            _k_flat_nt[(n // _BLOCK_NT,)](
                x, out, BLOCK=_BLOCK_NT, MODE=mode, DT=dt, num_warps=_WARPS
            )
            return
    _k_flat[((n + _BLOCK - 1) // _BLOCK,)](
        x, out, n, BLOCK=_BLOCK, MODE=mode, DT=dt, LONG=n > _INT32_MAX, num_warps=_WARPS
    )


def _launch_strided(x, out, n, mode):
    shape = x.shape
    si = x.stride()
    so = out.stride()
    long_ = n > _INT32_MAX
    if not long_:
        mx = 0
        for st, sz in zip(si, shape):
            if sz > 1:
                mx += (sz - 1) * (st if st >= 0 else -st)
        for st, sz in zip(so, shape):
            if sz > 1:
                mx += (sz - 1) * (st if st >= 0 else -st)
        long_ = mx > _INT32_MAX
    grid = ((n + _BLOCK - 1) // _BLOCK,)
    _k_strided[grid](
        x,
        out,
        n,
        *_pad6(shape, 1),
        *_pad6(si, 0),
        *_pad6(so, 0),
        RANK=len(shape),
        BLOCK=_BLOCK,
        MODE=mode,
        DT=_dt_of(out.dtype),
        LONG=long_,
        num_warps=_WARPS,
    )


def _dispatch(x, out, mode):
    """Run the elementwise kernel from ``x`` into ``out`` (same shape)."""
    n = out.numel()
    if n == 0:
        return
    if x.is_contiguous() and out.is_contiguous():
        _launch_flat(x, out, n, mode)
        return
    dim = x.dim()
    if dim > _MAXRANK:
        if dim == 0:
            _launch_flat(x, out, n, mode)
            return
        for i in range(x.shape[0]):
            _dispatch(x[i], out[i], mode)
        return
    si = x.stride()
    if si == out.stride() and _is_dense_stride(si, x.shape):
        # identical dense physical ordering: flat buffers line up exactly
        _launch_flat(x, out, n, mode)
        return
    _launch_strided(x, out, n, mode)


def _floor(x):
    out = torch.empty_like(x)
    _dispatch(x, out, _MODE_FLOOR)
    return out


class _FloorFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return _floor(x)

    @staticmethod
    def backward(ctx, grad_out):
        z = torch.empty_like(grad_out)
        _dispatch(z, z, _MODE_ZERO)
        return z


def run(*args, **kwargs):
    if args:
        x = args[0]
        out = kwargs.get("out") if kwargs else None
    else:
        out = kwargs.pop("out", None)
        x = kwargs.pop("self", None)
        if x is None:
            x = kwargs.pop("input", None)
        if x is None:
            x = kwargs.pop("x", None)
        if x is None:
            raise TypeError("run() missing required argument 'self'")
    if out is not None:
        if out.shape != x.shape or out.dtype != x.dtype or out.device != x.device:
            raise ValueError("out tensor must match input shape, dtype and device")
        _dispatch(x, out, _MODE_FLOOR)
        return out
    if x.requires_grad and torch.is_grad_enabled():
        return _FloorFn.apply(x)
    return _floor(x)
