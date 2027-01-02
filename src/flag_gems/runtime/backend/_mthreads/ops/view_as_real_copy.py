"""Triton implementation of aten::view_as_real_copy (and its .out overload).

Semantics (verified against the target oracle):
  * complex input only, otherwise RuntimeError;
  * result is a freshly allocated contiguous real tensor of shape shape + (2,)
    whose component dtype is the real component dtype of the input;
  * a lazily conjugated input is accepted, its imaginary part is negated in the
    result while the input keeps its conjugate bit (never mutated);
  * the out overload is keyword-only, keeps the caller layout, returns the same
    object.
The kernels read raw component floats from a zero-copy real-typed alias of the
input storage, so no framework arithmetic is involved.

Three copy shapes, dispatched from metadata only:
  flat   - input and out linear: one contiguous float lane per program;
  row    - input's last dim contiguous but rows strided/padded: contiguous
           float runs per output row, row base resolved once per program;
  gather - general strides: per-element index decomposition, interleaved store.
"""

import logging

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

_CDT = {
    torch.complex64: torch.float32,
    torch.complex128: torch.float64,
    torch.complex32: torch.float16,
}

_FLAT_BLOCK = 1024
_FLAT_WARPS = 4
_ROW_BLOCK = 4096
_GATHER_BLOCK = 512
_ROW_MIN_INNER = 256  # component floats per row worth a row-wise copy


# --------------------------------------------------------------------------- #
# kernels
# --------------------------------------------------------------------------- #
@triton.jit
def _off5(i, s0, s1, s2, s3, s4, t0, t1, t2, t3, t4, BLOCK: tl.constexpr):
    """Row-major index decomposition (innermost dim first, padded to 5 dims)."""
    off = tl.zeros([BLOCK], tl.int64)
    r = i
    off += (r % s0).to(tl.int64) * t0
    r = r // s0
    off += (r % s1).to(tl.int64) * t1
    r = r // s1
    off += (r % s2).to(tl.int64) * t2
    r = r // s2
    off += (r % s3).to(tl.int64) * t3
    r = r // s3
    off += (r % s4).to(tl.int64) * t4
    return off


@triton.jit
def _off5s(r, s0, s1, s2, s3, s4, t0, t1, t2, t3, t4):
    """Scalar variant of _off5, evaluated once per program."""
    off = r.to(tl.int64) * 0
    off += (r % s0).to(tl.int64) * t0
    r = r // s0
    off += (r % s1).to(tl.int64) * t1
    r = r // s1
    off += (r % s2).to(tl.int64) * t2
    r = r // s2
    off += (r % s3).to(tl.int64) * t3
    r = r // s3
    off += (r % s4).to(tl.int64) * t4
    return off


@triton.jit
def _flat_copy(
    x_ptr,
    o_ptr,
    off_x,
    total,
    NEG_RE: tl.constexpr,
    NEG_IM: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    idx = pid * BLOCK + tl.arange(0, BLOCK)
    m = idx < total
    v = tl.load(x_ptr + off_x + idx, mask=m)
    if NEG_RE:
        v = tl.where((idx % 2) == 0, -v, v)
    if NEG_IM:
        v = tl.where((idx % 2) == 1, -v, v)
    tl.store(o_ptr + idx, v, mask=m)


@triton.jit
def _row_copy(
    x_ptr,
    o_ptr,
    off_x,
    nchunk,
    inner2,
    rs2,
    sz0,
    sz1,
    sz2,
    sz3,
    sz4,
    xs0,
    xs1,
    xs2,
    xs3,
    xs4,
    PACKED_ROWS: tl.constexpr,
    NEG_RE: tl.constexpr,
    NEG_IM: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    row = pid // nchunk
    chunk = pid - row * nchunk
    if PACKED_ROWS:
        base = row.to(tl.int64) * rs2
    else:
        base = _off5s(row, sz0, sz1, sz2, sz3, sz4, xs0, xs1, xs2, xs3, xs4)
    idx = chunk * BLOCK + tl.arange(0, BLOCK)
    m = idx < inner2
    v = tl.load(x_ptr + (off_x + base + idx), mask=m)
    if NEG_RE:
        v = tl.where((idx % 2) == 0, -v, v)
    if NEG_IM:
        v = tl.where((idx % 2) == 1, -v, v)
    tl.store(o_ptr + (row.to(tl.int64) * inner2 + idx), v, mask=m)


@triton.jit
def _gather_copy(
    x_ptr,
    o_ptr,
    N,
    off_x,
    sz0,
    sz1,
    sz2,
    sz3,
    sz4,
    xs0,
    xs1,
    xs2,
    xs3,
    xs4,
    os0,
    os1,
    os2,
    os3,
    os4,
    osl,
    NEG_RE: tl.constexpr,
    NEG_IM: tl.constexpr,
    OUT_LINEAR: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    i = pid * BLOCK + tl.arange(0, BLOCK)
    m = i < N
    ox = _off5(i, sz0, sz1, sz2, sz3, sz4, xs0, xs1, xs2, xs3, xs4, BLOCK)
    re = tl.load(x_ptr + (off_x + ox), mask=m, other=0.0)
    im = tl.load(x_ptr + (off_x + ox + 1), mask=m, other=0.0)
    if NEG_RE:
        re = -re
    if NEG_IM:
        im = -im
    if OUT_LINEAR:
        v = tl.interleave(re, im)
        j = 2 * pid * BLOCK + tl.arange(0, 2 * BLOCK)
        tl.store(o_ptr + j, v, mask=tl.interleave(m, m))
    else:
        oo = _off5(i, sz0, sz1, sz2, sz3, sz4, os0, os1, os2, os3, os4, BLOCK)
        tl.store(o_ptr + oo, re, mask=m)
        tl.store(o_ptr + oo + osl, im, mask=m)


@triton.jit
def _grad_copy(
    g_ptr,
    d_ptr,
    N,
    gl,
    sz0,
    sz1,
    sz2,
    sz3,
    sz4,
    gs0,
    gs1,
    gs2,
    gs3,
    gs4,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    i = pid * BLOCK + tl.arange(0, BLOCK)
    m = i < N
    og = _off5(i, sz0, sz1, sz2, sz3, sz4, gs0, gs1, gs2, gs3, gs4, BLOCK)
    re = tl.load(g_ptr + og, mask=m, other=0.0)
    im = tl.load(g_ptr + (og + gl), mask=m, other=0.0)
    v = tl.interleave(re, im)
    j = 2 * pid * BLOCK + tl.arange(0, 2 * BLOCK)
    tl.store(d_ptr + j, v, mask=tl.interleave(m, m))


# --------------------------------------------------------------------------- #
# host helpers
# --------------------------------------------------------------------------- #
def _alias(x, cdt):
    """(zero-copy real-typed pointer source, component offset inside it).

    A dtype view succeeds exactly when the storage of x can be reinterpreted as
    component floats: rank > 0, last-dim stride 1 and no lazy neg bit. The
    conj bit is cleared with a zero-copy conj() first.
    """
    if x.dim() == 0:
        y = x.conj() if x.is_conj() else x
        return y.view(1).view(cdt), 0
    try:
        y = x.conj() if x.is_conj() else x
        return y.view(cdt), 0
    except RuntimeError:
        return (
            torch.empty(0, dtype=cdt, device=x.device).set_(
                x.untyped_storage(), 0, (1,), (1,)
            ),
            2 * x.storage_offset(),
        )


def _pad5(size, stride):
    """Innermost-first, padded to 5 dims."""
    sz = list(size)[::-1]
    st = list(stride)[::-1]
    n = len(sz)
    return sz + [1] * (5 - n), st + [0] * (5 - n)


# The flat copy dominates every latency-bound workload, where the JIT dispatch
# cost is comparable to the whole copy. Triton returns the CompiledKernel of a
# launch, so the bound launcher can be reused for an identical argument
# signature (dtype, sign flags, component offset and total are part of the key,
# which keeps the compiled specialisation exactly in step).
_FLAT_RUNNERS = {}
_DIRECT_OK = True


def _flat_launch(base, o, off_x, total, neg_re, neg_im, cdt):
    global _DIRECT_OK
    key = (cdt, neg_re, neg_im, off_x, total)
    if _DIRECT_OK:
        runner = _FLAT_RUNNERS.get(key)
        if runner is not None:
            runner(base, o, off_x, total, neg_re, neg_im, _FLAT_BLOCK)
            return
    grid = ((total + _FLAT_BLOCK - 1) // _FLAT_BLOCK,)
    kern = _flat_copy[grid](
        base,
        o,
        off_x,
        total,
        NEG_RE=neg_re,
        NEG_IM=neg_im,
        BLOCK=_FLAT_BLOCK,
        num_warps=_FLAT_WARPS,
    )
    if _DIRECT_OK:
        try:
            _FLAT_RUNNERS[key] = kern[(grid[0], 1, 1)]
        except Exception:
            _DIRECT_OK = False


def _launch(x, o, N, cdt):
    base, off_x = _alias(x, cdt)
    conj = x.is_conj()
    neg = x.is_neg()
    neg_re = neg
    neg_im = conj != neg
    o_contig = o.is_contiguous()

    if o_contig and x.is_contiguous():
        _flat_launch(base, o, off_x, 2 * N, neg_re, neg_im, cdt)
        return

    # The strided kernels decompose up to five leading dimensions.
    rank = x.dim()
    if rank > 5:
        raise RuntimeError(
            "view_as_real_copy supports at most 5 dimensions for "
            "non-contiguous inputs, got %d" % rank
        )

    if o_contig and rank > 0 and x.stride(rank - 1) == 1:
        inner = x.shape[rank - 1]
        inner2 = 2 * inner
        # a row-wise copy needs one decomposed row index and contiguous runs
        if inner2 >= _ROW_MIN_INNER:
            sz, xs = _pad5(x.shape[:-1], x.stride()[:-1])
            xs = [2 * s for s in xs]
            packed = True
            for k in range(rank - 2):
                if x.stride(k) != x.stride(k + 1) * x.shape[k + 1]:
                    packed = False
                    break
            rs2 = 2 * x.stride(rank - 2) if rank >= 2 else 0
            nchunk = (inner2 + _ROW_BLOCK - 1) // _ROW_BLOCK
            grid = (N // inner * nchunk,)
            _row_copy[grid](
                base,
                o,
                off_x,
                nchunk,
                inner2,
                rs2,
                sz[0],
                sz[1],
                sz[2],
                sz[3],
                sz[4],
                xs[0],
                xs[1],
                xs[2],
                xs[3],
                xs[4],
                PACKED_ROWS=packed,
                NEG_RE=neg_re,
                NEG_IM=neg_im,
                BLOCK=_ROW_BLOCK,
                num_warps=4,
            )
            return

    sz, xs = _pad5(x.shape, x.stride())
    _, os_ = _pad5(o.shape[:-1], o.stride()[:-1])
    xs = [2 * s for s in xs]
    grid = ((N + _GATHER_BLOCK - 1) // _GATHER_BLOCK,)
    _gather_copy[grid](
        base,
        o,
        N,
        off_x,
        sz[0],
        sz[1],
        sz[2],
        sz[3],
        sz[4],
        xs[0],
        xs[1],
        xs[2],
        xs[3],
        xs[4],
        os_[0],
        os_[1],
        os_[2],
        os_[3],
        os_[4],
        o.stride(-1),
        NEG_RE=neg_re,
        NEG_IM=neg_im,
        OUT_LINEAR=o_contig,
        BLOCK=_GATHER_BLOCK,
        num_warps=4,
    )


def _backward(g, dt):
    cdt = _CDT[dt]
    shape = g.shape[:-1]
    N = 1
    for s in shape:
        N *= s
    dst = torch.empty(shape, dtype=dt, device=g.device)
    if N == 0:
        return dst
    if g.dtype != cdt:
        g = g.to(cdt)
    base_d = torch.empty(0, dtype=cdt, device=g.device).set_(
        dst.untyped_storage(), 0, (1,), (1,)
    )
    sz, gs = _pad5(shape, g.stride()[:-1])
    grid = ((N + _GATHER_BLOCK - 1) // _GATHER_BLOCK,)
    _grad_copy[grid](
        g,
        base_d,
        N,
        g.stride(-1),
        sz[0],
        sz[1],
        sz[2],
        sz[3],
        sz[4],
        gs[0],
        gs[1],
        gs[2],
        gs[3],
        gs[4],
        BLOCK=_GATHER_BLOCK,
        num_warps=4,
    )
    return dst


class _ViewAsRealCopy(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        cdt = _CDT[x.dtype]
        ctx.dt = x.dtype
        o = torch.empty(x.shape + (2,), dtype=cdt, device=x.device)
        N = x.numel()
        if N:
            _launch(x, o, N, cdt)
        return o

    @staticmethod
    def backward(ctx, g):
        return _backward(g, ctx.dt)


# --------------------------------------------------------------------------- #
# entry point
# --------------------------------------------------------------------------- #
def view_as_real_copy(self, *, out=None):
    logger.debug("GEMS_MTHREADS VIEW_AS_REAL_COPY")
    try:
        cdt = _CDT[self.dtype]
    except (KeyError, AttributeError):
        raise RuntimeError("view_as_real is only supported for complex tensors")

    x = self
    shape = x.shape

    if out is None:
        if x.requires_grad and torch.is_grad_enabled():
            return _ViewAsRealCopy.apply(x)
        o = torch.empty(shape + (2,), dtype=cdt, device=x.device)
        N = x.numel()
        if N:
            _launch(x, o, N, cdt)
        return o

    if not isinstance(out, torch.Tensor):
        raise RuntimeError("Expected a value of type 'Tensor' for argument 'out'")
    if out.dtype != cdt:
        raise RuntimeError(
            "Expected out tensor to have dtype %s, but got %s instead"
            % (cdt, out.dtype)
        )
    if out.requires_grad:
        raise RuntimeError(
            "functions with out=... arguments don't support automatic "
            "differentiation, but one of the arguments requires grad."
        )
    if tuple(out.shape) != tuple(shape) + (2,):
        raise RuntimeError(
            "Expected out tensor of shape %s but got %s"
            % (tuple(shape) + (2,), tuple(out.shape))
        )
    if out.device != x.device:
        raise RuntimeError(
            "Expected out tensor to have device %s, but got %s instead"
            % (x.device, out.device)
        )
    if out.numel() > 1 and 0 in out.stride():
        raise RuntimeError(
            "unsupported operation: more than one element of the written-to "
            "tensor refers to a single memory location."
        )
    N = x.numel()
    if N:
        _launch(x, out, N, cdt)
    return out
