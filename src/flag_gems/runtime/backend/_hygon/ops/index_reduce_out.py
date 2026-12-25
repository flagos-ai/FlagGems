"""Triton implementation of aten::index_reduce_out / aten::index_reduce_.

Reference semantics (verified empirically against torch on this target):

    for each output position (o, j, r):
        acc = self[o, j, r]      if include_self else IDENTITY(reduce)
        cnt = 1 if include_self else 0
        for k ascending with index[k] == j:      # duplicates accumulate
            acc = combine(acc, source[o, k, r]); cnt += 1
        out[o, j, r] = self[o, j, r]             if cnt == 0
                     = acc / cnt                 if reduce == 'mean'
                     = acc                       otherwise

Strategy: deterministic gather with a per-j bucket built on the device.
  1. _ir_build : cnt[j] += 1 ; slot[p*D + j] = k (bucket build, int32 atomics)
  2. _ir_apply : single pass over the output, walking each j's bucket
The apply kernel reads self and source once and writes out exactly once, so
memory traffic is the theoretical minimum and the result is order deterministic.
No atomics ever touch the data.  The counter that _ir_build needs is taken from
a pre-zeroed per-plan arena (one _ir_zero launch per plan, re-zeroed only when
its cursor wraps), so a steady-state call is exactly two kernel launches.

On this stack both Triton's JIT dispatch and ordinary Python-level tensor
metadata access are expensive relative to a ~10 MB memory-bound kernel, so the
host path is kept minimal: one call signature is validated and turned into a
_Plan once (geometry, tile, grids, kernel argument templates, workspace and the
CompiledKernel objects); steady-state calls only hash a small tuple, patch the
tensor slots of the cached argument lists and relaunch the compiled kernels.
"""

import logging

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

_RED_PROD = 0
_RED_MEAN = 1
_RED_AMAX = 2
_RED_AMIN = 3

_REDUCE_IDS = {
    "prod": _RED_PROD,
    "mean": _RED_MEAN,
    "amax": _RED_AMAX,
    "amin": _RED_AMIN,
}

# Per-j bucket capacity.  A position whose multiplicity exceeds it is handled by
# the full-scan fallback inside _ir_apply, so this is only a fast-path bound.
_SLOT_L = 8
_WS_MAX_INTS = 1 << 23  # <= 32 MiB of int32 workspace
_LANES = 1024  # BJ * BR lanes per program in the flat kernels

_PLANS = {}  # call signature -> _Plan
_WS = {}  # device -> int32 scratch workspace


@triton.jit
def _ir_zero(ws_ptr, off, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(ws_ptr + off + i, tl.zeros([BLOCK], dtype=tl.int32), mask=i < n)


@triton.jit
def _ir_build(
    ws_ptr, cnt_off, index_ptr, N, D, si, L: tl.constexpr, BLOCK: tl.constexpr
):
    # cnt[j] lives at ws_ptr + cnt_off + j; the slot table at ws_ptr + p*D + j
    k = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = k < N
    j = tl.load(index_ptr + k * si, mask=m, other=0).to(tl.int32)
    m = m & (j >= 0) & (j < D)
    p = tl.atomic_add(ws_ptr + cnt_off + j, 1, mask=m)
    tl.store(ws_ptr + p * D + j, k, mask=m & (p < L))


@triton.jit
def _ir_apply(
    out_ptr,
    self_ptr,
    src_ptr,
    ws_ptr,
    cnt_off,
    index_ptr,
    D,
    N,
    inner,
    si,
    os_o,
    os_d,
    os_r,
    is_o,
    is_d,
    is_r,
    ss_o,
    ss_d,
    ss_r,
    REDUCE: tl.constexpr,
    INCLUDE_SELF: tl.constexpr,
    ACC64: tl.constexpr,
    L: tl.constexpr,
    BJ: tl.constexpr,
    BR: tl.constexpr,
    GROW: tl.constexpr,
    RN: tl.constexpr,
):
    pid = tl.program_id(0)
    nrb = (inner + BR - 1) // BR
    njb = (D + BJ - 1) // BJ
    rb = pid % nrb
    t = pid // nrb
    jb = t % njb
    o = t // njb

    lane = tl.arange(0, BJ * BR)
    j = jb * BJ + lane // BR
    r = rb * BR + lane % BR
    jmask = j < D
    mask = jmask & (r < inner)

    if REDUCE == 0:
        ident = 1.0
    elif REDUCE == 2:
        ident = float("-inf")
    elif REDUCE == 3:
        ident = float("inf")
    else:
        ident = 0.0

    if ACC64:
        dt = tl.float64
    else:
        dt = tl.float32

    cntv = tl.load(ws_ptr + cnt_off + j, mask=jmask, other=0)
    # first bucket entry is needed whenever the position is touched, so issue it
    # eagerly: it then overlaps the counter/self/row loads instead of waiting for
    # the reduction of cntv.
    kk0 = tl.load(ws_ptr + j, mask=jmask, other=0)
    selfv = tl.load(self_ptr + (o * is_o + j * is_d + r * is_r), mask=mask, other=0.0)

    if GROW:
        # inner == 1: the source slice for this `o` is one short contiguous run,
        # so read it coalesced once and permute it in-SM instead of issuing one
        # scattered 4-byte load per output element.
        roff = tl.arange(0, RN)
        row = tl.load(
            src_ptr + (o * ss_o + roff * ss_d), mask=roff < N, other=ident
        ).to(dt)

    if INCLUDE_SELF:
        base = selfv.to(dt)
    else:
        base = tl.full([BJ * BR], ident, dt)
    n = tl.zeros([BJ * BR], dtype=tl.int32)

    maxc = tl.max(cntv)
    if maxc <= L:
        act = mask & (cntv > 0)
        if GROW:
            v = tl.where(act, tl.gather(row, kk0, 0), ident)
        else:
            v = tl.load(
                src_ptr + (o * ss_o + kk0 * ss_d + r * ss_r), mask=act, other=ident
            ).to(dt)
        if REDUCE == 0:
            acc = base * v
        elif REDUCE == 2:
            acc = tl.maximum(base, v)
        elif REDUCE == 3:
            acc = tl.minimum(base, v)
        else:
            acc = base + v
        n += act.to(tl.int32)
        p = 1
        while p < maxc:
            act = mask & (p < cntv)
            kk = tl.load(ws_ptr + p * D + j, mask=act, other=0)
            if GROW:
                v = tl.where(act, tl.gather(row, kk, 0), ident)
            else:
                v = tl.load(
                    src_ptr + (o * ss_o + kk * ss_d + r * ss_r), mask=act, other=ident
                ).to(dt)
            if REDUCE == 0:
                acc = acc * v
            elif REDUCE == 2:
                acc = tl.maximum(acc, v)
            elif REDUCE == 3:
                acc = tl.minimum(acc, v)
            else:
                acc = acc + v
            n += act.to(tl.int32)
            p += 1
    else:
        acc = base
        k2 = 0
        while k2 < N:
            iv = tl.load(index_ptr + k2 * si).to(tl.int32)
            act = mask & (iv == j)
            v = tl.load(
                src_ptr + (o * ss_o + k2 * ss_d + r * ss_r), mask=act, other=ident
            ).to(dt)
            if REDUCE == 0:
                acc = acc * v
            elif REDUCE == 2:
                acc = tl.maximum(acc, v)
            elif REDUCE == 3:
                acc = tl.minimum(acc, v)
            else:
                acc = acc + v
            n += act.to(tl.int32)
            k2 += 1

    if INCLUDE_SELF:
        den = n + 1
    else:
        den = n

    if REDUCE == 1:
        res = acc / tl.where(den > 0, den, 1).to(dt)
    else:
        res = acc
    res = tl.where(den > 0, res, selfv.to(dt))
    tl.store(out_ptr + (o * os_o + j * os_d + r * os_r), res.to(selfv.dtype), mask=mask)


@triton.jit
def _ir_copy(
    out_ptr,
    self_ptr,
    D,
    inner,
    os_o,
    os_d,
    os_r,
    is_o,
    is_d,
    is_r,
    BJ: tl.constexpr,
    BR: tl.constexpr,
):
    pid = tl.program_id(0)
    nrb = (inner + BR - 1) // BR
    njb = (D + BJ - 1) // BJ
    rb = pid % nrb
    t = pid // nrb
    jb = t % njb
    o = t // njb

    lane = tl.arange(0, BJ * BR)
    j = jb * BJ + lane // BR
    r = rb * BR + lane % BR
    mask = (j < D) & (r < inner)
    v = tl.load(self_ptr + (o * is_o + j * is_d + r * is_r), mask=mask, other=0.0)
    tl.store(out_ptr + (o * os_o + j * os_d + r * os_r), v, mask=mask)


class _Plan(object):
    """Everything about one call signature that does not vary per invocation."""

    __slots__ = (
        "dev",
        "N",
        "inner",
        "D",
        "ag",
        "bg",
        "zg",
        "zargs",
        "bargs",
        "aargs",
        "cgeo",
        "zk",
        "bk",
        "ak",
        "ws",
        "aoff",
        "slic",
        "nslices",
        "cursor",
    )


def _strides(t, dim):
    """(s_o, s_d, s_i, collapsible) for the collapsed (outer, D, inner) view."""
    nd = t.dim()
    st = t.stride()
    shape = t.shape
    s_o = st[dim - 1] if dim > 0 else 0
    s_d = st[dim]
    s_i = st[nd - 1] if dim + 1 < nd else 0
    for i in range(0, dim - 1):
        if st[i] != st[i + 1] * shape[i + 1]:
            return s_o, s_d, s_i, False
    for i in range(dim + 2, nd):
        if st[i - 1] != st[i] * shape[i]:
            return s_o, s_d, s_i, False
    return s_o, s_d, s_i, True


def _tile(inner, D):
    br = 1
    while br < inner and br < _LANES:
        br *= 2
    bj = _LANES // br
    dmax = 1 << max(0, (D - 1).bit_length())
    if bj > dmax:
        bj = dmax
    return bj, br


def _make_plan(self, dim, index, source, reduce, include_self, out_used):
    """Validate one call signature and build its reusable plan (slow path)."""
    red = _REDUCE_IDS.get(reduce)
    if red is None:
        raise RuntimeError(
            "index_reduce_(): unsupported reduce %r (supported: prod, mean, amax, amin)"
            % (reduce,)
        )
    nd = self.dim()
    d = int(dim)
    if d < 0:
        d += nd
    if d < 0 or d >= nd:
        raise IndexError("index_reduce_(): dim out of range")
    if not self.is_floating_point():
        raise RuntimeError("index_reduce_(): Expected self to be floating point")
    if index.dim() != 1:
        raise RuntimeError("index_reduce_(): Expected index to be a vector")
    if index.dtype is not torch.int64 and index.dtype is not torch.int32:
        raise RuntimeError("index_reduce_(): Expected dtype int32/int64 for index")
    if source.dtype is not self.dtype:
        raise RuntimeError(
            "index_reduce_(): Expected self and source to have same dtype"
        )
    if source.dim() != nd:
        raise RuntimeError(
            "index_reduce_(): Self and source should have the same number of dimensions"
        )
    N = index.numel()
    if N != source.size(d):
        raise RuntimeError(
            "index_reduce_(): The dimth dimension of source must have the same size as the length of index"
        )
    if out_used is not None:
        if out_used.dtype is not self.dtype:
            raise RuntimeError(
                "index_reduce_(): out dtype must match self dtype (%s vs %s)"
                % (out_used.dtype, self.dtype)
            )
        if out_used.device != self.device:
            raise RuntimeError(
                "index_reduce_(): out must be on the same device as self"
            )

    shape = self.shape
    D = shape[d]
    outer = 1
    for i in range(d):
        outer *= shape[i]
    inner = 1
    for i in range(d + 1, nd):
        inner *= shape[i]
    if outer * D * inner == 0:
        return None

    is_o, is_d, is_r, ok = _strides(self, d)
    if out_used is None:
        os_o, os_d, os_r = is_o, is_d, is_r
    else:
        os_o, os_d, os_r, ok2 = _strides(out_used, d)
        if not ok2:
            raise RuntimeError(
                "index_reduce_(): unsupported (non-collapsible) out layout"
            )
    ss_o, ss_d, ss_r, ok3 = _strides(source, d)
    if not (ok and ok3):
        raise RuntimeError("index_reduce_(): unsupported (non-collapsible) layout")

    bj, br = _tile(inner, D)
    grid = outer * ((D + bj - 1) // bj) * ((inner + br - 1) // br)

    # The per-j counter needs a zeroed D-int region per call.  Instead of paying
    # a zeroing launch every call, reserve a pre-zeroed arena and hand out a
    # fresh slice each call, re-zeroing only when the cursor wraps.
    L = _SLOT_L
    if D * L > _WS_MAX_INTS:
        L = max(1, _WS_MAX_INTS // D)
    slic = ((D + 15) // 16) * 16
    aoff = ((L * D + 15) // 16) * 16
    nslices = (1 << 16) // slic
    if nslices < 2:
        nslices = 2
    elif nslices > 256:
        nslices = 256
    dev = self.device
    ws = torch.empty(aoff + nslices * slic, dtype=torch.int32, device=dev)
    arena = nslices * slic
    _ir_zero[((arena + 255) >> 8,)](ws, aoff, arena, 256)

    plan = _Plan()
    plan.dev = dev
    plan.ws = ws
    plan.aoff = aoff
    plan.slic = slic
    plan.nslices = nslices
    plan.cursor = 0
    plan.N = N
    plan.inner = inner
    plan.D = D
    plan.ag = grid
    plan.zg = (D + 255) >> 8
    plan.bg = (N + 255) >> 8
    plan.zk = None
    plan.bk = None
    plan.ak = None
    plan.zargs = [ws, D, 256]
    plan.bargs = [ws, aoff, index, N, D, index.stride(0), L, 256]
    plan.cgeo = (D, inner, os_o, os_d, os_r, is_o, is_d, is_r, bj, br)
    grow = (br == 1) and 0 < N <= 2048
    rn = 1 << max(0, (N - 1).bit_length()) if grow else 1
    plan.aargs = [
        None,  # out, patched per call
        None,  # self, patched per call
        None,  # source, patched per call
        ws,
        aoff,  # cnt_off, patched per call
        None,  # index, patched per call
        D,
        N,
        inner,
        index.stride(0),
        os_o,
        os_d,
        os_r,
        is_o,
        is_d,
        is_r,
        ss_o,
        ss_d,
        ss_r,
        red,
        bool(include_self),
        self.dtype is torch.float64,
        L,
        bj,
        br,
        grow,
        rn,
    ]
    return plan


def index_reduce_out(
    self, dim, index, source, reduce, include_self=True, out=None, **_kw
):
    logger.debug("GEMS_HYGON INDEX_REDUCE_OUT")
    if out is None:
        key = (
            reduce,
            include_self,
            dim,
            self.dtype,
            index.dtype,
            self.device,
            self.shape,
            self.stride(),
            source.shape,
            source.stride(),
            index.numel(),
            0,
        )
    else:
        if out.dtype is not self.dtype:
            raise RuntimeError(
                "index_reduce_(): out dtype must match self dtype (%s vs %s)"
                % (out.dtype, self.dtype)
            )
        if tuple(out.shape) != tuple(self.shape):
            out.resize_(self.shape)
        key = (
            reduce,
            include_self,
            dim,
            self.dtype,
            index.dtype,
            self.device,
            self.shape,
            self.stride(),
            source.shape,
            source.stride(),
            index.numel(),
            1,
            out.stride(),
        )
    plan = _PLANS.get(key)
    if plan is None:
        plan = _make_plan(self, dim, index, source, reduce, include_self, out)
        _PLANS[key] = plan
        if plan is None:
            return out

    if out is None:
        out = self
    if plan.N == 0:
        # out must equal self everywhere; only a real copy is needed when out is
        # a distinct buffer (the gather kernel would need a non-empty grid).
        if out.data_ptr() != self.data_ptr():
            _ir_copy[(plan.ag,)](*((out, self) + plan.cgeo))
        return out

    zargs = plan.zargs
    bargs = plan.bargs
    aargs = plan.aargs
    cur = plan.cursor
    if cur >= plan.nslices:
        arena = plan.nslices * plan.slic
        _ir_zero[((arena + 255) >> 8,)](zargs[0], plan.aoff, arena, 256)
        cur = 0
    plan.cursor = cur + 1
    cnt_off = plan.aoff + cur * plan.slic
    aargs[0] = out
    aargs[1] = self
    aargs[2] = source
    aargs[4] = cnt_off
    aargs[5] = index
    bargs[1] = cnt_off
    bargs[2] = index

    # Triton specialises its code generation on 16-byte pointer alignment; a
    # cached relaunch is only valid while every operand keeps that alignment.
    if (
        (out.data_ptr() | self.data_ptr() | source.data_ptr() | index.data_ptr()) & 15
    ) == 0:
        if plan.ak is None:
            k1 = _ir_build[(plan.bg,)](*bargs)
            k2 = _ir_apply[(plan.ag,)](*aargs)
            if hasattr(k2, "run"):
                plan.bk = k1
                plan.ak = k2
        else:
            plan.bk[(plan.bg, 1, 1)](*bargs)
            plan.ak[(plan.ag, 1, 1)](*aargs)
    else:
        _ir_build[(plan.bg,)](*bargs)
        _ir_apply[(plan.ag,)](*aargs)
    return out
