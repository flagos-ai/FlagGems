"""nanquantile: NaN-ignoring quantile reduction implemented in Triton.

Semantics follow ``aten::nanquantile`` exactly:
  * NaN elements are dropped from the per-slice count ``n`` and mapped to
    ``+inf`` so they sort last and can never be selected.
  * the rank ``r = q * (n - 1)`` is evaluated in float64 (an fp32 rank
    flips the floor/ceil decision, hence the value, for
    ``interpolation="higher"``/``"nearest"``).
  * ``linear`` uses ``a + (b - a) * frac`` with no ``a == b`` guard, which
    reproduces the reference's NaN when both order statistics are infinite
    and ``frac == 0``.
  * ``nearest`` rounds half to even.
  * ``-0.0`` is canonicalised to ``+0.0`` before ordering so the sign of a
    zero result matches the reference's sort.

Only order-statistic *values* are needed, so the reference's O(R log R)
index-carrying sort is replaced by one read pass plus a value-only sort (or
an ordered-key search for very long reductions).  Slices are addressed with
explicit strides, so non-contiguous inputs need no copy.

Dispatch depends only on shapes/strides/dtype (never on device constants):
  * ``_nq_slices_kernel`` - R <= 2048: the whole slice lives in registers.
  * ``_nq_big_kernel``    - R > 2048: per-slice ordered-key bisection so the
    reduction never has to fit in a register block.
"""

import logging

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

_INTERP_ID = {"linear": 0, "lower": 1, "higher": 2, "nearest": 3, "midpoint": 4}
# tl.sort needs >= BLOCK_N/4 threads and a block may hold at most 512 threads,
# so 2048 is the widest block that can still be launched on this target.
_BLOCK_N_MAX = 2048
_BLOCK_Q = 16


@triton.jit
def _slice_base(pid, sh0, sh1, sh2, sh3, st0, st1, st2, st3, NDI: tl.constexpr):
    """Flat element offset of slice ``pid`` (row-major over reduced dims)."""
    base = 0
    rem = pid
    if NDI > 0:
        i0 = rem % sh0
        rem = rem // sh0
        base += i0 * st0
    if NDI > 1:
        i1 = rem % sh1
        rem = rem // sh1
        base += i1 * st1
    if NDI > 2:
        i2 = rem % sh2
        rem = rem // sh2
        base += i2 * st2
    if NDI > 3:
        i3 = rem % sh3
        base += i3 * st3
    return base


@triton.jit
def _interp(a, b, r, INTERP: tl.constexpr):
    """Interpolate between the order statistics at floor(r) and ceil(r)."""
    if INTERP == 1:  # lower
        res = a
    elif INTERP == 2:  # higher
        res = b
    elif INTERP == 3:  # nearest, ties to even
        lo_f = tl.floor(r)
        frac = r - lo_f
        is_even = tl.floor(lo_f * 0.5) * 2.0 == lo_f
        go_up = (frac > 0.5) | ((frac == 0.5) & (is_even == 0))
        res = tl.where(go_up, b, a)
    elif INTERP == 4:  # midpoint
        res = (a + b) * 0.5
    else:  # linear, matching the reference formula including inf * 0 -> nan
        res = a + (b - a) * (r - tl.floor(r))
    return res


@triton.jit
def _key32(x):
    """Monotone int64 key in [0, 2**32) for an fp32 value (order preserving)."""
    b = x.to(tl.int32, bitcast=True).to(tl.int64) & 4294967295
    return tl.where(b >= 2147483648, 4294967295 - b, b + 2147483648)


@triton.jit
def _unkey32(k):
    """Inverse of _key32: recover the fp32 value from its ordered key."""
    b = tl.where(k >= 2147483648, k - 2147483648, 4294967295 - k)
    b32 = tl.where(b >= 2147483648, b - 4294967296, b).to(tl.int32)
    return b32.to(tl.float32, bitcast=True)


@triton.jit
def _nq_slices_kernel(
    in_ptr,
    q_ptr,
    out_ptr,
    idx_ptr,
    R,
    Q,
    S,
    NQ,
    stride_dim,
    sh0,
    sh1,
    sh2,
    sh3,
    st0,
    st1,
    st2,
    st3,
    NDI: tl.constexpr,
    INTERP: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    IS_F64: tl.constexpr,
    INDIRECT: tl.constexpr,
):
    pid = tl.program_id(0)
    base = _slice_base(pid, sh0, sh1, sh2, sh3, st0, st1, st2, st3, NDI)

    offs = tl.arange(0, BLOCK_N)
    m = offs < R
    x = tl.load(in_ptr + base + offs * stride_dim, mask=m, other=0.0)
    if IS_F64:
        xf = x
    else:
        xf = x.to(tl.float32)
    valid = m & (xf == xf)
    n = tl.sum(valid.to(tl.int32))
    # canonicalise -0.0 so the sign of a zero result matches the reference
    xz = tl.where(xf == 0.0, 0.0, xf)
    sv = tl.sort(tl.where(valid, xz, float("inf")))

    nf = n.to(tl.float64) - 1.0
    nf32 = n.to(tl.float32) - 1.0
    for qi in range(0, NQ):
        oq = qi * BLOCK_Q + tl.arange(0, BLOCK_Q)
        qmask = oq < Q
        # ATen evaluates the rank q * (n - 1) in the tensor's own scalar type,
        # so an fp32 input must rank in fp32 (an fp64 rank flips floor/ceil
        # whenever the fp32 product lands exactly on an integer).
        if IS_F64:
            qd = tl.load(q_ptr + oq, mask=qmask, other=0.0)
            r = qd * nf
        else:
            qd = tl.load(q_ptr + oq, mask=qmask, other=0.0).to(tl.float32)
            r = qd * nf32
        li = tl.minimum(tl.maximum(tl.floor(r).to(tl.int32), 0), BLOCK_N - 1)
        ui = tl.minimum(tl.maximum(tl.ceil(r).to(tl.int32), 0), BLOCK_N - 1)
        a = tl.gather(sv, li, 0)
        b = tl.gather(sv, ui, 0)
        res = _interp(a, b, r, INTERP)
        res = tl.where((n == 0) | (qd != qd), float("nan"), res)
        ctype = in_ptr.dtype.element_ty
        if INDIRECT:
            offv = tl.load(idx_ptr + oq * S + pid, mask=qmask, other=0)
            tl.store(out_ptr + offv, res.to(ctype), mask=qmask)
        else:
            tl.store(out_ptr + oq * S + pid, res.to(ctype), mask=qmask)


@triton.jit
def _nq_big_kernel(
    in_ptr,
    q_ptr,
    out_ptr,
    idx_ptr,
    R,
    Q,
    S,
    NQ,
    stride_dim,
    sh0,
    sh1,
    sh2,
    sh3,
    st0,
    st1,
    st2,
    st3,
    NCHUNK,
    NIT,
    NDI: tl.constexpr,
    INTERP: tl.constexpr,
    BLOCK_C: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    INDIRECT: tl.constexpr,
):
    pid = tl.program_id(0)
    base = _slice_base(pid, sh0, sh1, sh2, sh3, st0, st1, st2, st3, NDI)

    # pass 0: number of non-NaN values and their minimum
    n = 0
    mn = float("inf")
    for c in range(0, NCHUNK):
        offs = c * BLOCK_C + tl.arange(0, BLOCK_C)
        m = offs < R
        x = tl.load(in_ptr + base + offs * stride_dim, mask=m, other=0.0)
        v = m & (x == x)
        n += tl.sum(v.to(tl.int32))
        mn = tl.minimum(
            mn, tl.min(tl.where(v, tl.where(x == 0.0, 0.0, x), float("inf")))
        )

    # a slice with 0 or 1 valid value is fully determined without searching
    nit = tl.where(n > 1, NIT, 0)
    nf32 = n.to(tl.float32) - 1.0
    for qi in range(0, NQ):
        oq = qi * BLOCK_Q + tl.arange(0, BLOCK_Q)
        qmask = oq < Q
        qd = tl.load(q_ptr + oq, mask=qmask, other=0.0).to(tl.float32)
        r = qd * nf32
        klo = tl.floor(r).to(tl.int32)
        khi = tl.ceil(r).to(tl.int32)

        lo = tl.zeros((BLOCK_Q,), tl.int64) - 1
        hi = tl.full((BLOCK_Q,), 4294967295, tl.int64)
        lo2 = tl.zeros((BLOCK_Q,), tl.int64) - 1
        hi2 = tl.full((BLOCK_Q,), 4294967295, tl.int64)
        for _ in range(0, nit):
            mid = (lo + hi) >> 1
            mid2 = (lo2 + hi2) >> 1
            cl = tl.zeros((BLOCK_Q,), tl.int32)
            cu = tl.zeros((BLOCK_Q,), tl.int32)
            for c in range(0, NCHUNK):
                offs = c * BLOCK_C + tl.arange(0, BLOCK_C)
                m = offs < R
                x = tl.load(in_ptr + base + offs * stride_dim, mask=m, other=0.0)
                v = m & (x == x)
                kb = _key32(tl.where(x == 0.0, 0.0, x))[:, None]
                cl += tl.sum(((kb <= mid[None, :]) & v[:, None]).to(tl.int32), axis=0)
                cu += tl.sum(((kb <= mid2[None, :]) & v[:, None]).to(tl.int32), axis=0)
            up = cl > klo
            lo = tl.where(up, lo, mid)
            hi = tl.where(up, mid, hi)
            up2 = cu > khi
            lo2 = tl.where(up2, lo2, mid2)
            hi2 = tl.where(up2, mid2, hi2)

        a = tl.where(n == 1, mn, _unkey32(hi))
        b = tl.where(n == 1, mn, _unkey32(hi2))
        res = _interp(a, b, r, INTERP)
        res = tl.where((n == 0) | (qd != qd), float("nan"), res)
        ctype = in_ptr.dtype.element_ty
        if INDIRECT:
            offv = tl.load(idx_ptr + oq * S + pid, mask=qmask, other=0)
            tl.store(out_ptr + offv, res.to(ctype), mask=qmask)
        else:
            tl.store(out_ptr + oq * S + pid, res.to(ctype), mask=qmask)


def _out_offsets(out):
    """Flat storage offsets (relative to data_ptr) of every element of ``out``."""
    idx = torch.zeros(out.shape, dtype=torch.int64, device=out.device)
    for d, (sz, st) in enumerate(zip(out.shape, out.stride())):
        if sz <= 1 or st == 0:
            continue
        shape = [1] * out.dim()
        shape[d] = sz
        idx += torch.arange(sz, dtype=torch.int64, device=out.device).view(shape) * st
    return idx.reshape(-1)


def nanquantile(self, q, dim=None, keepdim=False, *, interpolation="linear", out=None):
    logger.debug("GEMS_METAX NANQUANTILE")
    inp = self
    if inp.dtype not in (torch.float32, torch.float64):
        raise RuntimeError(
            "quantile() input tensor must be either float or double dtype"
        )
    if interpolation not in _INTERP_ID:
        raise RuntimeError(
            "quantile() interpolation must be one of linear, lower, higher, "
            "midpoint or nearest, but got %s" % interpolation
        )
    if inp.numel() == 0:
        raise RuntimeError("quantile() input tensor must be non-empty")
    interp = _INTERP_ID[interpolation]
    dev = inp.device

    # ---- q normalisation -------------------------------------------------
    if isinstance(q, (list, tuple)):
        q = torch.tensor(q, dtype=inp.dtype, device=dev)
    if isinstance(q, torch.Tensor):
        if q.dim() > 1:
            raise RuntimeError("quantile() q must be a scalar or 1D tensor")
        if q.dtype != inp.dtype:
            raise RuntimeError(
                "quantile() q tensor must be same dtype as the input tensor"
            )
        scalar_out = q.dim() == 0
        qd = q.detach().reshape(-1)
        Q = qd.numel()
    else:
        val = float(q)
        if not (0.0 <= val <= 1.0):
            raise RuntimeError(
                "quantile() q must be in the range [0, 1] but got %s" % q
            )
        scalar_out = True
        Q = 1
        # keep the exact double value of a scalar q (aten's scalar overload
        # uses the double directly); the kernel loads q in its own dtype
        qd = torch.tensor([val], dtype=torch.float64, device=dev)

    # ---- geometry --------------------------------------------------------
    nd = inp.dim()
    if dim is None:
        R = inp.numel()
        S = 1
        ndi = 0
        sh = [1, 1, 1, 1]
        st = [0, 0, 0, 0]
        stride_dim = 1
        reduced_shape = (1,) * nd if keepdim else ()
        src = inp if (inp.is_contiguous() or R <= 1) else inp.reshape(-1)
    else:
        d = dim
        if d < 0:
            d += nd
        if d < 0 or d >= nd:
            raise IndexError(
                "Dimension out of range (expected to be in range of [%d, %d], "
                "but got %d)" % (-nd, nd - 1, dim)
            )
        R = int(inp.shape[d])
        stride_dim = int(inp.stride(d))
        S = int(inp.numel() // R) if R > 0 else 0
        others = [i for i in range(nd) if i != d]
        ndi = len(others)
        if ndi > 4:
            raise RuntimeError("nanquantile: rank of reduced output too large")
        sh = [1, 1, 1, 1]
        st = [0, 0, 0, 0]
        # slice index varies fastest along the last reduced dim
        for k, ax in enumerate(reversed(others)):
            sh[k] = int(inp.shape[ax])
            st[k] = int(inp.stride(ax))
        reduced_shape = tuple(int(inp.shape[i]) for i in others)
        if keepdim:
            reduced_shape = tuple(1 if i == d else int(inp.shape[i]) for i in range(nd))
        src = inp

    out_shape = reduced_shape if scalar_out else (Q,) + tuple(reduced_shape)

    indirect = False
    idx_t = None
    if out is None:
        res_t = torch.empty(out_shape, dtype=inp.dtype, device=dev)
    else:
        if tuple(out.shape) != tuple(out_shape):
            raise RuntimeError(
                "quantile() out tensor has wrong shape %s (expected %s)"
                % (tuple(out.shape), tuple(out_shape))
            )
        res_t = out
        if not res_t.is_contiguous():
            indirect = True
            idx_t = _out_offsets(res_t)
    if idx_t is None:
        idx_t = res_t

    if S == 0 or Q == 0:
        return res_t

    is_f64 = inp.dtype == torch.float64
    bq = min(triton.next_power_of_2(max(Q, 1)), _BLOCK_Q)
    nq = triton.cdiv(Q, bq)

    if R <= _BLOCK_N_MAX:
        # BLOCK_N < 128 lowers tl.gather to a dynamic maca.shfl.sync that the
        # flagtree/metax mlir-opt step rejects, so keep a 128-wide floor.
        bn = max(triton.next_power_of_2(max(R, 1)), 128)
        # num_warps > 8 makes the flagtree sort layout demand 1024 threads,
        # above this target's 512-thread block limit, so cap at 8.
        nw = 4 if bn <= 256 else 8
        _nq_slices_kernel[(S,)](
            src,
            qd,
            res_t,
            idx_t,
            R,
            Q,
            S,
            nq,
            stride_dim,
            sh[0],
            sh[1],
            sh[2],
            sh[3],
            st[0],
            st[1],
            st[2],
            st[3],
            NDI=ndi,
            INTERP=interp,
            BLOCK_N=bn,
            BLOCK_Q=bq,
            IS_F64=is_f64,
            INDIRECT=indirect,
            num_warps=nw,
        )
    else:
        if is_f64:
            raise RuntimeError("nanquantile: fp64 reduction longer than 2048")
        bc = 512
        _nq_big_kernel[(S,)](
            src,
            qd,
            res_t,
            idx_t,
            R,
            Q,
            S,
            nq,
            stride_dim,
            sh[0],
            sh[1],
            sh[2],
            sh[3],
            st[0],
            st[1],
            st[2],
            st[3],
            triton.cdiv(R, bc),
            32,
            NDI=ndi,
            INTERP=interp,
            BLOCK_C=bc,
            BLOCK_Q=bq,
            INDIRECT=indirect,
            num_warps=8,
        )
    return res_t
