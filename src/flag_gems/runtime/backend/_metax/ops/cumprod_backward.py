import logging

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Core math (axis-parametrized so both tile layouts share one implementation).
#
#   S   = reverse inclusive cumsum of grad*y            (S_k = sum_{j>=k} g_j y_j)
#   dx  = S_k / x_k                                     for x_k != 0
#   dx  = 0                                             where x_k == 0
#   z   = index of the FIRST zero of x in the fiber     (N when none)
#   dx_z = c * sum_{j>=z} g_j * R_j,  c = prod_{t<z} x_t,  R_j = prod_{z<t<=j} x_t
#
# The reference (aten::cumprod_backward) has a *global* branch: when any element
# of the input is zero it ignores the passed forward output and recomputes the
# running product exactly. `_cpb_core` therefore takes `y` already resolved by
# the caller (passed tensor or recomputed product).
# ---------------------------------------------------------------------------
@triton.jit
def _cpb_core(x, g, y, msk, n2d, N, AXIS: tl.constexpr):
    S = tl.cumsum(g * y, axis=AXIS, reverse=True)
    zero = (x == 0.0) & msk
    z = tl.min(tl.where(zero, n2d, N), axis=AXIS)
    dx = tl.where(zero, 0.0, S / tl.where(zero, 1.0, x))
    if tl.max(zero.to(tl.int32)) > 0:
        zz = tl.expand_dims(z, AXIS)
        # c = prod_{t<z} x_t: a cumulative product that is 1 from z on
        m1 = tl.where((n2d < zz) & msk, x, 1.0)
        cp1 = tl.cumprod(m1, axis=AXIS)
        c = tl.sum(tl.where(n2d == zz, cp1, 0.0), axis=AXIS)
        # R restarts at 1 at index z and self-truncates at a second zero
        m2 = tl.where((n2d > zz) & msk, x, 1.0)
        R = tl.cumprod(m2, axis=AXIS)
        # the j == z term (g_z * 1) is included: (n2d >= zz)
        dz = c * tl.sum(tl.where((n2d >= zz) & msk, g * R, 0.0), axis=AXIS)
        dx = tl.where((n2d == zz) & msk, tl.expand_dims(dz, AXIS), dx)
    return dx, zero


@triton.jit
def _flag_any(F, nfl, GFP: tl.constexpr):
    idx = tl.arange(0, GFP)
    return tl.max(tl.load(F + idx, mask=idx < nfl, other=0)) > 0


# Register-resident tiles: fiber axis 0, reduction dim on the last axis.
#   USE_REC=False -> reference fast path (uses the passed forward output) and
#                    publishes this program's "contains a zero" flag.
#   USE_REC=True  -> reference zero path (recomputes the product); bails out
#                    immediately unless some program reported a zero.
@triton.jit
def _cpb_kernel(
    G,
    X,
    Y,
    O,
    F,
    N,
    fibers,
    inner,
    nfl,
    gso,
    gsn,
    gsi,
    xso,
    xsn,
    xsi,
    yso,
    ysn,
    ysi,
    oso,
    osn,
    osi,
    BLKN: tl.constexpr,
    BLKI: tl.constexpr,
    USE_REC: tl.constexpr,
    ATOMIC: tl.constexpr,
    GFP: tl.constexpr,
):
    pid = tl.program_id(0)
    run = True
    if USE_REC:
        run = _flag_any(F, nfl, GFP)
    if run:
        fid = pid * BLKI + tl.arange(0, BLKI)
        fm = fid < fibers
        o = fid // inner
        i = fid - o * inner
        n = tl.arange(0, BLKN)
        m = fm[:, None] & (n < N)[None, :]
        gb = (o * gso + i * gsi)[:, None]
        xb = (o * xso + i * xsi)[:, None]
        yb = (o * yso + i * ysi)[:, None]
        ob = (o * oso + i * osi)[:, None]
        x = tl.load(X + xb + (n * xsn)[None, :], mask=m, other=0.0).to(tl.float32)
        g = tl.load(G + gb + (n * gsn)[None, :], mask=m, other=0.0).to(tl.float32)
        y = tl.load(Y + yb + (n * ysn)[None, :], mask=m, other=0.0).to(tl.float32)
        if USE_REC:
            y = tl.cumprod(tl.where(m, x, 1.0), axis=1)
        dx, zero = _cpb_core(x, g, y, m, n[None, :], N, 1)
        tl.store(O + ob + (n * osn)[None, :], dx.to(O.dtype.element_ty), mask=m)
        if not USE_REC:
            zf = tl.max(zero.to(tl.int32))
            if ATOMIC:
                tl.atomic_add(F, zf)
            else:
                tl.store(F + pid, zf)


# Chunked streaming kernel for fibers longer than one register tile (N > BLKN).
# Each program owns BLKI fibers and walks BLKN-wide chunks from the END of the
# fiber backwards, carrying the suffix sum across chunks, so a whole fiber costs
# exactly 4 element touches (grad, input, output, out) with no extra passes.
# It implements the reference fast path only; the zero-present semantics are
# supplied by the `USE_REC` companion launch, which is gated by the same flag.
@triton.jit
def _cpb_kernel_chunk(
    G,
    X,
    Y,
    O,
    F,
    N,
    fibers,
    inner,
    gso,
    gsn,
    gsi,
    xso,
    xsn,
    xsi,
    yso,
    ysn,
    ysi,
    oso,
    osn,
    osi,
    BLKN: tl.constexpr,
    BLKI: tl.constexpr,
):
    pid = tl.program_id(0)
    fid = pid * BLKI + tl.arange(0, BLKI)
    fm = fid < fibers
    o = fid // inner
    i = fid - o * inner
    gb = (o * gso + i * gsi)[:, None]
    xb = (o * xso + i * xsi)[:, None]
    yb = (o * yso + i * ysi)[:, None]
    ob = (o * oso + i * osi)[:, None]
    n = tl.arange(0, BLKN)
    carry = tl.zeros([BLKI], tl.float32)
    zf = 0
    nch = tl.cdiv(N, BLKN)
    for c in range(0, nch):
        nn = (nch - 1 - c) * BLKN + n
        m = fm[:, None] & (nn < N)[None, :]
        x = tl.load(X + xb + (nn * xsn)[None, :], mask=m, other=0.0).to(tl.float32)
        g = tl.load(G + gb + (nn * gsn)[None, :], mask=m, other=0.0).to(tl.float32)
        y = tl.load(Y + yb + (nn * ysn)[None, :], mask=m, other=0.0).to(tl.float32)
        gy = g * y
        S = tl.cumsum(gy, axis=1, reverse=True) + carry[:, None]
        zero = (x == 0.0) & m
        dx = tl.where(zero, 0.0, S / tl.where(zero, 1.0, x))
        tl.store(O + ob + (nn * osn)[None, :], dx.to(O.dtype.element_ty), mask=m)
        carry += tl.sum(gy, axis=1)
        zf = zf | tl.max(zero.to(tl.int32))
    tl.atomic_add(F, zf)


# Serial fallback for fibers longer than the register tile (N > BLKN).
@triton.jit
def _cpb_kernel_seq(
    G,
    X,
    Y,
    O,
    F,
    N,
    inner,
    nfl,
    gso,
    gsn,
    gsi,
    xso,
    xsn,
    xsi,
    yso,
    ysn,
    ysi,
    oso,
    osn,
    osi,
    USE_REC: tl.constexpr,
    ATOMIC: tl.constexpr,
    GFP: tl.constexpr,
):
    pid = tl.program_id(0)
    run = True
    if USE_REC:
        run = _flag_any(F, nfl, GFP)
    if run:
        o = pid // inner
        i = pid - o * inner
        gb = o * gso + i * gsi
        xb = o * xso + i * xsi
        yb = o * yso + i * ysi
        ob = o * oso + i * osi
        if USE_REC:
            # exact running product of the input, parked in the output buffer
            pr = 1.0
            for n in range(0, N):
                xv = tl.load(X + xb + n * xsn).to(tl.float32)
                pr = pr * xv
                tl.store(O + ob + n * osn, pr.to(O.dtype.element_ty))
        z = N
        found = 0
        cp = 1.0
        c = 1.0
        R = 1.0
        accz = 0.0
        for n in range(0, N):
            xv = tl.load(X + xb + n * xsn).to(tl.float32)
            if found == 0:
                if xv == 0.0:
                    found = 1
                    z = n
                    c = cp
                    R = 1.0
                    gv = tl.load(G + gb + n * gsn).to(tl.float32)
                    accz = gv
                else:
                    cp = cp * xv
            else:
                R = R * xv
                gv = tl.load(G + gb + n * gsn).to(tl.float32)
                accz = accz + gv * R
        dz = c * accz
        acc = 0.0
        for n in range(N - 1, -1, -1):
            xv = tl.load(X + xb + n * xsn).to(tl.float32)
            gv = tl.load(G + gb + n * gsn).to(tl.float32)
            if USE_REC:
                yv = tl.load(O + ob + n * osn).to(tl.float32)
            else:
                yv = tl.load(Y + yb + n * ysn).to(tl.float32)
            acc = acc + gv * yv
            if found > 0 and n == z:
                dv = dz
            elif xv == 0.0:
                dv = 0.0
            else:
                dv = acc / xv
            tl.store(O + ob + n * osn, dv.to(O.dtype.element_ty))
        if not USE_REC:
            if ATOMIC:
                tl.atomic_add(F, (found > 0).to(tl.int32))
            else:
                tl.store(F + pid, (found > 0).to(tl.int32))


def _collapsible(shape, strides, d):
    rank = len(shape)
    for k in range(d - 1):
        if strides[k] != strides[k + 1] * shape[k + 1]:
            return False
    for k in range(d + 1, rank - 1):
        if strides[k] != strides[k + 1] * shape[k + 1]:
            return False
    return True


def _fiber_view(t, d, rank):
    strides = t.stride()
    so = strides[d - 1] if d > 0 else 0
    sn = strides[d]
    si = strides[d + 1] if d + 1 < rank else 0
    return so, sn, si


def cumprod_backward(grad, input, dim=None, output=None):
    logger.debug("GEMS_METAX CUMPROD_BACKWARD")
    # tolerate the (grad, input, output, dim) call order as well
    if isinstance(dim, torch.Tensor) and not isinstance(output, torch.Tensor):
        dim, output = output, dim
    x_in = input
    rank = x_in.dim()
    d = int(dim) % rank
    shape = tuple(x_in.shape)
    N = shape[d]

    out = torch.empty_like(x_in)
    if x_in.numel() == 0 or N == 0:
        return out
    if output is None:
        raise ValueError("cumprod_backward requires the forward output tensor")

    outer = 1
    for k in range(d):
        outer *= shape[k]
    inner = 1
    for k in range(d + 1, rank):
        inner *= shape[k]
    fibers = outer * inner
    if fibers == 0:
        return out

    gso, gsn, gsi = _fiber_view(grad, d, rank)
    xso, xsn, xsi = _fiber_view(x_in, d, rank)
    yso, ysn, ysi = _fiber_view(output, d, rank)
    oso, osn, osi = _fiber_view(out, d, rank)

    if not (
        _collapsible(shape, grad.stride(), d)
        and _collapsible(shape, x_in.stride(), d)
        and _collapsible(shape, output.stride(), d)
    ):
        raise NotImplementedError("non-collapsible layout")

    dev = x_in.device
    BLKN = min(triton.next_power_of_2(N), 1024)
    if N > BLKN:
        # long fibers: streaming chunked kernel plus the flag-gated zero-path
        # companion (correct serial routine, only entered when a zero exists)
        grid = fibers
        flags = torch.zeros(1, dtype=torch.int32, device=dev)
        _cpb_kernel_chunk[(grid,)](
            grad,
            x_in,
            output,
            out,
            flags,
            N,
            fibers,
            inner,
            gso,
            gsn,
            gsi,
            xso,
            xsn,
            xsi,
            yso,
            ysn,
            ysi,
            oso,
            osn,
            osi,
            BLKN=BLKN,
            BLKI=1,
            num_warps=4,
        )
        _cpb_kernel_seq[(fibers,)](
            grad,
            x_in,
            output,
            out,
            flags,
            N,
            inner,
            1,
            gso,
            gsn,
            gsi,
            xso,
            xsn,
            xsi,
            yso,
            ysn,
            ysi,
            oso,
            osn,
            osi,
            USE_REC=True,
            ATOMIC=True,
            GFP=1,
            num_warps=1,
        )
        return out

    BLKI = max(1, min(1024 // BLKN, triton.next_power_of_2(fibers)))
    grid = triton.cdiv(fibers, BLKI)
    atomic = grid > 2048
    nslots = 1 if atomic else grid
    flags = (
        torch.zeros(nslots, dtype=torch.int32, device=dev)
        if atomic
        else torch.empty(nslots, dtype=torch.int32, device=dev)
    )
    GFP = triton.next_power_of_2(nslots)
    args = (
        grad,
        x_in,
        output,
        out,
        flags,
        N,
        fibers,
        inner,
        nslots,
        gso,
        gsn,
        gsi,
        xso,
        xsn,
        xsi,
        yso,
        ysn,
        ysi,
        oso,
        osn,
        osi,
    )
    num_warps = max(1, min(8, (BLKN * BLKI) // 256))
    _cpb_kernel[(grid,)](
        *args,
        BLKN=BLKN,
        BLKI=BLKI,
        USE_REC=False,
        ATOMIC=atomic,
        GFP=GFP,
        num_warps=num_warps,
    )
    _cpb_kernel[(grid,)](
        *args,
        BLKN=BLKN,
        BLKI=BLKI,
        USE_REC=True,
        ATOMIC=atomic,
        GFP=GFP,
        num_warps=num_warps,
    )
    return out
