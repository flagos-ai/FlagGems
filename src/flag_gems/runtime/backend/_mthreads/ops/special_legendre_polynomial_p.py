import logging

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)


_GEOM = [
    (128, 4),
    (256, 4),
    (512, 4),
    (1024, 4),
    (2048, 4),
    (2048, 8),
    (4096, 8),
    (8192, 16),
]
_CONFIGS = [triton.Config({"BLOCK": b}, num_warps=w) for (b, w) in _GEOM]


@triton.autotune(configs=_CONFIGS, key=["numel"])
@triton.jit
def _legendre_flat_kernel(
    x_ptr,
    out_ptr,
    numel,
    N_DEG: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    if numel % BLOCK == 0:
        # BLOCK divides numel exactly: every offset of this program is in
        # bounds, so drop predication from the load and the store.
        x = tl.load(x_ptr + offs).to(tl.float32)

        if N_DEG == 0:
            res = tl.full([BLOCK], 1.0, tl.float32)
        elif N_DEG == 1:
            res = x
        elif N_DEG > 1:
            p0 = tl.full([BLOCK], 1.0, tl.float32)
            p1 = x
            # Bonnet's recurrence with torch's exact opmath ordering:
            #   (k) P_k = (2k-1) x P_{k-1} - (k-1) P_{k-2}
            for k in tl.static_range(2, N_DEG + 1):
                p2 = ((2.0 * k - 1.0) * x * p1 - (k - 1.0) * p0) / k
                p0 = p1
                p1 = p2
            res = p1
        else:
            # torch returns p1 == x for negative n
            res = x
        tl.store(out_ptr + offs, res.to(out_ptr.dtype.element_ty))
    else:
        mask = offs < numel
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)

        if N_DEG == 0:
            res = tl.full([BLOCK], 1.0, tl.float32)
        elif N_DEG == 1:
            res = x
        elif N_DEG > 1:
            p0 = tl.full([BLOCK], 1.0, tl.float32)
            p1 = x
            for k in tl.static_range(2, N_DEG + 1):
                p2 = ((2.0 * k - 1.0) * x * p1 - (k - 1.0) * p0) / k
                p0 = p1
                p1 = p2
            res = p1
        else:
            res = x
        tl.store(out_ptr + offs, res.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _legendre_small_kernel(
    x_ptr,
    out_ptr,
    numel,
    N_DEG: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Launch-bound inputs: one fixed geometry, no autotune wrapper on the
    # per-call path.
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    if numel % BLOCK == 0:
        x = tl.load(x_ptr + offs).to(tl.float32)

        if N_DEG == 0:
            res = tl.full([BLOCK], 1.0, tl.float32)
        elif N_DEG == 1:
            res = x
        elif N_DEG > 1:
            p0 = tl.full([BLOCK], 1.0, tl.float32)
            p1 = x
            for k in tl.static_range(2, N_DEG + 1):
                p2 = ((2.0 * k - 1.0) * x * p1 - (k - 1.0) * p0) / k
                p0 = p1
                p1 = p2
            res = p1
        else:
            res = x
        tl.store(out_ptr + offs, res.to(out_ptr.dtype.element_ty))
    else:
        mask = offs < numel
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)

        if N_DEG == 0:
            res = tl.full([BLOCK], 1.0, tl.float32)
        elif N_DEG == 1:
            res = x
        elif N_DEG > 1:
            p0 = tl.full([BLOCK], 1.0, tl.float32)
            p1 = x
            for k in tl.static_range(2, N_DEG + 1):
                p2 = ((2.0 * k - 1.0) * x * p1 - (k - 1.0) * p0) / k
                p0 = p1
                p1 = p2
            res = p1
        else:
            res = x
        tl.store(out_ptr + offs, res.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _legendre_strided_kernel(
    x_ptr,
    out_ptr,
    numel,
    d0,
    d1,
    d2,
    d3,
    d4,
    d5,
    d6,
    d7,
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
    N_DEG: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    rem = offs.to(tl.int64)
    xoff = tl.zeros([BLOCK], tl.int64)
    ooff = tl.zeros([BLOCK], tl.int64)
    # innermost first; padded slots have size 1 / stride 0 and are no-ops
    idx = rem % d7
    rem = rem // d7
    xoff += idx * xs7
    ooff += idx * os7
    idx = rem % d6
    rem = rem // d6
    xoff += idx * xs6
    ooff += idx * os6
    idx = rem % d5
    rem = rem // d5
    xoff += idx * xs5
    ooff += idx * os5
    idx = rem % d4
    rem = rem // d4
    xoff += idx * xs4
    ooff += idx * os4
    idx = rem % d3
    rem = rem // d3
    xoff += idx * xs3
    ooff += idx * os3
    idx = rem % d2
    rem = rem // d2
    xoff += idx * xs2
    ooff += idx * os2
    idx = rem % d1
    rem = rem // d1
    xoff += idx * xs1
    ooff += idx * os1
    idx = rem % d0
    xoff += idx * xs0
    ooff += idx * os0

    x = tl.load(x_ptr + xoff, mask=mask, other=0.0).to(tl.float32)

    if N_DEG == 0:
        res = tl.full([BLOCK], 1.0, tl.float32)
    elif N_DEG == 1:
        res = x
    elif N_DEG > 1:
        p0 = tl.full([BLOCK], 1.0, tl.float32)
        p1 = x
        for k in tl.static_range(2, N_DEG + 1):
            p2 = ((2.0 * k - 1.0) * x * p1 - (k - 1.0) * p0) / k
            p0 = p1
            p1 = p2
        res = p1
    else:
        res = x

    tl.store(out_ptr + ooff, res.to(out_ptr.dtype.element_ty), mask=mask)


def _merge_layout(shape, stride):
    """Collapse adjacent dims (innermost first) into (size, stride) pairs.

    Returns exactly 8 slots; unused slots are (1, 0), which are no-ops for the
    flat-index decomposition.
    """
    dims = []
    strides = []
    for size, st in zip(reversed(tuple(shape)), reversed(tuple(stride))):
        if size == 1:
            continue
        if dims and st == strides[-1] * dims[-1]:
            dims[-1] *= size
        else:
            dims.append(size)
            strides.append(st)
    if len(dims) > 8:
        raise NotImplementedError("layout needs more than 8 non-mergeable dims")
    while len(dims) < 8:
        dims.append(1)
        strides.append(0)
    return dims, strides


def _run_contig(x, out, deg, numel):
    if numel <= 16384:
        _legendre_small_kernel[((numel + 127) // 128,)](
            x, out, numel, deg, BLOCK=128, num_warps=4
        )
        return out
    _legendre_flat_kernel[lambda meta: (triton.cdiv(numel, meta["BLOCK"]),)](
        x, out, numel, deg
    )
    return out


def _run_strided(x, out, deg, numel):
    xd, xs = _merge_layout(x.shape, x.stride())
    od, ost = _merge_layout(out.shape, out.stride())
    del od
    BLOCK = 1024
    grid = ((numel + BLOCK - 1) // BLOCK,)
    _legendre_strided_kernel[grid](
        x,
        out,
        numel,
        xd[0],
        xd[1],
        xd[2],
        xd[3],
        xd[4],
        xd[5],
        xd[6],
        xd[7],
        xs[0],
        xs[1],
        xs[2],
        xs[3],
        xs[4],
        xs[5],
        xs[6],
        xs[7],
        ost[0],
        ost[1],
        ost[2],
        ost[3],
        ost[4],
        ost[5],
        ost[6],
        ost[7],
        N_DEG=deg,
        BLOCK=BLOCK,
        num_warps=4,
    )
    return out


def special_legendre_polynomial_p(x, n):
    logger.debug("GEMS_MTHREADS SPECIAL_LEGENDRE_POLYNOMIAL_P")
    deg = n if type(n) is int else int(n)
    out = torch.empty_like(x)
    numel = x.numel()
    if numel == 0:
        return out
    if x.is_contiguous():
        return _run_contig(x, out, deg, numel)
    return _run_strided(x, out, deg, numel)
