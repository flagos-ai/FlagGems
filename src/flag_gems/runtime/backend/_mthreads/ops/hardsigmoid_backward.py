"""hardsigmoid_backward: out = grad_output * (1/6) where -3 < self < 3 else 0."""

import logging

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)


@triton.jit
def _hsb_flat_kernel(
    g_ptr, s_ptr, o_ptr, N, BLOCK: tl.constexpr, EVEN: tl.constexpr, INT64: tl.constexpr
):
    pid = tl.program_id(0)
    if INT64:
        offs = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    else:
        offs = pid * BLOCK + tl.arange(0, BLOCK)
    if EVEN:
        mask = None
    else:
        mask = offs < N
    a = tl.load(g_ptr + offs, mask=mask)
    b = tl.load(s_ptr + offs, mask=mask)
    af = a.to(tl.float32)
    bf = b.to(tl.float32)
    r = tl.where((bf > -3.0) & (bf < 3.0), af * 0.16666667, 0.0)
    tl.store(o_ptr + offs, r, mask=mask)


@triton.jit
def _hsb_strided_kernel(
    g_ptr,
    s_ptr,
    o_ptr,
    N,
    n1,
    n2,
    n3,
    n4,
    ga1,
    ga2,
    ga3,
    ga4,
    gs1,
    gs2,
    gs3,
    gs4,
    BLOCK: tl.constexpr,
    NDIM: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    if NDIM == 1:
        ia = offs * ga1
        ib = offs * gs1
    elif NDIM == 2:
        i2 = offs % n2
        i1 = offs // n2
        ia = i1 * ga1 + i2 * ga2
        ib = i1 * gs1 + i2 * gs2
    elif NDIM == 3:
        i3 = offs % n3
        r3 = offs // n3
        i2 = r3 % n2
        i1 = r3 // n2
        ia = i1 * ga1 + i2 * ga2 + i3 * ga3
        ib = i1 * gs1 + i2 * gs2 + i3 * gs3
    else:
        i4 = offs % n4
        r4 = offs // n4
        i3 = r4 % n3
        r3 = r4 // n3
        i2 = r3 % n2
        i1 = r3 // n2
        ia = i1 * ga1 + i2 * ga2 + i3 * ga3 + i4 * ga4
        ib = i1 * gs1 + i2 * gs2 + i3 * gs3 + i4 * gs4
    a = tl.load(g_ptr + ia, mask=mask)
    b = tl.load(s_ptr + ib, mask=mask)
    af = a.to(tl.float32)
    bf = b.to(tl.float32)
    r = tl.where((bf > -3.0) & (bf < 3.0), af * 0.16666667, 0.0)
    tl.store(o_ptr + offs, r, mask=mask)


def _aligned_strides(t, shape):
    """Strides of t broadcast to `shape` (0 for broadcast/missing dims)."""
    ts = t.shape
    st = t.stride()
    lead = len(shape) - len(ts)
    res = []
    for i in range(len(shape)):
        j = i - lead
        if j < 0:
            res.append(0)
        elif ts[j] == 1:
            res.append(0)
        else:
            res.append(st[j])
    return res


def _fold(shape, sa, sb):
    """Drop size-1 dims and merge adjacent mergeable dims, preserving addressing."""
    dims = []
    for size, pa, pb in zip(shape, sa, sb):
        if size == 1:
            continue
        dims.append([size, pa, pb])
    out = []
    for d in reversed(dims):
        if out:
            cur = out[-1]
            if cur[1] == d[1] * d[0] and cur[2] == d[2] * d[0]:
                out[-1] = [cur[0] * d[0], d[1], d[2]]
                continue
        out.append(list(d))
    out.reverse()
    return out


def hardsigmoid_backward(grad_output, self):
    logger.debug("GEMS_MTHREADS HARDSIGMOID_BACKWARD")
    a = grad_output
    b = self
    sa = a.shape
    sb = b.shape

    if sa == sb and a.is_contiguous() and b.is_contiguous():
        out = torch.empty_like(a)
        N = out.numel()
        if N:
            BLOCK = 1024
            grid = ((N + (BLOCK - 1)) // BLOCK,)
            _hsb_flat_kernel[grid](
                a,
                b,
                out,
                N,
                BLOCK=BLOCK,
                EVEN=(N % BLOCK == 0),
                INT64=(N > 2147483647),
                num_warps=4,
            )
        return out

    if sa == sb:
        shape = sa
    else:
        shape = torch.broadcast_shapes(sa, sb)
    if a.dtype == b.dtype:
        odtype = a.dtype
    else:
        odtype = torch.result_type(a, b)
    out = torch.empty(shape, dtype=odtype, device=a.device)
    N = out.numel()
    if N == 0:
        return out

    dims = _fold(shape, _aligned_strides(a, shape), _aligned_strides(b, shape))
    ndim = len(dims)
    if ndim == 0:
        dims = [[1, 0, 0]]
        ndim = 1

    if ndim == 1 and dims[0][1] == 1 and dims[0][2] == 1:
        BLOCK = 1024
        grid = ((N + (BLOCK - 1)) // BLOCK,)
        _hsb_flat_kernel[grid](
            a,
            b,
            out,
            N,
            BLOCK=BLOCK,
            EVEN=(N % BLOCK == 0),
            INT64=(N > 2147483647),
            num_warps=4,
        )
        return out
    if ndim > 4:
        raise RuntimeError("hardsigmoid_backward: rank > 4 unsupported")

    sl = [[1, 0, 0], [1, 0, 0], [1, 0, 0], [1, 0, 0]]
    for k, d in enumerate(dims):
        sl[4 - ndim + k] = d
    (n1, ga1, gs1), (n2, ga2, gs2), (n3, ga3, gs3), (n4, ga4, gs4) = sl

    BLOCK = 1024
    grid = ((N + (BLOCK - 1)) // BLOCK,)
    _hsb_strided_kernel[grid](
        a,
        b,
        out,
        N,
        n1,
        n2,
        n3,
        n4,
        ga1,
        ga2,
        ga3,
        ga4,
        gs1,
        gs2,
        gs3,
        gs4,
        BLOCK=BLOCK,
        NDIM=ndim,
        num_warps=4,
    )
    return out
