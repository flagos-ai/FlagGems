"""Triton implementation of aten::_foreach_cosh_ / aten::_foreach_cosh
(in-place and out-of-place, list of tensors).

Architecture:
  * small-list fused path: ONE Triton launch covers every contiguous element of
    the whole list (grid = (len(list), blocks_per_tensor)); 16 pointer slots are
    passed and the tensor is selected from program_id(0).  This removes the
    per-element launch cost that dominates small inputs.
  * large path: one launch per list element (grid = (cdiv(numel, BLOCK),)),
    which was measured to be launch-overhead free at that size.
  * non-contiguous elements use a generic strided kernel.

``run`` mutates every element in place and returns None.  ``run_out`` is the
out-of-place twin: it allocates one result per input and returns the list.  The
out-of-place path is only taken for large contiguous lists (the generic shared
executor is cheaper while the call is launch-shaped) and mirrors the in-place
tiling; fp16 evaluates libdevice ``cosh`` because the fp32 exp/divide body is
compute-bound there, while fp32/bf16 keep the exp body (measured faster).
"""

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice as _ld

_BLOCK = 1024
# Tiling for the large (per-tensor) path: same 8 elements per thread as
# _BLOCK/4 warps, but twice the warps per block and half the block count.
_BLOCK_LARGE = 32768
_LARGE_WARPS = 32
# Above this per-tensor element count the per-tensor launch path is used: at
# that size kernel time dominates by orders of magnitude over launch cost.
_FUSE_MAX = 65536
_MAX_SLOTS = 16
# Tiling for the fused small-list path: minimise the number of blocks (per-block
# dispatch cost dominates at these sizes) while keeping 4 elements per thread.
_BLOCK_SMALL = 4096
_SMALL_WARPS = 8


@triton.jit
def _cosh_chunk(p, n, base, BLOCK: tl.constexpr):
    offs = base + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(p + offs, mask=mask)
    xf = x.to(tl.float32)
    t = tl.exp(xf)
    y = 0.5 * (t + 1.0 / t)
    tl.store(p + offs, y.to(x.dtype), mask=mask)


@triton.jit
def _cosh_contig_kernel(x_ptr, n, BLOCK: tl.constexpr):
    _cosh_chunk(x_ptr, n, tl.program_id(0) * BLOCK, BLOCK)


@triton.jit
def _cosh_exact_kernel(x_ptr, BLOCK: tl.constexpr):
    # numel is an exact multiple of BLOCK: no bounds check, so the load/store
    # can be emitted as full-width vector accesses.
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs)
    xf = x.to(tl.float32)
    t = tl.exp(xf)
    y = 0.5 * (t + 1.0 / t)
    tl.store(x_ptr + offs, y.to(x.dtype))


@triton.jit
def _cosh_fused_kernel(
    p0,
    n0,
    p1,
    n1,
    p2,
    n2,
    p3,
    n3,
    p4,
    n4,
    p5,
    n5,
    p6,
    n6,
    p7,
    n7,
    p8,
    n8,
    p9,
    n9,
    p10,
    n10,
    p11,
    n11,
    p12,
    n12,
    p13,
    n13,
    p14,
    n14,
    p15,
    n15,
    BLOCK: tl.constexpr,
):
    t = tl.program_id(0)
    base = tl.program_id(1) * BLOCK
    if t == 0:
        _cosh_chunk(p0, n0, base, BLOCK)
    elif t == 1:
        _cosh_chunk(p1, n1, base, BLOCK)
    elif t == 2:
        _cosh_chunk(p2, n2, base, BLOCK)
    elif t == 3:
        _cosh_chunk(p3, n3, base, BLOCK)
    elif t == 4:
        _cosh_chunk(p4, n4, base, BLOCK)
    elif t == 5:
        _cosh_chunk(p5, n5, base, BLOCK)
    elif t == 6:
        _cosh_chunk(p6, n6, base, BLOCK)
    elif t == 7:
        _cosh_chunk(p7, n7, base, BLOCK)
    elif t == 8:
        _cosh_chunk(p8, n8, base, BLOCK)
    elif t == 9:
        _cosh_chunk(p9, n9, base, BLOCK)
    elif t == 10:
        _cosh_chunk(p10, n10, base, BLOCK)
    elif t == 11:
        _cosh_chunk(p11, n11, base, BLOCK)
    elif t == 12:
        _cosh_chunk(p12, n12, base, BLOCK)
    elif t == 13:
        _cosh_chunk(p13, n13, base, BLOCK)
    elif t == 14:
        _cosh_chunk(p14, n14, base, BLOCK)
    else:
        _cosh_chunk(p15, n15, base, BLOCK)


@triton.jit
def _cosh_strided_kernel(x_ptr, n, s0, s1, s2, s3, d1, d2, d3, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = (pid * BLOCK + tl.arange(0, BLOCK)).to(tl.int64)
    mask = offs < n
    i3 = offs % d3
    r = offs // d3
    i2 = r % d2
    r2 = r // d2
    i1 = r2 % d1
    i0 = r2 // d1
    addr = i0 * s0 + i1 * s1 + i2 * s2 + i3 * s3
    x = tl.load(x_ptr + addr, mask=mask, other=0.0)
    xf = x.to(tl.float32)
    y = 0.5 * (tl.exp(xf) + tl.exp(-xf))
    tl.store(x_ptr + addr, y.to(x.dtype), mask=mask)


def _next_pow2(v):
    p = 1
    while p < v:
        p *= 2
    return p


def _apply_strided(t):
    dims = [1, 1, 1, 1]
    strides = [0, 0, 0, 0]
    nd = t.dim()
    shape = list(t.shape)
    tstride = list(t.stride())
    for k in range(nd):
        dims[4 - nd + k] = shape[k]
        strides[4 - nd + k] = tstride[k]
    n = t.numel()
    block = min(_BLOCK, _next_pow2(max(n, 1)))
    grid = ((n + block - 1) // block,)
    _cosh_strided_kernel[grid](
        t,
        n,
        strides[0],
        strides[1],
        strides[2],
        strides[3],
        dims[1],
        dims[2],
        dims[3],
        BLOCK=block,
        num_warps=4,
    )


def _apply_one(t):
    if t.numel() == 0:
        return
    if t.is_contiguous():
        n = t.numel()
        if n % _BLOCK_LARGE == 0:
            _cosh_exact_kernel[(n // _BLOCK_LARGE,)](
                t, BLOCK=_BLOCK_LARGE, num_warps=_LARGE_WARPS
            )
            return
        if n % _BLOCK == 0:
            _cosh_exact_kernel[(n // _BLOCK,)](t, BLOCK=_BLOCK, num_warps=4)
            return
        block = min(_BLOCK, _next_pow2(max(n, 1)))
        grid = ((n + block - 1) // block,)
        _cosh_contig_kernel[grid](t, n, BLOCK=block, num_warps=4)
        return
    if t.dim() <= 4:
        _apply_strided(t)
        return
    for i in range(t.shape[0]):
        _apply_one(t[i])


def _apply_fused(group):
    """One launch for the whole contiguous group (len(group) <= _MAX_SLOTS)."""
    first = group[0]
    args = []
    maxn = 0
    for t in group:
        n = t.numel()
        args.append(t)
        args.append(n)
        if n > maxn:
            maxn = n
    for _ in range(_MAX_SLOTS - len(group)):
        args.append(first)
        args.append(0)
    if maxn == 0:
        return
    nblocks = (maxn + _BLOCK_SMALL - 1) // _BLOCK_SMALL
    _cosh_fused_kernel[(len(group), nblocks)](
        *args, BLOCK=_BLOCK_SMALL, num_warps=_SMALL_WARPS
    )


def run(self, *args, **kwargs):
    seq = self
    if isinstance(seq, torch.Tensor):
        seq = [seq]
    count = len(seq)
    if count == 0:
        return None
    contig = []
    has_other = False
    for t in seq:
        if t.is_contiguous():
            contig.append(t)
        else:
            has_other = True
    if contig:
        maxn = 0
        for t in contig:
            n = t.numel()
            if n > maxn:
                maxn = n
        if maxn <= _FUSE_MAX:
            start = 0
            total = len(contig)
            while start < total:
                _apply_fused(contig[start : start + _MAX_SLOTS])
                start += _MAX_SLOTS
        else:
            for t in contig:
                _apply_one(t)
    if has_other:
        for t in seq:
            if not t.is_contiguous():
                _apply_one(t)
    return None


# ---------------------------------------------------------------------------
# out-of-place (aten::_foreach_cosh)
# ---------------------------------------------------------------------------


@triton.jit
def _cosh_value(x, LD: tl.constexpr):
    """cosh of one element.

    ``LD`` selects libdevice ``cosh`` (computed in fp32).  Measured on this
    target at sixteen 4096x4096 tensors: fp16 ld 4.6 ms against 5.7 ms for the
    exp body, while fp32 is 8.3 ms against 6.3 ms and bf16 8.2 ms against
    7.3 ms, so only fp16 takes it.  Both bodies agree with native to the last
    bit on fp16/bf16 and to the fp32 test tolerance on fp32.
    """
    if LD:
        return _ld.cosh(x.to(tl.float32))
    # 0.5*(exp(x) + exp(-x)) as one exp and a reciprocal: same value as the
    # scalar kernels, one transcendental instead of two.
    xf = x.to(tl.float32)
    t = tl.exp(xf)
    return 0.5 * (t + 1.0 / t)


@triton.jit
def _cosh_out_exact_kernel(x_ptr, y_ptr, BLOCK: tl.constexpr, LD: tl.constexpr):
    # numel is an exact multiple of BLOCK: no bounds check, so the load/store
    # can be emitted as full-width vector accesses.
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offs)
    tl.store(y_ptr + offs, _cosh_value(x, LD).to(x.dtype))


@triton.jit
def _cosh_out_contig_kernel(x_ptr, y_ptr, n, BLOCK: tl.constexpr, LD: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    tl.store(y_ptr + offs, _cosh_value(x, LD).to(x.dtype), mask=mask)


def _apply_one_out(t):
    """Allocate the result for one contiguous tensor and fill it.

    Tiling mirrors :func:`_apply_one`: the large exact block when the element
    count divides, the small exact block when it divides, and a masked block
    otherwise.  ``t`` is contiguous, so ``empty_like`` is too and flat indices
    address both buffers identically.
    """
    out = torch.empty_like(t)
    n = t.numel()
    if n == 0:
        return out
    ld = t.dtype == torch.float16
    if n % _BLOCK_LARGE == 0:
        _cosh_out_exact_kernel[(n // _BLOCK_LARGE,)](
            t, out, BLOCK=_BLOCK_LARGE, LD=ld, num_warps=_LARGE_WARPS
        )
        return out
    if n % _BLOCK == 0:
        _cosh_out_exact_kernel[(n // _BLOCK,)](
            t, out, BLOCK=_BLOCK, LD=ld, num_warps=4
        )
        return out
    block = min(_BLOCK, _next_pow2(max(n, 1)))
    _cosh_out_contig_kernel[((n + block - 1) // block,)](
        t, out, n, BLOCK=block, LD=ld, num_warps=4
    )
    return out


def run_out(seq):
    """Out-of-place twin of :func:`run`; returns the list of fresh results.

    Every element must be contiguous, floating and on one device -- the caller
    checks that, and keeps the shared executor for everything else so the
    dtype, layout and error contract is unchanged.
    """
    return [_apply_one_out(t) for t in seq]
