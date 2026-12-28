# Kunlunxin (XPU) in-place foreach-minimum override.
#
# Formal integration of the frozen generation166 candidate:
#   /share/project/yy/KernelOpt/kernelgen/KGEN/traj/klx/generation166-20round-20261129/runs/foreach_minimum_list_/stages/optimize/work/1R/agent0/.best_kernel.py
#   sha256 9deb92417dcbad12c521c4ab78a866dfb5367192165da822430eeb04e26ad94d
# Registered through SpecOpRegistrar by exporting _foreach_minimum__List from
# _kunlunxin/ops/__init__.py. Candidate kernel/helper bodies are unchanged
# (only the in-place entry point is renamed run -> _run); the wrapper and
# logger below are the integration additions, the logger being required by
# the master registration-liveness test.
#
# Repair pass 2026-12-07:
# * The rank>4 recursion now squeezes size-1 axes and expands a broadcast
#   operand to the written-to shape before slicing, so it selects the same
#   axis in both operands.  The previous code dropped the size-1 axis only
#   from the collapsed dimension list and then selected axis 0 of the
#   unsqueezed tensor, which raised "shape mismatch" for a valid
#   non-contiguous view such as (1,2,4,6,3,5).
# * Inputs the specialised kernels cannot represent (internal overlap in the
#   written-to tensor, mixed/unsupported dtypes, mixed devices, empty or
#   ragged lists) are delegated to the generic FlagGems executor, which is
#   the master implementation of this overload and therefore carries the
#   exact dtype/promotion, overlap and error contract.
import logging

import torch
import triton
import triton.language as tl

from flag_gems.ops._foreach_binary import (
    _foreach_minimum__List as _generic_minimum_list,
)
from flag_gems.utils.foreach import has_internal_overlap

BLOCK = 2048
WARPS = 8
MAXSLOT = 16
# Below this element count a per-pair launch costs more than the kernel itself,
# so the whole group is fused into a single launch.
FUSE_MAX = 1 << 17

# Per-dtype launch configuration for the large per-pair path:
# (elements per program, warps, force fp32 arithmetic for the minimum)
_CFG = {
    torch.float16: (16384, 8, False),
    torch.bfloat16: (16384, 8, True),
}
_DEFAULT_CFG = (16384, 8, False)

# Dtypes the specialised kernels can address directly.  bool is rejected by the
# generic executor (minimum has no bool kernel) and complex needs the generic
# real-component plumbing, so both take the master path.
_SUPPORTED_DTYPES = (
    torch.float16,
    torch.bfloat16,
    torch.float32,
    torch.float64,
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
    torch.uint8,
)


@triton.jit
def _min_body(
    aptr,
    bptr,
    offs,
    n,
    EVEN: tl.constexpr,
    IS_FLOAT: tl.constexpr,
):
    if EVEN:
        a = tl.load(aptr + offs)
        b = tl.load(bptr + offs)
        if IS_FLOAT:
            r = tl.minimum(a, b, propagate_nan=tl.PropagateNan.ALL)
        else:
            r = tl.minimum(a, b)
        tl.store(aptr + offs, r.to(aptr.dtype.element_ty))
    else:
        m = offs < n
        a = tl.load(aptr + offs, mask=m)
        b = tl.load(bptr + offs, mask=m)
        if IS_FLOAT:
            r = tl.minimum(a, b, propagate_nan=tl.PropagateNan.ALL)
        else:
            r = tl.minimum(a, b)
        tl.store(aptr + offs, r.to(aptr.dtype.element_ty), mask=m)


@triton.jit
def _min_contig_kernel(
    a_ptr,
    b_ptr,
    n,
    BLOCK: tl.constexpr,
    EVEN: tl.constexpr,
    IS_FLOAT: tl.constexpr,
    WIDE: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    if EVEN:
        a = tl.load(a_ptr + offs)
        b = tl.load(b_ptr + offs)
        if IS_FLOAT:
            if WIDE:
                r = tl.minimum(
                    a.to(tl.float32),
                    b.to(tl.float32),
                    propagate_nan=tl.PropagateNan.ALL,
                )
            else:
                r = tl.minimum(a, b, propagate_nan=tl.PropagateNan.ALL)
        else:
            r = tl.minimum(a, b)
        tl.store(a_ptr + offs, r.to(a_ptr.dtype.element_ty))
    else:
        m = offs < n
        a = tl.load(a_ptr + offs, mask=m)
        b = tl.load(b_ptr + offs, mask=m)
        if IS_FLOAT:
            if WIDE:
                r = tl.minimum(
                    a.to(tl.float32),
                    b.to(tl.float32),
                    propagate_nan=tl.PropagateNan.ALL,
                )
            else:
                r = tl.minimum(a, b, propagate_nan=tl.PropagateNan.ALL)
        else:
            r = tl.minimum(a, b)
        tl.store(a_ptr + offs, r.to(a_ptr.dtype.element_ty), mask=m)


@triton.jit
def _min_fused_kernel(
    a0,
    b0,
    a1,
    b1,
    a2,
    b2,
    a3,
    b3,
    a4,
    b4,
    a5,
    b5,
    a6,
    b6,
    a7,
    b7,
    a8,
    b8,
    a9,
    b9,
    a10,
    b10,
    a11,
    b11,
    a12,
    b12,
    a13,
    b13,
    a14,
    b14,
    a15,
    b15,
    n,
    tiles,
    BLOCK: tl.constexpr,
    EVEN: tl.constexpr,
    IS_FLOAT: tl.constexpr,
):
    pid = tl.program_id(0)
    pair = pid // tiles
    tile = pid - pair * tiles
    offs = tile * BLOCK + tl.arange(0, BLOCK)
    if pair == 0:
        _min_body(a0, b0, offs, n, EVEN, IS_FLOAT)
    if pair == 1:
        _min_body(a1, b1, offs, n, EVEN, IS_FLOAT)
    if pair == 2:
        _min_body(a2, b2, offs, n, EVEN, IS_FLOAT)
    if pair == 3:
        _min_body(a3, b3, offs, n, EVEN, IS_FLOAT)
    if pair == 4:
        _min_body(a4, b4, offs, n, EVEN, IS_FLOAT)
    if pair == 5:
        _min_body(a5, b5, offs, n, EVEN, IS_FLOAT)
    if pair == 6:
        _min_body(a6, b6, offs, n, EVEN, IS_FLOAT)
    if pair == 7:
        _min_body(a7, b7, offs, n, EVEN, IS_FLOAT)
    if pair == 8:
        _min_body(a8, b8, offs, n, EVEN, IS_FLOAT)
    if pair == 9:
        _min_body(a9, b9, offs, n, EVEN, IS_FLOAT)
    if pair == 10:
        _min_body(a10, b10, offs, n, EVEN, IS_FLOAT)
    if pair == 11:
        _min_body(a11, b11, offs, n, EVEN, IS_FLOAT)
    if pair == 12:
        _min_body(a12, b12, offs, n, EVEN, IS_FLOAT)
    if pair == 13:
        _min_body(a13, b13, offs, n, EVEN, IS_FLOAT)
    if pair == 14:
        _min_body(a14, b14, offs, n, EVEN, IS_FLOAT)
    if pair == 15:
        _min_body(a15, b15, offs, n, EVEN, IS_FLOAT)


@triton.jit
def _min_strided_kernel(
    a_ptr,
    b_ptr,
    n,
    s0,
    s1,
    s2,
    s3,
    as0,
    as1,
    as2,
    as3,
    bs0,
    bs1,
    bs2,
    bs3,
    BLOCK: tl.constexpr,
    NDIM: tl.constexpr,
    IS_FLOAT: tl.constexpr,
):
    pid = tl.program_id(0)
    idx = (pid * BLOCK).to(tl.int64) + tl.arange(0, BLOCK).to(tl.int64)
    m = idx < n
    rem = idx
    offa = tl.zeros((BLOCK,), dtype=tl.int64)
    offb = tl.zeros((BLOCK,), dtype=tl.int64)
    if NDIM > 0:
        i = rem % s0
        rem = rem // s0
        offa += i * as0
        offb += i * bs0
    if NDIM > 1:
        i = rem % s1
        rem = rem // s1
        offa += i * as1
        offb += i * bs1
    if NDIM > 2:
        i = rem % s2
        rem = rem // s2
        offa += i * as2
        offb += i * bs2
    if NDIM > 3:
        i = rem % s3
        rem = rem // s3
        offa += i * as3
        offb += i * bs3
    a = tl.load(a_ptr + offa, mask=m)
    b = tl.load(b_ptr + offb, mask=m)
    if IS_FLOAT:
        r = tl.minimum(a, b, propagate_nan=tl.PropagateNan.ALL)
    else:
        r = tl.minimum(a, b)
    tl.store(a_ptr + offa, r.to(a_ptr.dtype.element_ty), mask=m)


def _launch_pair(a, b, n):
    block, warps, wide = _CFG.get(a.dtype, _DEFAULT_CFG)
    grid = ((n + block - 1) // block,)
    _min_contig_kernel[grid](
        a,
        b,
        n,
        BLOCK=block,
        EVEN=(n % block == 0),
        IS_FLOAT=a.dtype.is_floating_point,
        WIDE=wide,
        num_warps=warps,
    )


def _launch_fused_list(alist, blist, n, dtype, p):
    """One fused launch over a homogeneous group of small contiguous pairs."""
    if p == 1:
        _launch_pair(alist[0], blist[0], n)
        return
    args = []
    for k in range(MAXSLOT):
        if k < p:
            args.append(alist[k])
            args.append(blist[k])
        else:
            args.append(alist[0])
            args.append(blist[0])
    tiles = (n + BLOCK - 1) // BLOCK
    _min_fused_kernel[(p * tiles,)](
        *args,
        n,
        tiles,
        BLOCK=BLOCK,
        EVEN=(n % BLOCK == 0),
        IS_FLOAT=dtype.is_floating_point,
        num_warps=WARPS,
    )


def _collapse(shape, sa, sb):
    """Collapse adjacent dims, outermost first. Returns list of (size, stride_a, stride_b)."""
    dims = []
    for sz, x, y in zip(shape, sa, sb):
        if sz == 1:
            continue
        dims.append((sz, x, y))
    out = []
    for d in dims:
        if out and out[-1][1] == d[1] * d[0] and out[-1][2] == d[2] * d[0]:
            out[-1] = (out[-1][0] * d[0], d[1], d[2])
        else:
            out.append(d)
    return out


def _strided_pair(a, b, n):
    # Align the logical index space first: a broadcastable ``b`` becomes a
    # stride-0 view of the written-to shape, so every later slice selects the
    # same elements of both operands.  ``expand`` copies nothing.
    if a.shape != b.shape:
        b = b.expand(a.shape)
    if a.is_contiguous() and b.is_contiguous():
        _launch_pair(a, b, n)
        return
    # Size-1 axes contribute no elements and must not consume one of the four
    # kernel slots.  Squeeze them from *both* operands (views only); the old
    # code removed them from the collapsed list but still indexed the
    # unsqueezed tensor, so a leading size-1 axis selected the wrong dimension.
    if any(s == 1 for s in a.shape):
        a = a.squeeze()
        b = b.squeeze()
    dims = _collapse(a.shape, a.stride(), b.stride())
    while len(dims) > 4:
        # Split the outermost surviving axis and recurse.  ``_collapse`` may
        # merge that axis with the following ones, so the loop bound is the
        # post-squeeze axis-0 size, never ``dims[0][0]``.
        for k in range(a.shape[0]):
            sub_a = a.select(0, k)
            sub_b = b.select(0, k)
            _strided_pair(sub_a, sub_b, sub_a.numel())
        return
    if not dims:
        return
    if len(dims) == 1 and dims[0][1] == 1 and dims[0][2] == 1:
        _launch_pair(a, b, n)
        return
    d = list(reversed(dims))  # innermost first
    sz = [1, 1, 1, 1]
    xa = [0, 0, 0, 0]
    xb = [0, 0, 0, 0]
    for i, (s, u, v) in enumerate(d):
        sz[i] = s
        xa[i] = u
        xb[i] = v
    grid = ((n + BLOCK - 1) // BLOCK,)
    _min_strided_kernel[grid](
        a,
        b,
        n,
        sz[0],
        sz[1],
        sz[2],
        sz[3],
        xa[0],
        xa[1],
        xa[2],
        xa[3],
        xb[0],
        xb[1],
        xb[2],
        xb[3],
        BLOCK=BLOCK,
        NDIM=len(d),
        IS_FLOAT=a.dtype.is_floating_point,
        num_warps=WARPS,
    )


def _general(self, other, n_pairs):
    group = []
    sig = None
    for i in range(n_pairs):
        a = self[i]
        b = other[i]
        numel = a.numel()
        if numel == 0:
            continue
        if a.shape == b.shape and a.is_contiguous() and b.is_contiguous():
            if numel > FUSE_MAX:
                if group:
                    _launch_fused_list(
                        [g[0] for g in group],
                        [g[1] for g in group],
                        group[0][0].numel(),
                        group[0][0].dtype,
                        len(group),
                    )
                    group = []
                sig = None
                _launch_pair(a, b, numel)
                continue
            cur = (a.dtype, b.dtype, numel, a.stride(), b.stride())
            if group and (cur != sig or len(group) >= MAXSLOT):
                _launch_fused_list(
                    [g[0] for g in group],
                    [g[1] for g in group],
                    group[0][0].numel(),
                    group[0][0].dtype,
                    len(group),
                )
                group = []
            sig = cur
            group.append((a, b))
            continue
        if group:
            _launch_fused_list(
                [g[0] for g in group],
                [g[1] for g in group],
                group[0][0].numel(),
                group[0][0].dtype,
                len(group),
            )
            group = []
        sig = None
        _strided_pair(a, b, numel)
    if group:
        _launch_fused_list(
            [g[0] for g in group],
            [g[1] for g in group],
            group[0][0].numel(),
            group[0][0].dtype,
            len(group),
        )


def _needs_generic(self, other):
    """Whether the master executor must handle this call.

    The specialised kernels address only homogeneous lists of distinct,
    non-overlapping tensors.  Everything the master contract defines
    differently -- empty/ragged lists, mixed dtypes or devices, bool/complex,
    or an in-place destination with internal overlap (``expand``) -- is handed
    to the generic FlagGems executor, which is the master implementation of
    this overload and therefore carries its exact promotion, overlap and error
    semantics.
    """
    if not isinstance(self, (list, tuple)) or not isinstance(other, (list, tuple)):
        return True
    if len(self) != len(other) or len(self) == 0:
        return True
    for a, b in zip(self, other):
        if not isinstance(a, torch.Tensor) or not isinstance(b, torch.Tensor):
            return True
        if a.device != b.device or a.dtype is not b.dtype:
            return True
        if a.dtype not in _SUPPORTED_DTYPES:
            return True
        if not a.is_contiguous() and has_internal_overlap(a):
            return True
    return False


def _run(self, other):
    if _needs_generic(self, other):
        return _generic_minimum_list(self, other)
    n_pairs = len(self)
    if 0 < n_pairs <= MAXSLOT:
        a0 = self[0]
        b0 = other[0]
        n = a0.numel()
        if (
            n
            and n <= FUSE_MAX
            and a0.shape == b0.shape
            and a0.is_contiguous()
            and b0.is_contiguous()
        ):
            dt = a0.dtype
            ok = True
            for a, b in zip(self, other):
                if (
                    a.dtype is not dt
                    or not a.is_contiguous()
                    or not b.is_contiguous()
                    or a.numel() != n
                    or a.shape != b.shape
                ):
                    ok = False
                    break
            if ok:
                _launch_fused_list(self, other, n, dt, n_pairs)
                return None
    _general(self, other, n_pairs)
    return None


logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)


def _foreach_minimum__List(self, other):
    """``aten::_foreach_minimum_.List``: in-place min, returns ``()`` -> None."""
    logger.debug("GEMS_KUNLUNXIN _FOREACH_MINIMUM_")
    return _run(self, other)
