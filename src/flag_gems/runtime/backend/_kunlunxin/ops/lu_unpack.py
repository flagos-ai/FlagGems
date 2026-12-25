# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Kunlunxin (XPU) backend override.  The frozen KernelGen candidate is
# integrated here rather than in the generic ops tree because its kernels
# document P800-specific tile/program-width constraints.  The pre-existing
# vendor module's empty-input semantics are preserved.

"""lu_unpack (+ fused packed-LU gradient) implemented with Triton kernels.

Forward mirrors ``aten::lu_unpack`` (P, L, U) and is routed through a
``torch.autograd.Function`` so that the only timed path -- the autograd call that
produces the packed gradient -- is Triton kernels that touch every byte once.

Packed-LU gradient (torch/csrc/autograd/FunctionsManual.cpp ``lu_unpack_backward``):
    dA[..., i, j] = (i > j) ? grad_L[..., i, j] : grad_U[..., i, j]
with an undefined grad contributing zeros over its whole region.

Two kernel forms are kept, selected by output size, because they win in
different regimes on this device:

  * ``_grad_masked_kernel``  -- one masked select-copy over the whole output.
    Minimum traffic (masked-off lanes are not fetched).  Best for very small
    outputs, which are launch bound, and for large streaming outputs, where the
    half-read of each source dominates the extra instruction cost.
  * triangle + remainder split, with unmasked loads -- fewer instructions per
    element.  Best for mid-size outputs that stay cache resident, where the
    doubled read of the diagonal block costs no bandwidth.
"""

import logging
import types

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Backward: flat contiguous copy (or zero fill) of a source that has exactly the
# output's layout, used as the bulk pass for rectangular factors.
# ---------------------------------------------------------------------------
@triton.jit
def _grad_flat_copy_kernel(
    src_ptr,
    out_ptr,
    total,
    sSb,
    sOb,
    B: tl.constexpr,
    EXACT: tl.constexpr,
    ZERO: tl.constexpr,
):
    pid = tl.program_id(0)
    bidx = tl.program_id(1)

    idx = pid * B + tl.arange(0, B)
    if EXACT:
        if ZERO:
            val = tl.zeros([B], dtype=out_ptr.dtype.element_ty)
        else:
            val = tl.load(src_ptr + bidx * sSb + idx)
        tl.store(out_ptr + bidx * sOb + idx, val)
    else:
        keep = idx < total
        if ZERO:
            val = tl.zeros([B], dtype=out_ptr.dtype.element_ty)
        else:
            val = tl.load(src_ptr + bidx * sSb + idx, mask=keep, other=0.0)
        tl.store(out_ptr + bidx * sOb + idx, val, mask=keep)


# ---------------------------------------------------------------------------
# Backward: triangular fix-up of the k x k block from the other gradient.
# ---------------------------------------------------------------------------
@triton.jit
def _grad_tri_fix_kernel(
    src_ptr,
    out_ptr,
    k,
    sSb,
    sSm,
    sSn,
    sOb,
    sOm,
    B: tl.constexpr,
    LOWER: tl.constexpr,
    ZERO: tl.constexpr,
):
    pid_c = tl.program_id(0)
    row = tl.program_id(1)
    bidx = tl.program_id(2)

    cols = pid_c * B + tl.arange(0, B)
    cmask = cols < k
    if LOWER:
        sel = (row > cols) & cmask
    else:
        sel = (cols >= row) & cmask
    if ZERO:
        val = tl.zeros([B], dtype=out_ptr.dtype.element_ty)
    else:
        val = tl.load(
            src_ptr + bidx * sSb + row * sSm + cols * sSn, mask=sel, other=0.0
        )
    tl.store(out_ptr + bidx * sOb + row * sOm + cols, val, mask=sel)


# ---------------------------------------------------------------------------
# Backward: square factors as one flat contiguous stream.
# For m == n == k the packed gradient, grad_L and grad_U are all (n, n)
# contiguous, so the flat offset of element (i, j) is the same in all three.
# That allows 8K-element contiguous tiles per program (a row-based grid caps the
# tile at n elements) with the triangle predicate from a shift and a mask.
# ---------------------------------------------------------------------------
@triton.jit
def _grad_square_kernel(
    gL_ptr,
    gU_ptr,
    out_ptr,
    shift,
    maskv,
    sLb,
    sUb,
    sOb,
    B: tl.constexpr,
    HAS_L: tl.constexpr,
    HAS_U: tl.constexpr,
):
    pid = tl.program_id(0)
    bidx = tl.program_id(1)

    idx = pid * B + tl.arange(0, B)
    lower = (idx >> shift) > (idx & maskv)
    go = gL_ptr + bidx * sLb + idx
    uo = gU_ptr + bidx * sUb + idx
    # Both sources have the output's layout and cover it fully, so the loads need
    # no predication at all; the triangle only selects, it does not mask.
    if HAS_L and HAS_U:
        vl = tl.load(go)
        vu = tl.load(uo)
        val = tl.where(lower, vl, vu)
    elif HAS_L:
        vl = tl.load(go)
        val = tl.where(lower, vl, tl.zeros([B], dtype=out_ptr.dtype.element_ty))
    elif HAS_U:
        vu = tl.load(uo)
        val = tl.where(lower, tl.zeros([B], dtype=out_ptr.dtype.element_ty), vu)
    else:
        val = tl.zeros([B], dtype=out_ptr.dtype.element_ty)
    tl.store(out_ptr + bidx * sOb + idx, val)


# ---------------------------------------------------------------------------
# Backward: masked select-copy over the whole packed gradient (minimum traffic).
# ---------------------------------------------------------------------------
@triton.jit
def _grad_masked_kernel(
    gL_ptr,
    gU_ptr,
    out_ptr,
    n,
    sLb,
    sLm,
    sLn,
    sUb,
    sUm,
    sUn,
    sOb,
    sOm,
    B: tl.constexpr,
    HAS_L: tl.constexpr,
    HAS_U: tl.constexpr,
):
    pid_c = tl.program_id(0)
    row = tl.program_id(1)
    bidx = tl.program_id(2)

    cols = pid_c * B + tl.arange(0, B)
    cmask = cols < n
    lower = row > cols
    dst = out_ptr + bidx * sOb + row * sOm + cols
    if HAS_L and HAS_U:
        vl = tl.load(
            gL_ptr + bidx * sLb + row * sLm + cols * sLn,
            mask=lower & cmask,
            other=0.0,
        )
        vu = tl.load(
            gU_ptr + bidx * sUb + row * sUm + cols * sUn,
            mask=(cols >= row) & cmask,
            other=0.0,
        )
        val = tl.where(lower, vl, vu)
    elif HAS_L:
        vl = tl.load(
            gL_ptr + bidx * sLb + row * sLm + cols * sLn,
            mask=lower & cmask,
            other=0.0,
        )
        # XPU masked loads do not reliably zero the masked-off lanes, so select
        # the kept lanes explicitly.  Storing the raw masked-load value would
        # leak stale data into the upper triangle when grad_U is absent.
        val = tl.where(lower & cmask, vl, tl.zeros([B], dtype=out_ptr.dtype.element_ty))
    elif HAS_U:
        vu = tl.load(
            gU_ptr + bidx * sUb + row * sUm + cols * sUn,
            mask=(cols >= row) & cmask,
            other=0.0,
        )
        val = tl.where(
            (cols >= row) & cmask, vu, tl.zeros([B], dtype=out_ptr.dtype.element_ty)
        )
    else:
        val = tl.zeros([B], dtype=out_ptr.dtype.element_ty)
    tl.store(dst, val, mask=cmask)


# ---------------------------------------------------------------------------
# Backward: diagonal k x k block, unmasked pair of loads (cache-resident case).
# ---------------------------------------------------------------------------
@triton.jit
def _grad_tri_kernel(
    gL_ptr,
    gU_ptr,
    out_ptr,
    sLb,
    sLm,
    sLn,
    sUb,
    sUm,
    sUn,
    sOb,
    sOm,
    B: tl.constexpr,
    HAS_L: tl.constexpr,
    HAS_U: tl.constexpr,
):
    pid_c = tl.program_id(0)
    row = tl.program_id(1)
    bidx = tl.program_id(2)

    cols = pid_c * B + tl.arange(0, B)
    lower = row > cols
    dst = out_ptr + bidx * sOb + row * sOm + cols
    if HAS_L and HAS_U:
        vl = tl.load(gL_ptr + bidx * sLb + row * sLm + cols * sLn)
        vu = tl.load(gU_ptr + bidx * sUb + row * sUm + cols * sUn)
        val = tl.where(lower, vl, vu)
    elif HAS_L:
        vl = tl.load(gL_ptr + bidx * sLb + row * sLm + cols * sLn)
        val = tl.where(lower, vl, tl.zeros([B], dtype=out_ptr.dtype.element_ty))
    elif HAS_U:
        vu = tl.load(gU_ptr + bidx * sUb + row * sUm + cols * sUn)
        val = tl.where(lower, tl.zeros([B], dtype=out_ptr.dtype.element_ty), vu)
    else:
        val = tl.zeros([B], dtype=out_ptr.dtype.element_ty)
    tl.store(dst, val)


# ---------------------------------------------------------------------------
# Backward: diagonal k x k block as a BR x B tile, unmasked pair of loads.
# Used when the output is cache resident, where the doubled read of the block
# costs no bandwidth and a bigger tile keeps enough bytes in flight.
# ---------------------------------------------------------------------------
@triton.jit
def _grad_tri_tile_kernel(
    gL_ptr,
    gU_ptr,
    out_ptr,
    sLb,
    sLm,
    sLn,
    sUb,
    sUm,
    sUn,
    sOb,
    sOm,
    BR: tl.constexpr,
    B: tl.constexpr,
    HAS_L: tl.constexpr,
    HAS_U: tl.constexpr,
):
    pid_c = tl.program_id(0)
    pid_r = tl.program_id(1)
    bidx = tl.program_id(2)

    rows = pid_r * BR + tl.arange(0, BR)
    cols = pid_c * B + tl.arange(0, B)
    lower = rows[:, None] > cols[None, :]
    dst = out_ptr + bidx * sOb + rows[:, None] * sOm + cols[None, :]
    if HAS_L and HAS_U:
        vl = tl.load(gL_ptr + bidx * sLb + rows[:, None] * sLm + cols[None, :] * sLn)
        vu = tl.load(gU_ptr + bidx * sUb + rows[:, None] * sUm + cols[None, :] * sUn)
        val = tl.where(lower, vl, vu)
    elif HAS_L:
        vl = tl.load(gL_ptr + bidx * sLb + rows[:, None] * sLm + cols[None, :] * sLn)
        val = tl.where(lower, vl, tl.zeros([BR, B], dtype=out_ptr.dtype.element_ty))
    elif HAS_U:
        vu = tl.load(gU_ptr + bidx * sUb + rows[:, None] * sUm + cols[None, :] * sUn)
        val = tl.where(lower, tl.zeros([BR, B], dtype=out_ptr.dtype.element_ty), vu)
    else:
        val = tl.zeros([BR, B], dtype=out_ptr.dtype.element_ty)
    tl.store(dst, val)


# ---------------------------------------------------------------------------
# Backward: rectangular remainder as a BR x B tile, plain copy or zero fill.
# ---------------------------------------------------------------------------
@triton.jit
def _grad_copy_tile_kernel(
    src_ptr,
    out_ptr,
    sSb,
    sSm,
    sSn,
    sOb,
    sOm,
    r0,
    c0,
    BR: tl.constexpr,
    B: tl.constexpr,
    ZERO: tl.constexpr,
):
    pid_c = tl.program_id(0)
    pid_r = tl.program_id(1)
    bidx = tl.program_id(2)

    rows = r0 + pid_r * BR + tl.arange(0, BR)
    cols = c0 + pid_c * B + tl.arange(0, B)
    dst = out_ptr + bidx * sOb + rows[:, None] * sOm + cols[None, :]
    if ZERO:
        val = tl.zeros([BR, B], dtype=out_ptr.dtype.element_ty)
    else:
        val = tl.load(src_ptr + bidx * sSb + rows[:, None] * sSm + cols[None, :] * sSn)
    tl.store(dst, val)


# ---------------------------------------------------------------------------
# Backward: rectangular remainder, plain (strided) copy or zero fill.
# ---------------------------------------------------------------------------
@triton.jit
def _grad_copy_kernel(
    src_ptr,
    out_ptr,
    sSb,
    sSm,
    sSn,
    sOb,
    sOm,
    r0,
    c0,
    B: tl.constexpr,
    ZERO: tl.constexpr,
):
    pid_c = tl.program_id(0)
    pid_r = tl.program_id(1)
    bidx = tl.program_id(2)

    row = r0 + pid_r
    cols = c0 + pid_c * B + tl.arange(0, B)
    if ZERO:
        val = tl.zeros([B], dtype=out_ptr.dtype.element_ty)
    else:
        val = tl.load(src_ptr + bidx * sSb + row * sSm + cols * sSn)
    tl.store(out_ptr + bidx * sOb + row * sOm + cols, val)


# ---------------------------------------------------------------------------
# Forward pieces.
# ---------------------------------------------------------------------------
@triton.jit
def _unpack_l_kernel(
    a_ptr,
    l_ptr,
    k,
    sAb,
    sAm,
    sAn,
    sLb,
    sLm,
    BN: tl.constexpr,
):
    pid_n = tl.program_id(0)
    row = tl.program_id(1)
    bidx = tl.program_id(2)

    cols = pid_n * BN + tl.arange(0, BN)
    cmask = cols < k
    a = tl.load(a_ptr + bidx * sAb + row * sAm + cols * sAn, mask=cmask, other=0.0)
    one = tl.full([BN], 1.0, dtype=a_ptr.dtype.element_ty)
    zero = tl.full([BN], 0.0, dtype=a_ptr.dtype.element_ty)
    val = tl.where(row > cols, a, tl.where(cols == row, one, zero))
    tl.store(l_ptr + bidx * sLb + row * sLm + cols, val, mask=cmask)


@triton.jit
def _unpack_u_kernel(
    a_ptr,
    u_ptr,
    n,
    sAb,
    sAm,
    sAn,
    sUb,
    sUm,
    BN: tl.constexpr,
):
    pid_n = tl.program_id(0)
    row = tl.program_id(1)
    bidx = tl.program_id(2)

    cols = pid_n * BN + tl.arange(0, BN)
    cmask = cols < n
    a = tl.load(a_ptr + bidx * sAb + row * sAm + cols * sAn, mask=cmask, other=0.0)
    zero = tl.full([BN], 0.0, dtype=a_ptr.dtype.element_ty)
    val = tl.where(cols >= row, a, zero)
    tl.store(u_ptr + bidx * sUb + row * sUm + cols, val, mask=cmask)


@triton.jit
def _perm_kernel(
    piv_ptr,
    perm_ptr,
    m,
    k,
    sPb,
    sPm,
    BR: tl.constexpr,
):
    pid = tl.program_id(0)
    bidx = tl.program_id(1)

    rows = pid * BR + tl.arange(0, BR)
    # LAPACK applies pivots[i]-1 as the i-th row interchange of the identity;
    # this tracks the image of every row through all of them.
    perm = rows
    for i in range(0, k):
        p = tl.load(piv_ptr + bidx * sPb + i * sPm) - 1
        perm = tl.where(perm == i, p, tl.where(perm == p, i, perm))
    tl.store(perm_ptr + bidx * m + rows, perm, mask=rows < m)


@triton.jit
def _unpack_p_kernel(
    perm_ptr,
    p_ptr,
    m,
    sOb,
    sOm,
    BC: tl.constexpr,
):
    pid_c = tl.program_id(0)
    row = tl.program_id(1)
    bidx = tl.program_id(2)

    cur = tl.load(perm_ptr + bidx * m + row)
    cols = pid_c * BC + tl.arange(0, BC)
    one = tl.full([BC], 1.0, dtype=p_ptr.dtype.element_ty)
    zero = tl.full([BC], 0.0, dtype=p_ptr.dtype.element_ty)
    val = tl.where(cols == cur, one, zero)
    tl.store(p_ptr + bidx * sOb + row * sOm + cols, val, mask=cols < m)


# ---------------------------------------------------------------------------
# Host helpers.
# ---------------------------------------------------------------------------
def _pow2_upto(x, cap, floor):
    b = floor
    while b < x and b < cap:
        b *= 2
    return b


# Output-size classes for the packed gradient.  Below the first bound the call is
# launch bound, above the second it is streaming; the unrolled/region-split form
# only wins in between, where the output stays resident.
_TINY_ELEMS = 16384
_RESIDENT_ELEMS = 4000000


def _split_block(m, n):
    """Column block and row tile for the region-split kernels, or None.

    The column block must divide m and n and stay at least 64 lanes wide: this
    backend spreads a program's tile over 64 cores and narrower tiles yield
    wrong values.  The row tile grows the per-program payload (bounded so the
    live tile stays near 16 KB) while keeping at least 32 programs per launch.
    """
    b = 1024
    while b > 64 and (m % b or n % b):
        b >>= 1
    if b < 64 or m % b or n % b:
        return None
    br = 16
    cap = 4096 // b
    if br > cap:
        br = cap
    while br > 1 and (m % br or n % br):
        br >>= 1
    k = m if m < n else n
    while br > 1 and (k // b) * (k // br) < 32:
        br >>= 1
    return b, br


def _merged_batch_stride(t):
    shape = t.shape
    strides = t.stride()
    nd = len(shape)
    if nd <= 2:
        return 0
    for i in range(nd - 3):
        if strides[i] != shape[i + 1] * strides[i + 1]:
            return None
    return strides[-3]


def _merged_piv_stride(t):
    """Flat batch stride of a (..., k) pivots tensor."""
    shape = t.shape
    strides = t.stride()
    nd = len(shape)
    if nd <= 1:
        return 0
    for i in range(nd - 2):
        if strides[i] != shape[i + 1] * strides[i + 1]:
            return None
    return strides[-2]


def _packed_grad_plan(ctx, m, n, batch):
    """Fill the packed-gradient launch-plan fields of ``ctx``.

    Shared by the autograd ``forward`` (which records the plan for ``backward``)
    and the standalone :func:`lu_unpack_backward` entry, which only receives the
    gradient shapes and therefore derives the same plan from ``m``, ``n`` and the
    batch count.
    """
    total = m * n * batch
    k = m if m < n else n
    blk = None
    sq = None
    if m == n and m * n >= 64 and (n & (n - 1)) == 0:
        nn = m * n
        if nn <= 16384:
            bsq = nn
        else:
            bsq = nn // 32
            if bsq > 32768:
                bsq = 32768
            if bsq < 64:
                bsq = 64
        sq = (n.bit_length() - 1, n - 1, bsq)
    elif _TINY_ELEMS < total <= _RESIDENT_ELEMS:
        blk = _split_block(m, n)
    ctx.blk = blk
    ctx.sq = sq
    dom = None
    if sq is None and total > _RESIDENT_ELEMS:
        # One gradient then has exactly the output's layout: grad_U when
        # n > k == m, grad_L when m > k == n.  Copy it flat (unmasked), then
        # let the diagonal-block kernel overwrite the k x k block.
        nn = m * n
        bd = 32768
        while bd > 1024 and nn % bd:
            bd >>= 1
        bfx = 1024
        while bfx > 64 and k % bfx:
            bfx >>= 1
        if k % bfx == 0:
            if n > k and k == m:
                dom = (0, nn, bd, nn % bd == 0, bfx)
            elif m > k and k == n:
                dom = (1, nn, bd, nn % bd == 0, bfx)
    ctx.dom = dom
    if total > _RESIDENT_ELEMS:
        bm = _pow2_upto(n, 16384, 128)
    else:
        bm = _pow2_upto(n, 128, 128)
    ctx.masked_grid = ((n + bm - 1) // bm, m, batch)
    ctx.masked_blk = bm


class LuUnpackFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, LU_data):
        shape = LU_data.shape
        m = shape[-2]
        n = shape[-1]
        k = m if m < n else n
        batch = 1
        for d in shape[:-2]:
            batch *= int(d)

        bstride = _merged_batch_stride(LU_data)
        if bstride is None:
            LU_data = LU_data.contiguous()
            bstride = _merged_batch_stride(LU_data)

        sa = LU_data.stride()
        sAb = bstride
        sAm = sa[-2]
        sAn = sa[-1]

        dtype = LU_data.dtype
        device = LU_data.device
        bdims = shape[:-2]

        L = torch.empty(bdims + (m, k), dtype=dtype, device=device)
        U = torch.empty(bdims + (k, n), dtype=dtype, device=device)

        if batch > 0 and m > 0 and k > 0 and n > 0:
            bnl = _pow2_upto(k, 1024, 128)
            _unpack_l_kernel[((k + bnl - 1) // bnl, m, batch)](
                LU_data, L, k, sAb, sAm, sAn, k * m, k, bnl
            )
            bnu = _pow2_upto(n, 1024, 128)
            _unpack_u_kernel[((n + bnu - 1) // bnu, k, batch)](
                LU_data, U, n, sAb, sAm, sAn, k * n, n, bnu
            )

        ctx.out_shape = shape
        ctx.dtype = dtype
        ctx.device = device
        ctx.batch = batch
        ctx.mn = (m, n)
        ctx.k = k
        _packed_grad_plan(ctx, m, n, batch)
        return L, U

    @staticmethod
    def backward(ctx, grad_L, grad_U):
        has_l = grad_L is not None
        has_u = grad_U is not None
        m, n = ctx.mn
        k = ctx.k

        out = torch.empty(ctx.out_shape, dtype=ctx.dtype, device=ctx.device)

        if has_l:
            sLb = _merged_batch_stride(grad_L)
            if sLb is None:
                grad_L = grad_L.contiguous()
                sLb = _merged_batch_stride(grad_L)
            sL = grad_L.stride()
            sL = (sLb, sL[-2], sL[-1])
        else:
            grad_L = out
            sL = (0, 0, 0)

        if has_u:
            sUb = _merged_batch_stride(grad_U)
            if sUb is None:
                grad_U = grad_U.contiguous()
                sUb = _merged_batch_stride(grad_U)
            sU = grad_U.stride()
            sU = (sUb, sU[-2], sU[-1])
        else:
            grad_U = out
            sU = (0, 0, 0)

        blk = ctx.blk
        sq = ctx.sq
        if sq is not None and sL[1] == n and sL[2] == 1 and sU[1] == n and sU[2] == 1:
            shift, maskv, bsq = sq
            _grad_square_kernel[((m * n) // bsq, ctx.batch)](
                grad_L,
                grad_U,
                out,
                shift,
                maskv,
                sL[0],
                sU[0],
                m * n,
                bsq,
                has_l,
                has_u,
            )
            return out
        dom = ctx.dom
        if dom is not None:
            which, nn, bd, exact, bfx = dom
            if which == 0:
                ok = sU[1] == n and sU[2] == 1 and sL[1] == k and sL[2] == 1
            else:
                ok = sL[1] == n and sL[2] == 1 and sU[1] == n and sU[2] == 1
            if ok:
                if which == 0:
                    src, sS, zero = grad_U, sU, not has_u
                else:
                    src, sS, zero = grad_L, sL, not has_l
                _grad_flat_copy_kernel[((nn + bd - 1) // bd, ctx.batch)](
                    src,
                    out,
                    nn,
                    sS[0],
                    nn,
                    bd,
                    exact,
                    zero,
                )
                _grad_tri_kernel[(k // bfx, k, ctx.batch)](
                    grad_L,
                    grad_U,
                    out,
                    sL[0],
                    sL[1],
                    sL[2],
                    sU[0],
                    sU[1],
                    sU[2],
                    nn,
                    n,
                    bfx,
                    has_l,
                    has_u,
                )
                return out
        if blk is None:
            _grad_masked_kernel[ctx.masked_grid](
                grad_L,
                grad_U,
                out,
                n,
                sL[0],
                sL[1],
                sL[2],
                sU[0],
                sU[1],
                sU[2],
                m * n,
                n,
                ctx.masked_blk,
                has_l,
                has_u,
            )
        else:
            blk, brt = ctx.blk
            _grad_tri_tile_kernel[(k // blk, k // brt, ctx.batch)](
                grad_L,
                grad_U,
                out,
                sL[0],
                sL[1],
                sL[2],
                sU[0],
                sU[1],
                sU[2],
                m * n,
                n,
                brt,
                blk,
                has_l,
                has_u,
            )
            if n > k:
                _grad_copy_tile_kernel[((n - k) // blk, k // brt, ctx.batch)](
                    grad_U,
                    out,
                    sU[0],
                    sU[1],
                    sU[2],
                    m * n,
                    n,
                    0,
                    k,
                    brt,
                    blk,
                    not has_u,
                )
            if m > k:
                _grad_copy_tile_kernel[(k // blk, (m - k) // brt, ctx.batch)](
                    grad_L,
                    out,
                    sL[0],
                    sL[1],
                    sL[2],
                    m * n,
                    n,
                    k,
                    0,
                    brt,
                    blk,
                    not has_l,
                )
        return out


# ---------------------------------------------------------------------------
# Standalone packed-gradient entry.
# ---------------------------------------------------------------------------
def lu_unpack_backward(grad_L, grad_U, m, n):
    """Gradient of :func:`lu_unpack` with respect to the packed ``LU_data``.

    Public, tensors-in form of :meth:`LuUnpackFunction.backward`, mirroring
    ``torch/csrc/autograd/FunctionsManual.cpp::lu_unpack_backward``: the packed
    ``(..., m, n)`` gradient is assembled from ``grad_L`` ``(..., m, k)`` and
    ``grad_U`` ``(..., k, n)`` with ``k = min(m, n)``.  Either argument may be
    ``None`` when only the other unpacked matrix took part in the graph; a
    zero-element gradient yields a zero-element result.

    The kernels are the same candidate kernels the autograd path uses; the
    launch plan is recomputed from the gradient shapes because a direct caller
    has no saved forward context.
    """
    # A 1-D empty tensor is the placeholder returned by ``unpack_data=False``,
    # i.e. an unused output rather than a zero-size matrix.
    has_l = grad_L is not None and grad_L.dim() >= 2
    has_u = grad_U is not None and grad_U.dim() >= 2
    if not (has_l or has_u):
        return None

    m = int(m)
    n = int(n)
    k = min(m, n)
    if has_l and tuple(grad_L.shape[-2:]) != (m, k):
        raise RuntimeError(
            f"lu_unpack_backward: grad_L must end with ({m}, {k}), "
            f"got {tuple(grad_L.shape)}"
        )
    if has_u and tuple(grad_U.shape[-2:]) != (k, n):
        raise RuntimeError(
            f"lu_unpack_backward: grad_U must end with ({k}, {n}), "
            f"got {tuple(grad_U.shape)}"
        )

    source = grad_L if has_l else grad_U
    out_shape = source.shape[:-2] + (m, n)
    numel = 1
    for dim in out_shape:
        numel *= int(dim)
    if numel == 0:
        return torch.empty(out_shape, dtype=source.dtype, device=source.device)

    batch = numel // (m * n)
    ctx = types.SimpleNamespace(
        out_shape=out_shape,
        dtype=source.dtype,
        device=source.device,
        batch=batch,
        mn=(m, n),
        k=k,
    )
    _packed_grad_plan(ctx, m, n, batch)
    # ``backward`` is a pure static method over its ctx attributes, so the
    # standalone entry can reuse it with the plan computed above.
    return LuUnpackFunction.backward(
        ctx, grad_L if has_l else None, grad_U if has_u else None
    )


# ---------------------------------------------------------------------------
# Frozen-candidate entry point (installed as the Kunlunxin vendor lu_unpack).
# ---------------------------------------------------------------------------
def _run(LU_data, LU_pivots, unpack_data=True, unpack_pivots=True, **kwargs):
    shape = LU_data.shape
    m = shape[-2]
    n = shape[-1]
    k = m if m < n else n
    bdims = shape[:-2]
    batch = 1
    for d in bdims:
        batch *= int(d)
    dtype = LU_data.dtype
    device = LU_data.device

    if unpack_pivots:
        P = torch.empty(bdims + (m, m), dtype=dtype, device=device)
        if batch > 0 and m > 0 and k > 0:
            sPb = _merged_piv_stride(LU_pivots)
            if sPb is None:
                LU_pivots = LU_pivots.contiguous()
                sPb = _merged_piv_stride(LU_pivots)
            sp = LU_pivots.stride()
            br = _pow2_upto(m, 64, 16)
            perm = torch.empty(batch * m, dtype=torch.int32, device=device)
            _perm_kernel[((m + br - 1) // br, batch)](
                LU_pivots, perm, m, k, sPb, sp[-1], br
            )
            bc = _pow2_upto(m, 1024, 128)
            _unpack_p_kernel[((m + bc - 1) // bc, m, batch)](perm, P, m, m * m, m, bc)
    else:
        P = torch.empty(0, dtype=dtype, device=device)

    if unpack_data:
        L, U = LuUnpackFunction.apply(LU_data)
    else:
        L = torch.empty(0, dtype=dtype, device=device)
        U = torch.empty(0, dtype=dtype, device=device)

    return P, L, U


# ---------------------------------------------------------------------------
# Kunlunxin vendor entry points.
# ---------------------------------------------------------------------------
def _empty_lu_unpack_result(LU_data, LU_pivots, unpack_data, unpack_pivots):
    """ATen empty-input semantics (k == 0: no pivot swap, P is the identity)."""
    m, n = LU_data.shape[-2], LU_data.shape[-1]
    batch_dims = LU_data.shape[:-2]
    device = LU_data.device
    dtype = LU_data.dtype
    k = min(m, n)
    if unpack_pivots:
        P = torch.zeros(*batch_dims, m, m, device=device, dtype=dtype)
        if m > 0:
            P.diagonal(dim1=-2, dim2=-1).fill_(1.0)
    else:
        P = torch.empty(0, device=device, dtype=dtype)
    if unpack_data:
        L = torch.empty(*batch_dims, m, k, device=device, dtype=dtype)
        U = torch.empty(*batch_dims, k, n, device=device, dtype=dtype)
    else:
        L = torch.empty(0, device=device, dtype=dtype)
        U = torch.empty(0, device=device, dtype=dtype)
    return (P, L, U)


def lu_unpack(LU_data, LU_pivots, unpack_data=True, unpack_pivots=True):
    """Kunlunxin `lu_unpack`: candidate forward + fused packed-LU backward."""
    logger.debug("GEMS_KUNLUNXIN LU_UNPACK")
    m, n = LU_data.shape[-2], LU_data.shape[-1]
    if m == 0 or n == 0:
        return _empty_lu_unpack_result(LU_data, LU_pivots, unpack_data, unpack_pivots)
    return _run(LU_data, LU_pivots, unpack_data, unpack_pivots)


def lu_unpack_out(
    LU_data, LU_pivots, unpack_data=True, unpack_pivots=True, *, P=None, L=None, U=None
):
    P_result, L_result, U_result = lu_unpack(
        LU_data, LU_pivots, unpack_data, unpack_pivots
    )
    # Match the generic op's out contract: write the computed result into the
    # caller's non-empty buffers.  ``Tensor.copy_`` keeps that contract without
    # a direct ``torch.ops.aten`` compute call, which production operator code
    # must not use.
    if P is not None and P_result.numel() > 0:
        P.copy_(P_result)
    else:
        P = P_result
    if L is not None and L_result.numel() > 0:
        L.copy_(L_result)
    else:
        L = L_result
    if U is not None and U_result.numel() > 0:
        U.copy_(U_result)
    else:
        U = U_result
    return (P, L, U)
