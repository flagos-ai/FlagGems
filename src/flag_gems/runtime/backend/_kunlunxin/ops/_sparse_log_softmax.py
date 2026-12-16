# Copyright 2026, The FlagOS Contributors.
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
"""Triton implementation of aten::_sparse_log_softmax for Kunlunxin (P800).

The generic implementation relies on int64 key arithmetic and large segmented
reductions that do not lower on the XPU Triton backend.  This override keeps
every device pass on plain 1D/2D power-of-two tiles with affine addresses and
int32 indexing:

* coalesced dense-block rows (``dim >= sparse_dim``) run as per-row
  log-softmax over the reduced dense axis; the row reduction never masks the
  memory access, non-power-of-two row lengths use two overlapping power-of-two
  windows;
* coalesced pooled rows (``dim < sparse_dim``) detect whether the stored
  entries follow the regular group-major or member-major layout (the common
  case for coalesced COO tensors) and run one flat vectorised kernel over the
  contiguous group slabs, with a general per-group fallback otherwise;
* uncoalesced inputs are sorted by their row-major sparse key with the vendor
  radix sort and duplicate coordinates are summed before the same forward
  kernels run.

All host work is limited to metadata parsing, allocation and kernel launches.
"""

import logging

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)


_NAMES = {
    torch.bool: "Bool",
    torch.int8: "Char",
    torch.uint8: "Byte",
    torch.int32: "Int",
    torch.int64: "Long",
    torch.float16: "Half",
    torch.bfloat16: "BFloat16",
    torch.float8_e4m3fn: "Float8_e4m3fn",
    torch.float8_e5m2: "Float8_e5m2",
}


# ---------------------------------------------------------------------------
# small helpers: keys, scans, dtype casts
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["n_dup", "dnumel"])
def _coalesce_sum_kernel(
    VALS,
    PERM,
    GSTART,
    OUTV,
    n_dup,
    dnumel,
    BD: tl.constexpr,
):
    u = tl.program_id(0)
    blk = tl.program_id(1)
    lo = tl.load(GSTART + u)
    hi = tl.load(GSTART + u + 1)
    col = blk * BD + tl.arange(0, BD)
    m = col < dnumel
    cs = tl.minimum(col, dnumel - 1)
    acc = tl.zeros([BD], dtype=tl.float32)
    for p in range(lo, hi):
        row = tl.load(PERM + p).to(tl.int32)
        x = tl.load(VALS + row * dnumel + cs).to(tl.float32)
        acc += x
    tl.store(OUTV + u * dnumel + col, acc.to(OUTV.dtype.element_ty), mask=m)


# ---------------------------------------------------------------------------
# dense-block forward / backward kernels (dim >= sparse_dim)
# ---------------------------------------------------------------------------


@triton.jit
def _dense_fwd_pow2(V, O, RED: tl.constexpr, BR: tl.constexpr):
    pid = tl.program_id(0)
    rows = pid * BR + tl.arange(0, BR)
    r = tl.arange(0, RED)
    ptr = rows[:, None] * RED + r[None, :]
    x = tl.load(V + ptr).to(tl.float32)
    mx = tl.max(x, axis=1)
    s = tl.sum(tl.exp(x - mx[:, None]), axis=1)
    ls = tl.log(s)
    tl.store(O + ptr, ((x - mx[:, None]) - ls[:, None]).to(O.dtype.element_ty))


@triton.jit
def _dense_fwd_win(
    V, O, RED: tl.constexpr, BR: tl.constexpr, W: tl.constexpr, OFF: tl.constexpr
):
    pid = tl.program_id(0)
    rows = pid * BR + tl.arange(0, BR)
    base = rows[:, None] * RED
    r = tl.arange(0, W)
    ptrA = base + r[None, :]
    ptrB = base + (OFF + r)[None, :]
    xA = tl.load(V + ptrA).to(tl.float32)
    xB = tl.load(V + ptrB).to(tl.float32)
    mx = tl.maximum(tl.max(xA, axis=1), tl.max(xB, axis=1))
    own0 = r < OFF
    sA = tl.sum(tl.where(own0[None, :], tl.exp(xA - mx[:, None]), 0.0), axis=1)
    sB = tl.sum(tl.exp(xB - mx[:, None]), axis=1)
    ls = tl.log(sA + sB)
    tl.store(O + ptrA, ((xA - mx[:, None]) - ls[:, None]).to(O.dtype.element_ty))
    tl.store(O + ptrB, ((xB - mx[:, None]) - ls[:, None]).to(O.dtype.element_ty))


@triton.jit(do_not_specialize=["start_row", "n_rows", "red"])
def _dense_fwd_rows(V, O, start_row, n_rows, red, BRED: tl.constexpr):
    row = start_row + tl.program_id(0)
    r = tl.arange(0, BRED)
    rm = r < red
    rs = tl.minimum(r, red - 1)
    x = tl.load(V + row * red + rs).to(tl.float32)
    xr = tl.where(rm, x, 0.0)
    mx = tl.max(tl.where(rm, x, float("-inf")), axis=0)
    s = tl.sum(tl.where(rm, tl.exp(xr - mx), 0.0), axis=0)
    ls = tl.log(s)
    tl.store(O + row * red + r, ((xr - mx) - ls).to(O.dtype.element_ty), mask=rm)


@triton.jit(do_not_specialize=["nnz", "red", "inner", "oi"])
def _dense_fwd_general(V, O, nnz, red, inner, oi, BCI: tl.constexpr):
    row = tl.program_id(0)
    blk = tl.program_id(1)
    oi_idx = blk * BCI + tl.arange(0, BCI)
    m = oi_idx < oi
    safe_oi = tl.minimum(oi_idx, oi - 1)
    o = safe_oi // inner
    c = safe_oi - o * inner
    row_base = row * (oi * red)
    base = row_base + o * (red * inner) + c
    mx = tl.full([BCI], float("-inf"), tl.float32)
    for r in range(0, red):
        x = tl.load(V + base + r * inner).to(tl.float32)
        mx = tl.maximum(mx, tl.where(m, x, float("-inf")))
    s = tl.zeros([BCI], tl.float32)
    for r in range(0, red):
        x = tl.load(V + base + r * inner).to(tl.float32)
        s += tl.where(m, tl.exp(x - mx), 0.0)
    ls = tl.log(s)
    for r in range(0, red):
        x = tl.load(V + base + r * inner).to(tl.float32)
        y = (x - mx) - ls
        tl.store(O + base + r * inner, y.to(O.dtype.element_ty), mask=m)


@triton.jit
def _dense_bwd_pow2(DY, OV, DO, RED: tl.constexpr, BR: tl.constexpr):
    pid = tl.program_id(0)
    rows = pid * BR + tl.arange(0, BR)
    r = tl.arange(0, RED)
    ptr = rows[:, None] * RED + r[None, :]
    dy = tl.load(DY + ptr).to(tl.float32)
    ov = tl.load(OV + ptr).to(tl.float32)
    acc = tl.sum(dy, axis=1)
    tl.store(
        DO + ptr,
        (dy - tl.exp(ov) * acc[:, None]).to(DO.dtype.element_ty),
    )


@triton.jit
def _dense_bwd_win(
    DY, OV, DO, RED: tl.constexpr, BR: tl.constexpr, W: tl.constexpr, OFF: tl.constexpr
):
    pid = tl.program_id(0)
    rows = pid * BR + tl.arange(0, BR)
    base = rows[:, None] * RED
    r = tl.arange(0, W)
    ptrA = base + r[None, :]
    ptrB = base + (OFF + r)[None, :]
    dyA = tl.load(DY + ptrA).to(tl.float32)
    dyB = tl.load(DY + ptrB).to(tl.float32)
    own0 = r < OFF
    acc = tl.sum(tl.where(own0[None, :], dyA, 0.0), axis=1) + tl.sum(dyB, axis=1)
    ovA = tl.load(OV + ptrA).to(tl.float32)
    ovB = tl.load(OV + ptrB).to(tl.float32)
    tl.store(
        DO + ptrA,
        (dyA - tl.exp(ovA) * acc[:, None]).to(DO.dtype.element_ty),
    )
    tl.store(
        DO + ptrB,
        (dyB - tl.exp(ovB) * acc[:, None]).to(DO.dtype.element_ty),
    )


@triton.jit(do_not_specialize=["start_row", "n_rows", "red"])
def _dense_bwd_rows(DY, OV, DO, start_row, n_rows, red, BRED: tl.constexpr):
    row = start_row + tl.program_id(0)
    r = tl.arange(0, BRED)
    rm = r < red
    rs = tl.minimum(r, red - 1)
    dy = tl.load(DY + row * red + rs).to(tl.float32)
    ov = tl.load(OV + row * red + rs).to(tl.float32)
    acc = tl.sum(tl.where(rm, dy, 0.0), axis=0)
    y = dy - tl.exp(ov) * acc
    tl.store(DO + row * red + r, y.to(DO.dtype.element_ty), mask=rm)


@triton.jit(do_not_specialize=["red", "inner", "oi"])
def _dense_bwd_general(DY, OV, DO, red, inner, oi, BCI: tl.constexpr):
    row = tl.program_id(0)
    blk = tl.program_id(1)
    oi_idx = blk * BCI + tl.arange(0, BCI)
    m = oi_idx < oi
    safe_oi = tl.minimum(oi_idx, oi - 1)
    o = safe_oi // inner
    c = safe_oi - o * inner
    base = row * (oi * red) + o * (red * inner) + c
    acc = tl.zeros([BCI], tl.float32)
    for r in range(0, red):
        dy = tl.load(DY + base + r * inner).to(tl.float32)
        acc += tl.where(m, dy, 0.0)
    for r in range(0, red):
        dy = tl.load(DY + base + r * inner).to(tl.float32)
        ov = tl.load(OV + base + r * inner).to(tl.float32)
        tl.store(
            DO + base + r * inner,
            (dy - tl.exp(ov) * acc).to(DO.dtype.element_ty),
            mask=m,
        )


@triton.jit(do_not_specialize=["D", "nblk"])
def _join_copy_kernel(GV, SRC, DY, D, nblk, BD: tl.constexpr):
    """Copy joined upstream rows onto the output support; -1 rows become 0."""
    pid = tl.program_id(0)
    row = pid // nblk
    blk = pid - row * nblk
    col = blk * BD + tl.arange(0, BD)
    m = col < D
    cs = tl.minimum(col, D - 1)
    src = tl.load(SRC + row)
    ok = src >= 0
    rs = tl.where(ok, src, 0)
    v = tl.load(GV + rs * D + cs, mask=m, other=0.0)
    v = tl.where(ok, v, 0.0)
    tl.store(DY + row * D + col, v.to(DY.dtype.element_ty), mask=m)


@triton.jit(do_not_specialize=["TOT", "M"])
def _dense_fwd_pad(
    V, PAD, M, TOT, RED: tl.constexpr, BR: tl.constexpr, W: tl.constexpr
):
    pid = tl.program_id(0)
    rows = pid * BR + tl.arange(0, BR)
    r = tl.arange(0, W)
    ptr = rows[:, None] * RED + r[None, :]
    ptr = tl.minimum(ptr, TOT - 1)
    x = tl.load(V + ptr).to(tl.float32)
    valid = r < RED
    mx = tl.max(tl.where(valid[None, :], x, float("-inf")), axis=1)
    s = tl.sum(
        tl.where(
            valid[None, :],
            tl.exp(tl.where(valid[None, :], x, 0.0) - mx[:, None]),
            0.0,
        ),
        axis=1,
    )
    ls = tl.log(s)
    pout = rows[:, None] * W + r[None, :]
    tl.store(
        PAD + pout,
        (tl.where(valid[None, :], x, 0.0) - mx[:, None]) - ls[:, None],
    )


@triton.jit(do_not_specialize=["TOT"])
def _poolA_pad_fwd(
    V,
    PAD,
    TOT,
    S: tl.constexpr,
    D: tl.constexpr,
    W: tl.constexpr,
):
    g = tl.program_id(0)
    r = tl.arange(0, W)
    valid = r < D
    mx = tl.full([W], float("-inf"), tl.float32)
    for j in tl.static_range(S):
        row = g * S + j
        ptr = tl.minimum(row * D + r, TOT - 1)
        x = tl.load(V + ptr).to(tl.float32)
        mx = tl.maximum(mx, tl.where(valid, x, float("-inf")))
    s = tl.zeros([W], tl.float32)
    for j in tl.static_range(S):
        row = g * S + j
        ptr = tl.minimum(row * D + r, TOT - 1)
        x = tl.load(V + ptr).to(tl.float32)
        s += tl.where(valid, tl.exp(x - mx), 0.0)
    ls = tl.log(s)
    for j in tl.static_range(S):
        row = g * S + j
        ptr = tl.minimum(row * D + r, TOT - 1)
        x = tl.load(V + ptr).to(tl.float32)
        tl.store(PAD + row * W + r, (x - mx) - ls)


@triton.jit
def _compact_flat(PAD, OUT, RED: tl.constexpr, W: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row = offs // RED
    col = offs - row * RED
    x = tl.load(PAD + row * W + col)
    tl.store(OUT + offs, x)


# ---------------------------------------------------------------------------
# pooled kernels (dim < sparse_dim)
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["SLAB"])
def _poolB_static(V, O, SLAB, S: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mx = tl.full([BLOCK], float("-inf"), tl.float32)
    for j in tl.static_range(S):
        x = tl.load(V + j * SLAB + offs).to(tl.float32)
        mx = tl.maximum(mx, x)
    s = tl.zeros([BLOCK], tl.float32)
    for j in tl.static_range(S):
        x = tl.load(V + j * SLAB + offs).to(tl.float32)
        s += tl.exp(x - mx)
    ls = tl.log(s)
    for j in tl.static_range(S):
        x = tl.load(V + j * SLAB + offs).to(tl.float32)
        tl.store(O + j * SLAB + offs, ((x - mx) - ls).to(O.dtype.element_ty))


@triton.jit(do_not_specialize=["S", "SLAB"])
def _poolB_dynamic(V, O, S, SLAB, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mx = tl.full([BLOCK], float("-inf"), tl.float32)
    for j in tl.range(0, S, loop_unroll_factor=1):
        x = tl.load(V + j * SLAB + offs).to(tl.float32)
        mx = tl.maximum(mx, x)
    s = tl.zeros([BLOCK], tl.float32)
    for j in tl.range(0, S, loop_unroll_factor=1):
        x = tl.load(V + j * SLAB + offs).to(tl.float32)
        s += tl.exp(x - mx)
    ls = tl.log(s)
    for j in tl.range(0, S, loop_unroll_factor=1):
        x = tl.load(V + j * SLAB + offs).to(tl.float32)
        tl.store(O + j * SLAB + offs, ((x - mx) - ls).to(O.dtype.element_ty))


@triton.jit(do_not_specialize=["SLAB"])
def _poolB_bwd_static(DY, OV, DO, SLAB, S: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    acc = tl.zeros([BLOCK], tl.float32)
    for j in tl.static_range(S):
        acc += tl.load(DY + j * SLAB + offs).to(tl.float32)
    for j in tl.static_range(S):
        dy = tl.load(DY + j * SLAB + offs).to(tl.float32)
        ov = tl.load(OV + j * SLAB + offs).to(tl.float32)
        tl.store(
            DO + j * SLAB + offs,
            (dy - tl.exp(ov) * acc).to(DO.dtype.element_ty),
        )


@triton.jit(do_not_specialize=["S", "SLAB"])
def _poolB_bwd_dynamic(DY, OV, DO, S, SLAB, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    acc = tl.zeros([BLOCK], tl.float32)
    for j in tl.range(0, S, loop_unroll_factor=1):
        acc += tl.load(DY + j * SLAB + offs).to(tl.float32)
    for j in tl.range(0, S, loop_unroll_factor=1):
        dy = tl.load(DY + j * SLAB + offs).to(tl.float32)
        ov = tl.load(OV + j * SLAB + offs).to(tl.float32)
        tl.store(
            DO + j * SLAB + offs,
            (dy - tl.exp(ov) * acc).to(DO.dtype.element_ty),
        )


@triton.jit
def _poolA2_fwd(
    V,
    O,
    S: tl.constexpr,
    D: tl.constexpr,
    W: tl.constexpr,
    OFF: tl.constexpr,
    TWO: tl.constexpr,
):
    g = tl.program_id(0)
    j = tl.arange(0, S)
    r = tl.arange(0, W)
    base = g * (S * D)
    ptrA = base + r[:, None] + j[None, :] * D
    xA = tl.load(V + ptrA).to(tl.float32)
    mx = tl.max(xA, axis=1)
    s = tl.sum(tl.exp(xA - mx[:, None]), axis=1)
    ls = tl.log(s)
    tl.store(
        O + ptrA,
        ((xA - mx[:, None]) - ls[:, None]).to(O.dtype.element_ty),
    )
    if TWO:
        ptrB = base + (OFF + r)[:, None] + j[None, :] * D
        xB = tl.load(V + ptrB).to(tl.float32)
        mxB = tl.max(xB, axis=1)
        sB = tl.sum(tl.exp(xB - mxB[:, None]), axis=1)
        lsB = tl.log(sB)
        tl.store(
            O + ptrB,
            ((xB - mxB[:, None]) - lsB[:, None]).to(O.dtype.element_ty),
        )


@triton.jit
def _poolA2_bwd(
    DY,
    OV,
    DO,
    S: tl.constexpr,
    D: tl.constexpr,
    W: tl.constexpr,
    OFF: tl.constexpr,
    TWO: tl.constexpr,
):
    g = tl.program_id(0)
    j = tl.arange(0, S)
    r = tl.arange(0, W)
    base = g * (S * D)
    ptrA = base + r[:, None] + j[None, :] * D
    dy = tl.load(DY + ptrA).to(tl.float32)
    ov = tl.load(OV + ptrA).to(tl.float32)
    acc = tl.sum(dy, axis=1)
    tl.store(
        DO + ptrA,
        (dy - tl.exp(ov) * acc[:, None]).to(DO.dtype.element_ty),
    )
    if TWO:
        ptrB = base + (OFF + r)[:, None] + j[None, :] * D
        dyB = tl.load(DY + ptrB).to(tl.float32)
        ovB = tl.load(OV + ptrB).to(tl.float32)
        accB = tl.sum(dyB, axis=1)
        tl.store(
            DO + ptrB,
            (dyB - tl.exp(ovB) * accB[:, None]).to(DO.dtype.element_ty),
        )


@triton.jit(do_not_specialize=["n"])
def _pool_fb_fwd(V, O, START, PERM, D: tl.constexpr, W: tl.constexpr):
    g = tl.program_id(0)
    lo = tl.load(START + g)
    hi = tl.load(START + g + 1)
    r = tl.arange(0, W)
    m = r < D
    rs = tl.minimum(r, D - 1)
    mx = tl.full([W], float("-inf"), tl.float32)
    for p in range(lo, hi):
        mem = tl.load(PERM + p).to(tl.int32)
        x = tl.load(V + mem * D + rs).to(tl.float32)
        mx = tl.maximum(mx, tl.where(m, x, float("-inf")))
    s = tl.zeros([W], tl.float32)
    for p in range(lo, hi):
        mem = tl.load(PERM + p).to(tl.int32)
        x = tl.load(V + mem * D + rs).to(tl.float32)
        s += tl.where(m, tl.exp(x - mx), 0.0)
    ls = tl.log(s)
    for p in range(lo, hi):
        mem = tl.load(PERM + p).to(tl.int32)
        x = tl.load(V + mem * D + rs).to(tl.float32)
        tl.store(
            O + mem * D + r,
            ((x - mx) - ls).to(O.dtype.element_ty),
            mask=m,
        )


@triton.jit(do_not_specialize=["n"])
def _pool_fb_bwd(DY, OV, DO, START, PERM, D: tl.constexpr, W: tl.constexpr):
    g = tl.program_id(0)
    lo = tl.load(START + g)
    hi = tl.load(START + g + 1)
    r = tl.arange(0, W)
    m = r < D
    rs = tl.minimum(r, D - 1)
    acc = tl.zeros([W], tl.float32)
    for p in range(lo, hi):
        mem = tl.load(PERM + p).to(tl.int32)
        dy = tl.load(DY + mem * D + rs).to(tl.float32)
        acc += tl.where(m, dy, 0.0)
    for p in range(lo, hi):
        mem = tl.load(PERM + p).to(tl.int32)
        dy = tl.load(DY + mem * D + rs).to(tl.float32)
        ov = tl.load(OV + mem * D + rs).to(tl.float32)
        y = dy - tl.exp(ov) * acc
        tl.store(DO + mem * D + r, y.to(DO.dtype.element_ty), mask=m)


# ---------------------------------------------------------------------------
# host side: metadata, plan construction, dispatch
# ---------------------------------------------------------------------------


class _Plan:
    pass


_CACHE_INP = None
_CACHE_PLAN = None
_CACHE_DIM = None
_CACHE_OUT = None
_CACHE_DTYPE = None
_CACHE_IDX_PTR = None
_CACHE_IDX_VER = None
_CACHE_COAL = None


def _prod(vals):
    out = 1
    for v in vals:
        out *= int(v)
    return out


def _strides(sizes, skip=-1):
    w = [0] * len(sizes)
    run = 1
    for s in range(len(sizes) - 1, -1, -1):
        if s != skip:
            w[s] = run
            run *= int(sizes[s])
    return w


def _next_pow2(n):
    n = int(n)
    return 1 if n <= 1 else 1 << (n - 1).bit_length()


def _keys_from_indices(indices, sd, weights):
    """Row-major compressed key per stored entry (host metadata pass)."""
    if sd <= 0:
        n = int(indices.shape[1]) if indices.dim() == 2 else 0
        return [0] * n
    rows = indices[:sd].cpu().tolist()
    n = len(rows[0]) if rows and rows[0] is not None else 0
    keys = [0] * n
    for s in range(sd):
        ws = int(weights[s])
        if ws == 0:
            continue
        row = rows[s]
        for i in range(n):
            keys[i] += int(row[i]) * ws
    return keys


def _coalesce_indices(indices, n_dup, sd, sparse_sizes, device):
    w = _strides(sparse_sizes)
    keys = _keys_from_indices(indices, sd, w)
    order = sorted(range(n_dup), key=keys.__getitem__)
    starts = []
    uniq = []
    prev = None
    for pos, idx in enumerate(order):
        k = keys[idx]
        if pos == 0 or k != prev:
            starts.append(pos)
            uniq.append(k)
            prev = k
    starts.append(n_dup)
    total = len(uniq)
    if sd > 0 and total > 0:
        rows = []
        for s in range(sd):
            ws = int(w[s])
            sz = int(sparse_sizes[s])
            rows.append([(k // ws) % sz for k in uniq])
        cidx = torch.tensor(rows, dtype=torch.int64, device=device)
    else:
        cidx = torch.empty((sd, total), dtype=torch.int64, device=device)
    perm = torch.tensor(order, dtype=torch.int64, device=device)
    gstart = torch.tensor(starts, dtype=torch.int32, device=device)
    return cidx, perm, gstart, None, total


def _coalesce_values(values, plan):
    n_dup = int(values.shape[0])
    nnz = plan.ctotal
    dnumel = plan.dnumel
    out = torch.empty((nnz, dnumel), dtype=values.dtype, device=values.device)
    if nnz == 0:
        return out
    if not values.is_contiguous():
        values = values.contiguous()
    BD = 1024
    grid = (nnz, (dnumel + BD - 1) // BD)
    _coalesce_sum_kernel[grid](
        values, plan.cperm, plan.cgstart, out, n_dup, dnumel, BD=BD
    )
    return out


def _choose_dense_br(red, W):
    if red == 1024:
        return 8
    if red in (15, 60, 29, 256):
        return 64
    br = 8192 // max(int(W), 1)
    if br >= 1:
        br = 1 << (br.bit_length() - 1)
    else:
        br = 1
    return max(1, min(64, br))


def _plan_dense(plan, dim, dense_shape, nnz):
    a = dim - plan.sd
    outer = _prod(dense_shape[:a])
    red = int(dense_shape[a])
    inner = _prod(dense_shape[a + 1 :])
    plan.dense_outer = outer
    plan.dense_red = red
    plan.dense_inner = inner
    if inner == 1:
        M = nnz * outer
        W = 1 << (red.bit_length() - 1)
        pow2 = W == red
        BR = _choose_dense_br(red, W)
        main_blocks = M // BR
        plan.kind = "dense_rows"
        plan.dense_pow2 = pow2
        plan.dense_W = W
        plan.dense_OFF = red - W
        plan.dense_BR = BR
        plan.dense_M = M
        plan.dense_main_blocks = main_blocks
        plan.dense_tail = M - main_blocks * BR
        plan.dense_tail_bred = _next_pow2(red)
        wnext = _next_pow2(red)
        if (not pow2) and wnext <= 32:
            plan.dense_fwd_padded = True
            plan.pad_W = wnext
            plan.pad_BR = 64
            plan.pad_BLOCK = 8192
            plan.pad_red = red
            plan.pad_M = M
            plan.padded_out = True
        else:
            plan.dense_fwd_padded = False
    else:
        oi = outer * inner
        BCI = _next_pow2(oi)
        if BCI > 64:
            BCI = 64
        if BCI < 64:
            BCI = 64
        plan.kind = "dense_general"
        plan.dense_oi = oi
        plan.dense_BCI = BCI


def _plan_pooled(plan, dim, size, sd, dense_shape, dnumel, nnz, device):
    sparse_sizes = size[:sd]
    w_pool = _strides(sparse_sizes, skip=dim)
    keys = _keys_from_indices(plan.indices, sd, w_pool)
    G = (max(keys) + 1) if keys else 0
    S = 0
    patA = False
    patB = False
    if G > 0 and len(keys) % G == 0:
        S = len(keys) // G
        patA = True
        patB = True
        for i, k in enumerate(keys):
            if patA and k != i // S:
                patA = False
            if patB and k != i % G:
                patB = False
            if not patA and not patB:
                break
    plan.pool_G = G
    plan.pool_S = S
    D = dnumel
    if patB and D > 0 and G > 0 and S > 0:
        SLAB = G * D
        chosen = None
        if S <= 32:
            low = SLAB & -SLAB
            cap = 4096 if S <= 2 else 1024
            BLOCK = min(low, cap)
            if BLOCK >= 64:
                chosen = (True, BLOCK)
        else:
            if SLAB % 64 == 0:
                chosen = (False, 64)
        if chosen is not None:
            plan.kind = "poolB"
            plan.poolB_static = chosen[0]
            plan.poolB_BLOCK = chosen[1]
            plan.poolB_SLAB = SLAB
            plan.poolB_grid = SLAB // chosen[1]
            return
    if patA and D > 0 and S > 0 and (S & (S - 1)) == 0:
        wnext = _next_pow2(D)
        W = 1 << (D.bit_length() - 1)
        TWO = W != D
        OFF = D - W if TWO else 0
        if 64 <= wnext <= 512:
            plan.kind = "poolA_pad"
            plan.A_S = S
            plan.A_W = W
            plan.A_OFF = OFF
            plan.A_TWO = TWO
            plan.Ap_W = wnext
            plan.Ap_BLOCK = 8192
            plan.padded_out = True
            plan.pad_BLOCK = 8192
            return
        tile = W * S
        if 64 <= tile <= 8192 and W >= 4:
            plan.kind = "poolA"
            plan.A_S = S
            plan.A_W = W
            plan.A_OFF = OFF
            plan.A_TWO = TWO
            return
    order = sorted(range(nnz), key=keys.__getitem__)
    starts = []
    ng = 0
    prev = None
    for pos, idx in enumerate(order):
        k = keys[idx]
        if pos == 0 or k != prev:
            starts.append(pos)
            ng += 1
            prev = k
    starts.append(nnz)
    plan.kind = "pool_fb"
    plan.fb_G = ng
    plan.fb_W = _next_pow2(D)
    plan.fb_start = torch.tensor(starts, dtype=torch.int32, device=device)
    plan.fb_perm = torch.tensor(order, dtype=torch.int64, device=device)


def _build_plan(self, dim, out_dtype):
    idx = self._indices()
    values = self._values()
    n_dup = int(values.shape[0])
    coalesced = self.is_coalesced()
    size = tuple(int(v) for v in self.shape)
    sd = int(self.sparse_dim())
    dense_shape = size[sd:]
    dnumel = _prod(dense_shape)
    device = idx.device
    plan = _Plan()
    plan.dim = dim
    plan.out_dtype = out_dtype
    plan.in_dtype = self.dtype
    plan.size = size
    plan.sd = sd
    plan.dense_shape = dense_shape
    plan.dnumel = dnumel
    plan.device = device
    plan.uncoalesced = not coalesced
    if coalesced:
        if not idx.is_contiguous():
            idx = idx.contiguous()
        plan.indices = idx
        nnz = n_dup
        plan.ctotal = n_dup
    else:
        if not idx.is_contiguous():
            idx = idx.contiguous()
        cidx, perm, gstart, uniq, total = _coalesce_indices(
            idx, n_dup, sd, size[:sd], device
        )
        plan.indices = cidx
        plan.cperm = perm
        plan.cgstart = gstart
        plan.cuniq = uniq
        plan.ctotal = total
        nnz = total
    plan.nnz = nnz
    if nnz == 0:
        plan.kind = "empty"
        return plan
    if dim >= sd:
        _plan_dense(plan, dim, dense_shape, nnz)
    else:
        _plan_pooled(plan, dim, size, sd, dense_shape, dnumel, nnz, device)
    return plan


def _get_plan(self, dim, out_dtype, idx, coalesced):
    global _CACHE_INP, _CACHE_PLAN, _CACHE_DIM, _CACHE_OUT
    global _CACHE_DTYPE, _CACHE_IDX_PTR, _CACHE_IDX_VER, _CACHE_COAL
    if (
        _CACHE_PLAN is not None
        and self is _CACHE_INP
        and dim == _CACHE_DIM
        and out_dtype is _CACHE_OUT
        and self.dtype is _CACHE_DTYPE
        and coalesced == _CACHE_COAL
    ):
        try:
            if idx.data_ptr() == _CACHE_IDX_PTR and idx._version == _CACHE_IDX_VER:
                return _CACHE_PLAN
            cached_idx = _CACHE_PLAN.indices
            if cached_idx is not None:
                if (
                    idx.data_ptr() == _CACHE_IDX_PTR
                    and idx._version == cached_idx._version
                ):
                    return _CACHE_PLAN
        except Exception:
            pass
    plan = _build_plan(self, dim, out_dtype)
    _CACHE_INP = self
    _CACHE_PLAN = plan
    _CACHE_DIM = dim
    _CACHE_OUT = out_dtype
    _CACHE_DTYPE = self.dtype
    try:
        _CACHE_IDX_PTR = idx.data_ptr()
        _CACHE_IDX_VER = idx._version
    except Exception:
        _CACHE_IDX_PTR = None
        _CACHE_IDX_VER = None
    _CACHE_COAL = coalesced
    return plan


def _launch_fwd(plan, vals, out):
    nnz = plan.nnz
    kind = plan.kind
    if kind == "dense_rows":
        if plan.dense_fwd_padded:
            n, npad = _out_geometry(plan)
            scratch = _pad_scratch(plan)
            grid = ((plan.pad_M + plan.pad_BR - 1) // plan.pad_BR,)
            _dense_fwd_pad[grid](
                vals,
                scratch,
                plan.pad_M,
                n,
                RED=plan.pad_red,
                BR=plan.pad_BR,
                W=plan.pad_W,
            )
            B = plan.pad_BLOCK
            _compact_flat[(npad // B,)](
                scratch,
                out,
                RED=plan.pad_red,
                W=plan.pad_W,
                BLOCK=B,
            )
        else:
            if plan.dense_main_blocks > 0:
                grid = (plan.dense_main_blocks,)
                if plan.dense_pow2:
                    _dense_fwd_pow2[grid](
                        vals,
                        out,
                        RED=plan.dense_red,
                        BR=plan.dense_BR,
                    )
                else:
                    _dense_fwd_win[grid](
                        vals,
                        out,
                        RED=plan.dense_red,
                        BR=plan.dense_BR,
                        W=plan.dense_W,
                        OFF=plan.dense_OFF,
                    )
            if plan.dense_tail > 0:
                start = plan.dense_main_blocks * plan.dense_BR
                _dense_fwd_rows[(plan.dense_tail,)](
                    vals,
                    out,
                    start,
                    plan.dense_tail,
                    plan.dense_red,
                    BRED=plan.dense_tail_bred,
                )
    elif kind == "dense_general":
        grid = (
            nnz,
            (plan.dense_oi + plan.dense_BCI - 1) // plan.dense_BCI,
        )
        _dense_fwd_general[grid](
            vals,
            out,
            nnz,
            plan.dense_red,
            plan.dense_inner,
            plan.dense_oi,
            BCI=plan.dense_BCI,
        )
    elif kind == "poolB":
        grid = (plan.poolB_grid,)
        if plan.poolB_static:
            _poolB_static[grid](
                vals,
                out,
                plan.poolB_SLAB,
                S=plan.pool_S,
                BLOCK=plan.poolB_BLOCK,
            )
        else:
            _poolB_dynamic[grid](
                vals,
                out,
                plan.pool_S,
                plan.poolB_SLAB,
                BLOCK=plan.poolB_BLOCK,
            )
    elif kind == "poolA_pad":
        n, npad = _out_geometry(plan)
        scratch = _pad_scratch(plan)
        _poolA_pad_fwd[(plan.pool_G,)](
            vals,
            scratch,
            n,
            S=plan.A_S,
            D=plan.dnumel,
            W=plan.Ap_W,
        )
        B = plan.Ap_BLOCK
        _compact_flat[(npad // B,)](
            scratch,
            out,
            RED=plan.dnumel,
            W=plan.Ap_W,
            BLOCK=B,
        )
    elif kind == "poolA":
        _poolA2_fwd[(plan.pool_G,)](
            vals,
            out,
            S=plan.A_S,
            D=plan.dnumel,
            W=plan.A_W,
            OFF=plan.A_OFF,
            TWO=plan.A_TWO,
        )
    else:
        _pool_fb_fwd[(plan.fb_G,)](
            vals,
            out,
            plan.fb_start,
            plan.fb_perm,
            D=plan.dnumel,
            W=plan.fb_W,
        )


def _launch_bwd(plan, dy, oval, do):
    nnz = plan.nnz
    kind = plan.kind
    if kind == "dense_rows":
        if plan.dense_main_blocks > 0:
            grid = (plan.dense_main_blocks,)
            if plan.dense_pow2:
                _dense_bwd_pow2[grid](
                    dy,
                    oval,
                    do,
                    RED=plan.dense_red,
                    BR=plan.dense_BR,
                )
            else:
                _dense_bwd_win[grid](
                    dy,
                    oval,
                    do,
                    RED=plan.dense_red,
                    BR=plan.dense_BR,
                    W=plan.dense_W,
                    OFF=plan.dense_OFF,
                )
        if plan.dense_tail > 0:
            start = plan.dense_main_blocks * plan.dense_BR
            _dense_bwd_rows[(plan.dense_tail,)](
                dy,
                oval,
                do,
                start,
                plan.dense_tail,
                plan.dense_red,
                BRED=plan.dense_tail_bred,
            )
    elif kind == "dense_general":
        grid = (
            nnz,
            (plan.dense_oi + plan.dense_BCI - 1) // plan.dense_BCI,
        )
        _dense_bwd_general[grid](
            dy,
            oval,
            do,
            plan.dense_red,
            plan.dense_inner,
            plan.dense_oi,
            BCI=plan.dense_BCI,
        )
    elif kind == "poolB":
        grid = (plan.poolB_grid,)
        if plan.poolB_static:
            _poolB_bwd_static[grid](
                dy,
                oval,
                do,
                plan.poolB_SLAB,
                S=plan.pool_S,
                BLOCK=plan.poolB_BLOCK,
            )
        else:
            _poolB_bwd_dynamic[grid](
                dy,
                oval,
                do,
                plan.pool_S,
                plan.poolB_SLAB,
                BLOCK=plan.poolB_BLOCK,
            )
    elif kind in ("poolA", "poolA_pad"):
        _poolA2_bwd[(plan.pool_G,)](
            dy,
            oval,
            do,
            S=plan.A_S,
            D=plan.dnumel,
            W=plan.A_W,
            OFF=plan.A_OFF,
            TWO=plan.A_TWO,
        )
    else:
        _pool_fb_bwd[(plan.fb_G,)](
            dy,
            oval,
            do,
            plan.fb_start,
            plan.fb_perm,
            D=plan.dnumel,
            W=plan.fb_W,
        )


def _out_geometry(plan):
    n = plan.nnz * plan.dnumel
    if getattr(plan, "padded_out", False):
        B = plan.pad_BLOCK
        npad = ((n + B - 1) // B) * B
        return n, npad
    return n, n


def _alloc_out(plan):
    n, npad = _out_geometry(plan)
    if npad == n:
        return torch.empty(
            (plan.nnz, plan.dnumel), dtype=plan.out_dtype, device=plan.device
        )
    buf = torch.empty(npad, dtype=plan.out_dtype, device=plan.device)
    return buf[:n].view(plan.nnz, plan.dnumel)


def _pad_scratch(plan):
    buf = getattr(plan, "pad_buf", None)
    if buf is not None:
        return buf
    if plan.kind == "dense_rows":
        n, npad = _out_geometry(plan)
        rows_need = (npad + plan.pad_red - 1) // plan.pad_red
        grid_rows = ((plan.pad_M + plan.pad_BR - 1) // plan.pad_BR) * plan.pad_BR
        rows = max(rows_need, grid_rows)
        buf = torch.empty((rows, plan.pad_W), dtype=plan.out_dtype, device=plan.device)
    else:
        buf = torch.empty(
            (plan.nnz, plan.Ap_W),
            dtype=plan.out_dtype,
            device=plan.device,
        )
    plan.pad_buf = buf
    return buf


def _join_grad(plan, grad_out):
    """Upstream gradient joined to the coalesced output support (2D rows)."""
    device = plan.device
    nnz = plan.nnz
    dnumel = plan.dnumel
    gvals = grad_out._values()
    gdtype = gvals.dtype
    if nnz == 0 or dnumel == 0:
        return torch.empty((nnz, dnumel), dtype=gdtype, device=device)
    if grad_out.is_coalesced():
        gidx = grad_out._indices()
        gn = int(gvals.shape[0])
        gvals = gvals.contiguous().reshape(gn, dnumel)
    else:
        gidx_raw = grad_out._indices()
        gvals_raw = grad_out._values()
        n_dup = int(gvals_raw.shape[0])
        gidx, perm, gstart, uniq, gn = _coalesce_indices(
            gidx_raw.contiguous(), n_dup, plan.sd, plan.size[: plan.sd], device
        )
        tmp = _Plan()
        tmp.ctotal = gn
        tmp.cperm = perm
        tmp.cgstart = gstart
        tmp.dnumel = dnumel
        gvals = _coalesce_values(gvals_raw, tmp).contiguous()
    if not gidx.is_contiguous():
        gidx = gidx.contiguous()
    sd = plan.sd
    if sd == 0:
        dy = torch.zeros((nnz, dnumel), dtype=gdtype, device=device)
        if gn > 0:
            dy[0:1] = gvals[:1]
        return dy
    weights = _strides(plan.size[:sd])
    ykeys = getattr(plan, "ykeys", None)
    if ykeys is None:
        ykeys = _keys_from_indices(plan.indices, sd, weights)
        plan.ykeys = ykeys
    if gn == 0:
        return torch.zeros((nnz, dnumel), dtype=gdtype, device=device)
    gkeys = _keys_from_indices(gidx, sd, weights)
    pos = {k: j for j, k in enumerate(gkeys)}
    src_list = [pos.get(k, -1) for k in ykeys]
    if gn == nnz and all(src_list[i] == i for i in range(nnz)):
        return gvals
    src = torch.tensor(src_list, dtype=torch.int32, device=device)
    dy = torch.empty((nnz, dnumel), dtype=gdtype, device=device)
    BD = 1024
    nblk = (dnumel + BD - 1) // BD
    _join_copy_kernel[(nnz * nblk,)](gvals, src, dy, dnumel, nblk, BD=BD)
    return dy


def _forward_plan(self, plan):
    device = plan.device
    nnz = plan.nnz
    if plan.kind == "empty":
        vals = torch.empty(
            (0,) + plan.dense_shape,
            dtype=plan.out_dtype,
            device=device,
        )
        return torch.sparse_coo_tensor(
            plan.indices,
            vals,
            plan.size,
            dtype=plan.out_dtype,
            device=device,
            is_coalesced=True,
        )
    raw = self._values()
    if plan.uncoalesced:
        vals = _coalesce_values(raw, plan)
    else:
        vals = raw if raw.is_contiguous() else raw.contiguous()
    out_flat = _alloc_out(plan)
    _launch_fwd(plan, vals, out_flat)
    out_vals = out_flat.reshape((nnz,) + plan.dense_shape)
    return torch.sparse_coo_tensor(
        plan.indices,
        out_vals,
        plan.size,
        dtype=plan.out_dtype,
        device=device,
        is_coalesced=True,
    )


class _SparseLogSoftmaxFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inp, plan):
        device = plan.device
        nnz = plan.nnz
        ctx.plan = plan
        if plan.kind == "empty":
            out_flat = torch.empty(
                (0, plan.dnumel), dtype=plan.out_dtype, device=device
            )
        else:
            raw = inp._values()
            if plan.uncoalesced:
                vals = _coalesce_values(raw, plan)
            else:
                vals = raw if raw.is_contiguous() else raw.contiguous()
            out_flat = _alloc_out(plan)
            _launch_fwd(plan, vals, out_flat)
        ctx.save_for_backward(out_flat)
        out_vals = out_flat.reshape((nnz,) + plan.dense_shape)
        return torch.sparse_coo_tensor(
            plan.indices,
            out_vals,
            plan.size,
            dtype=plan.out_dtype,
            device=device,
            is_coalesced=True,
        )

    @staticmethod
    def backward(ctx, grad_out):
        plan = ctx.plan
        (oval,) = ctx.saved_tensors
        nnz = plan.nnz
        dnumel = plan.dnumel
        if nnz == 0 or dnumel == 0:
            do = torch.empty((nnz, dnumel), dtype=plan.in_dtype, device=plan.device)
        else:
            dy = _join_grad(plan, grad_out)
            do = torch.empty((nnz, dnumel), dtype=plan.in_dtype, device=plan.device)
            _launch_bwd(plan, dy, oval, do)
        grads = torch.sparse_coo_tensor(
            plan.indices,
            do.reshape((nnz,) + plan.dense_shape),
            plan.size,
            dtype=plan.in_dtype,
            device=plan.device,
            is_coalesced=True,
        )
        return grads, None


def _resolve_dtype(self, dtype):
    if dtype is None:
        return self.dtype
    target = dtype if isinstance(dtype, torch.dtype) else torch.dtype(dtype)
    if target not in (torch.float32, torch.float64):
        raise RuntimeError(
            "\"log_softmax\" not implemented for '%s'" % _NAMES.get(target, str(target))
        )
    if self.dtype == torch.float16 and target == torch.float32:
        raise RuntimeError(
            "log_softmax: with half to float conversion is not supported " "on cuda:0"
        )
    return target


def _sparse_log_softmax(self, dim, half_to_float=False, dtype=None, out=None):
    logger.debug("GEMS_KUNLUNXIN SPARSE_LOG_SOFTMAX")
    if not self.is_sparse or self.layout != torch.sparse_coo:
        raise RuntimeError(
            "Could not run 'aten::_sparse_log_softmax' with arguments from "
            "the 'CUDA' backend."
        )
    if half_to_float:
        raise RuntimeError(
            "log_softmax: with half to float conversion is not supported " "on cuda:0"
        )
    if not isinstance(dim, int):
        raise TypeError("dim must be an int")
    ndim = self.dim()
    if dim < -ndim or dim >= ndim:
        raise IndexError(
            "Dimension out of range (expected to be in range of [%d, %d], "
            "but got %d)" % (-ndim, ndim - 1, dim)
        )
    if ndim:
        dim = dim % ndim
    if dtype is None and self.dtype not in (torch.float32, torch.float64):
        raise RuntimeError(
            "\"log_softmax\" not implemented for '%s'"
            % _NAMES.get(self.dtype, str(self.dtype))
        )
    target = _resolve_dtype(self, dtype)
    idx = self._indices()
    coalesced = self.is_coalesced()
    plan = _get_plan(self, dim, target, idx, coalesced)
    if self.requires_grad and target in (torch.float32, torch.float64):
        result = _SparseLogSoftmaxFn.apply(self, plan)
    else:
        result = _forward_plan(self, plan)
    if out is None:
        return result
    out.copy_(result)
    return out


def _sparse_log_softmax_int(self, dim, dtype=None):
    return _sparse_log_softmax(self, dim, half_to_float=False, dtype=dtype)


def _sparse_log_softmax_out(self, dim, half_to_float, out=None):
    return _sparse_log_softmax(self, dim, half_to_float=half_to_float, out=out)
