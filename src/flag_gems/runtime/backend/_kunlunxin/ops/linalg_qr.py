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
"""Kunlunxin/XPU implementation of ``torch.linalg.qr`` (``aten::linalg_qr``).

The generic ``flag_gems.ops.linalg_qr`` kernel family is rejected by
``TritonXPULegalize`` on this backend (2-D axis-0 reductions, ``scf.if``
loop-carried dominance, ``arith.cmpi`` type mismatches), so every fp32 case
failed at compile time.

This module keeps the working matrix in a column-major (transposed) layout
``W[b, c, r]`` (row ``c`` is column ``c`` of A, contiguous over the matrix row
``r``) and runs a blocked Householder QR:

* panel factorisation of ``PANEL`` columns per launch, all panel column
  vectors held as separate 1-D register vectors (no 2-D extraction, no
  nested dynamic loops) -- one program per batch element;
* trailing update of a panel by one kernel with a 2-D tile
  ``(BC columns, MP rows)``; only a 2-D ``tl.sum(axis=1)`` is used (the
  reduction form the XPU compiler accepts);
* ``Q`` assembly with the same tile shape (columns of Q are the tile rows).

All working buffers are padded to tile multiples and accessed without masks
(``TritonXPU`` mis-lowers masked loads/stores whose addresses leave the
allocation); the padding is zero, which leaves the QR factorisation unchanged.
Tall-skinny shapes with more than 8192 rows use a two-level TSQR built from the
same primitives.  The TSQR path supports ``reduced`` and ``r`` modes for
``n <= 1024``; ``complete`` mode or ``n > 1024`` with ``m > 8192`` raises
``NotImplementedError`` (the generic kernels cannot lower on this backend).
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)

# Maximum number of lanes (matrix rows) handled by the tile kernels per tile.
_TILE_ELEMS = 8192
# Rows per block for the m > 8192 TSQR path.
_TSQR_RB = 1024


def _p2(x):
    return 1 << (max(1, int(x)) - 1).bit_length()


def _tile_cfg(mp):
    """(PANEL, BC) for a given padded row count MP."""
    if mp <= 1024:
        return 4, 8
    if mp <= 4096:
        return 1, 2
    return 1, 1


# ---------------------------------------------------------------------------
# Packing / transpose helpers
# ---------------------------------------------------------------------------


@libentry()
@triton.jit(
    do_not_specialize=["B", "m", "n", "nb_blocks", "RB", "n_alloc", "sAb", "sAm", "sAn"]
)
def _pack_kernel(
    A,
    Wflat,
    B,
    m,
    n,
    nb_blocks,
    RB,
    n_alloc,
    sAb,
    sAm,
    sAn,
    MP: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Pack A (B, m, n) into blocked column-major Wflat (B*nb, n_alloc, MP)."""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    b_eff = offs // (n_alloc * MP)
    rem = offs - b_eff * (n_alloc * MP)
    c = rem // MP
    r = rem - c * MP
    b = b_eff // nb_blocks
    bi = b_eff - b * nb_blocks
    grow = bi * RB + r
    sb = tl.minimum(b, B - 1)
    sg = tl.minimum(grow, m - 1)
    sc = tl.minimum(c, n - 1)
    val = tl.load(A + sb * sAb + sg * sAm + sc * sAn)
    valid = (grow < m) & (c < n) & (b < B)
    val = tl.where(valid, val, 0.0)
    tl.store(Wflat + offs, val)


@libentry()
@triton.jit(do_not_specialize=["B", "m"])
def _eye_kernel(Qflat, B, m, BLOCK: tl.constexpr):
    """Fill a batch of m x m identity matrices."""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mm = m * m
    b = offs // mm
    rem = offs - b * mm
    i = rem // m
    j = rem - i * m
    val = tl.where(i == j, 1.0, 0.0)
    tl.store(Qflat + offs, val.to(Qflat.dtype.element_ty))


@libentry()
@triton.jit(do_not_specialize=["B", "m", "qcols", "sQb"])
def _q_out_kernel(
    Qpad,
    Qout,
    B,
    m,
    qcols,
    sQb,
    MP: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Transpose Qpad[b, col, row] (padded) into contiguous Qout (B, m, qcols)."""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    plane = m * qcols
    b = offs // plane
    rem = offs - b * plane
    r = rem // qcols
    c = rem - r * qcols
    sb = tl.minimum(b, B - 1)
    sr = tl.minimum(r, m - 1)
    sc = tl.minimum(c, qcols - 1)
    val = tl.load(Qpad + sb * sQb + sc * MP + sr)
    tl.store(Qout + offs, val)


@libentry()
@triton.jit(do_not_specialize=["B", "n", "k", "rrows", "sWb"])
def _r_out_kernel(
    W,
    Rout,
    B,
    n,
    k,
    rrows,
    sWb,
    MP: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Extract R from packed W rows (upper triangle of columns 0..n-1)."""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    plane = rrows * n
    b = offs // plane
    rem = offs - b * plane
    r = rem // n
    c = rem - r * n
    sb = tl.minimum(b, B - 1)
    sr = tl.minimum(r, rrows - 1)
    sc = tl.minimum(c, n - 1)
    wv = tl.load(W + sb * sWb + sc * MP + sr)
    val = tl.where((r < k) & (r <= c), wv, 0.0)
    tl.store(Rout + offs, val)


# ---------------------------------------------------------------------------
# Panel factorisation (1 program per batch element)
# ---------------------------------------------------------------------------


@libentry()
@triton.jit(do_not_specialize=["j", "k", "B", "sWb", "sTb"])
def _panel4_kernel(W, TAU, j, k, B, sWb, sTb, MP: tl.constexpr):
    b = tl.program_id(0)
    rows = tl.arange(0, MP)
    wb = W + b * sWb
    x0 = tl.load(wb + (j + 0) * MP + rows)
    x1 = tl.load(wb + (j + 1) * MP + rows)
    x2 = tl.load(wb + (j + 2) * MP + rows)
    x3 = tl.load(wb + (j + 3) * MP + rows)

    # ---- column 0 ----
    c = j + 0
    alpha = tl.sum(tl.where(rows == c, x0, 0.0))
    sq = tl.sum(tl.where(rows > c, x0 * x0, 0.0))
    nr = tl.sqrt(alpha * alpha + sq)
    sf = sq > 0.0
    bt = tl.where(sf, -tl.where(alpha >= 0.0, 1.0, -1.0) * nr, alpha)
    dn = tl.where(sf, alpha - bt, 1.0)
    tt = tl.where(sf, (bt - alpha) / tl.where(sf, bt, 1.0), 0.0)
    tl_ = tl.where(sf, x0 / dn, 0.0)
    vv = tl.where(rows == c, 1.0, tl.where(rows > c, tl_, 0.0))
    act = c < k
    tt = tl.where(act, tt, 0.0)
    vv = tl.where(act, vv, 0.0)
    pk0 = tl.where(act, tl.where(rows < c, x0, tl.where(rows == c, bt, tl_)), x0)
    x1 = x1 - tt * tl.sum(vv * x1) * vv
    x2 = x2 - tt * tl.sum(vv * x2) * vv
    x3 = x3 - tt * tl.sum(vv * x3) * vv
    t0 = tt

    # ---- column 1 ----
    c = j + 1
    alpha = tl.sum(tl.where(rows == c, x1, 0.0))
    sq = tl.sum(tl.where(rows > c, x1 * x1, 0.0))
    nr = tl.sqrt(alpha * alpha + sq)
    sf = sq > 0.0
    bt = tl.where(sf, -tl.where(alpha >= 0.0, 1.0, -1.0) * nr, alpha)
    dn = tl.where(sf, alpha - bt, 1.0)
    tt = tl.where(sf, (bt - alpha) / tl.where(sf, bt, 1.0), 0.0)
    tl_ = tl.where(sf, x1 / dn, 0.0)
    vv = tl.where(rows == c, 1.0, tl.where(rows > c, tl_, 0.0))
    act = c < k
    tt = tl.where(act, tt, 0.0)
    vv = tl.where(act, vv, 0.0)
    pk1 = tl.where(act, tl.where(rows < c, x1, tl.where(rows == c, bt, tl_)), x1)
    x2 = x2 - tt * tl.sum(vv * x2) * vv
    x3 = x3 - tt * tl.sum(vv * x3) * vv
    t1 = tt

    # ---- column 2 ----
    c = j + 2
    alpha = tl.sum(tl.where(rows == c, x2, 0.0))
    sq = tl.sum(tl.where(rows > c, x2 * x2, 0.0))
    nr = tl.sqrt(alpha * alpha + sq)
    sf = sq > 0.0
    bt = tl.where(sf, -tl.where(alpha >= 0.0, 1.0, -1.0) * nr, alpha)
    dn = tl.where(sf, alpha - bt, 1.0)
    tt = tl.where(sf, (bt - alpha) / tl.where(sf, bt, 1.0), 0.0)
    tl_ = tl.where(sf, x2 / dn, 0.0)
    vv = tl.where(rows == c, 1.0, tl.where(rows > c, tl_, 0.0))
    act = c < k
    tt = tl.where(act, tt, 0.0)
    vv = tl.where(act, vv, 0.0)
    pk2 = tl.where(act, tl.where(rows < c, x2, tl.where(rows == c, bt, tl_)), x2)
    x3 = x3 - tt * tl.sum(vv * x3) * vv
    t2 = tt

    # ---- column 3 ----
    c = j + 3
    alpha = tl.sum(tl.where(rows == c, x3, 0.0))
    sq = tl.sum(tl.where(rows > c, x3 * x3, 0.0))
    nr = tl.sqrt(alpha * alpha + sq)
    sf = sq > 0.0
    bt = tl.where(sf, -tl.where(alpha >= 0.0, 1.0, -1.0) * nr, alpha)
    dn = tl.where(sf, alpha - bt, 1.0)
    tt = tl.where(sf, (bt - alpha) / tl.where(sf, bt, 1.0), 0.0)
    tl_ = tl.where(sf, x3 / dn, 0.0)
    act = c < k
    tt = tl.where(act, tt, 0.0)
    pk3 = tl.where(act, tl.where(rows < c, x3, tl.where(rows == c, bt, tl_)), x3)
    t3 = tt

    tl.store(wb + (j + 0) * MP + rows, pk0)
    tl.store(wb + (j + 1) * MP + rows, pk1)
    tl.store(wb + (j + 2) * MP + rows, pk2)
    tl.store(wb + (j + 3) * MP + rows, pk3)
    tb = TAU + b * sTb
    tl.store(tb + (j + 0), t0)
    tl.store(tb + (j + 1), t1)
    tl.store(tb + (j + 2), t2)
    tl.store(tb + (j + 3), t3)


@libentry()
@triton.jit(do_not_specialize=["j", "k", "B", "sWb", "sTb"])
def _panel2_kernel(W, TAU, j, k, B, sWb, sTb, MP: tl.constexpr):
    b = tl.program_id(0)
    rows = tl.arange(0, MP)
    wb = W + b * sWb
    x0 = tl.load(wb + (j + 0) * MP + rows)
    x1 = tl.load(wb + (j + 1) * MP + rows)

    c = j + 0
    alpha = tl.sum(tl.where(rows == c, x0, 0.0))
    sq = tl.sum(tl.where(rows > c, x0 * x0, 0.0))
    nr = tl.sqrt(alpha * alpha + sq)
    sf = sq > 0.0
    bt = tl.where(sf, -tl.where(alpha >= 0.0, 1.0, -1.0) * nr, alpha)
    dn = tl.where(sf, alpha - bt, 1.0)
    tt = tl.where(sf, (bt - alpha) / tl.where(sf, bt, 1.0), 0.0)
    tl_ = tl.where(sf, x0 / dn, 0.0)
    vv = tl.where(rows == c, 1.0, tl.where(rows > c, tl_, 0.0))
    act = c < k
    tt = tl.where(act, tt, 0.0)
    vv = tl.where(act, vv, 0.0)
    pk0 = tl.where(act, tl.where(rows < c, x0, tl.where(rows == c, bt, tl_)), x0)
    x1 = x1 - tt * tl.sum(vv * x1) * vv
    t0 = tt

    c = j + 1
    alpha = tl.sum(tl.where(rows == c, x1, 0.0))
    sq = tl.sum(tl.where(rows > c, x1 * x1, 0.0))
    nr = tl.sqrt(alpha * alpha + sq)
    sf = sq > 0.0
    bt = tl.where(sf, -tl.where(alpha >= 0.0, 1.0, -1.0) * nr, alpha)
    dn = tl.where(sf, alpha - bt, 1.0)
    tt = tl.where(sf, (bt - alpha) / tl.where(sf, bt, 1.0), 0.0)
    tl_ = tl.where(sf, x1 / dn, 0.0)
    act = c < k
    tt = tl.where(act, tt, 0.0)
    pk1 = tl.where(act, tl.where(rows < c, x1, tl.where(rows == c, bt, tl_)), x1)
    t1 = tt

    tl.store(wb + (j + 0) * MP + rows, pk0)
    tl.store(wb + (j + 1) * MP + rows, pk1)
    tb = TAU + b * sTb
    tl.store(tb + (j + 0), t0)
    tl.store(tb + (j + 1), t1)


@libentry()
@triton.jit(do_not_specialize=["j", "k", "B", "sWb", "sTb"])
def _panel1_kernel(W, TAU, j, k, B, sWb, sTb, MP: tl.constexpr):
    b = tl.program_id(0)
    rows = tl.arange(0, MP)
    wb = W + b * sWb
    x0 = tl.load(wb + j * MP + rows)
    c = j
    alpha = tl.sum(tl.where(rows == c, x0, 0.0))
    sq = tl.sum(tl.where(rows > c, x0 * x0, 0.0))
    nr = tl.sqrt(alpha * alpha + sq)
    sf = sq > 0.0
    bt = tl.where(sf, -tl.where(alpha >= 0.0, 1.0, -1.0) * nr, alpha)
    dn = tl.where(sf, alpha - bt, 1.0)
    tt = tl.where(sf, (bt - alpha) / tl.where(sf, bt, 1.0), 0.0)
    tl_ = tl.where(sf, x0 / dn, 0.0)
    act = c < k
    tt = tl.where(act, tt, 0.0)
    pk0 = tl.where(act, tl.where(rows < c, x0, tl.where(rows == c, bt, tl_)), x0)
    tl.store(wb + j * MP + rows, pk0)
    tl.store(TAU + b * sTb + j, tt)


# ---------------------------------------------------------------------------
# Trailing panel update
# ---------------------------------------------------------------------------


@libentry()
@triton.jit(do_not_specialize=["j0", "B", "sWb", "sTb"])
def _update_tile_kernel(
    W,
    TAU,
    j0,
    B,
    sWb,
    sTb,
    MP: tl.constexpr,
    PANEL: tl.constexpr,
    BC: tl.constexpr,
):
    pb = tl.program_id(0)
    pc = tl.program_id(1)
    rows = tl.arange(0, MP)
    cols = j0 + PANEL + pc * BC + tl.arange(0, BC)
    addr = W + pb * sWb + cols[:, None] * MP + rows[None, :]
    x = tl.load(addr)
    for t in tl.static_range(PANEL):
        r = j0 + t
        wrow = tl.load(W + pb * sWb + r * MP + rows)
        v = tl.where(rows == r, 1.0, tl.where(rows > r, wrow, 0.0))
        tau = tl.load(TAU + pb * sTb + r)
        dots = tl.sum(x * v[None, :], axis=1)
        x = x - tau * dots[:, None] * v[None, :]
    tl.store(addr, x)


@libentry()
@triton.jit(do_not_specialize=["j0", "B", "sWb", "sTb"])
def _update1_kernel(W, TAU, j0, B, sWb, sTb, MP: tl.constexpr):
    pb = tl.program_id(0)
    pc = tl.program_id(1)
    rows = tl.arange(0, MP)
    col = j0 + 1 + pc
    addr = W + pb * sWb + col * MP + rows
    x = tl.load(addr)
    r = j0
    wrow = tl.load(W + pb * sWb + r * MP + rows)
    v = tl.where(rows == r, 1.0, tl.where(rows > r, wrow, 0.0))
    tau = tl.load(TAU + pb * sTb + r)
    x = x - tau * tl.sum(v * x) * v
    tl.store(addr, x)


@libentry()
@triton.jit(do_not_specialize=["j0", "B", "sWb", "sTb"])
def _update_col_kernel(
    W,
    TAU,
    j0,
    B,
    sWb,
    sTb,
    MP: tl.constexpr,
    PANEL: tl.constexpr,
):
    pb = tl.program_id(0)
    pc = tl.program_id(1)
    rows = tl.arange(0, MP)
    col = j0 + PANEL + pc
    addr = W + pb * sWb + col * MP + rows
    x = tl.load(addr)
    for t in tl.static_range(PANEL):
        r = j0 + t
        wrow = tl.load(W + pb * sWb + r * MP + rows)
        zw = wrow * 0.0
        v = tl.where(rows == r, zw + 1.0, tl.where(rows > r, wrow, zw))
        tau = tl.load(TAU + pb * sTb + r)
        x = x - tau * tl.sum(v * x) * v
    tl.store(addr, x)


# ---------------------------------------------------------------------------
# Q assembly
# ---------------------------------------------------------------------------


@libentry()
@triton.jit(do_not_specialize=["k", "B", "sWb", "sTb", "sQb"])
def _q_tile_kernel(
    W,
    TAU,
    Qpad,
    k,
    B,
    sWb,
    sTb,
    sQb,
    MP: tl.constexpr,
    BC: tl.constexpr,
):
    pb = tl.program_id(0)
    pc = tl.program_id(1)
    rows = tl.arange(0, MP)
    cols = pc * BC + tl.arange(0, BC)
    z2 = tl.zeros((BC, MP), dtype=tl.float32)
    x = tl.where(rows[None, :] == cols[:, None], z2 + 1.0, z2)
    bound = tl.minimum(pc * BC + BC, k)
    for t in range(0, bound):
        j = bound - 1 - t
        wrow = tl.load(W + pb * sWb + j * MP + rows)
        zw = wrow * 0.0
        v = tl.where(rows == j, zw + 1.0, tl.where(rows > j, wrow, zw))
        tau = tl.load(TAU + pb * sTb + j)
        dots = tl.sum(x * v[None, :], axis=1)
        x = x - tau * dots[:, None] * v[None, :]
    tl.store(Qpad + pb * sQb + cols[:, None] * MP + rows[None, :], x)


@libentry()
@triton.jit(do_not_specialize=["k", "B", "sWb", "sTb", "sQb"])
def _q_col_kernel(
    W,
    TAU,
    Qpad,
    k,
    B,
    sWb,
    sTb,
    sQb,
    MP: tl.constexpr,
):
    pb = tl.program_id(0)
    c = tl.program_id(1)
    rows = tl.arange(0, MP)
    fl = rows.to(tl.float32)
    z1 = fl * 0.0
    x = tl.where(rows == c, z1 + 1.0, z1)
    for t in range(0, k):
        j = k - 1 - t
        wrow = tl.load(W + pb * sWb + j * MP + rows)
        zw = wrow * 0.0
        v = tl.where(rows == j, zw + 1.0, tl.where(rows > j, wrow, zw))
        tau = tl.load(TAU + pb * sTb + j)
        x = x - tau * tl.sum(v * x) * v
    tl.store(Qpad + pb * sQb + c * MP + rows, x)


@libentry()
@triton.jit(do_not_specialize=["k", "B", "sWb", "sTb", "sQb"])
def _q_apply_existing_kernel(
    W,
    TAU,
    Qpad,
    k,
    B,
    sWb,
    sTb,
    sQb,
    MP: tl.constexpr,
    BC: tl.constexpr,
):
    pb = tl.program_id(0)
    pc = tl.program_id(1)
    rows = tl.arange(0, MP)
    cols = pc * BC + tl.arange(0, BC)
    addr = Qpad + pb * sQb + cols[:, None] * MP + rows[None, :]
    x = tl.load(addr)
    for t in range(0, k):
        j = k - 1 - t
        wrow = tl.load(W + pb * sWb + j * MP + rows)
        zw = wrow * 0.0
        v = tl.where(rows == j, zw + 1.0, tl.where(rows > j, wrow, zw))
        tau = tl.load(TAU + pb * sTb + j)
        dots = tl.sum(x * v[None, :], axis=1)
        x = x - tau * dots[:, None] * v[None, :]
    tl.store(addr, x)


# ---------------------------------------------------------------------------
# Low-rank complete-Q assembly (Q = I - X V^T), used for large m, small k
# ---------------------------------------------------------------------------


@libentry()
@triton.jit(do_not_specialize=["i", "k", "B", "sWb", "sTb", "sZb"])
def _lr_combine_kernel(
    W,
    TAU,
    Xbuf,
    Zbuf,
    i,
    k,
    B,
    sWb,
    sTb,
    sZb,
    MP: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pb = tl.program_id(0)
    rb = tl.program_id(1)
    r = rb * BLOCK + tl.arange(0, BLOCK)
    wrow = tl.load(W + pb * sWb + i * MP + r)
    zw = wrow * 0.0
    acc = tl.where(r == i, zw + 1.0, tl.where(r > i, wrow, zw))
    for a in range(0, i):
        za = tl.load(Zbuf + pb * sZb + a)
        xa = tl.load(Xbuf + (pb * k + a) * MP + r)
        acc = acc - za * xa
    tau = tl.load(TAU + pb * sTb + i)
    tl.store(Xbuf + (pb * k + i) * MP + r, tau * acc)


@libentry()
@triton.jit(do_not_specialize=["k", "qcols", "B", "sWb", "sQb"])
def _lr_q_kernel(
    W,
    Xbuf,
    Qpad,
    k,
    qcols,
    B,
    sWb,
    sQb,
    sXb,
    MP: tl.constexpr,
):
    pb = tl.program_id(0)
    c = tl.program_id(1)
    rows = tl.arange(0, MP)
    fl = rows.to(tl.float32)
    z1 = fl * 0.0
    x = tl.where(rows == c, z1 + 1.0, z1)
    for i in range(0, k):
        xi = tl.load(Xbuf + pb * sXb + i * MP + rows)
        wic = tl.load(W + pb * sWb + i * MP + c)
        zc = wic * 0.0
        vc = tl.where(c == i, zc + 1.0, tl.where(c > i, wic, zc))
        x = x - vc * xi
    tl.store(Qpad + pb * sQb + c * MP + rows, x)


@libentry()
@triton.jit(do_not_specialize=["B", "sWb", "sGpb"])
def _lr_gram_part_kernel(
    W,
    Gpart,
    B,
    sWb,
    sGpb,
    MP: tl.constexpr,
    BLK: tl.constexpr,
    NBLK: tl.constexpr,
):
    pb = tl.program_id(0)
    pair = tl.program_id(1)
    blk = tl.program_id(2)
    i = pair // 8
    a = pair - i * 8
    rows = blk * BLK + tl.arange(0, BLK)
    wa = tl.load(W + pb * sWb + a * MP + rows)
    zwa = wa * 0.0
    va = tl.where(rows == a, zwa + 1.0, tl.where(rows > a, wa, zwa))
    wi = tl.load(W + pb * sWb + i * MP + rows)
    zwi = wi * 0.0
    vi = tl.where(rows == i, zwi + 1.0, tl.where(rows > i, wi, zwi))
    tl.store(Gpart + pb * sGpb + pair * NBLK + blk, tl.sum(va * vi))


@libentry()
@triton.jit(do_not_specialize=["B", "sGpb", "sGb"])
def _lr_gram_reduce_kernel(
    Gpart,
    G,
    B,
    sGpb,
    sGb,
    NBLK: tl.constexpr,
    NP: tl.constexpr,
):
    pb = tl.program_id(0)
    pair = tl.program_id(1)
    offs = tl.arange(0, NP)
    val = tl.load(Gpart + pb * sGpb + pair * NBLK + tl.minimum(offs, NBLK - 1))
    val = tl.where(offs < NBLK, val, 0.0)
    tl.store(G + pb * sGb + pair, tl.sum(val))


@libentry()
@triton.jit(do_not_specialize=["B", "sWb", "sTb", "sGb", "sXb"])
def _lr_build_x_kernel(
    W,
    TAU,
    G,
    Xbuf,
    B,
    sWb,
    sTb,
    sGb,
    sXb,
    MP: tl.constexpr,
    BR: tl.constexpr,
):
    pb = tl.program_id(0)
    rb = tl.program_id(1)
    rows = rb * BR + tl.arange(0, BR)
    w = tl.load(W + pb * sWb + 0 * MP + rows)
    zw = w * 0.0
    v = tl.where(rows == 0, zw + 1.0, tl.where(rows > 0, w, zw))
    x0 = tl.load(TAU + pb * sTb + 0) * v
    gb = G + pb * sGb

    w = tl.load(W + pb * sWb + 1 * MP + rows)
    zw = w * 0.0
    v = tl.where(rows == 1, zw + 1.0, tl.where(rows > 1, w, zw))
    x1 = tl.load(TAU + pb * sTb + 1) * (v - tl.load(gb + 1 * 8 + 0) * x0)

    w = tl.load(W + pb * sWb + 2 * MP + rows)
    zw = w * 0.0
    v = tl.where(rows == 2, zw + 1.0, tl.where(rows > 2, w, zw))
    x2 = tl.load(TAU + pb * sTb + 2) * (
        v - tl.load(gb + 2 * 8 + 0) * x0 - tl.load(gb + 2 * 8 + 1) * x1
    )

    w = tl.load(W + pb * sWb + 3 * MP + rows)
    zw = w * 0.0
    v = tl.where(rows == 3, zw + 1.0, tl.where(rows > 3, w, zw))
    x3 = tl.load(TAU + pb * sTb + 3) * (
        v
        - tl.load(gb + 3 * 8 + 0) * x0
        - tl.load(gb + 3 * 8 + 1) * x1
        - tl.load(gb + 3 * 8 + 2) * x2
    )

    w = tl.load(W + pb * sWb + 4 * MP + rows)
    zw = w * 0.0
    v = tl.where(rows == 4, zw + 1.0, tl.where(rows > 4, w, zw))
    x4 = tl.load(TAU + pb * sTb + 4) * (
        v
        - tl.load(gb + 4 * 8 + 0) * x0
        - tl.load(gb + 4 * 8 + 1) * x1
        - tl.load(gb + 4 * 8 + 2) * x2
        - tl.load(gb + 4 * 8 + 3) * x3
    )

    w = tl.load(W + pb * sWb + 5 * MP + rows)
    zw = w * 0.0
    v = tl.where(rows == 5, zw + 1.0, tl.where(rows > 5, w, zw))
    x5 = tl.load(TAU + pb * sTb + 5) * (
        v
        - tl.load(gb + 5 * 8 + 0) * x0
        - tl.load(gb + 5 * 8 + 1) * x1
        - tl.load(gb + 5 * 8 + 2) * x2
        - tl.load(gb + 5 * 8 + 3) * x3
        - tl.load(gb + 5 * 8 + 4) * x4
    )

    w = tl.load(W + pb * sWb + 6 * MP + rows)
    zw = w * 0.0
    v = tl.where(rows == 6, zw + 1.0, tl.where(rows > 6, w, zw))
    x6 = tl.load(TAU + pb * sTb + 6) * (
        v
        - tl.load(gb + 6 * 8 + 0) * x0
        - tl.load(gb + 6 * 8 + 1) * x1
        - tl.load(gb + 6 * 8 + 2) * x2
        - tl.load(gb + 6 * 8 + 3) * x3
        - tl.load(gb + 6 * 8 + 4) * x4
        - tl.load(gb + 6 * 8 + 5) * x5
    )

    w = tl.load(W + pb * sWb + 7 * MP + rows)
    zw = w * 0.0
    v = tl.where(rows == 7, zw + 1.0, tl.where(rows > 7, w, zw))
    x7 = tl.load(TAU + pb * sTb + 7) * (
        v
        - tl.load(gb + 7 * 8 + 0) * x0
        - tl.load(gb + 7 * 8 + 1) * x1
        - tl.load(gb + 7 * 8 + 2) * x2
        - tl.load(gb + 7 * 8 + 3) * x3
        - tl.load(gb + 7 * 8 + 4) * x4
        - tl.load(gb + 7 * 8 + 5) * x5
        - tl.load(gb + 7 * 8 + 6) * x6
    )

    xb = Xbuf + pb * sXb
    tl.store(xb + 0 * MP + rows, x0)
    tl.store(xb + 1 * MP + rows, x1)
    tl.store(xb + 2 * MP + rows, x2)
    tl.store(xb + 3 * MP + rows, x3)
    tl.store(xb + 4 * MP + rows, x4)
    tl.store(xb + 5 * MP + rows, x5)
    tl.store(xb + 6 * MP + rows, x6)
    tl.store(xb + 7 * MP + rows, x7)


@libentry()
@triton.jit(do_not_specialize=["k", "m", "B", "sWb", "sXb", "sQb"])
def _lr_q_1d_kernel(
    W,
    Xbuf,
    Qout,
    k,
    m,
    B,
    sWb,
    sXb,
    sQb,
    MP: tl.constexpr,
    BLOCK: tl.constexpr,
    KC: tl.constexpr,
):
    cb = tl.program_id(0)
    rb = tl.program_id(1)
    pb = tl.program_id(2)
    cols = cb * BLOCK + tl.arange(0, BLOCK)
    fl = cols.to(tl.float32)
    z = fl * 0.0
    r0 = rb * 4
    x0 = tl.where(cols == r0 + 0, z + 1.0, z)
    x1 = tl.where(cols == r0 + 1, z + 1.0, z)
    x2 = tl.where(cols == r0 + 2, z + 1.0, z)
    x3 = tl.where(cols == r0 + 3, z + 1.0, z)
    for i in tl.static_range(KC):
        wc = tl.load(W + pb * sWb + i * MP + cols)
        zw = wc * 0.0
        v = tl.where(cols == i, zw + 1.0, tl.where(cols > i, wc, zw))
        xb = Xbuf + pb * sXb + i * MP
        xi0 = tl.load(xb + r0 + 0)
        xi1 = tl.load(xb + r0 + 1)
        xi2 = tl.load(xb + r0 + 2)
        xi3 = tl.load(xb + r0 + 3)
        x0 = tl.fma(-xi0, v, x0)
        x1 = tl.fma(-xi1, v, x1)
        x2 = tl.fma(-xi2, v, x2)
        x3 = tl.fma(-xi3, v, x3)
    ob = Qout + pb * sQb
    tl.store(ob + (r0 + 0) * m + cols, x0)
    tl.store(ob + (r0 + 1) * m + cols, x1)
    tl.store(ob + (r0 + 2) * m + cols, x2)
    tl.store(ob + (r0 + 3) * m + cols, x3)


def _pad_to(n, mult):
    return ((int(n) + mult - 1) // mult) * mult


def _pack(A3, B, m, n, nb, RB, n_alloc, MP, BLOCK=1024):
    total = B * nb * n_alloc * MP
    grid = triton.cdiv(total, BLOCK)
    wflat = torch.empty(grid * BLOCK, dtype=A3.dtype, device=A3.device)
    _pack_kernel[(grid,)](
        A3,
        wflat,
        B,
        m,
        n,
        nb,
        RB,
        n_alloc,
        MP=MP,
        BLOCK=BLOCK,
    )
    return wflat, wflat[:total].view(B * nb, n_alloc, MP)


def _factor_packed(W, tau, B_eff, k, n, n_alloc, MP, panel, bc):
    """Blocked Householder factorisation on an already-packed W buffer."""
    sWb = n_alloc * MP
    sTb = n_alloc
    for j in range(0, k, panel):
        if panel == 4:
            _panel4_kernel[(B_eff,)](W, tau, j, k, B_eff, sWb, sTb, MP=MP)
        elif panel == 2:
            _panel2_kernel[(B_eff,)](W, tau, j, k, B_eff, sWb, sTb, MP=MP)
        else:
            _panel1_kernel[(B_eff,)](W, tau, j, k, B_eff, sWb, sTb, MP=MP)
        ncols = n - (j + panel)
        if ncols > 0:
            if bc == 1:
                _update1_kernel[(B_eff, ncols)](W, tau, j, B_eff, sWb, sTb, MP=MP)
            elif MP == 2048:
                _update_col_kernel[(B_eff, ncols)](
                    W, tau, j, B_eff, sWb, sTb, MP=MP, PANEL=panel
                )
            else:
                grid = (B_eff, triton.cdiv(ncols, bc))
                _update_tile_kernel[grid](
                    W,
                    tau,
                    j,
                    B_eff,
                    sWb,
                    sTb,
                    MP=MP,
                    PANEL=panel,
                    BC=bc,
                )


def _extract_r(W, B, n, k, rrows, sWb, MP, dtype, device, BLOCK=1024):
    total = B * rrows * n
    grid = triton.cdiv(total, BLOCK)
    out = torch.empty(grid * BLOCK, dtype=dtype, device=device)
    _r_out_kernel[(grid,)](
        W,
        out,
        B,
        n,
        k,
        rrows,
        sWb,
        MP=MP,
        BLOCK=BLOCK,
    )
    return out[:total].view(B, rrows, n)


def _build_q(W, tau, B, k, qcols, sWb, sTb, MP, bc, dtype, device, BLOCK=1024):
    qcols_pad = _pad_to(qcols, bc)
    qflat = torch.empty(B * qcols_pad * MP, dtype=dtype, device=device)
    Qpad = qflat.view(B, qcols_pad, MP)
    sQb = qcols_pad * MP
    if bc == 1:
        _q_col_kernel[(B, qcols_pad)](
            W,
            tau,
            Qpad,
            k,
            B,
            sWb,
            sTb,
            sQb,
            MP=MP,
            isCloseUnrollControl=True,
        )
    else:
        grid = (B, triton.cdiv(qcols_pad, bc))
        opts = {"isCloseUnrollControl": True} if MP < 512 else {}
        _q_tile_kernel[grid](
            W,
            tau,
            Qpad,
            k,
            B,
            sWb,
            sTb,
            sQb,
            MP=MP,
            BC=bc,
            **opts,
        )
    return Qpad, sQb


def _q_output(Qpad, sQb, B, m, qcols, MP, dtype, device, BLOCK=1024):
    total = B * m * qcols
    grid = triton.cdiv(total, BLOCK)
    out = torch.empty(grid * BLOCK, dtype=dtype, device=device)
    _q_out_kernel[(grid,)](
        Qpad,
        out,
        B,
        m,
        qcols,
        sQb,
        MP=MP,
        BLOCK=BLOCK,
    )
    return out[:total].view(B, m, qcols)


def _build_complete_lowrank(W, tau, B, k, m, sWb, sTb, MP, dtype, device):
    """Complete Q for m > 1024 with small k (<= 8): Q = I - X V^T."""
    xbuf = torch.empty(B * 8 * MP, dtype=dtype, device=device)
    BLKG = 1024
    NBLK = MP // BLKG
    gpart = torch.empty(B * 64 * NBLK, dtype=dtype, device=device)
    _lr_gram_part_kernel[(B, 64, NBLK)](
        W, gpart, B, sWb, 64 * NBLK, MP=MP, BLK=BLKG, NBLK=NBLK
    )
    gram = torch.empty(B * 64, dtype=dtype, device=device)
    NP = 1 << (NBLK - 1).bit_length()
    _lr_gram_reduce_kernel[(B, 64)](gpart, gram, B, 64 * NBLK, 64, NBLK=NBLK, NP=NP)
    BR = 512
    _lr_build_x_kernel[(B, MP // BR)](
        W, tau, gram, xbuf, B, sWb, sTb, 64, 8 * MP, MP=MP, BR=BR
    )
    if m % 1024 == 0:
        BLK = 4096 if m % 4096 == 0 else 1024
        qout = torch.empty(B * m * m, dtype=dtype, device=device)
        _lr_q_1d_kernel[(m // BLK, m // 4, B)](
            W,
            xbuf,
            qout,
            k,
            m,
            B,
            sWb,
            8 * MP,
            m * m,
            MP=MP,
            BLOCK=BLK,
            KC=k,
        )
        return qout.view(B, m, m)

    qcols = m
    qflat = torch.empty(B * qcols * MP, dtype=dtype, device=device)
    Qpad = qflat.view(B, qcols, MP)
    sQb = qcols * MP
    _lr_q_kernel[(B, qcols)](
        W,
        xbuf,
        Qpad,
        k,
        qcols,
        B,
        sWb,
        sQb,
        8 * MP,
        MP=MP,
    )
    return _q_output(Qpad, sQb, B, m, qcols, MP, dtype, device)


# ---------------------------------------------------------------------------
# TSQR path (m > 8192, n <= 1024)
# ---------------------------------------------------------------------------


@libentry()
@triton.jit(do_not_specialize=["B", "nb", "k", "n", "n_alloc_t", "sWblock"])
def _stack_r_kernel(
    Wblocks,
    Wtree_flat,
    B,
    nb,
    k,
    n,
    n_alloc_t,
    sWblock,
    MPB: tl.constexpr,
    MPT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    b = offs // (n_alloc_t * MPT)
    rem = offs - b * (n_alloc_t * MPT)
    c = rem // MPT
    rrow = rem - c * MPT
    nrow = nb * k
    valid = (b < B) & (c < n) & (rrow < nrow)
    sb = tl.minimum(b, B - 1)
    sc = tl.minimum(c, n - 1)
    sr = tl.minimum(rrow, nrow - 1)
    bi = sr // k
    r = sr - bi * k
    beff = sb * nb + bi
    wv = tl.load(Wblocks + beff * sWblock + sc * MPB + r)
    val = tl.where(valid & (r <= c), wv, 0.0)
    tl.store(Wtree_flat + offs, val)


@libentry()
@triton.jit(do_not_specialize=["nb", "k", "sQT", "sQb"])
def _init_qpad_tsqr_kernel(
    Qtree,
    Qpad,
    nb,
    k,
    sQT,
    sQb,
    MP: tl.constexpr,
    MPT: tl.constexpr,
):
    pb = tl.program_id(0)
    j = tl.program_id(1)
    b = pb // nb
    bi = pb - b * nb
    rows = tl.arange(0, MP)
    qrow = tl.minimum(bi * k + rows, MPT - 1)
    val = tl.load(Qtree + b * sQT + j * MPT + qrow)
    val = tl.where(rows < k, val, 0.0)
    tl.store(Qpad + pb * sQb + j * MP + rows, val)


@libentry()
@triton.jit(do_not_specialize=["B", "m", "qcols", "RB", "nb", "sQb"])
def _q_out_tsqr_kernel(
    Qpad,
    Qout,
    B,
    m,
    qcols,
    RB,
    nb,
    sQb,
    MP: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    plane = m * qcols
    b = offs // plane
    rem = offs - b * plane
    row = rem // qcols
    c = rem - row * qcols
    sb = tl.minimum(b, B - 1)
    srow = tl.minimum(row, m - 1)
    bi = srow // RB
    loc = srow - bi * RB
    sl = tl.minimum(loc, MP - 1)
    sc = tl.minimum(c, qcols - 1)
    val = tl.load(Qpad + (sb * nb + bi) * sQb + sc * MP + sl)
    tl.store(Qout + offs, val)


# ---------------------------------------------------------------------------
# Host wrapper
# ---------------------------------------------------------------------------


def _validate_mode(mode):
    if mode not in ("reduced", "complete", "r"):
        raise ValueError(
            f"linalg_qr: mode must be one of 'reduced', 'complete', 'r', got {mode!r}"
        )


def _validate_out(out, dtype, batch_shape, m, n, mode):
    k = min(m, n)
    if mode == "r":
        q_shape, r_shape = (0,), (*batch_shape, k, n)
    elif mode == "reduced":
        q_shape, r_shape = (*batch_shape, m, k), (*batch_shape, k, n)
    else:
        q_shape, r_shape = (*batch_shape, m, m), (*batch_shape, m, n)
    for name, t, shape in (("Q", out[0], q_shape), ("R", out[1], r_shape)):
        if t.dtype != dtype:
            raise RuntimeError(
                f"linalg_qr: expected out tensor {name} to have dtype {dtype}, "
                f"but got {t.dtype}"
            )
        if tuple(t.shape) != tuple(shape):
            raise RuntimeError(
                f"linalg_qr: out tensor {name} has shape {tuple(t.shape)}, "
                f"expected {tuple(shape)}"
            )


def _tsqr(A, sAb, sAm, sAn, B, m, n, mode, dtype, device):
    """Two-level TSQR path for m > 8192.

    Only ``reduced`` and ``r`` modes with n <= 1024 are supported: complete
    mode would materialise an m x m Q (over 1 GiB at m=16384), and wider
    inputs exceed the tree-R block used by the second-level factorisation.
    The generic ``flag_gems.ops.linalg_qr`` kernels do not lower on kunlunxin,
    so these cases raise ``NotImplementedError`` instead of falling back.
    """
    if mode == "complete":
        raise NotImplementedError(
            "linalg_qr: complete mode above 8192 rows is not supported on this backend"
        )
    if n > _TSQR_RB:
        raise NotImplementedError(
            "linalg_qr: inputs with m > 8192 and n > 1024 are not supported "
            "on this backend"
        )
    nb = (m + _TSQR_RB - 1) // _TSQR_RB
    mp = _p2(_TSQR_RB)
    panel, bc = _tile_cfg(mp)
    n_alloc = n + max(bc, panel) + 4
    total = B * nb * n_alloc * mp
    grid = triton.cdiv(total, 1024)
    wflat = torch.empty(grid * 1024, dtype=dtype, device=device)
    _pack_kernel[(grid,)](
        A,
        wflat,
        B,
        m,
        n,
        nb,
        _TSQR_RB,
        n_alloc,
        sAb,
        sAm,
        sAn,
        MP=mp,
        BLOCK=1024,
    )
    Wb = wflat[:total].view(B * nb, n_alloc, mp)
    sWb = n_alloc * mp
    tau_b = torch.zeros((B * nb, n_alloc), dtype=dtype, device=device)
    _factor_packed(Wb, tau_b, B * nb, n, n, n_alloc, mp, panel, bc)

    # combine the local R factors
    nrow = nb * n
    mp_t = max(2, _p2(nrow))
    panel_t, bc_t = _tile_cfg(mp_t)
    n_alloc_t = n + max(bc_t, panel_t) + 4
    total_t = B * n_alloc_t * mp_t
    grid_t = triton.cdiv(total_t, 1024)
    wtree_flat = torch.empty(grid_t * 1024, dtype=dtype, device=device)
    _stack_r_kernel[(grid_t,)](
        Wb,
        wtree_flat,
        B,
        nb,
        n,
        n,
        n_alloc_t,
        sWb,
        MPB=mp,
        MPT=mp_t,
        BLOCK=1024,
    )
    Wtree = wtree_flat[:total_t].view(B, n_alloc_t, mp_t)
    sWt = n_alloc_t * mp_t
    tau_t = torch.zeros((B, n_alloc_t), dtype=dtype, device=device)
    _factor_packed(Wtree, tau_t, B, n, n, n_alloc_t, mp_t, panel_t, bc_t)

    rrows = n
    R = _extract_r(Wtree, B, n, n, rrows, sWt, mp_t, dtype, device)
    if mode == "r":
        return A.new_empty(0), R

    # Q_tree reduced (B, qcols_pad_tree, mp_t) with qcols = n
    qcols = n
    Qtree, sQT = _build_q(
        Wtree, tau_t, B, n, qcols, sWt, n_alloc_t, mp_t, bc_t, dtype, device
    )
    qcols_pad = _pad_to(qcols, bc)
    qpad_b = torch.zeros(B * nb * qcols_pad * mp, dtype=dtype, device=device)
    sQb = qcols_pad * mp
    _init_qpad_tsqr_kernel[(B * nb, qcols)](
        Qtree,
        qpad_b,
        nb,
        n,
        sQT,
        sQb,
        MP=mp,
        MPT=mp_t,
    )
    qpad_b = qpad_b.view(B * nb, qcols_pad, mp)
    _q_apply_existing_kernel[(B * nb, triton.cdiv(qcols_pad, bc))](
        Wb,
        tau_b,
        qpad_b,
        n,
        B * nb,
        sWb,
        n_alloc,
        sQb,
        MP=mp,
        BC=bc,
    )
    total_q = B * m * qcols
    grid_q = triton.cdiv(total_q, 1024)
    qout = torch.empty(grid_q * 1024, dtype=dtype, device=device)
    _q_out_tsqr_kernel[(grid_q,)](
        qpad_b,
        qout,
        B,
        m,
        qcols,
        _TSQR_RB,
        nb,
        sQb,
        MP=mp,
        BLOCK=1024,
    )
    Q = qout[:total_q].view(B, m, qcols)
    return Q, R


def _linalg_qr(A, mode="reduced", *, out=None):
    _validate_mode(mode)
    if A.dim() < 2:
        raise RuntimeError("linalg_qr: input must have at least 2 dimensions")
    if A.dtype != torch.float32:
        raise NotImplementedError(
            "FlagGems linalg_qr supports float32 inputs on kunlunxin; "
            f"got dtype={A.dtype}"
        )

    orig_dtype = A.dtype
    batch_shape = A.shape[:-2]
    m, n = A.shape[-2], A.shape[-1]
    k = min(m, n)
    B = 1
    for d in batch_shape:
        B *= d

    if out is not None:
        _validate_out(out, orig_dtype, batch_shape, m, n, mode)

    if m == 0 or n == 0:
        if mode == "r":
            q_shape, r_shape = (0,), (*batch_shape, k, n)
        elif mode == "reduced":
            q_shape, r_shape = (*batch_shape, m, k), (*batch_shape, k, n)
        else:
            q_shape, r_shape = (*batch_shape, m, m), (*batch_shape, m, n)
        if out is not None:
            Q, R = out
        else:
            Q = A.new_empty(q_shape)
            R = A.new_empty(r_shape)
        if mode == "complete" and n == 0 and m > 0:
            dev = A.device
            with torch_device_fn.device(dev):
                total = B * m * m
                grid = triton.cdiv(total, 1024)
                qflat = torch.empty(grid * 1024, dtype=orig_dtype, device=dev)
                _eye_kernel[(grid,)](qflat, B, m, BLOCK=1024)
                eye = qflat[:total].view(*batch_shape, m, m)
            Q.copy_(eye)
        return Q, R

    device = A.device
    sAm = A.stride(-2)
    sAn = A.stride(-1)
    if A.dim() == 2:
        sAb = m * n
    else:
        bstrides = A.stride()[:-2]
        bshape = A.shape[:-2]
        sAb = bstrides[-1]
        ok = True
        exp = bstrides[-1]
        for idx in range(len(bshape) - 2, -1, -1):
            if bstrides[idx] != exp * bshape[idx + 1]:
                ok = False
                break
            exp = bstrides[idx]
        if not ok:
            A = A.contiguous()
            sAb, sAm, sAn = m * n, n, 1

    if m > 8192:
        with torch_device_fn.device(A.device):
            Q, R = _tsqr(A, sAb, sAm, sAn, B, m, n, mode, orig_dtype, device)
            if mode == "r":
                if out is not None:
                    out[1].copy_(R.reshape(out[1].shape))
                    return out[0], out[1]
                return Q, R.reshape(*batch_shape, k, n)
            if out is not None:
                out[0].copy_(Q.reshape(out[0].shape))
                out[1].copy_(R.reshape(out[1].shape))
                return out[0], out[1]
            return Q.reshape(*batch_shape, m, Q.shape[-1]), R.reshape(
                *batch_shape, R.shape[-2], n
            )

    with torch_device_fn.device(device):
        mp = max(64, _p2(m))
        panel, bc = _tile_cfg(mp)
        n_alloc = max(16, n + max(bc, panel) + 4)
        total = B * n_alloc * mp
        grid = triton.cdiv(total, 1024)
        wflat = torch.empty(grid * 1024, dtype=orig_dtype, device=device)
        _pack_kernel[(grid,)](
            A,
            wflat,
            B,
            m,
            n,
            1,
            m,
            n_alloc,
            sAb,
            sAm,
            sAn,
            MP=mp,
            BLOCK=1024,
        )
        W = wflat[:total].view(B, n_alloc, mp)
        sWb = n_alloc * mp
        if mode == "complete" and m > 1024 and k <= 8:
            tau = torch.zeros((B, n_alloc), dtype=orig_dtype, device=device)
        else:
            tau = torch.empty((B, n_alloc), dtype=orig_dtype, device=device)
        _factor_packed(W, tau, B, k, n, n_alloc, mp, panel, bc)

        rrows = k if mode in ("reduced", "r") else m
        R = _extract_r(W, B, n, k, rrows, sWb, mp, orig_dtype, device)

        if mode == "r":
            if out is not None:
                out[1].copy_(R.reshape(out[1].shape))
                return out[0], out[1]
            return A.new_empty(0), R.reshape(*batch_shape, k, n)

        qcols = k if mode == "reduced" else m
        if mode == "complete" and m > 1024 and k <= 8:
            Q = _build_complete_lowrank(
                W, tau, B, k, m, sWb, n_alloc, mp, orig_dtype, device
            )
        else:
            Qpad, sQb = _build_q(
                W,
                tau,
                B,
                k,
                qcols,
                sWb,
                n_alloc,
                mp,
                bc,
                orig_dtype,
                device,
            )
            Q = _q_output(Qpad, sQb, B, m, qcols, mp, orig_dtype, device)

    if out is not None:
        out_Q, out_R = out
        out_Q.copy_(Q.reshape(out_Q.shape))
        out_R.copy_(R.reshape(out_R.shape))
        return out_Q, out_R
    Q = Q.reshape(*batch_shape, m, qcols)
    R = R.reshape(*batch_shape, rrows, n)
    return Q, R


def linalg_qr(A, mode="reduced", *, out=None):
    logger.debug("GEMS_KUNLUNXIN LINALG_QR")
    return _linalg_qr(A, mode, out=out)


def linalg_qr_out(A, mode="reduced", *, Q, R):
    logger.debug("GEMS_KUNLUNXIN LINALG_QR_OUT")
    return _linalg_qr(A, mode, out=(Q, R))


__all__ = ["linalg_qr", "linalg_qr_out"]
