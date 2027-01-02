"""Batched matrix exponential (expm), Triton implementation.

Scaling-and-squaring with a degree-18 Taylor core (theta = 3.010066362817634,
the fp32 threshold of the T18 scheme).

Backend facts established by measurement on this target (kunlunxin / flagtree),
which drive the design:
  * ``tl.max(tl.sum(x, axis=0), axis=0)`` (two-stage reduce to scalar) is
    rejected and a full-axis reduce such as ``tl.sum(x * x)`` works, so the
    scaling factor is derived from the Frobenius norm, an upper bound of the
    2-norm used by the scaling-and-squaring error analysis.
  * loops with a runtime trip count that contain ``tl.dot`` hang or fail to
    compile, and ``tl.where``/``if`` around dot results break matmul lowering.
    The number of squarings is therefore uniform over one call: the max
    squared Frobenius norm is reduced on device, read back once, and the
    squaring ladder becomes a fixed host loop.
  * ``tl.dot(x, x, ...)`` with the same SSA value as both operands silently
    produces wrong values, so every dot takes two separately loaded operands.
  * a kernel holds only a few live matrix tiles, so the polynomial is split
    over small tiled kernels that communicate through ordinary scratch.
"""

import contextlib
import logging
import math

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

_THETA = 3.010066362817634
_SMAX = 20
_BLOCK_MAX = 64
_FLAT_MAX = 4096


@triton.jit
def _batch_off(idx, b0, bs0, b1, bs1, b2, bs2, b3, bs3, b4, bs4, b5, bs5):
    off = (idx % b0) * bs0
    idx = idx // b0
    off += (idx % b1) * bs1
    idx = idx // b1
    off += (idx % b2) * bs2
    idx = idx // b2
    off += (idx % b3) * bs3
    idx = idx // b3
    off += (idx % b4) * bs4
    idx = idx // b4
    off += (idx % b5) * bs5
    return off


# ---------------------------------------------------------------------------
# scaling factor: per-chunk squared norms, then a global max on device
# ---------------------------------------------------------------------------
@triton.jit
def _norm_part_kernel(
    A,
    PART,
    b0,
    bs0,
    b1,
    bs1,
    b2,
    bs2,
    b3,
    bs3,
    b4,
    bs4,
    b5,
    bs5,
    ars,
    acs,
    N,
    FLAT: tl.constexpr,
):
    pid = tl.program_id(0)
    nn = N * N
    nblk = tl.cdiv(nn, FLAT)
    pb = pid // nblk
    t = pid % nblk
    idx = t * FLAT + tl.arange(0, FLAT)
    mask = idx < nn
    i = idx // N
    j = idx - i * N
    off = _batch_off(pb, b0, bs0, b1, bs1, b2, bs2, b3, bs3, b4, bs4, b5, bs5)
    v = tl.load(A + off + i * ars + j * acs, mask=mask, other=0.0)
    f2 = tl.sum(v * v)
    f2 = tl.where(f2 == f2, f2, 0.0)
    tl.store(PART + pid, f2)


@triton.jit
def _max_kernel(SNR, OUT, OFS, NB, BLOCK: tl.constexpr):
    idx = OFS + tl.arange(0, BLOCK)
    v = tl.load(SNR + idx, mask=idx < NB, other=0.0)
    tl.store(OUT, tl.max(v))


# ---------------------------------------------------------------------------
# plain data movement kernels (flat indexing: no 2-D tile offsets)
# ---------------------------------------------------------------------------
@triton.jit
def _scale_flat(
    A,
    AS,
    b0,
    bs0,
    b1,
    bs1,
    b2,
    bs2,
    b3,
    bs3,
    b4,
    bs4,
    b5,
    bs5,
    ars,
    acs,
    N,
    SCALE,
    FLAT: tl.constexpr,
):
    pid = tl.program_id(0)
    nn = N * N
    nblk = tl.cdiv(nn, FLAT)
    pb = pid // nblk
    t = pid % nblk
    idx = t * FLAT + tl.arange(0, FLAT)
    mask = idx < nn
    i = idx // N
    j = idx - i * N
    off = _batch_off(pb, b0, bs0, b1, bs1, b2, bs2, b3, bs3, b4, bs4, b5, bs5)
    v = tl.load(A + off + i * ars + j * acs, mask=mask, other=0.0)
    tl.store(AS + pb * nn + idx, v * SCALE, mask=mask)


@triton.jit
def _copy_flat(
    SRC,
    DST,
    b0,
    bs0,
    b1,
    bs1,
    b2,
    bs2,
    b3,
    bs3,
    b4,
    bs4,
    b5,
    bs5,
    drs,
    dcs,
    N,
    FLAT: tl.constexpr,
):
    pid = tl.program_id(0)
    nn = N * N
    nblk = tl.cdiv(nn, FLAT)
    pb = pid // nblk
    t = pid % nblk
    idx = t * FLAT + tl.arange(0, FLAT)
    mask = idx < nn
    i = idx // N
    j = idx - i * N
    off_d = _batch_off(pb, b0, bs0, b1, bs1, b2, bs2, b3, bs3, b4, bs4, b5, bs5)
    v = tl.load(SRC + pb * nn + idx, mask=mask, other=0.0)
    tl.store(DST + off_d + i * drs + j * dcs, v, mask=mask)


# ---------------------------------------------------------------------------
# tiled matmul / combination kernels over contiguous (B, N, N) scratch
# ---------------------------------------------------------------------------
@triton.jit
def _norm_tile_kernel(
    A,
    SNR,
    b0,
    bs0,
    b1,
    bs1,
    b2,
    bs2,
    b3,
    bs3,
    b4,
    bs4,
    b5,
    bs5,
    ars,
    acs,
    N,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    off = _batch_off(pid, b0, bs0, b1, bs1, b2, bs2, b3, bs3, b4, bs4, b5, bs5)
    rows = tl.arange(0, BLOCK_N)
    cols = tl.arange(0, BLOCK_N)
    m = (rows[:, None] < N) & (cols[None, :] < N)
    a = tl.load(A + off + rows[:, None] * ars + cols[None, :] * acs, mask=m, other=0.0)
    f2 = tl.sum(a * a)
    f2 = tl.where(f2 == f2, f2, 0.0)
    tl.store(SNR + pid, f2)


@triton.jit
def _pow_kernel(
    A,
    AS,
    A2,
    A3,
    A6,
    b0,
    bs0,
    b1,
    bs1,
    b2,
    bs2,
    b3,
    bs3,
    b4,
    bs4,
    b5,
    bs5,
    ars,
    acs,
    N,
    SCALE,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    off_a = _batch_off(pid, b0, bs0, b1, bs1, b2, bs2, b3, bs3, b4, bs4, b5, bs5)
    off = pid * N * N
    rows = tl.arange(0, BLOCK_N)
    cols = tl.arange(0, BLOCK_N)
    m = (rows[:, None] < N) & (cols[None, :] < N)
    a = tl.load(
        A + off_a + rows[:, None] * ars + cols[None, :] * acs, mask=m, other=0.0
    )
    p = a * SCALE
    z = tl.zeros((BLOCK_N, BLOCK_N), dtype=tl.float32)
    a2 = tl.dot(p, p + 0.0, z, input_precision="ieee")
    a3 = tl.dot(a2, p, z, input_precision="ieee")
    a6 = tl.dot(a3, a3 + 0.0, z, input_precision="ieee")
    ptr = off + rows[:, None] * N + cols[None, :]
    tl.store(AS + ptr, p, mask=m)
    tl.store(A2 + ptr, a2, mask=m)
    tl.store(A3 + ptr, a3, mask=m)
    tl.store(A6 + ptr, a6, mask=m)


@triton.jit
def _midfinal_kernel(
    L0,
    L1,
    L2,
    L3,
    L4,
    OUT,
    b0,
    bs0,
    b1,
    bs1,
    b2,
    bs2,
    b3,
    bs3,
    b4,
    bs4,
    b5,
    bs5,
    ors,
    ocs,
    N,
    SM: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    off = pid * N * N
    rows = tl.arange(0, BLOCK_N)
    cols = tl.arange(0, BLOCK_N)
    m = (rows[:, None] < N) & (cols[None, :] < N)
    ptr = off + rows[:, None] * N + cols[None, :]
    z = tl.zeros((BLOCK_N, BLOCK_N), dtype=tl.float32)
    c = tl.dot(
        tl.load(L0 + ptr, mask=m, other=0.0),
        tl.load(L4 + ptr, mask=m, other=0.0),
        z,
        input_precision="ieee",
    )
    l2 = tl.load(L2 + ptr, mask=m, other=0.0)
    l3 = tl.load(L3 + ptr, mask=m, other=0.0)
    q = l2 + l3 + c
    b3n = l3 + c
    l1 = tl.load(L1 + ptr, mask=m, other=0.0)
    acc = l1 + tl.dot(q, b3n, z, input_precision="ieee")
    if SM >= 1:
        acc = tl.dot(acc, acc + 0.0, z, input_precision="ieee")
    if SM >= 2:
        acc = tl.dot(acc, acc + 0.0, z, input_precision="ieee")
    off_o = _batch_off(pid, b0, bs0, b1, bs1, b2, bs2, b3, bs3, b4, bs4, b5, bs5)
    tl.store(OUT + off_o + rows[:, None] * ors + cols[None, :] * ocs, acc, mask=m)


@triton.jit
def _powcomb_kernel(
    A,
    L0,
    L1,
    L2,
    L3,
    L4,
    N,
    SCALE,
    BLOCK_N: tl.constexpr,
):
    """Compact input: scale, powers and T18 combination in one program."""
    pid = tl.program_id(0)
    base = pid * N * N
    rows = tl.arange(0, BLOCK_N)
    cols = tl.arange(0, BLOCK_N)
    m = (rows[:, None] < N) & (cols[None, :] < N)
    ptr = base + rows[:, None] * N + cols[None, :]
    a = tl.load(A + ptr, mask=m, other=0.0)
    p1 = a * SCALE
    z = tl.zeros((BLOCK_N, BLOCK_N), dtype=tl.float32)
    p2 = tl.dot(p1, p1 + 0.0, z, input_precision="ieee")
    p3 = tl.dot(p2, p1, z, input_precision="ieee")
    p4 = tl.dot(p3, p3 + 0.0, z, input_precision="ieee")
    # identity tile without an i1 tile: 1 where i == j, else 0
    dij = (rows[:, None] - cols[None, :]).to(tl.float32)
    p0 = 1.0 - tl.minimum(tl.abs(dij), 1.0)

    c = (
        -1.00365581030144618291e-01 * p1
        - 8.02924648241156932449e-03 * p2
        - 8.92138498045729985177e-04 * p3
    )
    tl.store(L0 + ptr, c, mask=m)
    c = (
        3.97849749499645077844e-01 * p1
        + 1.36783778460411720168e00 * p2
        + 4.98289622525382669416e-01 * p3
        - 6.37898194594723280150e-04 * p4
    )
    tl.store(L1 + ptr, c, mask=m)
    c = (
        -1.09676396052962061844e01 * p0
        + 1.68015813878906206114e00 * p1
        + 5.71779846478865511061e-02 * p2
        - 6.98210122488052056106e-03 * p3
        + 3.34975017086070470649e-05 * p4
    )
    tl.store(L2 + ptr, c, mask=m)
    c = (
        -9.04316832390810593223e-02 * p0
        - 6.76404519071381882256e-02 * p1
        + 6.75961301770459654925e-02 * p2
        + 2.95552570429315521194e-02 * p3
        - 1.39180257516060693404e-05 * p4
    )
    tl.store(L3 + ptr, c, mask=m)
    c = (
        -9.23364619367118555360e-02 * p2
        - 1.69364939002081722752e-02 * p3
        - 1.40086798182036094347e-05 * p4
    )
    tl.store(L4 + ptr, c, mask=m)


@triton.jit
def _midfinal_flat(
    L0,
    L1,
    L2,
    L3,
    L4,
    OUT,
    N,
    SM: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    ptr = (
        pid * N * N
        + tl.arange(0, BLOCK_N)[:, None] * N
        + tl.arange(0, BLOCK_N)[None, :]
    )
    rows = tl.arange(0, BLOCK_N)
    cols = tl.arange(0, BLOCK_N)
    m = (rows[:, None] < N) & (cols[None, :] < N)
    z = tl.zeros((BLOCK_N, BLOCK_N), dtype=tl.float32)
    c = tl.dot(
        tl.load(L0 + ptr, mask=m, other=0.0),
        tl.load(L4 + ptr, mask=m, other=0.0),
        z,
        input_precision="ieee",
    )
    l2 = tl.load(L2 + ptr, mask=m, other=0.0)
    l3 = tl.load(L3 + ptr, mask=m, other=0.0)
    q = l2 + l3 + c
    b3n = l3 + c
    l1 = tl.load(L1 + ptr, mask=m, other=0.0)
    acc = l1 + tl.dot(q, b3n, z, input_precision="ieee")
    if SM >= 1:
        acc = tl.dot(acc, acc + 0.0, z, input_precision="ieee")
    if SM >= 2:
        acc = tl.dot(acc, acc + 0.0, z, input_precision="ieee")
    if SM >= 3:
        acc = tl.dot(acc, acc + 0.0, z, input_precision="ieee")
    if SM >= 4:
        acc = tl.dot(acc, acc + 0.0, z, input_precision="ieee")
    if SM >= 5:
        acc = tl.dot(acc, acc + 0.0, z, input_precision="ieee")
    tl.store(OUT + ptr, acc, mask=m)


@triton.jit
def _pow_packed(
    A,
    AS,
    A2,
    A3,
    A6,
    NB,
    N,
    SCALE,
    P: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """P small matrices packed into the diagonal blocks of one BLOCK tile."""
    pb = tl.program_id(0)
    rows = tl.arange(0, BLOCK)
    cols = tl.arange(0, BLOCK)
    bi = rows // N
    ri = rows - bi * N
    cj = cols // N
    rj = cols - cj * N
    gid = pb * P + bi
    m = (bi[:, None] == cj[None, :]) & (gid[:, None] < NB)
    off = gid[:, None] * N * N + ri[:, None] * N + rj[None, :]
    p = tl.load(A + off, mask=m, other=0.0) * SCALE
    z = tl.zeros((BLOCK, BLOCK), dtype=tl.float32)
    a2 = tl.dot(p, p + 0.0, z, input_precision="ieee")
    a3 = tl.dot(a2, p, z, input_precision="ieee")
    a6 = tl.dot(a3, a3 + 0.0, z, input_precision="ieee")
    tl.store(AS + off, p, mask=m)
    tl.store(A2 + off, a2, mask=m)
    tl.store(A3 + off, a3, mask=m)
    tl.store(A6 + off, a6, mask=m)


@triton.jit
def _cmf_flat(
    AS,
    A2,
    A3,
    A6,
    OUT,
    N,
    SM: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """T18 combination + mid + final (+ capped squarings) for one whole matrix."""
    pid = tl.program_id(0)
    rows = tl.arange(0, BLOCK_N)
    cols = tl.arange(0, BLOCK_N)
    m = (rows[:, None] < N) & (cols[None, :] < N)
    ptr = pid * N * N + rows[:, None] * N + cols[None, :]
    p1 = tl.load(AS + ptr, mask=m, other=0.0)
    p2 = tl.load(A2 + ptr, mask=m, other=0.0)
    p3 = tl.load(A3 + ptr, mask=m, other=0.0)
    p4 = tl.load(A6 + ptr, mask=m, other=0.0)
    dij = (rows[:, None] - cols[None, :]).to(tl.float32)
    p0 = 1.0 - tl.minimum(tl.abs(dij), 1.0)

    z = tl.zeros((BLOCK_N, BLOCK_N), dtype=tl.float32)
    c = tl.dot(
        -1.00365581030144618291e-01 * p1
        - 8.02924648241156932449e-03 * p2
        - 8.92138498045729985177e-04 * p3,
        -9.23364619367118555360e-02 * p2
        - 1.69364939002081722752e-02 * p3
        - 1.40086798182036094347e-05 * p4,
        z,
        input_precision="ieee",
    )
    b1 = (
        3.97849749499645077844e-01 * p1
        + 1.36783778460411720168e00 * p2
        + 4.98289622525382669416e-01 * p3
        - 6.37898194594723280150e-04 * p4
    )
    b2 = (
        -1.09676396052962061844e01 * p0
        + 1.68015813878906206114e00 * p1
        + 5.71779846478865511061e-02 * p2
        - 6.98210122488052056106e-03 * p3
        + 3.34975017086070470649e-05 * p4
    )
    b3 = (
        -9.04316832390810593223e-02 * p0
        - 6.76404519071381882256e-02 * p1
        + 6.75961301770459654925e-02 * p2
        + 2.95552570429315521194e-02 * p3
        - 1.39180257516060693404e-05 * p4
    )
    b3n = b3 + c
    acc = b1 + tl.dot(b2 + b3n, b3n, z, input_precision="ieee")
    if SM >= 1:
        acc = tl.dot(acc, acc + 0.0, z, input_precision="ieee")
    if SM >= 2:
        acc = tl.dot(acc, acc + 0.0, z, input_precision="ieee")
    if SM >= 3:
        acc = tl.dot(acc, acc + 0.0, z, input_precision="ieee")
    if SM >= 4:
        acc = tl.dot(acc, acc + 0.0, z, input_precision="ieee")
    tl.store(OUT + ptr, acc, mask=m)


@triton.jit
def _norm_flat(A, SNR, N, BLOCK_N: tl.constexpr):
    pid = tl.program_id(0)
    rows = tl.arange(0, BLOCK_N)
    cols = tl.arange(0, BLOCK_N)
    m = (rows[:, None] < N) & (cols[None, :] < N)
    ptr = pid * N * N + rows[:, None] * N + cols[None, :]
    a = tl.load(A + ptr, mask=m, other=0.0)
    f2 = tl.sum(a * a)
    f2 = tl.where(f2 == f2, f2, 0.0)
    tl.store(SNR + pid, f2)


@triton.jit
def _pow_flat(
    A,
    AS,
    A2,
    A3,
    A6,
    N,
    SCALE,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    rows = tl.arange(0, BLOCK_N)
    cols = tl.arange(0, BLOCK_N)
    m = (rows[:, None] < N) & (cols[None, :] < N)
    ptr = pid * N * N + rows[:, None] * N + cols[None, :]
    p = tl.load(A + ptr, mask=m, other=0.0) * SCALE
    z = tl.zeros((BLOCK_N, BLOCK_N), dtype=tl.float32)
    a2 = tl.dot(p, p + 0.0, z, input_precision="ieee")
    a3 = tl.dot(a2, p, z, input_precision="ieee")
    a6 = tl.dot(a3, a3 + 0.0, z, input_precision="ieee")
    tl.store(AS + ptr, p, mask=m)
    tl.store(A2 + ptr, a2, mask=m)
    tl.store(A3 + ptr, a3, mask=m)
    tl.store(A6 + ptr, a6, mask=m)


@triton.jit
def _flat_scale(A, AS, NTOT, SCALE, BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = idx < NTOT
    v = tl.load(A + idx, mask=m, other=0.0)
    tl.store(AS + idx, v * SCALE, mask=m)


@triton.jit
def _flat_copy(SRC, DST, NTOT, SCALE, BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = idx < NTOT
    v = tl.load(SRC + idx, mask=m, other=0.0)
    tl.store(DST + idx, v * SCALE, mask=m)


@triton.jit
def _comb_flat(
    AS,
    A2,
    A3,
    A6,
    L0,
    L1,
    L2,
    L3,
    L4,
    NTOT,
    NN,
    N,
    S1,
    S2,
    S3,
    S4,
    BLOCK: tl.constexpr,
):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = idx < NTOT
    r = idx % NN
    i = r // N
    j = r - i * N
    p0 = (i == j).to(tl.float32)
    p1 = tl.load(AS + idx, mask=m, other=0.0) * S1
    p2 = tl.load(A2 + idx, mask=m, other=0.0) * S2
    p3 = tl.load(A3 + idx, mask=m, other=0.0) * S3
    p4 = tl.load(A6 + idx, mask=m, other=0.0) * S4

    c = (
        -1.00365581030144618291e-01 * p1
        - 8.02924648241156932449e-03 * p2
        - 8.92138498045729985177e-04 * p3
    )
    tl.store(L0 + idx, c, mask=m)
    c = (
        3.97849749499645077844e-01 * p1
        + 1.36783778460411720168e00 * p2
        + 4.98289622525382669416e-01 * p3
        - 6.37898194594723280150e-04 * p4
    )
    tl.store(L1 + idx, c, mask=m)
    c = (
        -1.09676396052962061844e01 * p0
        + 1.68015813878906206114e00 * p1
        + 5.71779846478865511061e-02 * p2
        - 6.98210122488052056106e-03 * p3
        + 3.34975017086070470649e-05 * p4
    )
    tl.store(L2 + idx, c, mask=m)
    c = (
        -9.04316832390810593223e-02 * p0
        - 6.76404519071381882256e-02 * p1
        + 6.75961301770459654925e-02 * p2
        + 2.95552570429315521194e-02 * p3
        - 1.39180257516060693404e-05 * p4
    )
    tl.store(L3 + idx, c, mask=m)
    c = (
        -9.23364619367118555360e-02 * p2
        - 1.69364939002081722752e-02 * p3
        - 1.40086798182036094347e-05 * p4
    )
    tl.store(L4 + idx, c, mask=m)


@triton.jit
def _mm_kernel(
    A,
    B,
    CACC,
    COUT,
    N,
    HAS_ACC: tl.constexpr,
    SM: tl.constexpr,
    NT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    ntn = tl.cdiv(N, BLOCK)
    ntiles = ntn * ntn
    pb = pid // ntiles
    t = pid % ntiles
    ti = t // ntn
    tj = t % ntn

    rm = ti * BLOCK + tl.arange(0, BLOCK)
    rn = tj * BLOCK + tl.arange(0, BLOCK)
    mmask = rm < N
    nmask = rn < N
    base = pb * N * N

    acc = tl.zeros((BLOCK, BLOCK), dtype=tl.float32)
    for k0 in tl.static_range(NT):
        rk = k0 * BLOCK + tl.arange(0, BLOCK)
        km = rk < N
        a = tl.load(
            A + base + rm[:, None] * N + rk[None, :],
            mask=mmask[:, None] & km[None, :],
            other=0.0,
        )
        bt = tl.load(
            B + base + rk[:, None] * N + rn[None, :],
            mask=km[:, None] & nmask[None, :],
            other=0.0,
        )
        acc = tl.dot(a, bt, acc, input_precision="ieee")

    ptr = base + rm[:, None] * N + rn[None, :]
    outmask = mmask[:, None] & nmask[None, :]
    if HAS_ACC:
        acc += tl.load(CACC + ptr, mask=outmask, other=0.0)
    z = tl.zeros((BLOCK, BLOCK), dtype=tl.float32)
    if SM >= 1:
        acc = tl.dot(acc, acc + 0.0, z, input_precision="ieee")
    if SM >= 2:
        acc = tl.dot(acc, acc + 0.0, z, input_precision="ieee")
    tl.store(COUT + ptr, acc, mask=outmask)


@triton.jit
def _comb_kernel(AS, A2, A3, A6, L0, L1, L2, L3, L4, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    ntn = tl.cdiv(N, BLOCK)
    ntiles = ntn * ntn
    pb = pid // ntiles
    t = pid % ntiles
    ti = t // ntn
    tj = t % ntn

    rm = ti * BLOCK + tl.arange(0, BLOCK)
    rn = tj * BLOCK + tl.arange(0, BLOCK)
    m = (rm[:, None] < N) & (rn[None, :] < N)
    ptr = pb * N * N + rm[:, None] * N + rn[None, :]
    p0 = (rm[:, None] == rn[None, :]).to(tl.float32)
    p1 = tl.load(AS + ptr, mask=m, other=0.0)
    p2 = tl.load(A2 + ptr, mask=m, other=0.0)
    p3 = tl.load(A3 + ptr, mask=m, other=0.0)
    p4 = tl.load(A6 + ptr, mask=m, other=0.0)

    c = (
        -1.00365581030144618291e-01 * p1
        - 8.02924648241156932449e-03 * p2
        - 8.92138498045729985177e-04 * p3
    )
    tl.store(L0 + ptr, c, mask=m)
    c = (
        3.97849749499645077844e-01 * p1
        + 1.36783778460411720168e00 * p2
        + 4.98289622525382669416e-01 * p3
        - 6.37898194594723280150e-04 * p4
    )
    tl.store(L1 + ptr, c, mask=m)
    c = (
        -1.09676396052962061844e01 * p0
        + 1.68015813878906206114e00 * p1
        + 5.71779846478865511061e-02 * p2
        - 6.98210122488052056106e-03 * p3
        + 3.34975017086070470649e-05 * p4
    )
    tl.store(L2 + ptr, c, mask=m)
    c = (
        -9.04316832390810593223e-02 * p0
        - 6.76404519071381882256e-02 * p1
        + 6.75961301770459654925e-02 * p2
        + 2.95552570429315521194e-02 * p3
        - 1.39180257516060693404e-05 * p4
    )
    tl.store(L3 + ptr, c, mask=m)
    c = (
        -9.23364619367118555360e-02 * p2
        - 1.69364939002081722752e-02 * p3
        - 1.40086798182036094347e-05 * p4
    )
    tl.store(L4 + ptr, c, mask=m)


@triton.jit
def _mid_kernel(L0, L2, L3, L4, N, NT: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    ntn = tl.cdiv(N, BLOCK)
    ntiles = ntn * ntn
    pb = pid // ntiles
    t = pid % ntiles
    ti = t // ntn
    tj = t % ntn

    rm = ti * BLOCK + tl.arange(0, BLOCK)
    rn = tj * BLOCK + tl.arange(0, BLOCK)
    mmask = rm < N
    nmask = rn < N
    base = pb * N * N
    ptr = base + rm[:, None] * N + rn[None, :]
    outmask = mmask[:, None] & nmask[None, :]
    l2 = tl.load(L2 + ptr, mask=outmask, other=0.0)
    l3 = tl.load(L3 + ptr, mask=outmask, other=0.0)

    acc = tl.zeros((BLOCK, BLOCK), dtype=tl.float32)
    for k0 in tl.static_range(NT):
        rk = k0 * BLOCK + tl.arange(0, BLOCK)
        km = rk < N
        a = tl.load(
            L0 + base + rm[:, None] * N + rk[None, :],
            mask=mmask[:, None] & km[None, :],
            other=0.0,
        )
        bl = tl.load(
            L4 + base + rk[:, None] * N + rn[None, :],
            mask=km[:, None] & nmask[None, :],
            other=0.0,
        )
        acc = tl.dot(a, bl, acc, input_precision="ieee")

    tl.store(L2 + ptr, l2 + l3 + acc, mask=outmask)
    tl.store(L3 + ptr, l3 + acc, mask=outmask)


# ---------------------------------------------------------------------------
# host side
# ---------------------------------------------------------------------------


def _collapse(dims):
    res = []
    for size, stride in reversed(dims):
        if res and stride == res[-1][0] * res[-1][1]:
            res[-1] = (size * res[-1][0], res[-1][1])
        else:
            res.append((size, stride))
    res.reverse()
    return res


def _batch_args(shape, strides):
    dims = _collapse(list(zip(shape, strides)))
    if len(dims) > 6:
        raise RuntimeError("linalg_matrix_exp: batch rank too large")
    sizes = [1] * 6
    sts = [0] * 6
    for i, (sz, st) in enumerate(dims):
        sizes[i] = sz
        sts[i] = st
    return sizes, sts


def _device_guard(device):
    try:
        return torch.cuda.device(device)
    except Exception:
        return contextlib.nullcontext()


def _squarings(norm):
    if not (norm == norm) or norm <= 0.0:
        return 0
    if math.isinf(norm):
        # Non-finite input: saturate the ladder; the arithmetic then propagates
        # inf/nan the same way torch.linalg.matrix_exp does.
        return _SMAX
    s = int(math.ceil(math.log2(norm / _THETA)))
    return max(0, min(_SMAX, s))


def _linalg_matrix_exp_run(A, out=None):
    if A.dim() < 2:
        raise RuntimeError(
            "linalg.matrix_exp: The input tensor A must have at least 2 dimensions."
        )
    m, n = A.shape[-2], A.shape[-1]
    if m != n:
        raise RuntimeError(
            "linalg.matrix_exp: A must be batches of square matrices, "
            f"but they are {m} by {n} matrices"
        )
    if A.dtype != torch.float32:
        raise RuntimeError(
            "linalg.matrix_exp: only float32 is supported on this backend, "
            f"got {A.dtype}"
        )
    if out is not None:
        if out.dtype != A.dtype:
            raise RuntimeError("linalg_matrix_exp: dtype of out does not match")
        if out.device != A.device:
            raise RuntimeError("linalg_matrix_exp: device of out does not match")
        if tuple(out.shape) != tuple(A.shape):
            raise RuntimeError("linalg_matrix_exp: shape of out does not match")

    dest = (
        out
        if out is not None
        else torch.empty_like(A, memory_format=torch.contiguous_format)
    )
    if dest.numel() == 0:
        return dest

    nb = A.dim() - 2
    bshape = tuple(A.shape[:nb])
    bstrides = tuple(A.stride()[:nb])
    sizes, sts = _batch_args(bshape, bstrides)
    batch = 1
    for sz in bshape:
        batch *= sz

    ars, acs = A.stride(-2), A.stride(-1)
    bargs = (
        sizes[0],
        sts[0],
        sizes[1],
        sts[1],
        sizes[2],
        sts[2],
        sizes[3],
        sts[3],
        sizes[4],
        sts[4],
        sizes[5],
        sts[5],
    )
    dev = A.device
    f32 = torch.float32

    collapsed = _collapse(list(zip(bshape, bstrides)))
    if len(collapsed) == 0:
        lay_ok = batch == 1
    elif len(collapsed) == 1:
        lay_ok = collapsed[0][0] == batch and collapsed[0][1] == n * n
    else:
        lay_ok = False
    compact = lay_ok and ars == n and acs == 1
    dst_compact = compact and dest.is_contiguous() and dest.stride(-2) == n

    with _device_guard(dev):
        nn = n * n
        ntot = batch * nn
        vblk = 8192
        vgrid = (triton.cdiv(ntot, vblk),)
        block = min(_BLOCK_MAX, max(16, triton.next_power_of_2(n)))
        if n == 128:
            block = 128
        if n == 256:
            block = 128
        warps = 2 if block <= 32 else 4
        nt = triton.cdiv(n, block)
        flat = min(_FLAT_MAX, triton.next_power_of_2(nn))
        nblk = triton.cdiv(nn, flat)
        grid = (batch * nt * nt,)
        fgrid = (batch * nblk,)

        part = torch.empty(batch * nblk, dtype=f32, device=dev)
        if nt == 1:
            snr = torch.empty(batch, dtype=f32, device=dev)
            if compact:
                _norm_flat[(batch,)](A, snr, n, BLOCK_N=block, num_warps=4)
            else:
                _norm_tile_kernel[(batch,)](
                    A, snr, *bargs, ars, acs, n, BLOCK_N=block, num_warps=4
                )
        else:
            snr = part
            _norm_part_kernel[fgrid](A, snr, *bargs, ars, acs, n, FLAT=flat)

        nsnr = batch if nt == 1 else batch * nblk
        loose = 1.0 if nt == 1 else float(nblk)
        out_max = torch.empty(1, dtype=f32, device=dev)
        if nsnr <= 256:
            maxf2 = max(snr.tolist()) * loose
        elif nsnr <= 16384:
            blk = max(16, triton.next_power_of_2(nsnr))
            _max_kernel[(1,)](snr, out_max, 0, nsnr, BLOCK=blk)
            maxf2 = float(out_max.item()) * loose
        else:
            chunk = 16384
            nchunks = triton.cdiv(nsnr, chunk)
            parts = torch.empty(nchunks, dtype=f32, device=dev)
            for i in range(nchunks):
                _max_kernel[(1,)](snr, parts[i:], i * chunk, nsnr, BLOCK=chunk)
            maxf2 = max(float(v) for v in parts.tolist()) * loose

        smax = _squarings(math.sqrt(maxf2))
        scale = float(2.0**-smax)

        scratch = torch.empty(11, batch, n, n, dtype=f32, device=dev)
        a_s = scratch[0]
        a2 = scratch[1]
        a3 = scratch[2]
        a6 = scratch[3]
        pl = scratch[4:9]
        r0 = scratch[9]
        r1 = scratch[10]

        if nt == 1 and compact and dest.is_contiguous():
            _pow_flat[(batch,)](
                A,
                a_s,
                a2,
                a3,
                a6,
                n,
                scale,
                BLOCK_N=block,
                num_warps=warps,
            )
            ksq = min(smax, 4)
            inside = smax == ksq
            _comb_flat[vgrid](
                a_s,
                a2,
                a3,
                a6,
                pl[0],
                pl[1],
                pl[2],
                pl[3],
                pl[4],
                ntot,
                nn,
                n,
                1.0,
                1.0,
                1.0,
                1.0,
                BLOCK=vblk,
                num_warps=8,
            )
            _midfinal_flat[(batch,)](
                pl[0],
                pl[1],
                pl[2],
                pl[3],
                pl[4],
                dest if inside else r0,
                n,
                SM=ksq,
                BLOCK_N=block,
                num_warps=warps,
            )
            if inside:
                return dest
            _square_chain(dest, r0, r1, smax - ksq, grid, n, nt, block, True, warps)
            return dest

        if nt == 1:
            _pow_kernel[(batch,)](
                A,
                a_s,
                a2,
                a3,
                a6,
                *bargs,
                ars,
                acs,
                n,
                scale,
                BLOCK_N=block,
                num_warps=warps,
            )
            _comb_flat[vgrid](
                a_s,
                a2,
                a3,
                a6,
                pl[0],
                pl[1],
                pl[2],
                pl[3],
                pl[4],
                ntot,
                nn,
                n,
                1.0,
                1.0,
                1.0,
                1.0,
                BLOCK=vblk,
            )
            dsz, dsts = _batch_args(bshape, tuple(dest.stride()[:nb]))
            ksq = min(smax, 2)
            inside = dst_compact and smax == ksq
            if inside:
                margs = (
                    dsz[0],
                    dsts[0],
                    dsz[1],
                    dsts[1],
                    dsz[2],
                    dsts[2],
                    dsz[3],
                    dsts[3],
                    dsz[4],
                    dsts[4],
                    dsz[5],
                    dsts[5],
                    dest.stride(-2),
                    dest.stride(-1),
                )
            else:
                margs = (batch, nn, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, n, 1)
            _midfinal_kernel[(batch,)](
                pl[0],
                pl[1],
                pl[2],
                pl[3],
                pl[4],
                dest if inside else r0,
                *margs,
                n,
                SM=ksq,
                BLOCK_N=block,
                num_warps=warps,
            )
            if inside:
                return dest
            if dst_compact:
                _square_chain(dest, r0, r1, smax - ksq, grid, n, nt, block, True, warps)
                return dest
            src = _square_chain(
                dest, r0, r1, smax - ksq, grid, n, nt, block, False, warps
            )
            _copy_flat[fgrid](
                src,
                dest,
                dsz[0],
                dsts[0],
                dsz[1],
                dsts[1],
                dsz[2],
                dsts[2],
                dsz[3],
                dsts[3],
                dsz[4],
                dsts[4],
                dsz[5],
                dsts[5],
                dest.stride(-2),
                dest.stride(-1),
                n,
                FLAT=flat,
            )
            return dest

        if compact:
            pow1 = A
            s1 = scale
            s2 = scale * scale
            s3 = s2 * scale
            # p4 holds the unscaled A^6, so its weight is scale**6, not scale**9.
            s4 = s3 * s3
        else:
            _scale_flat[fgrid](A, a_s, *bargs, ars, acs, n, scale, FLAT=flat)
            pow1 = a_s
            s1 = 1.0
            s2 = 1.0
            s3 = 1.0
            s4 = 1.0
        _mm_kernel[grid](
            pow1,
            pow1,
            pow1,
            a2,
            n,
            HAS_ACC=False,
            SM=0,
            NT=nt,
            BLOCK=block,
            num_warps=warps,
        )
        _mm_kernel[grid](
            a2,
            pow1,
            a2,
            a3,
            n,
            HAS_ACC=False,
            SM=0,
            NT=nt,
            BLOCK=block,
            num_warps=warps,
        )
        _mm_kernel[grid](
            a3, a3, a3, a6, n, HAS_ACC=False, SM=0, NT=nt, BLOCK=block, num_warps=warps
        )
        _comb_flat[vgrid](
            pow1,
            a2,
            a3,
            a6,
            pl[0],
            pl[1],
            pl[2],
            pl[3],
            pl[4],
            ntot,
            nn,
            n,
            s1,
            s2,
            s3,
            s4,
            BLOCK=vblk,
            num_warps=8,
        )
        _mid_kernel[grid](
            pl[0], pl[2], pl[3], pl[4], n, NT=nt, BLOCK=block, num_warps=warps
        )
        ksq_t = 0
        # With zero remaining squarings and a compact destination no later
        # kernel writes dest, so the final matmul must target it directly.
        write_dest = dst_compact and smax == ksq_t
        _mm_kernel[grid](
            pl[2],
            pl[3],
            pl[1],
            dest if write_dest else r0,
            n,
            HAS_ACC=True,
            SM=ksq_t,
            NT=nt,
            BLOCK=block,
            num_warps=warps,
        )

        if dst_compact:
            if write_dest:
                return dest
            _square_chain(dest, r0, r1, smax - ksq_t, grid, n, nt, block, True, warps)
            return dest

        src = _square_chain(
            dest, r0, r1, smax - ksq_t, grid, n, nt, block, False, warps
        )
        dsz, dsts = _batch_args(bshape, tuple(dest.stride()[:nb]))
        _copy_flat[fgrid](
            src,
            dest,
            dsz[0],
            dsts[0],
            dsz[1],
            dsts[1],
            dsz[2],
            dsts[2],
            dsz[3],
            dsts[3],
            dsz[4],
            dsts[4],
            dsz[5],
            dsts[5],
            dest.stride(-2),
            dest.stride(-1),
            n,
            FLAT=flat,
        )
    return dest


def _square_chain(dest, r0, r1, smax, grid, n, nt, block, direct, warps):
    """Host-loop squarings; the last one writes straight into dest if direct."""
    src, dst_buf = r0, r1
    for step in range(smax):
        last = (step == smax - 1) and direct
        out = dest if last else dst_buf
        _mm_kernel[grid](
            src,
            src,
            src,
            out,
            n,
            HAS_ACC=False,
            SM=0,
            NT=nt,
            BLOCK=block,
            num_warps=warps,
        )
        if last:
            return dest
        src, dst_buf = dst_buf, src
    return src


# ---------------------------------------------------------------------------
# Formal Kunlunxin registration wrapper for screening integration.
# The candidate body above is unchanged; only the entry point was renamed.
# ---------------------------------------------------------------------------
def linalg_matrix_exp(A):
    """Batched matrix exponential (candidate replacement)."""
    logger.debug("GEMS_KUNLUNXIN LINALG_MATRIX_EXP")
    return _linalg_matrix_exp_run(A)


def linalg_matrix_exp_out(A, *, out=None):
    """Out variant backed by the same validated tiled compute path.

    The generic small-matrix kernel does not lower on this backend
    ('sdnn.ds' mask-rank failure at ops/linalg_matrix_exp.py norm), so the out
    dispatch reuses the vendor kernels instead of the generic implementation.
    ``out`` is written in place (identity preserved) and returned.
    """
    if out is None:
        raise TypeError("linalg_matrix_exp(): out must be provided for out variant")
    return _linalg_matrix_exp_run(A, out=out)
