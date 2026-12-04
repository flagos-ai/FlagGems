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

import logging
import math

import torch
import triton
import triton.language as tl

from flag_gems.ops._linalg_svd import _svd_backward
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)


@triton.jit
def _paired_columns(x, partner, C: tl.constexpr, R: tl.constexpr):
    row = tl.arange(0, R)
    indices = tl.reshape(partner[:, None] * R + row[None, :], (C * R,))
    return tl.reshape(tl.gather(tl.reshape(x, (C * R,)), indices, 0), (C, R))


@triton.jit
def _rotation(delta, ab, active, lower):
    sign = tl.where((delta > 0) | ((delta == 0) & lower), 1.0, -1.0)
    # Compute cos(theta) and sin(theta) using the double-angle formula.
    # Selecting opposite sine signs for the two partners applies the same
    # orthogonal plane rotation to the working matrix and its basis.
    hypot2 = delta * delta + 4.0 * ab * ab
    inv_hypot = tl.rsqrt(tl.where(active, hypot2, 1.0))
    cos2 = 0.5 * (1.0 + tl.abs(delta) * inv_hypot)
    inv_cos = tl.rsqrt(cos2)
    c = tl.where(active, cos2 * inv_cos, 1.0)[:, None]
    s = tl.where(active, sign * ab * inv_hypot * inv_cos, 0.0)[:, None]
    return c, s


@triton.jit
def _orthogonalize(x, v, C: tl.constexpr, R: tl.constexpr, MAX_SWEEPS: tl.constexpr):
    col = tl.arange(0, C)
    sweep = 0
    changed = True
    while (sweep < MAX_SWEEPS) & changed:
        rotated = tl.full((C,), False, tl.int1)
        for step in range(1, C):
            # For each nonzero XOR offset, every column has a unique partner.
            partner = col ^ step
            y = _paired_columns(x, partner, C, R)
            w = _paired_columns(v, partner, C, C)
            aa = tl.sum(x * x, axis=1)
            bb = tl.gather(aa, partner, axis=0)
            ab = tl.sum(x * y, axis=1)
            delta = bb - aa
            active = tl.abs(ab) > 1.0e-6 * tl.sqrt(aa) * tl.sqrt(bb)
            rotated = rotated | active
            c, s = _rotation(delta, ab, active, col < partner)
            x = c * x - s * y
            v = c * v - s * w
        changed = tl.sum(rotated.to(tl.int32), axis=0) > 0
        sweep += 1
    return x, v


@libentry()
@triton.jit
def _jacobi_svd(
    A,
    LONG,
    S,
    SHORT,
    ROWS: tl.constexpr,
    K: tl.constexpr,
    OUT: tl.constexpr,
    STRIDE_ROW: tl.constexpr,
    STRIDE_COL: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_COLS: tl.constexpr,
    LD_LONG: tl.constexpr,
    LD_SHORT: tl.constexpr,
    S_BATCH: tl.constexpr,
):
    batch = tl.program_id(0)
    columns = tl.arange(0, BLOCK_COLS)
    rows = tl.arange(0, BLOCK_ROWS)
    offset = batch.to(tl.int64) * ROWS * K
    x = tl.load(
        A + offset + columns[:, None] * STRIDE_COL + rows[None, :] * STRIDE_ROW,
        (columns[:, None] < K) & (rows[None, :] < ROWS),
        other=0.0,
    )
    scale = tl.max(tl.max(tl.abs(x), axis=1), axis=0)
    min_normal = tl.full((), 1.1754944e-38, tl.float32)
    scale = tl.maximum(scale, min_normal)
    x = (x / scale).to(tl.float32)
    v = (columns[:, None] == columns[None, :]).to(tl.float32)
    x, v = _orthogonalize(x, v, BLOCK_COLS, BLOCK_ROWS, 24)

    squares = tl.sum(x * x, axis=1)
    sigma = tl.sqrt(squares)
    tiny = (columns < K) & (squares < 1.0e-30)
    if tl.sum(tiny.to(tl.int32), axis=0) > 0:
        maximum = tl.max(tl.abs(x), axis=1)
        local_scale = tl.where(tiny & (maximum > 0.0), maximum, 1.0)
        local_scale = tl.maximum(local_scale, min_normal)
        normalized = x / local_scale[:, None]
        stable = local_scale * tl.sqrt(tl.sum(normalized * normalized, axis=1))
        sigma = tl.where(tiny, stable, sigma)
    order = (sigma[:, None] < sigma[None, :]) | (
        (sigma[:, None] == sigma[None, :]) & (columns[:, None] > columns[None, :])
    )
    rank = tl.sum(order.to(tl.int32), axis=1)
    tl.store(S + batch * S_BATCH + rank, sigma * scale, columns < K)
    tl.store(
        SHORT + (batch.to(tl.int64) * K + rank[:, None]) * LD_SHORT + columns[None, :],
        v,
        (columns[:, None] < K) & (columns[None, :] < K),
    )

    q = x * (1.0 / tl.where(sigma > 0.0, sigma, 1.0))[:, None]
    long_base = LONG + batch.to(tl.int64) * OUT * LD_LONG
    tl.store(
        long_base + rank[:, None] * LD_LONG + rows[None, :],
        q,
        (columns[:, None] < K) & (rows[None, :] < ROWS),
    )
    count = tl.sum(((columns < K) & (sigma > 0.0)).to(tl.int32), 0)
    _project_remaining(long_base, count, rows, ROWS, OUT, LD_LONG)


@libentry()
@triton.jit
def _identity(Out, N: tl.constexpr, SIZE: tl.constexpr, TILE: tl.constexpr):
    index = tl.program_id(0) * TILE + tl.arange(0, TILE)
    value = index // N % N == index % N
    tl.store(Out + index, value.to(tl.float32), index < SIZE)


def linalg_svd(A, full_matrices=True, *, driver=None):
    """Compute the singular value decomposition of a real FP32 Ascend tensor."""
    logger.debug("GEMS_ASCEND LINALG_SVD")
    if A.ndim < 2:
        raise RuntimeError(
            "linalg.svd: The input tensor A must have at least 2 dimensions."
        )
    if A.dtype != torch.float32:
        raise TypeError(f"linalg_svd only supports float32 input, got {A.dtype}")
    if driver is not None:
        raise RuntimeError("linalg.svd: driver is only supported on CUDA inputs")
    if torch.is_grad_enabled() and A.requires_grad:
        return _SvdAutograd.apply(A, full_matrices)
    return _linalg_svd_forward(A, full_matrices)


class _SvdAutograd(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, full_matrices):
        result = _linalg_svd_forward(a, full_matrices)
        ctx.save_for_backward(*result)
        return result

    @staticmethod
    def backward(ctx, grad_u, grad_s, grad_vh):
        u, s, vh = ctx.saved_tensors
        return _svd_backward(grad_u, grad_s, grad_vh, u, s, vh), None


def _linalg_svd_forward(A, full_matrices):
    *batch_shape, m, n = A.shape
    k = min(m, n)
    rows = max(m, n)
    out = rows if full_matrices else k
    u_cols = m if full_matrices else k
    vh_rows = n if full_matrices else k
    if A.numel():
        u = _empty_padded(A, batch_shape, (u_cols, m))
        s = _empty_padded(A, batch_shape, (k,))
        vh = _empty_padded(A, batch_shape, (vh_rows, n))
    else:
        u = torch.empty((*batch_shape, u_cols, m), device=A.device, dtype=A.dtype)
        s = torch.empty((*batch_shape, k), device=A.device, dtype=A.dtype)
        vh = torch.empty((*batch_shape, vh_rows, n), device=A.device, dtype=A.dtype)
    with torch_device_fn.device(A.device):
        if A.numel() == 0:
            for factor in (u, vh):
                if factor.numel():
                    _identity[(triton.cdiv(factor.numel(), 1024),)](
                        factor, factor.shape[-1], factor.numel(), 1024
                    )
        else:
            A = A.contiguous()
            wide = m < n
            long, short = (vh, u) if wide else (u, vh)
            sr, sc = (
                (A.stride(-1), A.stride(-2)) if wide else (A.stride(-2), A.stride(-1))
            )
            block_rows = max(8, triton.next_power_of_2(rows))
            block_cols = max(8, triton.next_power_of_2(k))
            ld_long = triton.cdiv(rows, 8) * 8
            ld_short = triton.cdiv(k, 8) * 8
            if rows <= 64:
                _jacobi_svd[(math.prod(batch_shape),)](
                    A,
                    long,
                    s,
                    short,
                    rows,
                    k,
                    out,
                    sr,
                    sc,
                    block_rows,
                    block_cols,
                    ld_long,
                    ld_short,
                    ld_short,
                )
            else:
                _run_streaming(
                    A,
                    long,
                    s,
                    short,
                    batch_shape,
                    rows,
                    k,
                    out,
                    sr,
                    sc,
                    ld_long,
                    ld_short,
                )
    return u.mT, s, vh


def _empty_padded(a, batch_shape, shape):
    # Independent vector-core writes must not share a DMA block.
    span = triton.cdiv(shape[-1], 8) * 8
    padded = torch.empty(
        (*batch_shape, *shape[:-1], span), dtype=a.dtype, device=a.device
    )
    return padded if span == shape[-1] else padded.narrow(-1, 0, shape[-1])


@libentry()
@triton.jit
def _initialize_work(
    A,
    Work,
    Basis,
    Scale,
    ROWS: tl.constexpr,
    K: tl.constexpr,
    STRIDE_ROW: tl.constexpr,
    STRIDE_COL: tl.constexpr,
    R: tl.constexpr,
    C: tl.constexpr,
):
    batch = tl.program_id(0)
    Base = A + batch.to(tl.int64) * ROWS * K
    work = Work + batch.to(tl.int64) * K * R
    basis = Basis + batch.to(tl.int64) * K * C
    rows = tl.arange(0, R)
    cols = tl.arange(0, C)
    vmax = tl.zeros((R,), tl.float32)
    for j in range(K):
        values = tl.load(
            Base + rows * STRIDE_ROW + j * STRIDE_COL, rows < ROWS, other=0.0
        )
        vmax = tl.maximum(vmax, tl.abs(values))
        tl.store(work + j * R + rows, values)
        tl.store(basis + j * C + cols, (j == cols).to(tl.float32))
    minimum = tl.full((), 1.1754944e-38, tl.float32)
    scale = tl.maximum(tl.max(vmax, axis=0), minimum)
    tl.store(Scale + batch, scale)
    for j in range(K):
        values = tl.load(work + j * R + rows)
        tl.store(work + j * R + rows, values / scale)


@libentry()
@triton.jit
def _streaming_jacobi(
    Work,
    Basis,
    R: tl.constexpr,
    C: tl.constexpr,
    K: tl.constexpr,
    BLOCK_PAIRS: tl.constexpr,
):
    batch = tl.program_id(0)
    work = Work + batch.to(tl.int64) * K * R
    basis = Basis + batch.to(tl.int64) * K * C
    row = tl.arange(0, R)
    column = tl.arange(0, C)
    lane = tl.arange(0, BLOCK_PAIRS)
    sweep = 0
    changed = True
    while (sweep < 24) & changed:
        rotated = tl.full((BLOCK_PAIRS,), False, tl.int1)
        for step in range(1, C):
            # In each XOR pair, only the lower index has this bit unset.
            bit = step & -step
            for start in range(0, C // 2, BLOCK_PAIRS):
                pair = start + lane
                p = (pair & (bit - 1)) | ((pair & -bit) << 1)
                q = p ^ step
                valid = (p < K) & (q < K)
                ip = p[:, None] * R + row[None, :]
                iq = q[:, None] * R + row[None, :]
                x = tl.load(work + ip, valid[:, None], 0.0)
                y = tl.load(work + iq, valid[:, None], 0.0)
                aa = tl.sum(x * x, axis=1)
                bb = tl.sum(y * y, axis=1)
                ab = tl.sum(x * y, axis=1)
                active = tl.abs(ab) > 1.0e-6 * tl.sqrt(aa) * tl.sqrt(bb)
                rotated = rotated | active
                c, s = _rotation(bb - aa, ab, active, p < q)
                cp, sp = (
                    p[:, None] * C + column[None, :],
                    q[:, None] * C + column[None, :],
                )
                v = tl.load(basis + cp, valid[:, None], 0.0)
                w = tl.load(basis + sp, valid[:, None], 0.0)
                tl.store(work + ip, c * x - s * y, valid[:, None])
                tl.store(work + iq, s * x + c * y, valid[:, None])
                tl.store(basis + cp, c * v - s * w, valid[:, None])
                tl.store(basis + sp, s * v + c * w, valid[:, None])
        changed = tl.sum(rotated.to(tl.int32), axis=0) > 0
        sweep += 1


@libentry()
@triton.jit
def _column_norms(Work, Norm, R: tl.constexpr, K: tl.constexpr):
    batch, col = tl.program_id(0), tl.program_id(1)
    row = tl.arange(0, R)
    values = tl.load(Work + (batch.to(tl.int64) * K + col) * R + row)
    squares = tl.sum(values * values, axis=0)
    norm = tl.sqrt(squares)
    if squares < 1.0e-30:
        minimum = tl.full((), 1.1754944e-38, tl.float32)
        scale = tl.maximum(tl.max(tl.abs(values), axis=0), minimum)
        normalized = values / scale
        norm = scale * tl.sqrt(tl.sum(normalized * normalized, axis=0))
    tl.store(Norm + batch.to(tl.int64) * K + col, norm)


@libentry()
@triton.jit
def _sort_columns(
    Work,
    Basis,
    Norm,
    Scale,
    Long,
    S,
    Short,
    R: tl.constexpr,
    C: tl.constexpr,
    ROWS: tl.constexpr,
    K: tl.constexpr,
    OUT: tl.constexpr,
    LD_LONG: tl.constexpr,
    LD_SHORT: tl.constexpr,
    S_BATCH: tl.constexpr,
):
    batch, col = tl.program_id(0), tl.program_id(1)
    batch = batch.to(tl.int64)
    rows, cols = tl.arange(0, R), tl.arange(0, C)
    scale = tl.load(Scale + batch)
    norm = tl.load(Norm + batch * K + col)
    other = tl.load(Norm + batch * K + cols, cols < K, other=-1.0)
    rank = tl.sum(
        ((other > norm) | ((other == norm) & (cols < col))).to(tl.int32), axis=0
    )
    x = tl.load(Work + (batch * K + col) * R + rows)
    v = tl.load(Basis + (batch * K + col) * C + cols)
    u = x / tl.where(norm > 0.0, norm, 1.0)
    tl.store(S + batch * S_BATCH + rank, norm * scale)
    tl.store(Long + (batch * OUT + rank) * LD_LONG + rows, u, rows < ROWS)
    tl.store(Short + (batch * K + rank) * LD_SHORT + cols, v, cols < K)


@libentry()
@triton.jit
def _finish_basis(
    Long,
    Norm,
    R: tl.constexpr,
    C: tl.constexpr,
    ROWS: tl.constexpr,
    K: tl.constexpr,
    OUT: tl.constexpr,
    LD_LONG: tl.constexpr,
    NORM_BATCH: tl.constexpr,
):
    batch = tl.program_id(0).to(tl.int64)
    base = Long + batch * OUT * LD_LONG
    rows, cols = tl.arange(0, R), tl.arange(0, C)
    norms = tl.load(Norm + batch * NORM_BATCH + cols, cols < K, 0.0)
    count = tl.sum((norms > 0.0).to(tl.int32), axis=0)

    _project_remaining(base, count, rows, ROWS, OUT, LD_LONG)


@triton.jit
def _project_remaining(
    base, count, rows, ROWS: tl.constexpr, OUT: tl.constexpr, LD_LONG: tl.constexpr
):
    if count < OUT:
        leverage = tl.full(rows.shape, 0.0, tl.float32)
        for j in range(count):
            vector = tl.load(base + j * LD_LONG + rows, rows < ROWS, 0.0)
            leverage += vector * vector
        for j in range(count, OUT):
            pivot = tl.argmax(tl.where(rows < ROWS, 1.0 - leverage, -1.0), axis=0)
            direction = (rows == pivot).to(tl.float32)
            for _ in tl.static_range(2):
                for index in range(j):
                    vector = tl.load(base + index * LD_LONG + rows, rows < ROWS, 0.0)
                    direction -= vector * tl.sum(direction * vector, axis=0)
            direction *= tl.rsqrt(tl.sum(direction * direction, axis=0))
            leverage += direction * direction
            tl.store(base + j * LD_LONG + rows, direction, rows < ROWS)


def _run_streaming(
    a,
    long,
    s,
    short,
    batch_shape,
    rows,
    k,
    out,
    stride_row,
    stride_col,
    ld_long,
    ld_short,
):
    batch = math.prod(batch_shape)
    r = triton.next_power_of_2(rows)
    c = max(2, triton.next_power_of_2(k))
    options = {"device": a.device, "dtype": a.dtype}
    work = torch.empty((batch, k, r), **options)
    basis = torch.empty((batch, k, c), **options)
    norm = torch.empty((batch, k), **options)
    scale = torch.empty((batch,), **options)
    _initialize_work[(batch,)](
        a,
        work,
        basis,
        scale,
        rows,
        k,
        stride_row,
        stride_col,
        r,
        c,
    )
    block_pairs = min(c // 2, max(1, min(16, 4096 // max(r, c))))
    _streaming_jacobi[(batch,)](work, basis, r, c, k, block_pairs)
    _column_norms[(batch, k)](work, norm, r, k)
    _sort_columns[(batch, k)](
        work,
        basis,
        norm,
        scale,
        long,
        s,
        short,
        r,
        c,
        rows,
        k,
        out,
        ld_long,
        ld_short,
        ld_short,
    )
    _finish_basis[(batch,)](long, norm, r, c, rows, k, out, ld_long, k)
