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
from flag_gems.utils import get_device_properties, libentry

logger = logging.getLogger(__name__)


@triton.jit
def _paired_columns(x, partner, C: tl.constexpr, R: tl.constexpr):
    row = tl.arange(0, R)
    indices = tl.reshape(partner[:, None] * R + row[None, :], (C * R,))
    return tl.reshape(tl.gather(tl.reshape(x, (C * R,)), indices, 0), (C, R))


@triton.jit
def _exchange(x, step, C: tl.constexpr, R: tl.constexpr):
    # With a power-of-two row pitch, XOR acts only on the column bits.
    indices = tl.arange(0, C * R) ^ (step * R)
    return tl.reshape(tl.gather(tl.reshape(x, (C * R,)), indices, 0), (C, R))


@triton.jit
def _panel_rotation(delta, ab, active, lower):
    # Use the small root of t*t + 2*tau*t - 1 = 0 for t = tan(theta).
    # The inactive denominator is finite. When the norms tie, use the
    # column order to give the two rows opposite sine coefficients.
    z = tl.abs(ab) + tl.abs(ab)
    tau = tl.abs(delta) / tl.where(active, z, 1.0)
    t = 1.0 / (tau + tl.sqrt(1.0 + tau * tau))
    positive = tl.where(lower, delta >= 0, delta > 0)
    t = tl.where(active, tl.where(positive == (ab > 0), t, -t), 0.0)
    cosine = tl.rsqrt(1.0 + t * t)
    c = cosine[:, None]
    s = (t * cosine)[:, None]
    return c, s


@triton.jit
def _rotate_panel(x, v, C: tl.constexpr, R: tl.constexpr, VCOLS: tl.constexpr):
    col = tl.arange(0, C)
    rotated = tl.full((C,), False, tl.int1)
    # XOR offsets below the half width keep both groups independent.
    for step in range(1, C // 2):
        # Each nonzero XOR offset matches columns without overlap.
        partner = col ^ step
        y = _exchange(x, step, C, R)
        w = _exchange(v, step, C, VCOLS)
        aa = tl.sum(x * x, axis=1)
        bb = tl.gather(aa, partner, axis=0)
        ab = tl.sum(x * y, axis=1)
        delta = bb - aa
        active = tl.abs(ab) > 1.0e-6 * tl.sqrt(aa) * tl.sqrt(bb)
        rotated = rotated | active
        c, s = _panel_rotation(delta, ab, active, col < partner)
        x = c * x - s * y
        v = c * v - s * w
    return x, v, tl.sum(rotated.to(tl.int32), axis=0) > 0


@triton.jit
def _orthogonalize(
    x,
    v,
    C: tl.constexpr,
    R: tl.constexpr,
    MAX_SWEEPS: tl.constexpr,
    COMPUTE_UV: tl.constexpr,
):
    col = tl.arange(0, C)
    # Reserve exponent space for the squared Gram entries. For resident
    # tiles the normalised input has squared norm at most 8192.
    x = x * 4194304.0
    sweep = 0
    changed = True
    while (sweep < MAX_SWEEPS) & changed:
        rotated = tl.full((C,), False, tl.int1)
        for step in range(1, C):
            # For each nonzero XOR offset, every column has a unique partner.
            partner = col ^ step
            y = _paired_columns(x, partner, C, R)
            if COMPUTE_UV:
                w = _paired_columns(v, partner, C, C)
            aa = tl.sum(x * x, axis=1)
            bb = tl.gather(aa, partner, axis=0)
            ab = tl.sum(x * y, axis=1)
            delta = bb - aa
            # Normalize the two components of the half-angle together.
            # For an inactive pair, including an underflowed norm, select
            # the unit vector before taking the reciprocal square root.
            d = 0.5 * tl.abs(delta)
            cross = ab * ab
            norm = tl.sqrt(d * d + cross)
            active = cross > 1.0e-12 * (aa * bb)
            rotated = rotated | active
            top = tl.where(active, d + norm, 1.0)
            # Only exact norm ties need a lane-order tie break.
            signed = tl.where(delta == 0, (partner - col).to(tl.float32), delta)
            bot = tl.where(active, tl.where(signed > 0, ab, -ab), 0.0)
            inv = tl.rsqrt(top * top + bot * bot)
            c = (top * inv)[:, None]
            s = (bot * inv)[:, None]
            x = c * x - s * y
            if COMPUTE_UV:
                v = c * v - s * w
        changed = tl.sum(rotated.to(tl.int32), axis=0) > 0
        sweep += 1
    return x * (1.0 / 4194304.0), v


@triton.jit
def _fill_invalid(long, short, s, rows, cols, ROWS, K, OUT, LD_LONG, LD_SHORT):
    # Match the Ascend reference without sorting NaNs into duplicate ranks.
    tl.store(s + cols, float("nan"), cols < K)
    for j in range(K):
        tl.store(short + j * LD_SHORT + cols, float("nan"), cols < K)
    for j in range(OUT):
        tl.store(long + j * LD_LONG + rows, float("nan"), rows < ROWS)


@libentry(cache_binding=True)
@triton.jit(
    do_not_specialize=[
        "BATCH",
        "ROWS",
        "K",
        "OUT",
        "STRIDE_ROW",
        "STRIDE_COL",
        "LD_LONG",
        "LD_SHORT",
    ],
)
def _solve_short(
    A,
    LONG,
    S,
    SHORT,
    BATCH,
    ROWS,
    K,
    OUT,
    STRIDE_ROW,
    STRIDE_COL,
    LD_LONG,
    LD_SHORT,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_COLS: tl.constexpr,
    COMPUTE_UV: tl.constexpr,
):
    for batch in range(tl.program_id(0), BATCH, tl.num_programs(0)):
        columns = tl.arange(0, BLOCK_COLS)
        rows = tl.arange(0, BLOCK_ROWS)
        offset = batch.to(tl.int64) * ROWS * K
        x = tl.load(
            A + offset + columns[:, None] * STRIDE_COL + rows[None, :] * STRIDE_ROW,
            (columns[:, None] < K) & (rows[None, :] < ROWS),
            other=0.0,
        )
        bits = x.to(tl.int32, bitcast=True) & 0x7FFFFFFF
        if tl.max(tl.max(bits, 1), 0) >= 0x7F800000:
            b = batch.to(tl.int64)
            if COMPUTE_UV:
                _fill_invalid(
                    LONG + b * OUT * LD_LONG,
                    SHORT + b * K * LD_SHORT,
                    S + b * LD_SHORT,
                    rows,
                    columns,
                    ROWS,
                    K,
                    OUT,
                    LD_LONG,
                    LD_SHORT,
                )
            else:
                tl.store(S + b * LD_SHORT + columns, float("nan"), columns < K)
        else:
            nonzero = bits != 0
            rank_bound = tl.minimum(
                tl.sum(tl.max(nonzero.to(tl.int32), axis=0), axis=0),
                tl.sum(tl.max(nonzero.to(tl.int32), axis=1), axis=0),
            )
            scale = tl.max(tl.max(tl.abs(x), axis=1), axis=0)
            min_normal = tl.full((), 1.1754944e-38, tl.float32)
            scale = tl.maximum(scale, min_normal)
            x = (x / scale).to(tl.float32)
            v = (columns[:, None] == columns[None, :]).to(tl.float32)
            x, v = _orthogonalize(x, v, BLOCK_COLS, BLOCK_ROWS, 24, COMPUTE_UV)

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
                (sigma[:, None] == sigma[None, :])
                & (columns[:, None] > columns[None, :])
            )
            rank = tl.sum(order.to(tl.int32), axis=1)
            tl.store(
                S + batch.to(tl.int64) * LD_SHORT + rank,
                tl.where(rank < rank_bound, sigma * scale, 0.0),
                columns < K,
            )
            if COMPUTE_UV:
                tl.store(
                    SHORT
                    + (batch.to(tl.int64) * K + rank[:, None]) * LD_SHORT
                    + columns[None, :],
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
                count = tl.minimum(
                    rank_bound, tl.sum(((columns < K) & (sigma > 0.0)).to(tl.int32), 0)
                )
                _project_remaining(long_base, count, rows, ROWS, OUT, LD_LONG)


@libentry(cache_binding=True)
@triton.jit(
    do_not_specialize=[
        "BATCH",
        "ROWS",
        "K",
        "OUT",
        "STRIDE_ROW",
        "STRIDE_COL",
        "LD_LONG",
        "LD_SHORT",
        "LD_WORK",
        "LD_BASIS",
        "LD_NORMS",
    ]
)
def _layout_jacobi(
    A,
    Work,
    Basis,
    Norm,
    Scale,
    Rank,
    Long,
    S,
    Short,
    BATCH,
    ROWS,
    K,
    OUT,
    STRIDE_ROW,
    STRIDE_COL,
    LD_LONG,
    LD_SHORT,
    LD_WORK,
    LD_BASIS,
    LD_NORMS,
    R: tl.constexpr,
    C: tl.constexpr,
    PACK_COLS: tl.constexpr,
    STAGE: tl.constexpr,
):
    row = tl.arange(0, R)
    rows, cols = row, tl.arange(0, C)
    if STAGE == 1:
        tiles: tl.constexpr = C // PACK_COLS
        for task in range(tl.program_id(0), BATCH * tiles, tl.num_programs(0)):
            batch = (task // tiles).to(tl.int64)
            base = A + batch * ROWS * K
            work = Work + batch * LD_WORK
            column = (task % tiles) * PACK_COLS + tl.arange(0, PACK_COLS)
            if STRIDE_ROW == 1:
                x = tl.load(
                    base + column[:, None] * STRIDE_COL + row[None, :],
                    (column[:, None] < K) & (row[None, :] < ROWS),
                    0.0,
                )
            else:
                x = tl.trans(
                    tl.load(
                        base + row[:, None] * STRIDE_ROW + column[None, :],
                        (row[:, None] < ROWS) & (column[None, :] < K),
                        0.0,
                    )
                )
            tl.store(work + column[:, None] * R + row[None, :], x)
        return
    for batch_id in range(tl.program_id(0), BATCH, tl.num_programs(0)):
        batch = batch_id.to(tl.int64)
        if STAGE == 2:
            work = Work + batch * LD_WORK
            basis = Basis + batch * LD_BASIS
            row_nonzero = tl.full((R,), False, tl.int1)
            occupied_cols = tl.full((), 0, tl.int32)
            vmax = tl.full((R,), 0, tl.int32)
            for j in range(C):
                x = tl.load(work + j * R + row)
                bits = x.to(tl.int32, bitcast=True) & 0x7FFFFFFF
                nonzero = bits != 0
                row_nonzero |= nonzero
                occupied_cols += tl.max(nonzero.to(tl.int32), 0)
                vmax = tl.maximum(vmax, bits)
                tl.store(basis + j * C + cols, (j == cols).to(tl.float32))
            occupied_rows = tl.sum(row_nonzero.to(tl.int32), 0)
            maximum = tl.max(vmax, 0)
            scale = tl.maximum(maximum.to(tl.float32, bitcast=True), 1.1754944e-38)
            for first in range(0, C, PACK_COLS):
                offsets = (first + tl.arange(0, PACK_COLS))[:, None] * R + row[None, :]
                tl.store(work + offsets, tl.load(work + offsets) / scale)
            tl.store(Scale + batch, scale)
            tl.store(
                Rank + batch,
                tl.where(
                    maximum >= 0x7F800000, -1, tl.minimum(occupied_rows, occupied_cols)
                ),
            )

        else:
            long_base = Long + batch * OUT * LD_LONG
            if K == 0:
                for col in range(OUT):
                    for first in range(0, ROWS, R):
                        row = first + rows
                        tl.store(
                            long_base + col * LD_LONG + row,
                            (row == col).to(tl.float32),
                            row < ROWS,
                        )
            else:
                scale = tl.load(Scale + batch)
                rank_bound = tl.load(Rank + batch)
                if rank_bound < 0:
                    _fill_invalid(
                        long_base,
                        Short + batch * K * LD_SHORT,
                        S + batch * LD_SHORT,
                        rows,
                        cols,
                        ROWS,
                        K,
                        OUT,
                        LD_LONG,
                        LD_SHORT,
                    )
                else:
                    norm_base = Norm + batch * LD_NORMS
                    norms = tl.load(norm_base + cols, cols < K, other=-1.0)
                    count = tl.minimum(
                        rank_bound, tl.sum((norms > 0.0).to(tl.int32), 0)
                    )
                    for col in range(K):
                        norm = tl.load(norm_base + col)
                        rank = tl.sum(
                            ((norms > norm) | ((norms == norm) & (cols < col))).to(
                                tl.int32
                            ),
                            0,
                        )
                        x = tl.load(Work + batch * LD_WORK + col * R + rows)
                        v = tl.load(Basis + batch * LD_BASIS + col * C + cols)
                        u = x / tl.where(norm > 0.0, norm, 1.0)
                        tl.store(
                            S + batch * LD_SHORT + rank,
                            tl.where(rank < rank_bound, norm * scale, 0.0),
                        )
                        tl.store(long_base + rank * LD_LONG + rows, u, rows < ROWS)
                        tl.store(
                            Short + (batch * K + rank) * LD_SHORT + cols, v, cols < K
                        )
                    _project_remaining(long_base, count, rows, ROWS, OUT, LD_LONG)


@libentry(cache_binding=True)
@triton.jit(
    do_not_specialize=["BATCH", "K", "LD_WORK", "LD_BASIS", "LD_NORMS", "ROUND"]
)
def _solve_jacobi(
    Work,
    Basis,
    Norm,
    Scale,
    Rank,
    BATCH,
    K,
    LD_WORK,
    LD_BASIS,
    LD_NORMS,
    ROUND,
    R: tl.constexpr,
    C: tl.constexpr,
    PANEL_COLS: tl.constexpr,
    RESIDENT: tl.constexpr,
    COMPUTE_UV: tl.constexpr,
):
    row = tl.arange(0, R)
    column = tl.arange(0, C)
    pid = tl.program_id(0)
    workers = tl.num_programs(0)
    if RESIDENT:
        for batch in range(tl.program_id(0), BATCH, tl.num_programs(0)):
            work = Work + batch.to(tl.int64) * LD_WORK
            basis = Basis + batch.to(tl.int64) * LD_BASIS
            norms = Norm + batch.to(tl.int64) * LD_NORMS
            # Zero-filled columns outside K stay zero and never rotate.
            work_offsets = column[:, None] * R + row[None, :]
            basis_offsets = column[:, None] * C + column[None, :]
            x = tl.load(work + work_offsets)
            bits = x.to(tl.int32, bitcast=True) & 0x7FFFFFFF
            nonzero = (bits != 0).to(tl.float32)
            occupied_rows = tl.sum((tl.sum(nonzero, axis=0) > 0).to(tl.int32), axis=0)
            occupied_cols = tl.sum((tl.sum(nonzero, axis=1) > 0).to(tl.int32), axis=0)
            rank_bound = tl.minimum(occupied_rows, occupied_cols)
            scale = tl.maximum(tl.max(tl.max(tl.abs(x), axis=1), axis=0), 1.1754944e-38)
            tl.store(Scale + batch, scale)
            tl.store(
                Rank + batch,
                tl.where(tl.max(tl.max(bits, 1), 0) >= 0x7F800000, -1, rank_bound),
            )
            v = (column[:, None] == column[None, :]).to(tl.float32)
            x, v = _orthogonalize(x / scale, v, C, R, 24, COMPUTE_UV)
            tl.store(work + work_offsets, x)
            if COMPUTE_UV:
                tl.store(basis + basis_offsets, v)
            square = tl.sum(x * x, axis=1)
            sigma = tl.sqrt(square)
            tiny = (column < K) & (square < 1.0e-30)
            if tl.sum(tiny.to(tl.int32), axis=0) > 0:
                local_scale = tl.maximum(tl.max(tl.abs(x), axis=1), 1.1754944e-38)
                normalized = x / tl.where(tiny, local_scale, 1.0)[:, None]
                sigma = tl.where(
                    tiny,
                    local_scale * tl.sqrt(tl.sum(normalized * normalized, axis=1)),
                    sigma,
                )
            if COMPUTE_UV:
                tl.store(norms + column, sigma)
            else:
                greater = sigma[:, None] < sigma[None, :]
                equal = sigma[:, None] == sigma[None, :]
                pos = tl.sum(
                    (greater | (equal & (column[:, None] > column[None, :]))).to(
                        tl.int32
                    ),
                    1,
                )
                if tl.max(tl.max(bits, 1), 0) >= 0x7F800000:
                    tl.store(norms + column, float("nan"), column < K)
                else:
                    tl.store(
                        norms + pos,
                        tl.where(pos < rank_bound, sigma * scale, 0.0),
                        column < K,
                    )
    else:
        group_width: tl.constexpr = PANEL_COLS // 2
        pairs = (K + PANEL_COLS - 1) // PANEL_COLS
        ring = 2 * pairs - 1
        lanes = tl.arange(0, group_width)
        if ROUND >= 0:
            # A stream boundary separates rounds, so no in-kernel barrier
            # can wait on an unscheduled peer. Alternate two vote buffers.
            step = ROUND % (ring + 1)
            sweep = ROUND // (ring + 1)
            votes = Norm + BATCH.to(tl.int64) * LD_NORMS
            bank = (sweep % 2) * workers
            own = votes + (bank + pid) * 8
            # A sweep begins with the vote over its predecessor. In later
            # rounds each worker only needs its own latched three-state vote.
            if step == 0:
                voter = tl.arange(0, C)
                previous = votes + (workers - bank + voter) * 8
                flags = tl.load(previous, (voter < workers) & (sweep > 0), 0.0)
                running = (sweep == 0) | (tl.max(flags, 0) > 0)
                changed = tl.full((), False, tl.int1)
            else:
                vote = tl.load(own)
                running = vote >= 0.0
                changed = vote > 0.0
            # A single worker can finish the convergence tail
            # in the same launch, without enqueueing idle stream rounds.
            tail = sweep == 11
            stride = tl.where(tail, 1, workers)
            active = running & ((tail == 0) | (pid == 0))
            while active & (sweep < 24):
                for task in range(pid, BATCH * pairs, stride):
                    batch = task // pairs
                    pair = task % pairs
                    work = Work + batch.to(tl.int64) * LD_WORK
                    basis = Basis + batch.to(tl.int64) * LD_BASIS
                    if step == 0:
                        # One contiguous tile covers two independent groups.
                        # Rotate both in parallel before crossing groups.
                        block = pair * PANEL_COLS + tl.arange(0, PANEL_COLS)
                        wp = work + block[:, None] * R + row[None, :]
                        bp = basis + block[:, None] * C + column[None, :]
                        panel, vectors, rotated = _rotate_panel(
                            tl.load(wp), tl.load(bp), PANEL_COLS, R, C
                        )
                        tl.store(wp, panel)
                        tl.store(bp, vectors)
                        changed = changed | rotated
                    else:
                        # Rounds 1..ring visit each pair of groups once.
                        p = (step + pair) % ring
                        q = tl.where(pair == 0, ring, (step + ring - pair) % ring)
                        p, q = tl.minimum(p, q), tl.maximum(p, q)
                        left = p * group_width + lanes
                        right = q * group_width + lanes
                        lp = work + left[:, None] * R + row[None, :]
                        rp = work + right[:, None] * R + row[None, :]
                        lv = basis + left[:, None] * C + column[None, :]
                        rv = basis + right[:, None] * C + column[None, :]
                        x = tl.load(lp)
                        y = tl.load(rp)
                        v = tl.load(lv)
                        w = tl.load(rv)
                        # Keep the left columns fixed. Circulate each right
                        # column together with its basis row and restore the
                        # original order after group_width plane rotations.
                        flags = tl.full((group_width,), False, tl.int1)
                        for idx in range(group_width):
                            aa = tl.sum(x * x, 1)
                            bb = tl.sum(y * y, 1)
                            ab = tl.sum(x * y, 1)
                            mask = tl.abs(ab) > 1.0e-6 * tl.sqrt(aa) * tl.sqrt(bb)
                            flags = flags | mask
                            c, s = _panel_rotation(bb - aa, ab, mask, True)
                            x, y = c * x - s * y, s * x + c * y
                            v, w = c * v - s * w, s * v + c * w
                            perm = (lanes + 1) % group_width
                            y = _paired_columns(y, perm, group_width, R)
                            w = _paired_columns(w, perm, group_width, C)
                        changed = changed | (tl.sum(flags.to(tl.int32), 0) > 0)
                        tl.store(lp, x)
                        tl.store(rp, y)
                        tl.store(lv, v)
                        tl.store(rv, w)
                step += 1
                active = tail
                if step == ring + 1:
                    step = 0
                    sweep += 1
                    active = tail & changed
                    if tail:
                        changed = False
            tl.store(own, tl.where(running, changed.to(tl.float32), -1.0))
        else:
            for batch in range(pid, BATCH, workers):
                work = Work + batch.to(tl.int64) * LD_WORK
                norms = Norm + batch.to(tl.int64) * LD_NORMS
                for col in range(K):
                    values = tl.load(work + col * R + row)
                    squares = tl.sum(values * values, axis=0)
                    norm = tl.sqrt(squares)
                    if squares < 1.0e-30:
                        minimum = tl.full((), 1.1754944e-38, tl.float32)
                        scale = tl.maximum(tl.max(tl.abs(values), axis=0), minimum)
                        normalized = values / scale
                        norm = scale * tl.sqrt(tl.sum(normalized * normalized, axis=0))
                    tl.store(norms + col, norm)


@triton.jit
def _project_remaining(base, count, rows, ROWS, OUT, LD_LONG):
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


def linalg_svd(A, full_matrices=True, *, driver=None):
    """Compute a real FP32 Ascend SVD with one-sided Jacobi rotations.

    Stop after a complete sweep with no pair above normalized correlation
    1e-6, or after 24 sweeps. The cap bounds work, not residual error.
    Tests check reconstruction, singular values and orthogonality through
    order 128, including separated spectra with condition number 1e3.
    No relative accuracy guarantee is made for near-zero singular values.
    """
    logger.debug("GEMS_ASCEND LINALG_SVD")
    return _decompose(A, full_matrices, True, driver)


def _decompose(A, full_matrices, compute_uv, driver):
    if A.ndim < 2:
        raise RuntimeError(
            "linalg.svd: The input tensor A must have at least 2 dimensions."
        )
    if driver is not None:
        raise RuntimeError("linalg.svd: driver is only supported on CUDA inputs")
    if A.dtype != torch.float32:
        raise TypeError(f"linalg_svd only supports float32 input, got {A.dtype}")
    if A.requires_grad and torch.is_grad_enabled():
        result = _LinalgSvdBackward.apply(A, full_matrices)
    else:
        result = _linalg_svd_forward(A, full_matrices, compute_uv)
    if compute_uv:
        return result
    return A.new_empty(0), result[1], A.new_empty(0)


def _linalg_svd(A, full_matrices=False, compute_uv=True, *, driver=None):
    """Implement the private ATen entry, including singular-values-only calls."""
    logger.debug("GEMS_ASCEND _LINALG_SVD")
    return _decompose(A, full_matrices and compute_uv, compute_uv, driver)


class _LinalgSvdBackward(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, full_matrices):
        result = _linalg_svd_forward(a, full_matrices)
        ctx.save_for_backward(*result)
        return result

    @staticmethod
    def backward(ctx, grad_u, grad_s, grad_vh):
        u, s, vh = ctx.saved_tensors
        return _svd_backward(grad_u, grad_s, grad_vh, u, s, vh), None


def _linalg_svd_forward(A, full_matrices, compute_uv=True):
    device = A.device
    if device.type != "npu":
        raise RuntimeError("Ascend SVD requires an NPU tensor")
    index = device.index
    if index != torch_device_fn.current_device():
        with torch_device_fn.device(device):
            return _linalg_svd_forward(A, full_matrices, compute_uv)
    shape = A.shape
    if len(shape) == 2:
        m, n = shape
        batch_shape, batch, grid = (), 1, (1,)
    else:
        *batch_shape, m, n = shape
        batch = math.prod(batch_shape)
        grid = (min(batch, get_device_properties(index).vector_core_num),)
    wide = m < n
    k, rows = (m, n) if wide else (n, m)
    out = rows if full_matrices else k
    ld_short, ld_long = (k + 7) & -8, (rows + 7) & -8
    s = A.new_empty((*batch_shape, ld_short))
    if (not k or not batch) and not compute_uv:
        return None, s[..., :k], None
    direct = rows <= 32
    if not compute_uv and direct:
        long = short = s
    elif out == rows == ld_long == k and A.is_contiguous():
        # Both padded output layouts already match the contiguous input.
        long = torch.empty_like(A)
        short = torch.empty_like(A)
    else:
        long = A.new_empty((*batch_shape, out, ld_long))
        short = A.new_empty((*batch_shape, k, ld_short))
    r = 1 << (ld_long - 1).bit_length() if rows else 8
    c = 1 << (ld_short - 1).bit_length() if k else 8
    sr, sc = (1, n) if wide else (n, 1)
    if k and batch:
        if not A.is_contiguous():
            A = A.contiguous()
        if direct:
            _solve_short[grid](
                A,
                long,
                s,
                short,
                batch,
                rows,
                k,
                out,
                sr,
                sc,
                ld_long,
                ld_short,
                r,
                c,
                compute_uv,
            )
        else:
            _solve_packed(
                A,
                long,
                short,
                s,
                batch,
                rows,
                k,
                out,
                sr,
                sc,
                ld_long,
                ld_short,
                grid,
                r,
                c,
                compute_uv,
            )
    elif out and batch:
        rank = torch.empty((0,), dtype=torch.int32, device=device)
        _layout_jacobi[grid](
            A,
            long,
            short,
            s,
            s,
            rank,
            long,
            s,
            short,
            batch,
            rows,
            k,
            out,
            0,
            0,
            ld_long,
            ld_short,
            0,
            0,
            0,
            min(r, 128),
            c,
            1,
            0,
        )
    if k != ld_short:
        s = s.narrow(-1, 0, k)
    if not compute_uv:
        return None, s, None
    if rows != ld_long:
        long = long.narrow(-1, 0, rows)
    if k != ld_short:
        short = short.narrow(-1, 0, k)
    if wide:
        return short.mT, s, long
    return long.mT, s, short


def _solve_packed(
    A,
    long,
    short,
    s,
    batch,
    rows,
    k,
    out,
    sr,
    sc,
    ld_long,
    ld_short,
    grid,
    r,
    c,
    compute_uv,
):
    props = get_device_properties(A.device.index)
    # Bound the two resident FP32 matrices and their gather/reduction temporaries.
    resident = c * (r + c) <= 8192
    ld_work, ld_basis = c * r, c * c
    work = A.new_empty((batch, ld_work))
    basis = A.new_empty((batch, ld_basis))
    panel_cols = min(c, max(2, min(16, 4096 // max(r, c))))
    # Use one DMA block per worker and a C-wide reduction for sweep votes.
    workers = min(
        props.vector_core_num, c, batch * ((k + panel_cols - 1) // panel_cols)
    )
    norm = (
        s if not compute_uv and resident else A.new_empty((batch * c + 16 * workers,))
    )
    scale = A.new_empty((batch,))
    rank = torch.empty((batch,), dtype=torch.int32, device=A.device)
    # A transposed FP32 input tile must span at least one 32-byte DMA
    # block on its contiguous axis, even when the row pitch grows.
    pack_cols = min(c, max(8, 1024 // r))
    layout_args = (
        A,
        work,
        basis,
        norm,
        scale,
        rank,
        long,
        s,
        short,
        batch,
        rows,
        k,
        out,
        sr,
        sc,
        ld_long,
        ld_short,
        ld_work,
        ld_basis,
        c,
        r,
        c,
        pack_cols,
    )
    pack_grid = (min(props.vector_core_num, batch * (c // pack_cols)),)

    _layout_jacobi[pack_grid](*layout_args, 1)
    if not resident:
        _layout_jacobi[grid](*layout_args, 2)
    solve_grid = grid if resident else (workers,)
    rounds = 0 if resident else 11 * (2 * ((k + panel_cols - 1) // panel_cols)) + 1
    args = (
        work,
        basis,
        norm,
        scale,
        rank,
        batch,
        k,
        ld_work,
        ld_basis,
        c if compute_uv or not resident else ld_short,
    )
    tile = (r, c, panel_cols, resident, compute_uv or not resident)
    kernel, _ = _solve_jacobi[solve_grid](
        *args,
        0 if rounds else -1,
        *tile,
        multibuffer=False,
        enable_auto_bind_sub_block=False,
    )
    if rounds:
        # Only the non-specialized round number changes. Keep tensors and
        # the current stream visible to Triton's hooks and profiler.
        launch = kernel[(workers, 1, 1)]
        stream = torch_device_fn.current_stream().npu_stream
        for iteration in range(1, rounds):
            launch(*args, iteration, *tile, stream=stream)
        launch(*args, -1, *tile, stream=stream)
    if compute_uv or not resident:
        _layout_jacobi[grid](*layout_args, 0)
