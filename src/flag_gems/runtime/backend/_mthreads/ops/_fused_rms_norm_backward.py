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

"""Fused RMS-normalization backward (grad_input + grad_weight) in Triton.

Matches the reference semantics:
    r      = rstd (already includes eps)
    g      = grad_out * weight            (weight optional)
    norm   = input * r
    dot    = sum_j norm * g               (fp32)
    dx     = (g - norm / N * dot) * r     (cast to input dtype)
    dw     = sum_m grad_out * norm        (fp32 accumulation, cast to input dtype)

``output_mask`` selects which of (dx, dw) is produced; a gated-off output is
returned as ``None``.  ``dw`` requires a weight tensor.

Every kernel takes the row stride as a constexpr and a compile-time flag that
says whether the launched tiles cover the matrix exactly.  In the exact case
all element-wise bounds comparisons are dropped, so the loads/stores keep their
widest vector form (this matters most for 2-byte dtypes).

Small and medium problems that need both outputs use one fused launch whose
1-D grid is [grad_input programs | grad_weight programs]; only the grad_weight
chunk union still needs the (cheap, tiled) final reduction.
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.ops._fused_rms_norm import (
    _fused_rms_norm_backward as default_fused_rms_norm_backward,
)
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(
    f'flag_gems.runtime.backend._mthreads.ops.{__name__.split(".")[-1]}'
)


# Above this N the single-pass register-resident dx kernel is replaced by a
# streaming two-pass kernel that keeps the tile size bounded.
_SMALL_N_MAX = 8192
# At or below this many elements a both-outputs call is served by one launch.
_FUSE_MAX = 1 << 20


# --------------------------------------------------------------------------- #
# grad_input: one program owns BM whole rows, single pass over N
# --------------------------------------------------------------------------- #
@libentry()
@triton.jit
def _rms_bwd_dx_kernel(
    X,
    DY,
    W,
    RSTD,
    DX,
    M,
    N,
    inv_n,
    S_ROW: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    HAS_W: tl.constexpr,
    EVEN: tl.constexpr,
):
    pid = tl.program_id(0)
    rows = pid * BM + tl.arange(0, BM)
    cols = tl.arange(0, BN)
    off = rows[:, None] * S_ROW + cols[None, :]

    if EVEN:
        x = tl.load(X + off).to(tl.float32)
        dy = tl.load(DY + off).to(tl.float32)
        if HAS_W:
            w = tl.load(W + cols).to(tl.float32)
            dy = dy * w[None, :]
        r = tl.load(RSTD + rows).to(tl.float32)
        norm = x * r[:, None]
        dot = tl.sum(norm * dy, axis=1)
        dx = (dy - (norm * inv_n) * dot[:, None]) * r[:, None]
        tl.store(DX + off, dx)
    else:
        rows_ok = rows < M
        cols_ok = cols < N
        mask = rows_ok[:, None] & cols_ok[None, :]
        x = tl.load(X + off, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(DY + off, mask=mask, other=0.0).to(tl.float32)
        if HAS_W:
            w = tl.load(W + cols, mask=cols_ok, other=0.0).to(tl.float32)
            dy = dy * w[None, :]
        r = tl.load(RSTD + rows, mask=rows_ok, other=0.0).to(tl.float32)
        norm = x * r[:, None]
        dot = tl.sum(norm * dy, axis=1)
        dx = (dy - (norm * inv_n) * dot[:, None]) * r[:, None]
        tl.store(DX + off, dx, mask=mask)


# --------------------------------------------------------------------------- #
# grad_input: streaming two-pass kernel for very large N
# --------------------------------------------------------------------------- #
@libentry()
@triton.jit
def _rms_bwd_dx_stream_kernel(
    X,
    DY,
    W,
    RSTD,
    DX,
    M,
    N,
    inv_n,
    S_ROW: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    HAS_W: tl.constexpr,
    EVEN: tl.constexpr,
):
    pid = tl.program_id(0)
    rows = pid * BM + tl.arange(0, BM)
    base = rows[:, None] * S_ROW

    if EVEN:
        r2 = tl.load(RSTD + rows).to(tl.float32)[:, None]
        dot = tl.zeros([BM], dtype=tl.float32)
        for n0 in range(0, N, BN):
            off = base + (n0 + tl.arange(0, BN))[None, :]
            x = tl.load(X + off).to(tl.float32)
            dy = tl.load(DY + off).to(tl.float32)
            if HAS_W:
                w = tl.load(W + n0 + tl.arange(0, BN)).to(tl.float32)
                dy = dy * w[None, :]
            dot += tl.sum((x * r2) * dy, axis=1)

        coef2 = (dot * inv_n)[:, None]
        for n0 in range(0, N, BN):
            off = base + (n0 + tl.arange(0, BN))[None, :]
            x = tl.load(X + off).to(tl.float32)
            dy = tl.load(DY + off).to(tl.float32)
            if HAS_W:
                w = tl.load(W + n0 + tl.arange(0, BN)).to(tl.float32)
                dy = dy * w[None, :]
            norm = x * r2
            tl.store(DX + off, (dy - norm * coef2) * r2)
    else:
        rows_ok = rows < M
        r2 = tl.load(RSTD + rows, mask=rows_ok, other=0.0).to(tl.float32)[:, None]
        dot = tl.zeros([BM], dtype=tl.float32)
        for n0 in range(0, N, BN):
            cols = n0 + tl.arange(0, BN)
            cols_ok = cols < N
            mask = rows_ok[:, None] & cols_ok[None, :]
            off = base + cols[None, :]
            x = tl.load(X + off, mask=mask, other=0.0).to(tl.float32)
            dy = tl.load(DY + off, mask=mask, other=0.0).to(tl.float32)
            if HAS_W:
                w = tl.load(W + cols, mask=cols_ok, other=0.0).to(tl.float32)
                dy = dy * w[None, :]
            dot += tl.sum((x * r2) * dy, axis=1)

        coef2 = (dot * inv_n)[:, None]
        for n0 in range(0, N, BN):
            cols = n0 + tl.arange(0, BN)
            cols_ok = cols < N
            mask = rows_ok[:, None] & cols_ok[None, :]
            off = base + cols[None, :]
            x = tl.load(X + off, mask=mask, other=0.0).to(tl.float32)
            dy = tl.load(DY + off, mask=mask, other=0.0).to(tl.float32)
            if HAS_W:
                w = tl.load(W + cols, mask=cols_ok, other=0.0).to(tl.float32)
                dy = dy * w[None, :]
            norm = x * r2
            tl.store(DX + off, (dy - norm * coef2) * r2, mask=mask)


# --------------------------------------------------------------------------- #
# grad_weight: column-blocked reduction over rows, split into C row chunks
# --------------------------------------------------------------------------- #
@libentry()
@triton.jit
def _rms_bwd_dw_kernel(
    X,
    DY,
    RSTD,
    DW,
    M,
    N,
    rpc,
    S_ROW: tl.constexpr,
    NCOL: tl.constexpr,
    BNC: tl.constexpr,
    BM: tl.constexpr,
    DIRECT: tl.constexpr,
    EVEN_N: tl.constexpr,
):
    pid = tl.program_id(0)
    chunk = pid // NCOL
    colblk = pid % NCOL
    row_start = chunk * rpc

    dcols = colblk * BNC + tl.arange(0, BNC)
    acc2 = tl.zeros([BM, BNC], dtype=tl.float32)
    row_limit = tl.minimum(row_start + rpc, M)

    if EVEN_N:
        for r0 in range(row_start, row_start + rpc, BM):
            drows = r0 + tl.arange(0, BM)
            drows_ok = drows < row_limit
            doff = drows[:, None] * S_ROW + dcols[None, :]
            x = tl.load(X + doff, mask=drows_ok[:, None], other=0.0).to(tl.float32)
            dy = tl.load(DY + doff, mask=drows_ok[:, None], other=0.0).to(tl.float32)
            r = tl.load(RSTD + drows, mask=drows_ok, other=0.0).to(tl.float32)
            acc2 += (x * dy) * r[:, None]
        acc = tl.sum(acc2, axis=0)
        if DIRECT:
            tl.store(DW + dcols, acc)
        else:
            tl.store(DW + chunk * N + dcols, acc)
    else:
        dcols_ok = dcols < N
        for r0 in range(row_start, row_start + rpc, BM):
            drows = r0 + tl.arange(0, BM)
            drows_ok = drows < row_limit
            dmask = drows_ok[:, None] & dcols_ok[None, :]
            doff = drows[:, None] * S_ROW + dcols[None, :]
            x = tl.load(X + doff, mask=dmask, other=0.0).to(tl.float32)
            dy = tl.load(DY + doff, mask=dmask, other=0.0).to(tl.float32)
            r = tl.load(RSTD + drows, mask=drows_ok, other=0.0).to(tl.float32)
            acc2 += (x * dy) * r[:, None]
        acc = tl.sum(acc2, axis=0)
        if DIRECT:
            tl.store(DW + dcols, acc, mask=dcols_ok)
        else:
            tl.store(DW + chunk * N + dcols, acc, mask=dcols_ok)


@libentry()
@triton.jit
def _rms_bwd_dw_reduce_kernel(PDW, DW, N, C, BLOCK: tl.constexpr, CT: tl.constexpr):
    pid = tl.program_id(0)
    cols = pid * BLOCK + tl.arange(0, BLOCK)
    mask = cols < N
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for c0 in range(0, C, CT):
        cs = c0 + tl.arange(0, CT)
        cmask = cs < C
        tile = tl.load(
            PDW + cs[:, None] * N + cols[None, :],
            mask=cmask[:, None] & mask[None, :],
            other=0.0,
        )
        acc += tl.sum(tile, axis=0)
    tl.store(DW + cols, acc, mask=mask)


# --------------------------------------------------------------------------- #
# both outputs in one launch: grid = [grad_input programs | grad_weight programs]
# --------------------------------------------------------------------------- #
@libentry()
@triton.jit
def _rms_bwd_fused_kernel(
    X,
    DY,
    W,
    RSTD,
    DX,
    PDW,
    M,
    N,
    inv_n,
    rpc,
    NDX,
    S_ROW: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    HAS_W: tl.constexpr,
    EVEN: tl.constexpr,
    NCOL: tl.constexpr,
    BNC: tl.constexpr,
    BM_DW: tl.constexpr,
    DIRECT: tl.constexpr,
    EVEN_DW: tl.constexpr,
):
    pid = tl.program_id(0)
    if pid < NDX:
        rows = pid * BM + tl.arange(0, BM)
        cols = tl.arange(0, BN)
        off = rows[:, None] * S_ROW + cols[None, :]
        if EVEN:
            x = tl.load(X + off).to(tl.float32)
            dy = tl.load(DY + off).to(tl.float32)
            if HAS_W:
                w = tl.load(W + cols).to(tl.float32)
                dy = dy * w[None, :]
            r = tl.load(RSTD + rows).to(tl.float32)
            norm = x * r[:, None]
            dot = tl.sum(norm * dy, axis=1)
            dx = (dy - (norm * inv_n) * dot[:, None]) * r[:, None]
            tl.store(DX + off, dx)
        else:
            rows_ok = rows < M
            cols_ok = cols < N
            mask = rows_ok[:, None] & cols_ok[None, :]
            x = tl.load(X + off, mask=mask, other=0.0).to(tl.float32)
            dy = tl.load(DY + off, mask=mask, other=0.0).to(tl.float32)
            if HAS_W:
                w = tl.load(W + cols, mask=cols_ok, other=0.0).to(tl.float32)
                dy = dy * w[None, :]
            r = tl.load(RSTD + rows, mask=rows_ok, other=0.0).to(tl.float32)
            norm = x * r[:, None]
            dot = tl.sum(norm * dy, axis=1)
            dx = (dy - (norm * inv_n) * dot[:, None]) * r[:, None]
            tl.store(DX + off, dx, mask=mask)
    else:
        p = pid - NDX
        chunk = p // NCOL
        colblk = p % NCOL
        row_start = chunk * rpc
        dcols = colblk * BNC + tl.arange(0, BNC)
        acc2 = tl.zeros([BM_DW, BNC], dtype=tl.float32)
        row_limit = tl.minimum(row_start + rpc, M)

        if EVEN_DW:
            for r0 in range(row_start, row_start + rpc, BM_DW):
                drows = r0 + tl.arange(0, BM_DW)
                drows_ok = drows < row_limit
                doff = drows[:, None] * S_ROW + dcols[None, :]
                x = tl.load(X + doff, mask=drows_ok[:, None], other=0.0).to(tl.float32)
                dy = tl.load(DY + doff, mask=drows_ok[:, None], other=0.0).to(
                    tl.float32
                )
                r = tl.load(RSTD + drows, mask=drows_ok, other=0.0).to(tl.float32)
                acc2 += (x * dy) * r[:, None]
            acc = tl.sum(acc2, axis=0)
            if DIRECT:
                tl.store(PDW + dcols, acc)
            else:
                tl.store(PDW + chunk * N + dcols, acc)
        else:
            dcols_ok = dcols < N
            for r0 in range(row_start, row_start + rpc, BM_DW):
                drows = r0 + tl.arange(0, BM_DW)
                drows_ok = drows < row_limit
                dmask = drows_ok[:, None] & dcols_ok[None, :]
                doff = drows[:, None] * S_ROW + dcols[None, :]
                x = tl.load(X + doff, mask=dmask, other=0.0).to(tl.float32)
                dy = tl.load(DY + doff, mask=dmask, other=0.0).to(tl.float32)
                r = tl.load(RSTD + drows, mask=drows_ok, other=0.0).to(tl.float32)
                acc2 += (x * dy) * r[:, None]
            acc = tl.sum(acc2, axis=0)
            if DIRECT:
                tl.store(PDW + dcols, acc, mask=dcols_ok)
            else:
                tl.store(PDW + chunk * N + dcols, acc, mask=dcols_ok)


# --------------------------------------------------------------------------- #
# host side
# --------------------------------------------------------------------------- #
def _dx_config(M, N):
    """Return (streaming, BM, BN, num_warps, even) for the grad_input kernel."""
    if N > _SMALL_N_MAX:
        bn = 4096
        bm = 1
        return True, bm, bn, 8, (N % bn == 0)
    bn = triton.next_power_of_2(N)
    max_rows = max(1, 4096 // bn)
    rows_per_prog = max(1, (M + 119) // 120)
    bm = min(max_rows, triton.next_power_of_2(rows_per_prog))
    while bm > 1 and M % bm != 0:
        bm //= 2
    if bn <= 1024:
        nw = 4
    elif bn <= 4096:
        nw = 8
    else:
        nw = 16
    return False, bm, bn, nw, (N == bn)


def _dw_config(M, N):
    """Return (BNC, ncol, C, rows_per_chunk, BM, num_warps, even_n)."""
    bnc = max(32, min(256, triton.next_power_of_2(N)))
    ncol = (N + bnc - 1) // bnc
    # Keep at least four column blocks when the row count is small so the
    # program count does not collapse for narrow rows.
    while ncol < 4 and bnc > 32:
        bnc //= 2
        ncol = (N + bnc - 1) // bnc
    bm = 16
    nw = 4 if bnc <= 64 else 8
    even_n = (N % bnc) == 0

    # Tiny problems: one program writes grad_weight directly (no scratch
    # buffer, no second launch); the extra launch costs more than the
    # parallelism it would buy.
    if M * N <= 16384:
        return bnc, ncol, 1, M, bm, nw, even_n

    target = 960  # programs, about 16 per SM
    c = (target + ncol - 1) // ncol
    c = min(c, max(1, M // bm))
    c = max(1, min(c, M))
    rpc = (M + c - 1) // c
    return bnc, ncol, c, rpc, bm, nw, even_n


@libentry()
@triton.jit
def _rms_stats(
    X,
    DY,
    W,
    R,
    DOT,
    PW,
    M: tl.constexpr,
    N: tl.constexpr,
    XS: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    rp, cp = tl.program_id(0), tl.program_id(1)
    rows = rp * BM + tl.arange(0, BM)
    cols = cp * BN + tl.arange(0, BN)
    mask = (rows[:, None] < M) & (cols[None, :] < N)
    x = tl.load(X + rows[:, None] * XS + cols[None, :], mask, other=0).to(tl.float32)
    dy = tl.load(DY + rows[:, None] * XS + cols[None, :], mask, other=0).to(tl.float32)
    r = tl.load(R + rows, rows < M, other=0).to(tl.float32)
    w = tl.load(W + cols, cols < N, other=0).to(tl.float32)
    norm = x * r[:, None]
    dot = tl.sum(norm * (dy * w[None, :]), 1)
    tl.store(DOT + rows * tl.cdiv(N, BN) + cp, dot, rows < M)
    tl.store(PW + rp * N + cols, tl.sum(norm * dy, 0), cols < N)


@libentry()
@triton.jit
def _rms_apply(
    X,
    DY,
    W,
    R,
    DOT,
    DX,
    M: tl.constexpr,
    N: tl.constexpr,
    XS: tl.constexpr,
    BN: tl.constexpr,
    BC: tl.constexpr,
):
    row, cp = tl.program_id(0), tl.program_id(1)
    cols = cp * BN + tl.arange(0, BN)
    ds = tl.arange(0, BC)
    dot = (
        tl.sum(
            tl.load(DOT + row * tl.cdiv(N, BN) + ds, ds < tl.cdiv(N, BN), other=0), 0
        )
        / N
    )
    x = tl.load(X + row * XS + cols, cols < N, other=0).to(tl.float32)
    dy = tl.load(DY + row * XS + cols, cols < N, other=0).to(tl.float32)
    w = tl.load(W + cols, cols < N, other=0).to(tl.float32)
    r = tl.load(R + row).to(tl.float32)
    dx = (dy * w - (x * r) * dot) * r
    tl.store(DX + row * N + cols, dx, cols < N)


@libentry()
@triton.jit
def _rms_weight(
    PW, DW, N: tl.constexpr, C: tl.constexpr, BR: tl.constexpr, BC: tl.constexpr
):
    cols = tl.program_id(0) * BC + tl.arange(0, BC)
    rows = tl.arange(0, BR)
    acc = tl.zeros((BR, BC), tl.float32)
    for start in range(tl.cdiv(C, BR)):
        r = start * BR + rows
        val = tl.load(
            PW + r[:, None] * N + cols[None, :],
            (r[:, None] < C) & (cols[None, :] < N),
            other=0,
        )
        acc += val
    tl.store(DW + cols, tl.sum(acc, 0), cols < N)


def _run(
    grad_out, input, normalized_shape, rstd, weight=None, output_mask=(True, True)
):
    """Backward of fused RMS normalization selected by ``output_mask``."""
    if isinstance(normalized_shape, int):
        normalized_shape = [normalized_shape]
    ns = [int(v) for v in normalized_shape]

    try:
        nmask = len(output_mask)
    except TypeError:
        nmask = -1
    if nmask != 2:
        raise ValueError("output_mask must contain two booleans")

    want_dx = bool(output_mask[0])
    want_dw = bool(output_mask[1])
    if want_dw and weight is None:
        raise RuntimeError("weight gradient requested without a weight tensor")
    if not want_dx and not want_dw:
        return None, None

    N = 1
    for v in ns:
        N *= v
    M = input.numel() // N

    nd = len(ns)
    if input.dim() > nd:
        s_row = input.stride(input.dim() - nd - 1)
        if s_row == 0:
            s_row = N
    else:
        s_row = N

    if (
        want_dx
        and want_dw
        and N > 8192
        and input.is_contiguous()
        and grad_out.is_contiguous()
    ):
        dx = torch.empty_like(input)
        dw = torch.empty(ns, dtype=input.dtype, device=input.device)
        # Wide rows use independent column tiles for both reductions; the
        # second pass applies dx without serially scanning the entire row.
        bm, bn = 8, 1024
        chunks = triton.cdiv(M, bm)
        nc = triton.cdiv(N, bn)
        pw = torch.empty((chunks, N), dtype=torch.float32, device=input.device)
        dot = torch.empty((M, nc), dtype=torch.float32, device=input.device)
        _rms_stats[(chunks, nc)](
            input,
            grad_out,
            weight,
            rstd,
            dot,
            pw,
            M,
            N,
            N,
            bm,
            bn,
            num_warps=4,
        )
        _rms_apply[(M, nc)](
            input,
            grad_out,
            weight,
            rstd,
            dot,
            dx,
            M,
            N,
            N,
            bn,
            triton.next_power_of_2(nc),
            num_warps=4,
        )
        _rms_weight[(triton.cdiv(N, 128),)](
            pw,
            dw,
            N,
            chunks,
            32,
            128,
            num_warps=4,
        )
        return dx, dw

    inv_n = 1.0 / float(N)
    has_w = weight is not None
    w_ptr = weight if has_w else input

    streaming, bm, bn, nw, even = _dx_config(M, N)

    grad_input = None
    grad_weight = None

    if want_dx and want_dw and not streaming and M * N <= _FUSE_MAX:
        # One launch serves both outputs.
        grad_input = torch.empty(input.shape, dtype=input.dtype, device=input.device)
        grad_weight = torch.empty(ns, dtype=input.dtype, device=input.device)
        bnc, ncol, c, rpc, bm_dw, nw_dw, even_n = _dw_config(M, N)
        direct = c == 1
        partial = (
            grad_weight
            if direct
            else torch.empty((c, N), dtype=torch.float32, device=input.device)
        )
        ndx = triton.cdiv(M, bm)
        _rms_bwd_fused_kernel[(ndx + c * ncol,)](
            input,
            grad_out,
            w_ptr,
            rstd,
            grad_input,
            partial,
            M,
            N,
            inv_n,
            rpc,
            ndx,
            S_ROW=s_row,
            BM=bm,
            BN=bn,
            HAS_W=has_w,
            EVEN=even,
            NCOL=ncol,
            BNC=bnc,
            BM_DW=bm_dw,
            DIRECT=direct,
            EVEN_DW=even_n,
            num_warps=max(nw, nw_dw),
        )
        if not direct:
            _rms_bwd_dw_reduce_kernel[(triton.cdiv(N, 256),)](
                partial,
                grad_weight,
                N,
                c,
                BLOCK=256,
                CT=16,
                num_warps=8,
            )
        return grad_input, grad_weight

    if want_dx:
        grad_input = torch.empty(input.shape, dtype=input.dtype, device=input.device)
        if streaming:
            _rms_bwd_dx_stream_kernel[(triton.cdiv(M, bm),)](
                input,
                grad_out,
                w_ptr,
                rstd,
                grad_input,
                M,
                N,
                inv_n,
                S_ROW=s_row,
                BM=bm,
                BN=bn,
                HAS_W=has_w,
                EVEN=even,
                num_warps=nw,
            )
        else:
            _rms_bwd_dx_kernel[(triton.cdiv(M, bm),)](
                input,
                grad_out,
                w_ptr,
                rstd,
                grad_input,
                M,
                N,
                inv_n,
                S_ROW=s_row,
                BM=bm,
                BN=bn,
                HAS_W=has_w,
                EVEN=even,
                num_warps=nw,
            )

    if want_dw:
        grad_weight = torch.empty(ns, dtype=input.dtype, device=input.device)
        bnc, ncol, c, rpc, bm_dw, nw_dw, even_n = _dw_config(M, N)
        direct = c == 1
        if direct:
            partial = grad_weight
        else:
            partial = torch.empty((c, N), dtype=torch.float32, device=input.device)
        _rms_bwd_dw_kernel[(c * ncol,)](
            input,
            grad_out,
            rstd,
            partial,
            M,
            N,
            rpc,
            S_ROW=s_row,
            NCOL=ncol,
            BNC=bnc,
            BM=bm_dw,
            DIRECT=direct,
            EVEN_N=even_n,
            num_warps=nw_dw,
        )
        if not direct:
            _rms_bwd_dw_reduce_kernel[(triton.cdiv(N, 256),)](
                partial,
                grad_weight,
                N,
                c,
                BLOCK=256,
                CT=16,
                num_warps=8,
            )

    return grad_input, grad_weight


_SUPPORTED_DTYPES = {torch.float16, torch.bfloat16, torch.float32}


def _fused_rms_norm_backward(
    grad_out, input, normalized_shape, rstd, weight=None, output_mask=(True, True)
):
    logger.debug("GEMS_MTHREADS _FUSED_RMS_NORM_BACKWARD")
    operands = [input, grad_out, rstd] + ([weight] if weight is not None else [])
    if (
        any(
            not isinstance(t, torch.Tensor)
            or t.device.type != "musa"
            or t.dtype not in _SUPPORTED_DTYPES
            or t.is_neg()
            or not t.is_contiguous()
            or t.device != input.device
            for t in operands
        )
        or input.numel() == 0
        or input.numel() >= 2**31
        or grad_out.shape != input.shape
        or grad_out.dtype != input.dtype
        or (weight is not None and weight.dtype != input.dtype)
        or not isinstance(normalized_shape, (list, tuple))
        or not normalized_shape
        or tuple(input.shape[-len(normalized_shape) :]) != tuple(normalized_shape)
        or (weight is not None and tuple(weight.shape) != tuple(normalized_shape))
    ):
        return default_fused_rms_norm_backward(
            grad_out, input, normalized_shape, rstd, weight, output_mask
        )
    with torch_device_fn.device(input.device):
        return _run(grad_out, input, normalized_shape, rstd, weight, output_mask)
