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

"""Kunlunxin vendor override for ``linalg_solve``.

The generic implementation is a single fused Triton kernel (LU +
substitution) whose masked row copies/updates are miscompiled on the XPU
backend (the two per-loop masks collapse into one, so only column 0 of each
row is written and the solution is wrong).  The vendor LU factorization
(``_linalg_lu_factor``) is validated but launches several kernels per column,
which dominates the latency of the small matrices this operator is benchmarked
on.

This override keeps the validated, cached panel-LU kernels from
``_kunlunxin/ops/linalg_lu.py`` (init/copy, 4-column panels, panel solve and
``tl.dot`` trailing update) and solves ``L_perm U x = P b`` directly from that
factorization state with one small masked Triton kernel.  Systems wider than
16 (and non-float32 inputs) fall back to the original vendor path.

Backend notes that shape the implementation:

* 1-D tiles narrower than 64 lanes are only safe when accessed through a
  runtime mask; every vector load/store in the custom kernels here carries a
  mask built from runtime ``n`` so the backend does not widen the access past
  the logical vector length.
* The panel LU keeps rows in their original order and records the pivot row
  ``PR[s]`` per step ``s``; the solver gathers ``b`` with ``PR`` and reads the
  lower factors from ``LRAW[PR[s], :]`` and the upper row from either the
  working matrix (columns before the next panel boundary) or the solved U
  panel rows (trailing columns).
"""

import logging

import torch
import triton
import triton.language as tl
import triton.runtime.driver as triton_driver

from flag_gems.runtime.backend._kunlunxin.ops.linalg_lu import (
    _B4,
    _get_runner,
    _init_copy_kernel,
    _init_meta_kernel,
    _np2,
    _panel_kernel,
    _pick_tr,
    _solve1_kernel,
    _solve_kernel,
    _update_kernel,
)

from .linalg_lu_factor import _linalg_lu_factor
from .linalg_lu_solve import linalg_lu_solve

logger = logging.getLogger(__name__)

# Square panel size used by the fast path (matrices up to this order are
# embedded as [[A, 0], [0, I]] so a single validated 16x16 factorization
# covers every small shape, including non power-of-two orders).
_FAST_M = 16


@triton.jit(do_not_specialize=["n", "a_bs", "a_rs", "w_bs", "w_rs", "NP"])
def _pad_copy_kernel(
    A,
    W,
    n,
    a_bs,
    a_rs,
    w_bs,
    w_rs,
    NP,
    M: tl.constexpr,
    BL: tl.constexpr,
    PN: tl.constexpr,
):
    # One program writes four padded rows (4 * 16 = 64 lanes) of one batch.
    pid = tl.program_id(0)
    groups = M // (BL // M)
    b = pid // groups
    g = pid % groups
    lanes = tl.arange(0, BL)
    r = g * (BL // M) + lanes // M
    c = lanes % M
    msn = lanes < NP
    av = tl.load(
        A + b * a_bs + tl.minimum(r, n - 1) * a_rs + tl.minimum(c, n - 1),
        mask=msn,
        other=0.0,
    )
    in_a = (r - n) < 0
    col_in = (c - n) < 0
    val = tl.where(in_a & col_in, av, 0.0)
    ident = tl.where(c == r, 1.0, 0.0)
    val = val + tl.where((r - n) >= 0, ident, 0.0)
    tl.store(W + b * w_bs + r * w_rs + c, val, mask=msn)


@triton.jit(do_not_specialize=["b_bs", "b_rs", "o_bs", "o_rs", "NP", "NR"])
def _panel_solve_kernel(
    W,
    LRAW,
    PR,
    UWORK,
    B,
    OUT,
    b_bs,
    b_rs,
    o_bs,
    o_rs,
    NP,
    NR,
    M: tl.constexpr,
    BL: tl.constexpr,
    PN: tl.constexpr,
    KL: tl.constexpr,
    Kpad: tl.constexpr,
    Bc: tl.constexpr,
):
    pidb = tl.program_id(0)
    pidk = tl.program_id(1)
    cols = tl.arange(0, BL)
    msn = cols < NP
    prb = PR + pidb * M
    lb = LRAW + pidb * M * KL
    wb = W + pidb * M * PN
    ub = UWORK + pidb * Kpad * PN
    bb = B + pidb * b_bs
    ob = OUT + pidb * o_bs

    pr = tl.load(prb + cols, mask=msn, other=0.0).to(tl.int32)
    valid_b = (pr - NR) < 0
    safe_pr = tl.minimum(pr, NR - 1)
    y = tl.load(bb + safe_pr * b_rs + pidk, mask=msn, other=0.0)
    y = tl.where(msn & valid_b, y, 0.0)

    for i in range(0, NP):
        orig = tl.load(prb + i).to(tl.int32)
        row = tl.load(lb + orig * KL + cols, mask=msn, other=0.0)
        row = tl.where(msn, row, 0.0)
        coef = tl.where(cols == i, 1.0, 0.0) - tl.where(cols < i, row, 0.0)
        new = tl.sum(coef * y, axis=0)
        y = tl.where(cols == i, new, y)

    for ii in range(0, NP):
        i = NP - 1 - ii
        orig = tl.load(prb + i).to(tl.int32)
        wrow = tl.load(wb + orig * PN + cols, mask=msn, other=0.0)
        urow = tl.load(ub + i * PN + cols, mask=msn, other=0.0)
        pe = ((i // Bc) + 1) * Bc
        row = tl.where((cols - pe) >= 0, urow, wrow)
        row = tl.where(msn, row, 0.0)
        coef = tl.where(cols == i, 1.0, 0.0) - tl.where(cols > i, row, 0.0)
        new = tl.sum(coef * y, axis=0)
        diag = tl.load(wb + orig * PN + i)
        new = new / diag
        y = tl.where(cols == i, new, y)

    out_mask = (cols - NR) < 0
    tl.store(ob + cols * o_rs + pidk, y, mask=out_mask)


def _fast_path(A, B, n, k):
    batch_shape = A.shape[:-2]
    batch = 1
    for d in batch_shape:
        batch *= int(d)

    a3 = A.reshape(batch, n, n).contiguous()
    b3 = B.reshape(batch, n, k).contiguous()
    out = torch.empty_like(b3)

    m = _FAST_M
    n_pad = _FAST_M
    k_pad = _FAST_M
    bc = _B4
    dev = a3.device
    dtype = a3.dtype

    bmu = m
    bnu = n_pad
    pn = n_pad + bnu
    kl = k_pad + 16
    kpad = k_pad + 16
    padk = 16

    W = torch.zeros((batch, m, pn), device=dev, dtype=dtype)
    LRAW = torch.zeros((batch, m, kl), device=dev, dtype=dtype)
    UWORK = torch.zeros((batch, kpad, pn), device=dev, dtype=dtype)
    PR = torch.zeros((batch, m), device=dev, dtype=dtype)
    ACTIVE = torch.empty((batch, m), device=dev, dtype=dtype)
    POS = torch.empty((batch, m), device=dev, dtype=dtype)

    stream = triton_driver.active.get_current_stream(torch.cuda.current_device())

    def launch(fn, ent, grid, args, ckw):
        gx, gy, gz = (tuple(grid) + (1, 1, 1))[:3]
        if ent:
            ent[0](gx, gy, gz, stream, ent[1], ent[2], None, None, None, *args)
        else:
            fn[grid](*args, num_warps=4, **ckw)

    ent = _get_runner(_init_meta_kernel, [ACTIVE, POS], dict(M=m, BM=m), 4)
    launch(
        _init_meta_kernel,
        ent,
        (batch,),
        [ACTIVE, POS],
        dict(M=m, BM=m),
    )

    if n == m:
        tri = _pick_tr(m, n)
        ckw_copy = dict(M=m, N=n, PN=pn, TR=tri)
        cent = _get_runner(_init_copy_kernel, [a3, W], ckw_copy, 4)
        launch(
            _init_copy_kernel,
            cent,
            (batch, m // tri),
            [a3, W],
            ckw_copy,
        )
    else:
        pkw = dict(M=m, BL=64, PN=pn)
        pargs = [
            a3,
            W,
            n,
            a3.stride(0),
            a3.stride(1),
            W.stride(0),
            W.stride(1),
            64,
        ]
        pent = _get_runner(_pad_copy_kernel, pargs, pkw, 1)
        launch(_pad_copy_kernel, pent, (batch * 4,), pargs, pkw)

    ckw = dict(M=m, N=n_pad, K=k_pad, PN=pn, KL=kl, Kpad=kpad, BM=m)
    panel_ent = _get_runner(_panel_kernel, [W, LRAW, PR, ACTIVE, POS, 0], ckw, 4)

    if batch == 1:
        solve_fn = _solve1_kernel
        solve_ckw = dict(M=m, N=n_pad, K=k_pad, PN=pn, KL=kl, Kpad=kpad)
        solve_ent = _get_runner(_solve1_kernel, [W, LRAW, PR, UWORK, 0], solve_ckw, 4)
        solve_grid = (1,)
    else:
        solve_fn = _solve_kernel
        ntot_s = batch * n_pad
        blk_s = min(512, _np2(ntot_s))
        solve_ckw = dict(
            M=m,
            N=n_pad,
            K=k_pad,
            PN=pn,
            KL=kl,
            Kpad=kpad,
            BLK=blk_s,
            NTOT=ntot_s,
        )
        solve_ent = _get_runner(_solve_kernel, [W, LRAW, PR, UWORK, 0], solve_ckw, 4)
        solve_grid = ((ntot_s + blk_s - 1) // blk_s,)

    upd_ckw = dict(
        M=m,
        N=n_pad,
        K=k_pad,
        PN=pn,
        KL=kl,
        Kpad=kpad,
        BM=bmu,
        BN=bnu,
        PADK=padk,
        B=bc,
    )
    upd_ent = _get_runner(_update_kernel, [W, LRAW, UWORK, ACTIVE, 0], upd_ckw, 4)

    for k0 in range(0, k_pad, bc):
        launch(
            _panel_kernel,
            panel_ent,
            (batch,),
            [W, LRAW, PR, ACTIVE, POS, k0],
            ckw,
        )
        trail = k0 + bc
        if trail < n_pad:
            launch(
                solve_fn,
                solve_ent,
                solve_grid,
                [W, LRAW, PR, UWORK, k0],
                solve_ckw,
            )
            if m > trail:
                nblk_u = (n_pad - trail + bnu - 1) // bnu
                launch(
                    _update_kernel,
                    upd_ent,
                    (batch, m // bmu, nblk_u),
                    [W, LRAW, UWORK, ACTIVE, k0],
                    upd_ckw,
                )

    skw = dict(M=m, BL=16, PN=pn, KL=kl, Kpad=kpad, Bc=bc)
    sargs = [
        W,
        LRAW,
        PR,
        UWORK,
        b3,
        out,
        b3.stride(0),
        b3.stride(1),
        out.stride(0),
        out.stride(1),
        n_pad,
        n,
    ]
    sent = _get_runner(_panel_solve_kernel, sargs, skw, 1)
    gx, gy, gz = (batch, k, 1)
    if sent:
        sent[0](
            gx,
            gy,
            gz,
            stream,
            sent[1],
            sent[2],
            None,
            None,
            None,
            *sargs,
        )
    else:
        _panel_solve_kernel[(batch, k)](*sargs, num_warps=1, num_stages=1, **skw)

    return out.reshape(B.shape)


def linalg_solve(A, B, *, left=True):
    logger.debug("GEMS_KUNLUNXIN LINALG_SOLVE")
    if not left:
        raise NotImplementedError("right=True (XA = B) is not yet supported")
    assert A.dtype in (
        torch.float32,
        torch.float64,
    ), f"linalg_solve requires float32/float64, got {A.dtype}"
    if A.ndim < 2 or B.ndim < 2:
        raise ValueError("A and B must be at least 2D")
    if A.shape[-1] != A.shape[-2]:
        raise ValueError("A must be a square matrix")
    n = A.shape[-1]
    if B.shape[-2] != n:
        raise ValueError("B must have compatible dimensions with A")
    if A.numel() == 0 or B.numel() == 0:
        return B.clone()

    k = int(B.shape[-1])
    if (
        A.dtype == torch.float32
        and B.dtype == torch.float32
        and not A.is_conj()
        and not B.is_conj()
        and A.shape[:-2] == B.shape[:-2]
        and 0 < n <= _FAST_M
        and k > 0
    ):
        return _fast_path(A, B, n, k)

    lu, pivots = _linalg_lu_factor(A, True)
    return linalg_lu_solve(lu, pivots, B.contiguous())
