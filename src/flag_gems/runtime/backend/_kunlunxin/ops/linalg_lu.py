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
from collections import namedtuple

import torch
import triton
import triton.language as tl
from triton.runtime import driver as triton_driver

from flag_gems.runtime import torch_device_fn

from .copy import copy_
from .linalg_lu_factor import _check_linalg_lu_factor, _linalg_lu_factor
from .lu_unpack import lu_unpack

logger = logging.getLogger(__name__)
LinalgLUResult = namedtuple("LinalgLUResult", ["P", "L", "U"])

# torch.linalg.lu returns torch.return_types.linalg_lu, whose fields are
# addressable as .P / .L / .U; the tests and callers rely on that interface.
LinalgLUResult = namedtuple("LinalgLUResult", ["P", "L", "U"])

# ---------------------------------------------------------------------------
# Blocked in-register LU factorization for the Kunlunxin XPU backend.
#
# The generic per-column launch chain is unusable here (6 Triton launches per
# column, minutes for 256x256), and the XPU compiler rejects register tiles
# that mix a carried column loop with stores and rejects 2-D axis-0
# reductions.  This implementation keeps each kernel 1-D (except the small
# batched 16-row panel) and emits:
#
#   * a "panel" kernel that factors a fixed 8-column panel (4 columns for
#     4x4 inputs) in registers with partial pivoting, storing L columns in
#     LRAW and recording pivot rows in PR / row positions in POS / row
#     availability in ACTIVE;
#   * a flat "solve" kernel computing the U rows of that panel for all columns;
#   * a tile "update" kernel applying the panel's rank-B update with tl.dot
#     (PADK=16 pads the K dimension with zeros in the zero-initialized
#     workspace padding);
#   * prefix/unpack kernels that assemble P, L and U from the pivoting arrays.
#
# All masks in the kernels are all-true for the supported power-of-two shapes,
# which avoids the XPU partial-predicate store miscompile.  Workspaces are
# allocated per call; compiled Triton runners are cached to keep the
# per-launch host overhead small.
# ---------------------------------------------------------------------------

_B4 = 4
_B8 = 8


@triton.jit(do_not_specialize=["K0"])
def _panel_kernel(
    W,
    LRAW,
    PR,
    ACTIVE,
    POS,
    K0,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    PN: tl.constexpr,
    KL: tl.constexpr,
    Kpad: tl.constexpr,
    BM: tl.constexpr,
):
    pid = tl.program_id(0)
    baseW = pid * M * PN
    baseL = pid * M * KL
    baseA = pid * M
    basePR = pid * M
    rows = tl.arange(0, BM)
    rmask = rows < M
    rt = rows.to(tl.float32)
    K0f = K0.to(tl.float32)
    act = tl.load(ACTIVE + baseA + rows, mask=rmask)
    pos_vec = tl.load(POS + baseA + rows, mask=rmask)
    pr_vec = tl.load(PR + basePR + rows, mask=rmask)
    c0 = tl.load(W + baseW + rows * PN + (K0 + 0), mask=rmask)
    c1 = tl.load(W + baseW + rows * PN + (K0 + 1), mask=rmask)
    c2 = tl.load(W + baseW + rows * PN + (K0 + 2), mask=rmask)
    c3 = tl.load(W + baseW + rows * PN + (K0 + 3), mask=rmask)
    bits = tl.abs(c0).to(tl.int32, bitcast=True)
    key_i = tl.where(act > 0.5, (bits // 1024) * 1024 + (1023 - rows), -1)
    mx = tl.max(key_i, axis=0)
    prf = (1023 - (mx % 1024)).to(tl.float32)
    pm = rt == prf
    piv = tl.sum(tl.where(pm, c0, 0.0), axis=0)
    inv = 1.0 / tl.where(piv != 0.0, piv, 1.0)
    lv = tl.where(act > 0.5, tl.where(piv != 0.0, c0 * inv, 0.0), 0.0)
    lv = tl.where(pm, 0.0, lv)
    tl.store(LRAW + baseL + rows * KL + (K0 + 0), lv, mask=rmask)
    act = tl.where(pm, 0.0, act)
    jv = K0f + 0.0
    pos_vec = tl.where(pm, jv, pos_vec)
    pr_vec = tl.where(rt == jv, prf, pr_vec)
    u1 = tl.sum(tl.where(pm, c1, 0.0), axis=0)
    c1 = c1 - lv * u1
    u2 = tl.sum(tl.where(pm, c2, 0.0), axis=0)
    c2 = c2 - lv * u2
    u3 = tl.sum(tl.where(pm, c3, 0.0), axis=0)
    c3 = c3 - lv * u3
    bits = tl.abs(c1).to(tl.int32, bitcast=True)
    key_i = tl.where(act > 0.5, (bits // 1024) * 1024 + (1023 - rows), -1)
    mx = tl.max(key_i, axis=0)
    prf = (1023 - (mx % 1024)).to(tl.float32)
    pm = rt == prf
    piv = tl.sum(tl.where(pm, c1, 0.0), axis=0)
    inv = 1.0 / tl.where(piv != 0.0, piv, 1.0)
    lv = tl.where(act > 0.5, tl.where(piv != 0.0, c1 * inv, 0.0), 0.0)
    lv = tl.where(pm, 0.0, lv)
    tl.store(LRAW + baseL + rows * KL + (K0 + 1), lv, mask=rmask)
    act = tl.where(pm, 0.0, act)
    jv = K0f + 1.0
    pos_vec = tl.where(pm, jv, pos_vec)
    pr_vec = tl.where(rt == jv, prf, pr_vec)
    u2 = tl.sum(tl.where(pm, c2, 0.0), axis=0)
    c2 = c2 - lv * u2
    u3 = tl.sum(tl.where(pm, c3, 0.0), axis=0)
    c3 = c3 - lv * u3
    bits = tl.abs(c2).to(tl.int32, bitcast=True)
    key_i = tl.where(act > 0.5, (bits // 1024) * 1024 + (1023 - rows), -1)
    mx = tl.max(key_i, axis=0)
    prf = (1023 - (mx % 1024)).to(tl.float32)
    pm = rt == prf
    piv = tl.sum(tl.where(pm, c2, 0.0), axis=0)
    inv = 1.0 / tl.where(piv != 0.0, piv, 1.0)
    lv = tl.where(act > 0.5, tl.where(piv != 0.0, c2 * inv, 0.0), 0.0)
    lv = tl.where(pm, 0.0, lv)
    tl.store(LRAW + baseL + rows * KL + (K0 + 2), lv, mask=rmask)
    act = tl.where(pm, 0.0, act)
    jv = K0f + 2.0
    pos_vec = tl.where(pm, jv, pos_vec)
    pr_vec = tl.where(rt == jv, prf, pr_vec)
    u3 = tl.sum(tl.where(pm, c3, 0.0), axis=0)
    c3 = c3 - lv * u3
    bits = tl.abs(c3).to(tl.int32, bitcast=True)
    key_i = tl.where(act > 0.5, (bits // 1024) * 1024 + (1023 - rows), -1)
    mx = tl.max(key_i, axis=0)
    prf = (1023 - (mx % 1024)).to(tl.float32)
    pm = rt == prf
    piv = tl.sum(tl.where(pm, c3, 0.0), axis=0)
    inv = 1.0 / tl.where(piv != 0.0, piv, 1.0)
    lv = tl.where(act > 0.5, tl.where(piv != 0.0, c3 * inv, 0.0), 0.0)
    lv = tl.where(pm, 0.0, lv)
    tl.store(LRAW + baseL + rows * KL + (K0 + 3), lv, mask=rmask)
    act = tl.where(pm, 0.0, act)
    jv = K0f + 3.0
    pos_vec = tl.where(pm, jv, pos_vec)
    pr_vec = tl.where(rt == jv, prf, pr_vec)
    tl.store(W + baseW + rows * PN + (K0 + 0), c0, mask=rmask)
    tl.store(W + baseW + rows * PN + (K0 + 1), c1, mask=rmask)
    tl.store(W + baseW + rows * PN + (K0 + 2), c2, mask=rmask)
    tl.store(W + baseW + rows * PN + (K0 + 3), c3, mask=rmask)
    tl.store(ACTIVE + baseA + rows, act, mask=rmask)
    tl.store(POS + baseA + rows, pos_vec, mask=rmask)
    tl.store(PR + basePR + rows, pr_vec, mask=rmask)


@triton.jit(do_not_specialize=["K0"])
def _panel_g_kernel(
    W,
    LRAW,
    PR,
    ACTIVE,
    POS,
    K0,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    PN: tl.constexpr,
    KL: tl.constexpr,
    Kpad: tl.constexpr,
    G: tl.constexpr,
):
    pid = tl.program_id(0)
    gidx = pid * G + tl.arange(0, G)
    rows = tl.arange(0, M)
    rt = rows.to(tl.float32)
    K0f = K0.to(tl.float32)
    baseA = gidx[:, None] * M + rows[None, :]
    act = tl.load(ACTIVE + baseA)
    pos_vec = tl.load(POS + baseA)
    pr_vec = tl.load(PR + baseA)
    c0 = tl.load(W + gidx[:, None] * (M * PN) + rows[None, :] * PN + (K0 + 0))
    c1 = tl.load(W + gidx[:, None] * (M * PN) + rows[None, :] * PN + (K0 + 1))
    c2 = tl.load(W + gidx[:, None] * (M * PN) + rows[None, :] * PN + (K0 + 2))
    c3 = tl.load(W + gidx[:, None] * (M * PN) + rows[None, :] * PN + (K0 + 3))
    bits = tl.abs(c0).to(tl.int32, bitcast=True)
    key_i = tl.where(act > 0.5, (bits // 1024) * 1024 + (1023 - rows[None, :]), -1)
    mx = tl.max(key_i, axis=1)
    prf = (1023 - (mx % 1024)).to(tl.float32)
    pm = rt[None, :] == prf[:, None]
    piv = tl.sum(tl.where(pm, c0, 0.0), axis=1)
    inv = 1.0 / tl.where(piv != 0.0, piv, 1.0)
    lv = tl.where((act > 0.5) & (piv[:, None] != 0.0), c0 * inv[:, None], 0.0)
    lv = tl.where(pm, 0.0, lv)
    tl.store(LRAW + gidx[:, None] * (M * KL) + rows[None, :] * KL + (K0 + 0), lv)
    act = tl.where(pm, 0.0, act)
    jv = K0f + 0.0
    pos_vec = tl.where(pm, jv, pos_vec)
    pr_vec = tl.where(rt[None, :] == jv, prf[:, None], pr_vec)
    u1 = tl.sum(tl.where(pm, c1, 0.0), axis=1)
    c1 = c1 - u1[:, None] * lv
    u2 = tl.sum(tl.where(pm, c2, 0.0), axis=1)
    c2 = c2 - u2[:, None] * lv
    u3 = tl.sum(tl.where(pm, c3, 0.0), axis=1)
    c3 = c3 - u3[:, None] * lv
    bits = tl.abs(c1).to(tl.int32, bitcast=True)
    key_i = tl.where(act > 0.5, (bits // 1024) * 1024 + (1023 - rows[None, :]), -1)
    mx = tl.max(key_i, axis=1)
    prf = (1023 - (mx % 1024)).to(tl.float32)
    pm = rt[None, :] == prf[:, None]
    piv = tl.sum(tl.where(pm, c1, 0.0), axis=1)
    inv = 1.0 / tl.where(piv != 0.0, piv, 1.0)
    lv = tl.where((act > 0.5) & (piv[:, None] != 0.0), c1 * inv[:, None], 0.0)
    lv = tl.where(pm, 0.0, lv)
    tl.store(LRAW + gidx[:, None] * (M * KL) + rows[None, :] * KL + (K0 + 1), lv)
    act = tl.where(pm, 0.0, act)
    jv = K0f + 1.0
    pos_vec = tl.where(pm, jv, pos_vec)
    pr_vec = tl.where(rt[None, :] == jv, prf[:, None], pr_vec)
    u2 = tl.sum(tl.where(pm, c2, 0.0), axis=1)
    c2 = c2 - u2[:, None] * lv
    u3 = tl.sum(tl.where(pm, c3, 0.0), axis=1)
    c3 = c3 - u3[:, None] * lv
    bits = tl.abs(c2).to(tl.int32, bitcast=True)
    key_i = tl.where(act > 0.5, (bits // 1024) * 1024 + (1023 - rows[None, :]), -1)
    mx = tl.max(key_i, axis=1)
    prf = (1023 - (mx % 1024)).to(tl.float32)
    pm = rt[None, :] == prf[:, None]
    piv = tl.sum(tl.where(pm, c2, 0.0), axis=1)
    inv = 1.0 / tl.where(piv != 0.0, piv, 1.0)
    lv = tl.where((act > 0.5) & (piv[:, None] != 0.0), c2 * inv[:, None], 0.0)
    lv = tl.where(pm, 0.0, lv)
    tl.store(LRAW + gidx[:, None] * (M * KL) + rows[None, :] * KL + (K0 + 2), lv)
    act = tl.where(pm, 0.0, act)
    jv = K0f + 2.0
    pos_vec = tl.where(pm, jv, pos_vec)
    pr_vec = tl.where(rt[None, :] == jv, prf[:, None], pr_vec)
    u3 = tl.sum(tl.where(pm, c3, 0.0), axis=1)
    c3 = c3 - u3[:, None] * lv
    bits = tl.abs(c3).to(tl.int32, bitcast=True)
    key_i = tl.where(act > 0.5, (bits // 1024) * 1024 + (1023 - rows[None, :]), -1)
    mx = tl.max(key_i, axis=1)
    prf = (1023 - (mx % 1024)).to(tl.float32)
    pm = rt[None, :] == prf[:, None]
    piv = tl.sum(tl.where(pm, c3, 0.0), axis=1)
    inv = 1.0 / tl.where(piv != 0.0, piv, 1.0)
    lv = tl.where((act > 0.5) & (piv[:, None] != 0.0), c3 * inv[:, None], 0.0)
    lv = tl.where(pm, 0.0, lv)
    tl.store(LRAW + gidx[:, None] * (M * KL) + rows[None, :] * KL + (K0 + 3), lv)
    act = tl.where(pm, 0.0, act)
    jv = K0f + 3.0
    pos_vec = tl.where(pm, jv, pos_vec)
    pr_vec = tl.where(rt[None, :] == jv, prf[:, None], pr_vec)
    tl.store(W + gidx[:, None] * (M * PN) + rows[None, :] * PN + (K0 + 0), c0)
    tl.store(W + gidx[:, None] * (M * PN) + rows[None, :] * PN + (K0 + 1), c1)
    tl.store(W + gidx[:, None] * (M * PN) + rows[None, :] * PN + (K0 + 2), c2)
    tl.store(W + gidx[:, None] * (M * PN) + rows[None, :] * PN + (K0 + 3), c3)
    tl.store(ACTIVE + baseA, act)
    tl.store(POS + baseA, pos_vec)
    tl.store(PR + baseA, pr_vec)


@triton.jit(do_not_specialize=["K0"])
def _solve_kernel(
    W,
    LRAW,
    PR,
    UWORK,
    K0,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    PN: tl.constexpr,
    KL: tl.constexpr,
    Kpad: tl.constexpr,
    BLK: tl.constexpr,
    NTOT: tl.constexpr,
):
    pid = tl.program_id(0)
    idx = pid * BLK + tl.arange(0, BLK)
    valid = idx < NTOT
    g = idx // N
    col = idx % N
    basePR = g * M
    baseW = g * M * PN
    baseL = g * M * KL
    baseU = g * Kpad * PN
    pr0 = tl.load(PR + basePR + K0 + 0, mask=valid, other=0).to(tl.int32)
    pr1 = tl.load(PR + basePR + K0 + 1, mask=valid, other=0).to(tl.int32)
    pr2 = tl.load(PR + basePR + K0 + 2, mask=valid, other=0).to(tl.int32)
    pr3 = tl.load(PR + basePR + K0 + 3, mask=valid, other=0).to(tl.int32)
    cm = valid
    w0 = tl.load(W + baseW + pr0 * PN + col, mask=cm, other=0.0)
    w1 = tl.load(W + baseW + pr1 * PN + col, mask=cm, other=0.0)
    w2 = tl.load(W + baseW + pr2 * PN + col, mask=cm, other=0.0)
    w3 = tl.load(W + baseW + pr3 * PN + col, mask=cm, other=0.0)
    l10 = tl.load(LRAW + baseL + pr1 * KL + (K0 + 0), mask=cm, other=0.0)
    l20 = tl.load(LRAW + baseL + pr2 * KL + (K0 + 0), mask=cm, other=0.0)
    l21 = tl.load(LRAW + baseL + pr2 * KL + (K0 + 1), mask=cm, other=0.0)
    l30 = tl.load(LRAW + baseL + pr3 * KL + (K0 + 0), mask=cm, other=0.0)
    l31 = tl.load(LRAW + baseL + pr3 * KL + (K0 + 1), mask=cm, other=0.0)
    l32 = tl.load(LRAW + baseL + pr3 * KL + (K0 + 2), mask=cm, other=0.0)
    u0 = w0
    u1 = w1 - l10 * u0
    u2 = w2 - l20 * u0 - l21 * u1
    u3 = w3 - l30 * u0 - l31 * u1 - l32 * u2
    tl.store(UWORK + baseU + (K0 + 0) * PN + col, u0, mask=cm)
    tl.store(UWORK + baseU + (K0 + 1) * PN + col, u1, mask=cm)
    tl.store(UWORK + baseU + (K0 + 2) * PN + col, u2, mask=cm)
    tl.store(UWORK + baseU + (K0 + 3) * PN + col, u3, mask=cm)


@triton.jit(do_not_specialize=["K0"])
def _solve1_kernel(
    W,
    LRAW,
    PR,
    UWORK,
    K0,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    PN: tl.constexpr,
    KL: tl.constexpr,
    Kpad: tl.constexpr,
):
    g = tl.program_id(0)
    cols = tl.arange(0, N)
    cm = cols < N
    baseW = g * M * PN
    baseL = g * M * KL
    baseU = g * Kpad * PN
    basePR = g * M
    pr0 = tl.load(PR + basePR + K0 + 0).to(tl.int32)
    pr1 = tl.load(PR + basePR + K0 + 1).to(tl.int32)
    pr2 = tl.load(PR + basePR + K0 + 2).to(tl.int32)
    pr3 = tl.load(PR + basePR + K0 + 3).to(tl.int32)
    w0 = tl.load(W + baseW + pr0 * PN + cols, mask=cm)
    w1 = tl.load(W + baseW + pr1 * PN + cols, mask=cm)
    w2 = tl.load(W + baseW + pr2 * PN + cols, mask=cm)
    w3 = tl.load(W + baseW + pr3 * PN + cols, mask=cm)
    l10 = tl.load(LRAW + baseL + pr1 * KL + (K0 + 0))
    l20 = tl.load(LRAW + baseL + pr2 * KL + (K0 + 0))
    l21 = tl.load(LRAW + baseL + pr2 * KL + (K0 + 1))
    l30 = tl.load(LRAW + baseL + pr3 * KL + (K0 + 0))
    l31 = tl.load(LRAW + baseL + pr3 * KL + (K0 + 1))
    l32 = tl.load(LRAW + baseL + pr3 * KL + (K0 + 2))
    u0 = w0
    u1 = w1 - l10 * u0
    u2 = w2 - l20 * u0 - l21 * u1
    u3 = w3 - l30 * u0 - l31 * u1 - l32 * u2
    tl.store(UWORK + baseU + (K0 + 0) * PN + cols, u0, mask=cm)
    tl.store(UWORK + baseU + (K0 + 1) * PN + cols, u1, mask=cm)
    tl.store(UWORK + baseU + (K0 + 2) * PN + cols, u2, mask=cm)
    tl.store(UWORK + baseU + (K0 + 3) * PN + cols, u3, mask=cm)


@triton.jit(do_not_specialize=["K0"])
def _update_kernel(
    W,
    LRAW,
    UWORK,
    ACTIVE,
    K0,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    PN: tl.constexpr,
    KL: tl.constexpr,
    Kpad: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    PADK: tl.constexpr,
    B: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_r = tl.program_id(1)
    pid_c = tl.program_id(2)
    rows = pid_r * BM + tl.arange(0, BM)
    cols = K0 + B + pid_c * BN + tl.arange(0, BN)
    lk = tl.arange(0, PADK)
    baseW = pid_b * M * PN
    baseL = pid_b * M * KL
    baseU = pid_b * Kpad * PN
    baseA = pid_b * M
    rmask = rows < M
    cmask = cols < PN
    L = tl.load(
        LRAW + baseL + rows[:, None] * KL + (K0 + lk)[None, :],
        mask=rmask[:, None] & (lk[None, :] < PADK),
    )
    U = tl.load(
        UWORK + baseU + (K0 + lk)[:, None] * PN + cols[None, :],
        mask=(lk[:, None] < PADK) & cmask[None, :],
    )
    cur = tl.load(
        W + baseW + rows[:, None] * PN + cols[None, :],
        mask=rmask[:, None] & cmask[None, :],
    )
    act = tl.load(ACTIVE + baseA + rows, mask=rmask)
    upd = tl.dot(L, U, input_precision="ieee")
    out = cur - act[:, None] * upd
    tl.store(
        W + baseW + rows[:, None] * PN + cols[None, :],
        out,
        mask=rmask[:, None] & cmask[None, :],
    )


@triton.jit
def _init_meta_kernel(ACTIVE, POS, M: tl.constexpr, BM: tl.constexpr):
    pid = tl.program_id(0)
    rows = tl.arange(0, BM)
    rm = rows < M
    tl.store(ACTIVE + pid * M + rows, tl.full((BM,), 1.0, tl.float32), mask=rm)
    tl.store(POS + pid * M + rows, tl.full((BM,), -1.0, tl.float32), mask=rm)


@triton.jit
def _init_copy_kernel(
    A, W, M: tl.constexpr, N: tl.constexpr, PN: tl.constexpr, TR: tl.constexpr
):
    pid = tl.program_id(0)
    pid_r = tl.program_id(1)
    TILE: tl.constexpr = TR * N
    flat = tl.arange(0, TILE)
    fmask = flat < TILE
    rloc = flat // N
    col = flat % N
    row = pid_r * TR + rloc
    v = tl.load(A + pid * M * N + row * N + col, mask=fmask)
    tl.store(W + pid * M * PN + row * PN + col, v, mask=fmask)


@triton.jit(do_not_specialize=["K0"])
def _panel8_kernel(
    W,
    LRAW,
    PR,
    ACTIVE,
    POS,
    K0,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    PN: tl.constexpr,
    KL: tl.constexpr,
    Kpad: tl.constexpr,
):
    pid = tl.program_id(0)
    baseW = pid * M * PN
    baseL = pid * M * KL
    baseA = pid * M
    basePR = pid * M
    rows = tl.arange(0, M)
    rt = rows.to(tl.float32)
    K0f = K0.to(tl.float32)
    act = tl.load(ACTIVE + baseA + rows)
    pos_vec = tl.load(POS + baseA + rows)
    pr_vec = tl.load(PR + basePR + rows)
    c0 = tl.load(W + baseW + rows * PN + (K0 + 0))
    c1 = tl.load(W + baseW + rows * PN + (K0 + 1))
    c2 = tl.load(W + baseW + rows * PN + (K0 + 2))
    c3 = tl.load(W + baseW + rows * PN + (K0 + 3))
    c4 = tl.load(W + baseW + rows * PN + (K0 + 4))
    c5 = tl.load(W + baseW + rows * PN + (K0 + 5))
    c6 = tl.load(W + baseW + rows * PN + (K0 + 6))
    c7 = tl.load(W + baseW + rows * PN + (K0 + 7))
    bits = tl.abs(c0).to(tl.int32, bitcast=True)
    key_i = tl.where(act > 0.5, (bits // 1024) * 1024 + (1023 - rows), -1)
    mx = tl.max(key_i, axis=0)
    prf = (1023 - (mx % 1024)).to(tl.float32)
    pm = rt == prf
    piv = tl.sum(tl.where(pm, c0, 0.0), axis=0)
    inv = 1.0 / tl.where(piv != 0.0, piv, 1.0)
    lv = tl.where(act > 0.5, tl.where(piv != 0.0, c0 * inv, 0.0), 0.0)
    lv = tl.where(pm, 0.0, lv)
    tl.store(LRAW + baseL + rows * KL + (K0 + 0), lv)
    act = tl.where(pm, 0.0, act)
    jv = K0f + 0.0
    pos_vec = tl.where(pm, jv, pos_vec)
    pr_vec = tl.where(rt == jv, prf, pr_vec)
    u1 = tl.sum(tl.where(pm, c1, 0.0), axis=0)
    c1 = c1 - lv * u1
    u2 = tl.sum(tl.where(pm, c2, 0.0), axis=0)
    c2 = c2 - lv * u2
    u3 = tl.sum(tl.where(pm, c3, 0.0), axis=0)
    c3 = c3 - lv * u3
    u4 = tl.sum(tl.where(pm, c4, 0.0), axis=0)
    c4 = c4 - lv * u4
    u5 = tl.sum(tl.where(pm, c5, 0.0), axis=0)
    c5 = c5 - lv * u5
    u6 = tl.sum(tl.where(pm, c6, 0.0), axis=0)
    c6 = c6 - lv * u6
    u7 = tl.sum(tl.where(pm, c7, 0.0), axis=0)
    c7 = c7 - lv * u7
    bits = tl.abs(c1).to(tl.int32, bitcast=True)
    key_i = tl.where(act > 0.5, (bits // 1024) * 1024 + (1023 - rows), -1)
    mx = tl.max(key_i, axis=0)
    prf = (1023 - (mx % 1024)).to(tl.float32)
    pm = rt == prf
    piv = tl.sum(tl.where(pm, c1, 0.0), axis=0)
    inv = 1.0 / tl.where(piv != 0.0, piv, 1.0)
    lv = tl.where(act > 0.5, tl.where(piv != 0.0, c1 * inv, 0.0), 0.0)
    lv = tl.where(pm, 0.0, lv)
    tl.store(LRAW + baseL + rows * KL + (K0 + 1), lv)
    act = tl.where(pm, 0.0, act)
    jv = K0f + 1.0
    pos_vec = tl.where(pm, jv, pos_vec)
    pr_vec = tl.where(rt == jv, prf, pr_vec)
    u2 = tl.sum(tl.where(pm, c2, 0.0), axis=0)
    c2 = c2 - lv * u2
    u3 = tl.sum(tl.where(pm, c3, 0.0), axis=0)
    c3 = c3 - lv * u3
    u4 = tl.sum(tl.where(pm, c4, 0.0), axis=0)
    c4 = c4 - lv * u4
    u5 = tl.sum(tl.where(pm, c5, 0.0), axis=0)
    c5 = c5 - lv * u5
    u6 = tl.sum(tl.where(pm, c6, 0.0), axis=0)
    c6 = c6 - lv * u6
    u7 = tl.sum(tl.where(pm, c7, 0.0), axis=0)
    c7 = c7 - lv * u7
    bits = tl.abs(c2).to(tl.int32, bitcast=True)
    key_i = tl.where(act > 0.5, (bits // 1024) * 1024 + (1023 - rows), -1)
    mx = tl.max(key_i, axis=0)
    prf = (1023 - (mx % 1024)).to(tl.float32)
    pm = rt == prf
    piv = tl.sum(tl.where(pm, c2, 0.0), axis=0)
    inv = 1.0 / tl.where(piv != 0.0, piv, 1.0)
    lv = tl.where(act > 0.5, tl.where(piv != 0.0, c2 * inv, 0.0), 0.0)
    lv = tl.where(pm, 0.0, lv)
    tl.store(LRAW + baseL + rows * KL + (K0 + 2), lv)
    act = tl.where(pm, 0.0, act)
    jv = K0f + 2.0
    pos_vec = tl.where(pm, jv, pos_vec)
    pr_vec = tl.where(rt == jv, prf, pr_vec)
    u3 = tl.sum(tl.where(pm, c3, 0.0), axis=0)
    c3 = c3 - lv * u3
    u4 = tl.sum(tl.where(pm, c4, 0.0), axis=0)
    c4 = c4 - lv * u4
    u5 = tl.sum(tl.where(pm, c5, 0.0), axis=0)
    c5 = c5 - lv * u5
    u6 = tl.sum(tl.where(pm, c6, 0.0), axis=0)
    c6 = c6 - lv * u6
    u7 = tl.sum(tl.where(pm, c7, 0.0), axis=0)
    c7 = c7 - lv * u7
    bits = tl.abs(c3).to(tl.int32, bitcast=True)
    key_i = tl.where(act > 0.5, (bits // 1024) * 1024 + (1023 - rows), -1)
    mx = tl.max(key_i, axis=0)
    prf = (1023 - (mx % 1024)).to(tl.float32)
    pm = rt == prf
    piv = tl.sum(tl.where(pm, c3, 0.0), axis=0)
    inv = 1.0 / tl.where(piv != 0.0, piv, 1.0)
    lv = tl.where(act > 0.5, tl.where(piv != 0.0, c3 * inv, 0.0), 0.0)
    lv = tl.where(pm, 0.0, lv)
    tl.store(LRAW + baseL + rows * KL + (K0 + 3), lv)
    act = tl.where(pm, 0.0, act)
    jv = K0f + 3.0
    pos_vec = tl.where(pm, jv, pos_vec)
    pr_vec = tl.where(rt == jv, prf, pr_vec)
    u4 = tl.sum(tl.where(pm, c4, 0.0), axis=0)
    c4 = c4 - lv * u4
    u5 = tl.sum(tl.where(pm, c5, 0.0), axis=0)
    c5 = c5 - lv * u5
    u6 = tl.sum(tl.where(pm, c6, 0.0), axis=0)
    c6 = c6 - lv * u6
    u7 = tl.sum(tl.where(pm, c7, 0.0), axis=0)
    c7 = c7 - lv * u7
    bits = tl.abs(c4).to(tl.int32, bitcast=True)
    key_i = tl.where(act > 0.5, (bits // 1024) * 1024 + (1023 - rows), -1)
    mx = tl.max(key_i, axis=0)
    prf = (1023 - (mx % 1024)).to(tl.float32)
    pm = rt == prf
    piv = tl.sum(tl.where(pm, c4, 0.0), axis=0)
    inv = 1.0 / tl.where(piv != 0.0, piv, 1.0)
    lv = tl.where(act > 0.5, tl.where(piv != 0.0, c4 * inv, 0.0), 0.0)
    lv = tl.where(pm, 0.0, lv)
    tl.store(LRAW + baseL + rows * KL + (K0 + 4), lv)
    act = tl.where(pm, 0.0, act)
    jv = K0f + 4.0
    pos_vec = tl.where(pm, jv, pos_vec)
    pr_vec = tl.where(rt == jv, prf, pr_vec)
    u5 = tl.sum(tl.where(pm, c5, 0.0), axis=0)
    c5 = c5 - lv * u5
    u6 = tl.sum(tl.where(pm, c6, 0.0), axis=0)
    c6 = c6 - lv * u6
    u7 = tl.sum(tl.where(pm, c7, 0.0), axis=0)
    c7 = c7 - lv * u7
    bits = tl.abs(c5).to(tl.int32, bitcast=True)
    key_i = tl.where(act > 0.5, (bits // 1024) * 1024 + (1023 - rows), -1)
    mx = tl.max(key_i, axis=0)
    prf = (1023 - (mx % 1024)).to(tl.float32)
    pm = rt == prf
    piv = tl.sum(tl.where(pm, c5, 0.0), axis=0)
    inv = 1.0 / tl.where(piv != 0.0, piv, 1.0)
    lv = tl.where(act > 0.5, tl.where(piv != 0.0, c5 * inv, 0.0), 0.0)
    lv = tl.where(pm, 0.0, lv)
    tl.store(LRAW + baseL + rows * KL + (K0 + 5), lv)
    act = tl.where(pm, 0.0, act)
    jv = K0f + 5.0
    pos_vec = tl.where(pm, jv, pos_vec)
    pr_vec = tl.where(rt == jv, prf, pr_vec)
    u6 = tl.sum(tl.where(pm, c6, 0.0), axis=0)
    c6 = c6 - lv * u6
    u7 = tl.sum(tl.where(pm, c7, 0.0), axis=0)
    c7 = c7 - lv * u7
    bits = tl.abs(c6).to(tl.int32, bitcast=True)
    key_i = tl.where(act > 0.5, (bits // 1024) * 1024 + (1023 - rows), -1)
    mx = tl.max(key_i, axis=0)
    prf = (1023 - (mx % 1024)).to(tl.float32)
    pm = rt == prf
    piv = tl.sum(tl.where(pm, c6, 0.0), axis=0)
    inv = 1.0 / tl.where(piv != 0.0, piv, 1.0)
    lv = tl.where(act > 0.5, tl.where(piv != 0.0, c6 * inv, 0.0), 0.0)
    lv = tl.where(pm, 0.0, lv)
    tl.store(LRAW + baseL + rows * KL + (K0 + 6), lv)
    act = tl.where(pm, 0.0, act)
    jv = K0f + 6.0
    pos_vec = tl.where(pm, jv, pos_vec)
    pr_vec = tl.where(rt == jv, prf, pr_vec)
    u7 = tl.sum(tl.where(pm, c7, 0.0), axis=0)
    c7 = c7 - lv * u7
    bits = tl.abs(c7).to(tl.int32, bitcast=True)
    key_i = tl.where(act > 0.5, (bits // 1024) * 1024 + (1023 - rows), -1)
    mx = tl.max(key_i, axis=0)
    prf = (1023 - (mx % 1024)).to(tl.float32)
    pm = rt == prf
    piv = tl.sum(tl.where(pm, c7, 0.0), axis=0)
    inv = 1.0 / tl.where(piv != 0.0, piv, 1.0)
    lv = tl.where(act > 0.5, tl.where(piv != 0.0, c7 * inv, 0.0), 0.0)
    lv = tl.where(pm, 0.0, lv)
    tl.store(LRAW + baseL + rows * KL + (K0 + 7), lv)
    act = tl.where(pm, 0.0, act)
    jv = K0f + 7.0
    pos_vec = tl.where(pm, jv, pos_vec)
    pr_vec = tl.where(rt == jv, prf, pr_vec)
    tl.store(W + baseW + rows * PN + (K0 + 0), c0)
    tl.store(W + baseW + rows * PN + (K0 + 1), c1)
    tl.store(W + baseW + rows * PN + (K0 + 2), c2)
    tl.store(W + baseW + rows * PN + (K0 + 3), c3)
    tl.store(W + baseW + rows * PN + (K0 + 4), c4)
    tl.store(W + baseW + rows * PN + (K0 + 5), c5)
    tl.store(W + baseW + rows * PN + (K0 + 6), c6)
    tl.store(W + baseW + rows * PN + (K0 + 7), c7)
    tl.store(ACTIVE + baseA + rows, act)
    tl.store(POS + baseA + rows, pos_vec)
    tl.store(PR + basePR + rows, pr_vec)


@triton.jit(do_not_specialize=["K0"])
def _panel_g8_kernel(
    W,
    LRAW,
    PR,
    ACTIVE,
    POS,
    K0,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    PN: tl.constexpr,
    KL: tl.constexpr,
    Kpad: tl.constexpr,
    G: tl.constexpr,
):
    pid = tl.program_id(0)
    gidx = pid * G + tl.arange(0, G)
    rows = tl.arange(0, M)
    rt = rows.to(tl.float32)
    K0f = K0.to(tl.float32)
    baseA = gidx[:, None] * M + rows[None, :]
    act = tl.load(ACTIVE + baseA)
    pos_vec = tl.load(POS + baseA)
    pr_vec = tl.load(PR + baseA)
    c0 = tl.load(W + gidx[:, None] * (M * PN) + rows[None, :] * PN + (K0 + 0))
    c1 = tl.load(W + gidx[:, None] * (M * PN) + rows[None, :] * PN + (K0 + 1))
    c2 = tl.load(W + gidx[:, None] * (M * PN) + rows[None, :] * PN + (K0 + 2))
    c3 = tl.load(W + gidx[:, None] * (M * PN) + rows[None, :] * PN + (K0 + 3))
    c4 = tl.load(W + gidx[:, None] * (M * PN) + rows[None, :] * PN + (K0 + 4))
    c5 = tl.load(W + gidx[:, None] * (M * PN) + rows[None, :] * PN + (K0 + 5))
    c6 = tl.load(W + gidx[:, None] * (M * PN) + rows[None, :] * PN + (K0 + 6))
    c7 = tl.load(W + gidx[:, None] * (M * PN) + rows[None, :] * PN + (K0 + 7))
    bits = tl.abs(c0).to(tl.int32, bitcast=True)
    key_i = tl.where(act > 0.5, (bits // 1024) * 1024 + (1023 - rows[None, :]), -1)
    mx = tl.max(key_i, axis=1)
    prf = (1023 - (mx % 1024)).to(tl.float32)
    pm = rt[None, :] == prf[:, None]
    piv = tl.sum(tl.where(pm, c0, 0.0), axis=1)
    inv = 1.0 / tl.where(piv != 0.0, piv, 1.0)
    lv = tl.where((act > 0.5) & (piv[:, None] != 0.0), c0 * inv[:, None], 0.0)
    lv = tl.where(pm, 0.0, lv)
    tl.store(LRAW + gidx[:, None] * (M * KL) + rows[None, :] * KL + (K0 + 0), lv)
    act = tl.where(pm, 0.0, act)
    jv = K0f + 0.0
    pos_vec = tl.where(pm, jv, pos_vec)
    pr_vec = tl.where(rt[None, :] == jv, prf[:, None], pr_vec)
    u1 = tl.sum(tl.where(pm, c1, 0.0), axis=1)
    c1 = c1 - u1[:, None] * lv
    u2 = tl.sum(tl.where(pm, c2, 0.0), axis=1)
    c2 = c2 - u2[:, None] * lv
    u3 = tl.sum(tl.where(pm, c3, 0.0), axis=1)
    c3 = c3 - u3[:, None] * lv
    u4 = tl.sum(tl.where(pm, c4, 0.0), axis=1)
    c4 = c4 - u4[:, None] * lv
    u5 = tl.sum(tl.where(pm, c5, 0.0), axis=1)
    c5 = c5 - u5[:, None] * lv
    u6 = tl.sum(tl.where(pm, c6, 0.0), axis=1)
    c6 = c6 - u6[:, None] * lv
    u7 = tl.sum(tl.where(pm, c7, 0.0), axis=1)
    c7 = c7 - u7[:, None] * lv
    bits = tl.abs(c1).to(tl.int32, bitcast=True)
    key_i = tl.where(act > 0.5, (bits // 1024) * 1024 + (1023 - rows[None, :]), -1)
    mx = tl.max(key_i, axis=1)
    prf = (1023 - (mx % 1024)).to(tl.float32)
    pm = rt[None, :] == prf[:, None]
    piv = tl.sum(tl.where(pm, c1, 0.0), axis=1)
    inv = 1.0 / tl.where(piv != 0.0, piv, 1.0)
    lv = tl.where((act > 0.5) & (piv[:, None] != 0.0), c1 * inv[:, None], 0.0)
    lv = tl.where(pm, 0.0, lv)
    tl.store(LRAW + gidx[:, None] * (M * KL) + rows[None, :] * KL + (K0 + 1), lv)
    act = tl.where(pm, 0.0, act)
    jv = K0f + 1.0
    pos_vec = tl.where(pm, jv, pos_vec)
    pr_vec = tl.where(rt[None, :] == jv, prf[:, None], pr_vec)
    u2 = tl.sum(tl.where(pm, c2, 0.0), axis=1)
    c2 = c2 - u2[:, None] * lv
    u3 = tl.sum(tl.where(pm, c3, 0.0), axis=1)
    c3 = c3 - u3[:, None] * lv
    u4 = tl.sum(tl.where(pm, c4, 0.0), axis=1)
    c4 = c4 - u4[:, None] * lv
    u5 = tl.sum(tl.where(pm, c5, 0.0), axis=1)
    c5 = c5 - u5[:, None] * lv
    u6 = tl.sum(tl.where(pm, c6, 0.0), axis=1)
    c6 = c6 - u6[:, None] * lv
    u7 = tl.sum(tl.where(pm, c7, 0.0), axis=1)
    c7 = c7 - u7[:, None] * lv
    bits = tl.abs(c2).to(tl.int32, bitcast=True)
    key_i = tl.where(act > 0.5, (bits // 1024) * 1024 + (1023 - rows[None, :]), -1)
    mx = tl.max(key_i, axis=1)
    prf = (1023 - (mx % 1024)).to(tl.float32)
    pm = rt[None, :] == prf[:, None]
    piv = tl.sum(tl.where(pm, c2, 0.0), axis=1)
    inv = 1.0 / tl.where(piv != 0.0, piv, 1.0)
    lv = tl.where((act > 0.5) & (piv[:, None] != 0.0), c2 * inv[:, None], 0.0)
    lv = tl.where(pm, 0.0, lv)
    tl.store(LRAW + gidx[:, None] * (M * KL) + rows[None, :] * KL + (K0 + 2), lv)
    act = tl.where(pm, 0.0, act)
    jv = K0f + 2.0
    pos_vec = tl.where(pm, jv, pos_vec)
    pr_vec = tl.where(rt[None, :] == jv, prf[:, None], pr_vec)
    u3 = tl.sum(tl.where(pm, c3, 0.0), axis=1)
    c3 = c3 - u3[:, None] * lv
    u4 = tl.sum(tl.where(pm, c4, 0.0), axis=1)
    c4 = c4 - u4[:, None] * lv
    u5 = tl.sum(tl.where(pm, c5, 0.0), axis=1)
    c5 = c5 - u5[:, None] * lv
    u6 = tl.sum(tl.where(pm, c6, 0.0), axis=1)
    c6 = c6 - u6[:, None] * lv
    u7 = tl.sum(tl.where(pm, c7, 0.0), axis=1)
    c7 = c7 - u7[:, None] * lv
    bits = tl.abs(c3).to(tl.int32, bitcast=True)
    key_i = tl.where(act > 0.5, (bits // 1024) * 1024 + (1023 - rows[None, :]), -1)
    mx = tl.max(key_i, axis=1)
    prf = (1023 - (mx % 1024)).to(tl.float32)
    pm = rt[None, :] == prf[:, None]
    piv = tl.sum(tl.where(pm, c3, 0.0), axis=1)
    inv = 1.0 / tl.where(piv != 0.0, piv, 1.0)
    lv = tl.where((act > 0.5) & (piv[:, None] != 0.0), c3 * inv[:, None], 0.0)
    lv = tl.where(pm, 0.0, lv)
    tl.store(LRAW + gidx[:, None] * (M * KL) + rows[None, :] * KL + (K0 + 3), lv)
    act = tl.where(pm, 0.0, act)
    jv = K0f + 3.0
    pos_vec = tl.where(pm, jv, pos_vec)
    pr_vec = tl.where(rt[None, :] == jv, prf[:, None], pr_vec)
    u4 = tl.sum(tl.where(pm, c4, 0.0), axis=1)
    c4 = c4 - u4[:, None] * lv
    u5 = tl.sum(tl.where(pm, c5, 0.0), axis=1)
    c5 = c5 - u5[:, None] * lv
    u6 = tl.sum(tl.where(pm, c6, 0.0), axis=1)
    c6 = c6 - u6[:, None] * lv
    u7 = tl.sum(tl.where(pm, c7, 0.0), axis=1)
    c7 = c7 - u7[:, None] * lv
    bits = tl.abs(c4).to(tl.int32, bitcast=True)
    key_i = tl.where(act > 0.5, (bits // 1024) * 1024 + (1023 - rows[None, :]), -1)
    mx = tl.max(key_i, axis=1)
    prf = (1023 - (mx % 1024)).to(tl.float32)
    pm = rt[None, :] == prf[:, None]
    piv = tl.sum(tl.where(pm, c4, 0.0), axis=1)
    inv = 1.0 / tl.where(piv != 0.0, piv, 1.0)
    lv = tl.where((act > 0.5) & (piv[:, None] != 0.0), c4 * inv[:, None], 0.0)
    lv = tl.where(pm, 0.0, lv)
    tl.store(LRAW + gidx[:, None] * (M * KL) + rows[None, :] * KL + (K0 + 4), lv)
    act = tl.where(pm, 0.0, act)
    jv = K0f + 4.0
    pos_vec = tl.where(pm, jv, pos_vec)
    pr_vec = tl.where(rt[None, :] == jv, prf[:, None], pr_vec)
    u5 = tl.sum(tl.where(pm, c5, 0.0), axis=1)
    c5 = c5 - u5[:, None] * lv
    u6 = tl.sum(tl.where(pm, c6, 0.0), axis=1)
    c6 = c6 - u6[:, None] * lv
    u7 = tl.sum(tl.where(pm, c7, 0.0), axis=1)
    c7 = c7 - u7[:, None] * lv
    bits = tl.abs(c5).to(tl.int32, bitcast=True)
    key_i = tl.where(act > 0.5, (bits // 1024) * 1024 + (1023 - rows[None, :]), -1)
    mx = tl.max(key_i, axis=1)
    prf = (1023 - (mx % 1024)).to(tl.float32)
    pm = rt[None, :] == prf[:, None]
    piv = tl.sum(tl.where(pm, c5, 0.0), axis=1)
    inv = 1.0 / tl.where(piv != 0.0, piv, 1.0)
    lv = tl.where((act > 0.5) & (piv[:, None] != 0.0), c5 * inv[:, None], 0.0)
    lv = tl.where(pm, 0.0, lv)
    tl.store(LRAW + gidx[:, None] * (M * KL) + rows[None, :] * KL + (K0 + 5), lv)
    act = tl.where(pm, 0.0, act)
    jv = K0f + 5.0
    pos_vec = tl.where(pm, jv, pos_vec)
    pr_vec = tl.where(rt[None, :] == jv, prf[:, None], pr_vec)
    u6 = tl.sum(tl.where(pm, c6, 0.0), axis=1)
    c6 = c6 - u6[:, None] * lv
    u7 = tl.sum(tl.where(pm, c7, 0.0), axis=1)
    c7 = c7 - u7[:, None] * lv
    bits = tl.abs(c6).to(tl.int32, bitcast=True)
    key_i = tl.where(act > 0.5, (bits // 1024) * 1024 + (1023 - rows[None, :]), -1)
    mx = tl.max(key_i, axis=1)
    prf = (1023 - (mx % 1024)).to(tl.float32)
    pm = rt[None, :] == prf[:, None]
    piv = tl.sum(tl.where(pm, c6, 0.0), axis=1)
    inv = 1.0 / tl.where(piv != 0.0, piv, 1.0)
    lv = tl.where((act > 0.5) & (piv[:, None] != 0.0), c6 * inv[:, None], 0.0)
    lv = tl.where(pm, 0.0, lv)
    tl.store(LRAW + gidx[:, None] * (M * KL) + rows[None, :] * KL + (K0 + 6), lv)
    act = tl.where(pm, 0.0, act)
    jv = K0f + 6.0
    pos_vec = tl.where(pm, jv, pos_vec)
    pr_vec = tl.where(rt[None, :] == jv, prf[:, None], pr_vec)
    u7 = tl.sum(tl.where(pm, c7, 0.0), axis=1)
    c7 = c7 - u7[:, None] * lv
    bits = tl.abs(c7).to(tl.int32, bitcast=True)
    key_i = tl.where(act > 0.5, (bits // 1024) * 1024 + (1023 - rows[None, :]), -1)
    mx = tl.max(key_i, axis=1)
    prf = (1023 - (mx % 1024)).to(tl.float32)
    pm = rt[None, :] == prf[:, None]
    piv = tl.sum(tl.where(pm, c7, 0.0), axis=1)
    inv = 1.0 / tl.where(piv != 0.0, piv, 1.0)
    lv = tl.where((act > 0.5) & (piv[:, None] != 0.0), c7 * inv[:, None], 0.0)
    lv = tl.where(pm, 0.0, lv)
    tl.store(LRAW + gidx[:, None] * (M * KL) + rows[None, :] * KL + (K0 + 7), lv)
    act = tl.where(pm, 0.0, act)
    jv = K0f + 7.0
    pos_vec = tl.where(pm, jv, pos_vec)
    pr_vec = tl.where(rt[None, :] == jv, prf[:, None], pr_vec)
    tl.store(W + gidx[:, None] * (M * PN) + rows[None, :] * PN + (K0 + 0), c0)
    tl.store(W + gidx[:, None] * (M * PN) + rows[None, :] * PN + (K0 + 1), c1)
    tl.store(W + gidx[:, None] * (M * PN) + rows[None, :] * PN + (K0 + 2), c2)
    tl.store(W + gidx[:, None] * (M * PN) + rows[None, :] * PN + (K0 + 3), c3)
    tl.store(W + gidx[:, None] * (M * PN) + rows[None, :] * PN + (K0 + 4), c4)
    tl.store(W + gidx[:, None] * (M * PN) + rows[None, :] * PN + (K0 + 5), c5)
    tl.store(W + gidx[:, None] * (M * PN) + rows[None, :] * PN + (K0 + 6), c6)
    tl.store(W + gidx[:, None] * (M * PN) + rows[None, :] * PN + (K0 + 7), c7)
    tl.store(ACTIVE + baseA, act)
    tl.store(POS + baseA, pos_vec)
    tl.store(PR + baseA, pr_vec)


@triton.jit(do_not_specialize=["K0"])
def _solve8_kernel(
    W,
    LRAW,
    PR,
    UWORK,
    K0,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    PN: tl.constexpr,
    KL: tl.constexpr,
    Kpad: tl.constexpr,
    BLK: tl.constexpr,
    NTOT: tl.constexpr,
):
    pid = tl.program_id(0)
    idx = pid * BLK + tl.arange(0, BLK)
    valid = idx < NTOT
    g = idx // N
    col = idx % N
    basePR = g * M
    baseW = g * M * PN
    baseL = g * M * KL
    baseU = g * Kpad * PN
    pr0 = tl.load(PR + basePR + K0 + 0, mask=valid, other=0).to(tl.int32)
    pr1 = tl.load(PR + basePR + K0 + 1, mask=valid, other=0).to(tl.int32)
    pr2 = tl.load(PR + basePR + K0 + 2, mask=valid, other=0).to(tl.int32)
    pr3 = tl.load(PR + basePR + K0 + 3, mask=valid, other=0).to(tl.int32)
    pr4 = tl.load(PR + basePR + K0 + 4, mask=valid, other=0).to(tl.int32)
    pr5 = tl.load(PR + basePR + K0 + 5, mask=valid, other=0).to(tl.int32)
    pr6 = tl.load(PR + basePR + K0 + 6, mask=valid, other=0).to(tl.int32)
    pr7 = tl.load(PR + basePR + K0 + 7, mask=valid, other=0).to(tl.int32)
    cm = valid
    w0 = tl.load(W + baseW + pr0 * PN + col, mask=cm, other=0.0)
    w1 = tl.load(W + baseW + pr1 * PN + col, mask=cm, other=0.0)
    l10 = tl.load(LRAW + baseL + pr1 * KL + (K0 + 0), mask=cm, other=0.0)
    w2 = tl.load(W + baseW + pr2 * PN + col, mask=cm, other=0.0)
    l20 = tl.load(LRAW + baseL + pr2 * KL + (K0 + 0), mask=cm, other=0.0)
    l21 = tl.load(LRAW + baseL + pr2 * KL + (K0 + 1), mask=cm, other=0.0)
    w3 = tl.load(W + baseW + pr3 * PN + col, mask=cm, other=0.0)
    l30 = tl.load(LRAW + baseL + pr3 * KL + (K0 + 0), mask=cm, other=0.0)
    l31 = tl.load(LRAW + baseL + pr3 * KL + (K0 + 1), mask=cm, other=0.0)
    l32 = tl.load(LRAW + baseL + pr3 * KL + (K0 + 2), mask=cm, other=0.0)
    w4 = tl.load(W + baseW + pr4 * PN + col, mask=cm, other=0.0)
    l40 = tl.load(LRAW + baseL + pr4 * KL + (K0 + 0), mask=cm, other=0.0)
    l41 = tl.load(LRAW + baseL + pr4 * KL + (K0 + 1), mask=cm, other=0.0)
    l42 = tl.load(LRAW + baseL + pr4 * KL + (K0 + 2), mask=cm, other=0.0)
    l43 = tl.load(LRAW + baseL + pr4 * KL + (K0 + 3), mask=cm, other=0.0)
    w5 = tl.load(W + baseW + pr5 * PN + col, mask=cm, other=0.0)
    l50 = tl.load(LRAW + baseL + pr5 * KL + (K0 + 0), mask=cm, other=0.0)
    l51 = tl.load(LRAW + baseL + pr5 * KL + (K0 + 1), mask=cm, other=0.0)
    l52 = tl.load(LRAW + baseL + pr5 * KL + (K0 + 2), mask=cm, other=0.0)
    l53 = tl.load(LRAW + baseL + pr5 * KL + (K0 + 3), mask=cm, other=0.0)
    l54 = tl.load(LRAW + baseL + pr5 * KL + (K0 + 4), mask=cm, other=0.0)
    w6 = tl.load(W + baseW + pr6 * PN + col, mask=cm, other=0.0)
    l60 = tl.load(LRAW + baseL + pr6 * KL + (K0 + 0), mask=cm, other=0.0)
    l61 = tl.load(LRAW + baseL + pr6 * KL + (K0 + 1), mask=cm, other=0.0)
    l62 = tl.load(LRAW + baseL + pr6 * KL + (K0 + 2), mask=cm, other=0.0)
    l63 = tl.load(LRAW + baseL + pr6 * KL + (K0 + 3), mask=cm, other=0.0)
    l64 = tl.load(LRAW + baseL + pr6 * KL + (K0 + 4), mask=cm, other=0.0)
    l65 = tl.load(LRAW + baseL + pr6 * KL + (K0 + 5), mask=cm, other=0.0)
    w7 = tl.load(W + baseW + pr7 * PN + col, mask=cm, other=0.0)
    l70 = tl.load(LRAW + baseL + pr7 * KL + (K0 + 0), mask=cm, other=0.0)
    l71 = tl.load(LRAW + baseL + pr7 * KL + (K0 + 1), mask=cm, other=0.0)
    l72 = tl.load(LRAW + baseL + pr7 * KL + (K0 + 2), mask=cm, other=0.0)
    l73 = tl.load(LRAW + baseL + pr7 * KL + (K0 + 3), mask=cm, other=0.0)
    l74 = tl.load(LRAW + baseL + pr7 * KL + (K0 + 4), mask=cm, other=0.0)
    l75 = tl.load(LRAW + baseL + pr7 * KL + (K0 + 5), mask=cm, other=0.0)
    l76 = tl.load(LRAW + baseL + pr7 * KL + (K0 + 6), mask=cm, other=0.0)
    u0 = w0
    u1 = w1 - l10 * u0
    u2 = w2 - l20 * u0 - l21 * u1
    u3 = w3 - l30 * u0 - l31 * u1 - l32 * u2
    u4 = w4 - l40 * u0 - l41 * u1 - l42 * u2 - l43 * u3
    u5 = w5 - l50 * u0 - l51 * u1 - l52 * u2 - l53 * u3 - l54 * u4
    u6 = w6 - l60 * u0 - l61 * u1 - l62 * u2 - l63 * u3 - l64 * u4 - l65 * u5
    u7 = w7 - l70 * u0 - l71 * u1 - l72 * u2 - l73 * u3 - l74 * u4 - l75 * u5 - l76 * u6
    tl.store(UWORK + baseU + (K0 + 0) * PN + col, u0, mask=cm)
    tl.store(UWORK + baseU + (K0 + 1) * PN + col, u1, mask=cm)
    tl.store(UWORK + baseU + (K0 + 2) * PN + col, u2, mask=cm)
    tl.store(UWORK + baseU + (K0 + 3) * PN + col, u3, mask=cm)
    tl.store(UWORK + baseU + (K0 + 4) * PN + col, u4, mask=cm)
    tl.store(UWORK + baseU + (K0 + 5) * PN + col, u5, mask=cm)
    tl.store(UWORK + baseU + (K0 + 6) * PN + col, u6, mask=cm)
    tl.store(UWORK + baseU + (K0 + 7) * PN + col, u7, mask=cm)


@triton.jit(do_not_specialize=["K0"])
def _solve1_8_kernel(
    W,
    LRAW,
    PR,
    UWORK,
    K0,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    PN: tl.constexpr,
    KL: tl.constexpr,
    Kpad: tl.constexpr,
):
    g = tl.program_id(0)
    cols = tl.arange(0, N)
    cm = cols < N
    baseW = g * M * PN
    baseL = g * M * KL
    baseU = g * Kpad * PN
    basePR = g * M
    pr0 = tl.load(PR + basePR + K0 + 0).to(tl.int32)
    pr1 = tl.load(PR + basePR + K0 + 1).to(tl.int32)
    pr2 = tl.load(PR + basePR + K0 + 2).to(tl.int32)
    pr3 = tl.load(PR + basePR + K0 + 3).to(tl.int32)
    pr4 = tl.load(PR + basePR + K0 + 4).to(tl.int32)
    pr5 = tl.load(PR + basePR + K0 + 5).to(tl.int32)
    pr6 = tl.load(PR + basePR + K0 + 6).to(tl.int32)
    pr7 = tl.load(PR + basePR + K0 + 7).to(tl.int32)
    w0 = tl.load(W + baseW + pr0 * PN + cols, mask=cm)
    w1 = tl.load(W + baseW + pr1 * PN + cols, mask=cm)
    l10 = tl.load(LRAW + baseL + pr1 * KL + (K0 + 0))
    w2 = tl.load(W + baseW + pr2 * PN + cols, mask=cm)
    l20 = tl.load(LRAW + baseL + pr2 * KL + (K0 + 0))
    l21 = tl.load(LRAW + baseL + pr2 * KL + (K0 + 1))
    w3 = tl.load(W + baseW + pr3 * PN + cols, mask=cm)
    l30 = tl.load(LRAW + baseL + pr3 * KL + (K0 + 0))
    l31 = tl.load(LRAW + baseL + pr3 * KL + (K0 + 1))
    l32 = tl.load(LRAW + baseL + pr3 * KL + (K0 + 2))
    w4 = tl.load(W + baseW + pr4 * PN + cols, mask=cm)
    l40 = tl.load(LRAW + baseL + pr4 * KL + (K0 + 0))
    l41 = tl.load(LRAW + baseL + pr4 * KL + (K0 + 1))
    l42 = tl.load(LRAW + baseL + pr4 * KL + (K0 + 2))
    l43 = tl.load(LRAW + baseL + pr4 * KL + (K0 + 3))
    w5 = tl.load(W + baseW + pr5 * PN + cols, mask=cm)
    l50 = tl.load(LRAW + baseL + pr5 * KL + (K0 + 0))
    l51 = tl.load(LRAW + baseL + pr5 * KL + (K0 + 1))
    l52 = tl.load(LRAW + baseL + pr5 * KL + (K0 + 2))
    l53 = tl.load(LRAW + baseL + pr5 * KL + (K0 + 3))
    l54 = tl.load(LRAW + baseL + pr5 * KL + (K0 + 4))
    w6 = tl.load(W + baseW + pr6 * PN + cols, mask=cm)
    l60 = tl.load(LRAW + baseL + pr6 * KL + (K0 + 0))
    l61 = tl.load(LRAW + baseL + pr6 * KL + (K0 + 1))
    l62 = tl.load(LRAW + baseL + pr6 * KL + (K0 + 2))
    l63 = tl.load(LRAW + baseL + pr6 * KL + (K0 + 3))
    l64 = tl.load(LRAW + baseL + pr6 * KL + (K0 + 4))
    l65 = tl.load(LRAW + baseL + pr6 * KL + (K0 + 5))
    w7 = tl.load(W + baseW + pr7 * PN + cols, mask=cm)
    l70 = tl.load(LRAW + baseL + pr7 * KL + (K0 + 0))
    l71 = tl.load(LRAW + baseL + pr7 * KL + (K0 + 1))
    l72 = tl.load(LRAW + baseL + pr7 * KL + (K0 + 2))
    l73 = tl.load(LRAW + baseL + pr7 * KL + (K0 + 3))
    l74 = tl.load(LRAW + baseL + pr7 * KL + (K0 + 4))
    l75 = tl.load(LRAW + baseL + pr7 * KL + (K0 + 5))
    l76 = tl.load(LRAW + baseL + pr7 * KL + (K0 + 6))
    u0 = w0
    u1 = w1 - l10 * u0
    u2 = w2 - l20 * u0 - l21 * u1
    u3 = w3 - l30 * u0 - l31 * u1 - l32 * u2
    u4 = w4 - l40 * u0 - l41 * u1 - l42 * u2 - l43 * u3
    u5 = w5 - l50 * u0 - l51 * u1 - l52 * u2 - l53 * u3 - l54 * u4
    u6 = w6 - l60 * u0 - l61 * u1 - l62 * u2 - l63 * u3 - l64 * u4 - l65 * u5
    u7 = w7 - l70 * u0 - l71 * u1 - l72 * u2 - l73 * u3 - l74 * u4 - l75 * u5 - l76 * u6
    tl.store(UWORK + baseU + (K0 + 0) * PN + cols, u0, mask=cm)
    tl.store(UWORK + baseU + (K0 + 1) * PN + cols, u1, mask=cm)
    tl.store(UWORK + baseU + (K0 + 2) * PN + cols, u2, mask=cm)
    tl.store(UWORK + baseU + (K0 + 3) * PN + cols, u3, mask=cm)
    tl.store(UWORK + baseU + (K0 + 4) * PN + cols, u4, mask=cm)
    tl.store(UWORK + baseU + (K0 + 5) * PN + cols, u5, mask=cm)
    tl.store(UWORK + baseU + (K0 + 6) * PN + cols, u6, mask=cm)
    tl.store(UWORK + baseU + (K0 + 7) * PN + cols, u7, mask=cm)


@triton.jit
def _unpack_l_kernel(
    LRAW,
    L,
    PR,
    M: tl.constexpr,
    K: tl.constexpr,
    KL: tl.constexpr,
    BLK: tl.constexpr,
    NTOT: tl.constexpr,
):
    pid = tl.program_id(0)
    pid_b = tl.program_id(1)
    idx = pid_b * BLK + tl.arange(0, BLK)
    p = idx // K
    col = idx % K
    valid = idx < NTOT
    src = tl.load(PR + pid * M + p, mask=valid, other=0).to(tl.int32)
    lv = tl.load(LRAW + pid * M * KL + src * KL + col, mask=valid, other=0.0)
    lv = tl.where(col == p, 1.0, lv)
    tl.store(L + pid * M * K + idx, lv, mask=valid)


@triton.jit
def _unpack_l_row_kernel(
    LRAW, L, POS2, M: tl.constexpr, K: tl.constexpr, KL: tl.constexpr
):
    pid = tl.program_id(0)
    r = tl.program_id(1)
    cols = tl.arange(0, K)
    cm = cols < K
    pos = tl.load(POS2 + pid * M + r)
    lv = tl.load(LRAW + pid * M * KL + r * KL + cols, mask=cm)
    pf = pos.to(tl.float32)
    lv = tl.where(cols.to(tl.float32) == pf, 1.0, lv)
    tl.store(L + pid * M * K + pos.to(tl.int32) * K + cols, lv, mask=cm)


@triton.jit
def _unpack_u_kernel(
    W,
    UWORK,
    U,
    PR,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    PN: tl.constexpr,
    Kpad: tl.constexpr,
    PE: tl.constexpr,
    BLK: tl.constexpr,
    NTOT: tl.constexpr,
):
    pid = tl.program_id(0)
    pid_b = tl.program_id(1)
    idx = pid_b * BLK + tl.arange(0, BLK)
    j = idx // N
    col = idx % N
    valid = idx < NTOT
    pr = tl.load(PR + pid * M + j, mask=valid, other=0).to(tl.int32)
    wpanel = tl.load(W + pid * M * PN + pr * PN + col, mask=valid, other=0.0)
    wtail = tl.load(UWORK + pid * Kpad * PN + j * PN + col, mask=valid, other=0.0)
    pe = ((j // PE) + 1) * PE
    w = tl.where(col < pe, wpanel, wtail)
    uv = tl.where(col >= j, w, 0.0)
    tl.store(U + pid * K * N + idx, uv, mask=valid)


@triton.jit
def _scan_init_kernel(POS, F, M: tl.constexpr):
    pid = tl.program_id(0)
    rows = tl.arange(0, M)
    rm = rows < M
    pos = tl.load(POS + pid * M + rows, mask=rm)
    tl.store(F + pid * M + rows, tl.where(pos < 0.0, 1.0, 0.0), mask=rm)


@triton.jit
def _scan_step_kernel(F, F2, M: tl.constexpr, SHIFT: tl.constexpr):
    pid = tl.program_id(0)
    rows = tl.arange(0, M)
    rm = rows < M
    v = tl.load(F + pid * M + rows, mask=rm)
    src = tl.where(rows >= SHIFT, rows - SHIFT, 0)
    p = tl.load(F + pid * M + src, mask=rm)
    p = tl.where(rows >= SHIFT, p, 0.0)
    tl.store(F2 + pid * M + rows, v + p, mask=rm)


@triton.jit
def _scan_fin_kernel(POS, POS2, F, M: tl.constexpr, K: tl.constexpr):
    pid = tl.program_id(0)
    rows = tl.arange(0, M)
    rm = rows < M
    pos = tl.load(POS + pid * M + rows, mask=rm)
    f = tl.load(F + pid * M + rows, mask=rm)
    newp = tl.where(pos < 0.0, K + (f - 1.0), pos)
    tl.store(POS2 + pid * M + rows, newp, mask=rm)


@triton.jit
def _p_direct_kernel(P, POS2, M: tl.constexpr, BLK: tl.constexpr, NTOT: tl.constexpr):
    pid = tl.program_id(0)
    pid_b = tl.program_id(1)
    idx = pid_b * BLK + tl.arange(0, BLK)
    row = idx // M
    col = idx % M
    valid = idx < NTOT
    pos = tl.load(POS2 + pid * M + row, mask=valid, other=0).to(tl.int32)
    v = tl.where(col == pos, 1.0, 0.0)
    tl.store(P + pid * M * M + idx, v, mask=valid)


_RUNNERS = {}
_RUNNER_LIMIT = 2048


def _pick_tr(dim_total, dim_other, cap=4096):
    TR = min(dim_total, max(1, cap // dim_other))
    while TR > 1 and (dim_total % TR or (TR & (TR - 1))):
        TR -= 1
    if dim_total % TR:
        TR = 1
    return TR


def _np2(v):
    x = 1
    while x < v:
        x *= 2
    return x


def _tensor_sig(args):
    return tuple(
        (a.dtype, a.device.index, a.data_ptr() % 16 == 0)
        for a in args
        if isinstance(a, torch.Tensor)
    )


def _scalar_sig(args):
    return tuple(type(a).__name__ for a in args if not isinstance(a, torch.Tensor))


def _get_runner(fn, sample_args, ckw, num_warps):
    tsig = _tensor_sig(sample_args)
    if not all(s[2] for s in tsig):
        return None
    key = (
        id(fn),
        num_warps,
        _scalar_sig(sample_args),
        tsig,
        tuple(sorted(ckw.items())),
    )
    ent = _RUNNERS.get(key)
    if ent is not None:
        return ent
    try:
        g = (1, 1, 1)
        jf = getattr(fn, "jit_function", fn)
        compiled = jf.warmup(*sample_args, grid=g, num_warps=num_warps, **ckw)
        ent = (compiled.run, compiled.function, compiled.packed_metadata)
    except Exception:
        ent = False
    if len(_RUNNERS) >= _RUNNER_LIMIT:
        _RUNNERS.clear()
    _RUNNERS[key] = ent
    return ent


def _fast_lu_supported(input, pivot):
    if not pivot or input.dtype != torch.float32 or input.dim() < 2:
        return False
    m, n = input.shape[-2], input.shape[-1]
    # XPU miscompiles kernels whose vector width is below 16 lanes, so tiny
    # matrices keep the generic per-column path (they are fast there anyway).
    if m < 16 or n < 16:
        return False
    # The panel pivot key packs the row index into the low 10 bits, so rows
    # beyond 1024 cannot be decoded; use the generic per-column fallback.
    if m > 1024:
        return False
    k = min(m, n)
    if k < _B4:
        return False
    # The 1-D kernels use tl.arange(0, M/N/K/BLK), which requires power-of-two
    # extents and makes every mask in the kernels all-true (XPU drops partial
    # predicates on some stores).
    for v in (m, n):
        if v & (v - 1):
            return False
    batch = input.numel() // (m * n)
    if batch <= 0 or (batch & (batch - 1)):
        return False
    return True


def _linalg_lu_fast(x, P, L, U):
    *bdims, m, n = x.shape
    k = min(m, n)
    # Keep the device-verified 4-column panel panel design active; the wider
    # 8-column kernels below are an unverified optimization draft.
    B = _B4
    batch = 1
    for d in bdims:
        batch *= d
    dev = x.device
    dtype = x.dtype
    BMu = 64 if m >= 64 else m
    BNu = 128 if n >= 128 else (64 if n >= 64 else n)
    # Row strides only need one extra BN tile (the update kernel writes up to
    # BN-1 columns past the trailing edge) and one 16-column dot padding block.
    PN = n + BNu
    KL = k + 16
    Kpad = k + 16
    PADK = 16
    W = torch.empty((batch, m, PN), device=dev, dtype=dtype)
    LRAW = torch.zeros((batch, m, KL), device=dev, dtype=dtype)
    UWORK = torch.zeros((batch, Kpad, PN), device=dev, dtype=dtype)
    PR = torch.zeros((batch, m), device=dev, dtype=dtype)
    ACTIVE = torch.empty((batch, m), device=dev, dtype=dtype)
    POS = torch.empty((batch, m), device=dev, dtype=dtype)
    stream = triton_driver.active.get_current_stream(torch.cuda.current_device())

    def go(fn, ent, grid, args, ckw):
        gx, gy, gz = (tuple(grid) + (1, 1, 1))[:3]
        if ent:
            ent[0](gx, gy, gz, stream, ent[1], ent[2], None, None, None, *args)
        else:
            fn[grid](*args, num_warps=4, **ckw)

    ent = _get_runner(_init_meta_kernel, [ACTIVE, POS], dict(M=m, BM=m), 4)
    go(_init_meta_kernel, ent, (batch,), [ACTIVE, POS], dict(M=m, BM=m))
    TRi = _pick_tr(m, n)
    ckw = dict(M=m, N=n, PN=PN, TR=TRi)
    ent = _get_runner(_init_copy_kernel, [x, W], ckw, 4)
    go(_init_copy_kernel, ent, (batch, m // TRi), [x, W], ckw)
    use_pg = batch > 1 and m == 16
    if B == _B8:
        if use_pg:
            G = 1
            while G * 2 <= batch and G * 2 <= 16:
                G *= 2
            if batch % G:
                G = 1
            ckw = dict(M=m, N=n, K=k, PN=PN, KL=KL, Kpad=Kpad, G=G)
            panel_ent = _get_runner(
                _panel_g8_kernel, [W, LRAW, PR, ACTIVE, POS, 0], ckw, 4
            )
            panel_fn = _panel_g8_kernel
            panel_grid = (batch // G,)
        else:
            ckw = dict(M=m, N=n, K=k, PN=PN, KL=KL, Kpad=Kpad)
            panel_ent = _get_runner(
                _panel8_kernel, [W, LRAW, PR, ACTIVE, POS, 0], ckw, 4
            )
            panel_fn = _panel8_kernel
            panel_grid = (batch,)
        if batch == 1:
            solve_fn = _solve1_8_kernel
            solve_ckw = dict(M=m, N=n, K=k, PN=PN, KL=KL, Kpad=Kpad)
            solve_ent = _get_runner(
                _solve1_8_kernel, [W, LRAW, PR, UWORK, 0], solve_ckw, 4
            )
            solve_grid = (1,)
        else:
            solve_fn = _solve8_kernel
            ntot_s = batch * n
            blk_s = min(512, _np2(ntot_s))
            solve_ckw = dict(
                M=m,
                N=n,
                K=k,
                PN=PN,
                KL=KL,
                Kpad=Kpad,
                BLK=blk_s,
                NTOT=ntot_s,
            )
            solve_ent = _get_runner(
                _solve8_kernel, [W, LRAW, PR, UWORK, 0], solve_ckw, 4
            )
            solve_grid = ((ntot_s + blk_s - 1) // blk_s,)
    else:
        if use_pg:
            G = 1
            while G * 2 <= batch and G * 2 <= 16:
                G *= 2
            if batch % G:
                G = 1
            ckw = dict(M=m, N=n, K=k, PN=PN, KL=KL, Kpad=Kpad, G=G)
            panel_ent = _get_runner(
                _panel_g_kernel, [W, LRAW, PR, ACTIVE, POS, 0], ckw, 4
            )
            panel_fn = _panel_g_kernel
            panel_grid = (batch // G,)
        else:
            ckw = dict(M=m, N=n, K=k, PN=PN, KL=KL, Kpad=Kpad, BM=m)
            panel_ent = _get_runner(
                _panel_kernel, [W, LRAW, PR, ACTIVE, POS, 0], ckw, 4
            )
            panel_fn = _panel_kernel
            panel_grid = (batch,)
        if batch == 1:
            solve_fn = _solve1_kernel
            solve_ckw = dict(M=m, N=n, K=k, PN=PN, KL=KL, Kpad=Kpad)
            solve_ent = _get_runner(
                _solve1_kernel, [W, LRAW, PR, UWORK, 0], solve_ckw, 4
            )
            solve_grid = (1,)
        else:
            solve_fn = _solve_kernel
            ntot_s = batch * n
            blk_s = min(512, _np2(ntot_s))
            solve_ckw = dict(
                M=m,
                N=n,
                K=k,
                PN=PN,
                KL=KL,
                Kpad=Kpad,
                BLK=blk_s,
                NTOT=ntot_s,
            )
            solve_ent = _get_runner(
                _solve_kernel, [W, LRAW, PR, UWORK, 0], solve_ckw, 4
            )
            solve_grid = ((ntot_s + blk_s - 1) // blk_s,)
    upd_ckw = dict(
        M=m, N=n, K=k, PN=PN, KL=KL, Kpad=Kpad, BM=BMu, BN=BNu, PADK=PADK, B=B
    )
    upd_ent = _get_runner(_update_kernel, [W, LRAW, UWORK, ACTIVE, 0], upd_ckw, 4)
    for k0 in range(0, k, B):
        go(panel_fn, panel_ent, panel_grid, [W, LRAW, PR, ACTIVE, POS, k0], ckw)
        trail = k0 + B
        if trail < n:
            go(
                solve_fn,
                solve_ent,
                solve_grid,
                [W, LRAW, PR, UWORK, k0],
                solve_ckw,
            )
            if m > trail:
                nblk_u = (n - trail + BNu - 1) // BNu
                go(
                    _update_kernel,
                    upd_ent,
                    (batch, m // BMu, nblk_u),
                    [W, LRAW, UWORK, ACTIVE, k0],
                    upd_ckw,
                )
    if m > k:
        POS2 = torch.empty_like(POS)
        F1 = torch.empty((batch, m), device=dev, dtype=dtype)
        F2 = torch.empty((batch, m), device=dev, dtype=dtype)
        sc_ckw = dict(M=m)
        sc_ent = _get_runner(_scan_init_kernel, [POS, F1], sc_ckw, 4)
        go(_scan_init_kernel, sc_ent, (batch,), [POS, F1], sc_ckw)
        shift = 1
        while shift < m:
            fc = dict(M=m, SHIFT=shift)
            ent_s = _get_runner(_scan_step_kernel, [F1, F2], fc, 4)
            go(_scan_step_kernel, ent_s, (batch,), [F1, F2], fc)
            F1, F2 = F2, F1
            shift *= 2
        fin_ckw = dict(M=m, K=k)
        fin_ent = _get_runner(_scan_fin_kernel, [POS, POS2, F1], fin_ckw, 4)
        go(_scan_fin_kernel, fin_ent, (batch,), [POS, POS2, F1], fin_ckw)
    else:
        POS2 = POS
    if m > k:
        ul_ckw = dict(M=m, K=k, KL=KL)
        ul_ent = _get_runner(_unpack_l_row_kernel, [LRAW, L, POS2], ul_ckw, 4)
        go(_unpack_l_row_kernel, ul_ent, (batch, m), [LRAW, L, POS2], ul_ckw)
    else:
        ntot_l = m * k
        blk_l = min(8192, _np2(ntot_l))
        ul_ckw = dict(M=m, K=k, KL=KL, BLK=blk_l, NTOT=ntot_l)
        ul_ent = _get_runner(_unpack_l_kernel, [LRAW, L, PR], ul_ckw, 4)
        go(
            _unpack_l_kernel,
            ul_ent,
            (batch, (ntot_l + blk_l - 1) // blk_l),
            [LRAW, L, PR],
            ul_ckw,
        )
    ntot_u = k * n
    blk_u = min(8192, _np2(ntot_u))
    uu_ckw = dict(M=m, N=n, K=k, PN=PN, Kpad=Kpad, PE=B, BLK=blk_u, NTOT=ntot_u)
    uu_ent = _get_runner(_unpack_u_kernel, [W, UWORK, U, PR], uu_ckw, 4)
    go(
        _unpack_u_kernel,
        uu_ent,
        (batch, (ntot_u + blk_u - 1) // blk_u),
        [W, UWORK, U, PR],
        uu_ckw,
    )
    ntot_p = m * m
    blk_p = min(8192, _np2(ntot_p))
    p_ckw = dict(M=m, BLK=blk_p, NTOT=ntot_p)
    p_ent = _get_runner(_p_direct_kernel, [P, POS2], p_ckw, 4)
    go(
        _p_direct_kernel,
        p_ent,
        (batch, (ntot_p + blk_p - 1) // blk_p),
        [P, POS2],
        p_ckw,
    )


def _resolve_linalg_lu_out_args(P, L, U, out):
    if out is not None:
        if P is not None or L is not None or U is not None:
            raise TypeError("linalg_lu(): out and P/L/U cannot both be set")
        if len(out) != 3:
            raise TypeError(
                "linalg_lu(): out must be a tuple of 3 tensors, " f"got {len(out)}"
            )
        return out
    if P is None or L is None or U is None:
        raise TypeError("linalg_lu(): P, L and U must all be provided for out variant")
    return P, L, U


def linalg_lu(input, *, pivot=True):
    logger.debug("GEMS_KUNLUNXIN LINALG_LU")
    _check_linalg_lu_factor(input, pivot)
    if _fast_lu_supported(input, pivot):
        x = input.contiguous()
        *bdims, m, n = x.shape
        k = min(m, n)
        P = torch.empty((*bdims, m, m), device=x.device, dtype=x.dtype)
        L = torch.empty((*bdims, m, k), device=x.device, dtype=x.dtype)
        U = torch.empty((*bdims, k, n), device=x.device, dtype=x.dtype)
        with torch_device_fn.device(input.device):
            _linalg_lu_fast(x, P, L, U)
        return LinalgLUResult(P, L, U)
    with torch_device_fn.device(input.device):
        lu, pivots = _linalg_lu_factor(input, pivot)
        P, L, U = lu_unpack(lu, pivots, unpack_data=True, unpack_pivots=pivot)
    return LinalgLUResult(P, L, U)


def linalg_lu_out(input, *, pivot=True, P=None, L=None, U=None, out=None):
    logger.debug("GEMS_KUNLUNXIN LINALG_LU.OUT")
    _check_linalg_lu_factor(input, pivot)
    p_out, l_out, u_out = _resolve_linalg_lu_out_args(P, L, U, out)
    if _fast_lu_supported(input, pivot):
        x = input.contiguous()
        *bdims, m, n = x.shape
        k = min(m, n)
        p_shape = (*bdims, m, m)
        l_shape = (*bdims, m, k)
        u_shape = (*bdims, k, n)
        direct = (
            p_out.device == x.device
            and l_out.device == x.device
            and u_out.device == x.device
            and p_out.dtype == x.dtype
            and l_out.dtype == x.dtype
            and u_out.dtype == x.dtype
            and tuple(p_out.shape) == p_shape
            and tuple(l_out.shape) == l_shape
            and tuple(u_out.shape) == u_shape
            and p_out.is_contiguous()
            and l_out.is_contiguous()
            and u_out.is_contiguous()
        )
        with torch_device_fn.device(input.device):
            if direct:
                _linalg_lu_fast(x, p_out, l_out, u_out)
            else:
                P_res = torch.empty(p_shape, device=x.device, dtype=x.dtype)
                L_res = torch.empty(l_shape, device=x.device, dtype=x.dtype)
                U_res = torch.empty(u_shape, device=x.device, dtype=x.dtype)
                _linalg_lu_fast(x, P_res, L_res, U_res)
        if not direct:
            if p_out.numel() != P_res.numel():
                p_out.resize_(P_res.shape)
            copy_(p_out, P_res)
            if l_out.shape != L_res.shape:
                l_out.resize_(L_res.shape)
            copy_(l_out, L_res)
            if u_out.shape != U_res.shape:
                u_out.resize_(U_res.shape)
            copy_(u_out, U_res)
        return LinalgLUResult(p_out, l_out, u_out)
    with torch_device_fn.device(input.device):
        lu, pivots = _linalg_lu_factor(input, pivot)
        P_res, L_res, U_res = lu_unpack(
            lu, pivots, unpack_data=True, unpack_pivots=pivot
        )

    if P_res.numel() > 0:
        if p_out.numel() != P_res.numel():
            p_out.resize_(P_res.shape)
        copy_(p_out, P_res)
    else:
        p_out.resize_((0,))
    if l_out.shape != L_res.shape:
        l_out.resize_(L_res.shape)
    copy_(l_out, L_res)
    if u_out.shape != U_res.shape:
        u_out.resize_(U_res.shape)
    copy_(u_out, U_res)
    return LinalgLUResult(p_out, l_out, u_out)
