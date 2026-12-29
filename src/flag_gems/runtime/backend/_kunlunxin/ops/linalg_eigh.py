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

"""XPU override for ``torch.linalg.eigh`` / ``aten::_linalg_eigh``.

The generic round-robin Jacobi kernels combine the vector row mask with a
scalar validity predicate (``(rows < N) & valid``).  On this XPU Triton
backend that scalar refinement of the mask is miscompiled: masked stores
ignore the predicate for replicated / tail lanes and write past the end of
the WORK and V buffers (corrupting the adjacent CS buffer), and small masks
store duplicated lanes.  Generic ``tl.load(..., mask=...)`` also issues tail
addresses on XPU.

This override implements a one-sided Jacobi eigensolver that keeps every
reduction on a directly loaded 1-D vector of a power-of-two padded length:

* ``n == 2``: closed-form 2x2 kernel (UPLO-aware, one launch).
* ``n in {4, 8}``: generated register-resident cyclic one-sided Jacobi kernel
  (one program per batch element, one launch).
* otherwise: blocked one-sided Jacobi over a power-of-two padded matrix.  For
  ``pad <= 64`` each round runs block pairs in parallel (B=4 blocks, round
  robin schedule, one launch per round); for ``pad == 128`` a single program
  per matrix walks the flattened pair list (compiles quickly, no 128-lane
  unrolled block code).  Eigenvalues are recovered from ``W . V`` and sorted
  with a rank kernel; complex inputs are embedded in a real symmetric matrix
  and mapped back by a pick kernel.
"""

import linecache
import logging

import torch
import triton
import triton.language as tl

from flag_gems.ops.linalg_eigh import _eigh_backward_launch
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Small closed-form 2x2 kernel
# ---------------------------------------------------------------------------


@triton.jit
def _eigh_2x2_uplo_kernel(A, W, V, UPPER: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * 4
    a = tl.load(A + base + 0).to(tl.float32)
    b = tl.load(A + base + 3).to(tl.float32)
    if UPPER:
        d = tl.load(A + base + 1).to(tl.float32)
    else:
        d = tl.load(A + base + 2).to(tl.float32)
    tau = (b - a) / (2.0 * d)
    sign_tau = tl.where(tau >= 0.0, 1.0, -1.0)
    t = sign_tau / (tl.abs(tau) + tl.sqrt(tau * tau + 1.0))
    c = 1.0 / tl.sqrt(1.0 + t * t)
    s = t * c
    has_d = tl.abs(d) > 0.0
    c = tl.where(has_d, c, 1.0)
    s = tl.where(has_d, s, 0.0)
    ev0 = c * c * a - 2.0 * c * s * d + s * s * b
    ev1 = s * s * a + 2.0 * c * s * d + c * c * b
    swap = ev0 > ev1
    w_min = tl.where(swap, ev1, ev0)
    w_max = tl.where(swap, ev0, ev1)
    v00 = tl.where(swap, s, c)
    v10 = tl.where(swap, c, -s)
    v01 = tl.where(swap, c, s)
    v11 = tl.where(swap, -s, c)
    tl.store(W + pid * 2 + 0, w_min)
    tl.store(W + pid * 2 + 1, w_max)
    tl.store(V + pid * 4 + 0, v00)
    tl.store(V + pid * 4 + 1, v01)
    tl.store(V + pid * 4 + 2, v10)
    tl.store(V + pid * 4 + 3, v11)


# ---------------------------------------------------------------------------
# Generated register-resident one-sided Jacobi (n in {4, 8})
# ---------------------------------------------------------------------------

_REG_SWEEPS = {4: 5, 8: 5}
_EIGH_REG_KERNELS = {}


def _eigh_reg_source(n, sweeps, upper):
    lines = []
    e = lines.append
    e("import triton")
    e("import triton.language as tl")
    e("")
    e("@triton.jit")
    e("def _eigh_reg_kernel(A_ptr, W_out, V_out, N: tl.constexpr, PAD: tl.constexpr):")
    e("    pid = tl.program_id(0)")
    e("    base = pid * N * N")
    e("    rs = tl.arange(0, PAD)")
    e("    vs = tl.arange(0, PAD)")
    for j in range(n):
        e(f"    col{j} = tl.load(A_ptr + base + rs * N + {j})")
        e(f"    row{j} = tl.load(A_ptr + base + {j} * N + rs)")
        cond = f"(rs <= {j})" if upper else f"(rs >= {j})"
        e(f"    w{j} = tl.where({cond}, col{j}, row{j})")
        e(f"    v{j} = tl.where(vs == {j}, 1.0, 0.0)")
    e(f"    for _sweep in tl.range(0, {sweeps}):")
    for p in range(n):
        for q in range(p + 1, n):
            e(f"        _a = tl.sum(v{p} * w{p})")
            e(f"        _b = tl.sum(v{q} * w{q})")
            e(f"        _d = tl.sum(v{p} * w{q})")
            e("        scale = tl.maximum(tl.abs(_a), tl.abs(_b)) + 1.0e-30")
            e("        rot = tl.abs(_d) > 1.0e-10 * scale")
            e("        tau = (_b - _a) / (2.0 * _d + 1.0e-30)")
            e("        sign_tau = tl.where(tau >= 0.0, 1.0, -1.0)")
            e("        t = sign_tau / (tl.abs(tau) + tl.sqrt(tau * tau + 1.0))")
            e("        c = 1.0 / tl.sqrt(1.0 + t * t)")
            e("        s = t * c")
            e("        c = tl.where(rot, c, 1.0)")
            e("        s = tl.where(rot, s, 0.0)")
            for pref in ("w", "v"):
                e(f"        _p = {pref}{p}")
                e(f"        _q = {pref}{q}")
                e(f"        {pref}{p} = c * _p - s * _q")
                e(f"        {pref}{q} = s * _p + c * _q")
    for j in range(n):
        e(f"    lam{j} = tl.sum(w{j} * v{j})")
    for j in range(n):
        e(f"    rank{j} = tl.full((), 0, dtype=tl.int32)")
        for k in range(n):
            if k == j:
                continue
            e(
                f"    rank{j} += ((lam{k} < lam{j}) | "
                f"((lam{k} == lam{j}) & ({k} < {j}))).to(tl.int32)"
            )
    e("    wvec = tl.zeros([PAD], dtype=tl.float32)")
    for j in range(n):
        e(f"    wvec = tl.where(vs == rank{j}, lam{j}, wvec)")
    e("    tl.store(W_out + pid * N + vs, wvec, mask=vs < N)")
    for j in range(n):
        e(
            f"    tl.store(V_out + pid * N * N + rank{j} * N + vs, "
            f"v{j}, mask=vs < N)"
        )
    return "\n".join(lines) + "\n"


def _get_reg_kernel(n, upper):
    sweeps = _REG_SWEEPS[n]
    key = (n, sweeps, upper)
    kern = _EIGH_REG_KERNELS.get(key)
    if kern is None:
        src = _eigh_reg_source(n, sweeps, upper)
        name = f"<eigh_reg_{n}_{sweeps}_{int(upper)}>"
        linecache.cache[name] = (len(src), None, src.splitlines(True), name)
        ns = {}
        exec(compile(src, name, "exec"), ns)
        kern = ns["_eigh_reg_kernel"]
        _EIGH_REG_KERNELS[key] = kern
    return kern


# ---------------------------------------------------------------------------
# Blocked one-sided Jacobi kernels (pad <= 64, B = 4 blocks)
# ---------------------------------------------------------------------------

_BLK_B = 4
_EIGH_BLK_KERNELS = {}


def _emit_rotation(e, p, q, b, v_off=0):
    e(f"    _a = tl.sum(v{p} * w{p})")
    e(f"    _b = tl.sum(v{q} * w{q})")
    e(f"    _d = tl.sum(v{p} * w{q})")
    e("    scale = tl.maximum(tl.abs(_a), tl.abs(_b)) + 1.0e-30")
    e("    rot = tl.abs(_d) > 1.0e-10 * scale")
    e("    tau = (_b - _a) / (2.0 * _d + 1.0e-30)")
    e("    sign_tau = tl.where(tau >= 0.0, 1.0, -1.0)")
    e("    t = sign_tau / (tl.abs(tau) + tl.sqrt(tau * tau + 1.0))")
    e("    c = 1.0 / tl.sqrt(1.0 + t * t)")
    e("    s = t * c")
    e("    c = tl.where(rot, c, 1.0)")
    e("    s = tl.where(rot, s, 0.0)")
    for pref in ("w", "v"):
        e(f"    _p = {pref}{p}")
        e(f"    _q = {pref}{q}")
        e(f"    {pref}{p} = c * _p - s * _q")
        e(f"    {pref}{q} = s * _p + c * _q")


def _eigh_blk_cross_source(pad, b):
    lines = []
    e = lines.append
    e("import triton")
    e("import triton.language as tl")
    e("")
    e("@triton.jit")
    e(
        "def _eigh_cross_kernel(W_T, V_T, ROUND, LIMIT, "
        "PAD: tl.constexpr, NBLOCKS: tl.constexpr):"
    )
    e("    batch = tl.program_id(0)")
    e("    pair = tl.program_id(1)")
    e("    ring = NBLOCKS - 1")
    e("    pblk = tl.where(pair == 0, 0, ((ROUND + pair) % ring) + 1)")
    e(
        "    qblk = tl.where(pair == 0, (ROUND % ring) + 1, "
        "((ROUND + ring - pair) % ring) + 1)"
    )
    e("    cols = tl.arange(0, PAD)")
    e("    smask = cols < LIMIT")
    e("    base = batch * PAD * PAD")
    e(f"    pbase = base + pblk * {b} * PAD")
    e(f"    qbase = base + qblk * {b} * PAD")
    for t in range(b):
        e(f"    w{t} = tl.load(W_T + pbase + {t} * PAD + cols)")
        e(f"    v{t} = tl.load(V_T + pbase + {t} * PAD + cols)")
    for t in range(b):
        e(f"    w{b + t} = tl.load(W_T + qbase + {t} * PAD + cols)")
        e(f"    v{b + t} = tl.load(V_T + qbase + {t} * PAD + cols)")
    for p in range(b):
        for q in range(b):
            _emit_rotation(e, p, b + q, b)
    for t in range(b):
        e(f"    tl.store(W_T + pbase + {t} * PAD + cols, w{t}, mask=smask)")
        e(f"    tl.store(V_T + pbase + {t} * PAD + cols, v{t}, mask=smask)")
    for t in range(b):
        e(f"    tl.store(W_T + qbase + {t} * PAD + cols, w{b + t}, mask=smask)")
        e(f"    tl.store(V_T + qbase + {t} * PAD + cols, v{b + t}, mask=smask)")
    return "\n".join(lines) + "\n"


def _eigh_blk_intra_source(pad, b):
    lines = []
    e = lines.append
    e("import triton")
    e("import triton.language as tl")
    e("")
    e("@triton.jit")
    e("def _eigh_intra_kernel(W_T, V_T, LIMIT, PAD: tl.constexpr):")
    e("    batch = tl.program_id(0)")
    e("    blk = tl.program_id(1)")
    e("    cols = tl.arange(0, PAD)")
    e("    smask = cols < LIMIT")
    e(f"    base = batch * PAD * PAD + blk * {b} * PAD")
    for t in range(b):
        e(f"    w{t} = tl.load(W_T + base + {t} * PAD + cols)")
        e(f"    v{t} = tl.load(V_T + base + {t} * PAD + cols)")
    for p in range(b):
        for q in range(p + 1, b):
            _emit_rotation(e, p, q, b)
    for t in range(b):
        e(f"    tl.store(W_T + base + {t} * PAD + cols, w{t}, mask=smask)")
        e(f"    tl.store(V_T + base + {t} * PAD + cols, v{t}, mask=smask)")
    return "\n".join(lines) + "\n"


def _get_blk_kernels(pad, b):
    key = (pad, b)
    kerns = _EIGH_BLK_KERNELS.get(key)
    if kerns is None:
        kerns = {}
        for tag, src, fn_name in (
            ("cross", _eigh_blk_cross_source(pad, b), "_eigh_cross_kernel"),
            ("intra", _eigh_blk_intra_source(pad, b), "_eigh_intra_kernel"),
        ):
            name = f"<eigh_blk_{tag}_{pad}_{b}>"
            linecache.cache[name] = (len(src), None, src.splitlines(True), name)
            ns = {}
            exec(compile(src, name, "exec"), ns)
            kerns[tag] = ns[fn_name]
        _EIGH_BLK_KERNELS[key] = kerns
    return kerns


# ---------------------------------------------------------------------------
# Flat one-sided Jacobi kernel (pad == 128, one program per matrix)
# ---------------------------------------------------------------------------


@libentry()
@triton.jit
def _eigh_flat_kernel(
    W_T,
    V_T,
    N_ACT,
    PAIRS,
    LIMIT,
    PAD: tl.constexpr,
    SWEEPS: tl.constexpr,
):
    batch = tl.program_id(0)
    cols = tl.arange(0, PAD)
    smask = cols < LIMIT
    w_base = W_T + batch * PAD * PAD
    v_base = V_T + batch * PAD * PAD
    two_n_m1 = 2 * N_ACT - 1
    for k in tl.range(0, SWEEPS * PAIRS):
        r = k % PAIRS
        disc = two_n_m1 * two_n_m1 - 8 * r
        p = ((two_n_m1 - tl.sqrt(disc.to(tl.float32))) * 0.5).to(tl.int32)
        start_p = (p * (2 * N_ACT - p - 1)) // 2
        q = p + 1 + (r - start_p)
        wp = tl.load(w_base + p * PAD + cols)
        wq = tl.load(w_base + q * PAD + cols)
        vp = tl.load(v_base + p * PAD + cols)
        vq = tl.load(v_base + q * PAD + cols)
        _a = tl.sum(vp * wp)
        _b = tl.sum(vq * wq)
        _d = tl.sum(vp * wq)
        scale = tl.maximum(tl.abs(_a), tl.abs(_b)) + 1.0e-30
        rot = tl.abs(_d) > 1.0e-10 * scale
        tau = (_b - _a) / (2.0 * _d + 1.0e-30)
        sign_tau = tl.where(tau >= 0.0, 1.0, -1.0)
        t = sign_tau / (tl.abs(tau) + tl.sqrt(tau * tau + 1.0))
        c = 1.0 / tl.sqrt(1.0 + t * t)
        s = t * c
        c = tl.where(rot, c, 1.0)
        s = tl.where(rot, s, 0.0)
        tl.store(w_base + p * PAD + cols, c * wp - s * wq, mask=smask)
        tl.store(w_base + q * PAD + cols, s * wp + c * wq, mask=smask)
        tl.store(v_base + p * PAD + cols, c * vp - s * vq, mask=smask)
        tl.store(v_base + q * PAD + cols, s * vp + c * vq, mask=smask)


# ---------------------------------------------------------------------------
# Initialisation, eigenvalue extraction, sorting, complex pick
# ---------------------------------------------------------------------------


@libentry()
@triton.jit
def _eigh_init_real_kernel(
    A,
    W_T,
    V_T,
    N,
    LIMIT,
    UPPER: tl.constexpr,
    PAD: tl.constexpr,
):
    batch = tl.program_id(0)
    j = tl.program_id(1)
    cols = tl.arange(0, PAD)
    mask_lim = cols < LIMIT
    r = tl.minimum(cols, N - 1)
    js = tl.minimum(j, N - 1)
    base = batch * N * N
    col_ij = tl.load(A + base + r * N + js)
    row_ji = tl.load(A + base + js * N + r)
    if UPPER:
        sym = tl.where(cols <= js, col_ij, row_ji)
    else:
        sym = tl.where(cols >= js, col_ij, row_ji)
    sym = tl.where(cols < N, sym, 0.0)
    padw = tl.where(cols == j, 1.0e12, 0.0)
    w = tl.where(j < N, sym, padw)
    tl.store(W_T + batch * PAD * PAD + j * PAD + cols, w, mask=mask_lim)
    ident = tl.where(cols == j, 1.0, 0.0)
    tl.store(V_T + batch * PAD * PAD + j * PAD + cols, ident, mask=mask_lim)


@libentry()
@triton.jit
def _eigh_init_complex_kernel(
    A_RI,
    W_T,
    V_T,
    N,
    LIMIT,
    UPPER: tl.constexpr,
    PAD: tl.constexpr,
):
    batch = tl.program_id(0)
    j = tl.program_id(1)
    cols = tl.arange(0, PAD)
    mask_lim = cols < LIMIT
    real_n = 2 * N
    row_blk = cols >= N
    col_blk = j >= N
    r = tl.where(row_blk, cols - N, cols)
    c = tl.where(col_blk, j - N, j)
    r_safe = tl.minimum(r, N - 1)
    c_safe = tl.minimum(tl.maximum(c, 0), N - 1)
    if UPPER:
        upper_tri = r <= c
    else:
        upper_tri = r >= c
    sr = tl.where(upper_tri, r_safe, c_safe)
    sc = tl.where(upper_tri, c_safe, r_safe)
    base_idx = ((batch * N + sr) * N + sc) * 2
    re = tl.load(A_RI + base_idx)
    im = tl.load(A_RI + base_idx + 1)
    im = tl.where(upper_tri, im, -im)
    val_c0 = tl.where(row_blk, im, re)
    val_c1 = tl.where(row_blk, re, -im)
    rval = tl.where(col_blk, val_c1, val_c0)
    rval = tl.where(cols < real_n, rval, 0.0)
    padw = tl.where(cols == j, 1.0e12, 0.0)
    w = tl.where(j < real_n, rval, padw)
    tl.store(W_T + batch * PAD * PAD + j * PAD + cols, w, mask=mask_lim)
    ident = tl.where(cols == j, 1.0, 0.0)
    tl.store(V_T + batch * PAD * PAD + j * PAD + cols, ident, mask=mask_lim)


@libentry()
@triton.jit
def _eigh_eigenvalues_kernel(
    W_T,
    V_T,
    LAM,
    LIMIT,
    PAD: tl.constexpr,
    RATIO: tl.constexpr,
):
    batch = tl.program_id(0)
    j = tl.program_id(1)
    cols = tl.arange(0, PAD)
    base = batch * PAD * PAD + j * PAD
    w = tl.load(W_T + base + cols)
    v = tl.load(V_T + base + cols)
    if RATIO:
        # Real path: ||Av||^2 / (w*v) cancels column-norm drift of V.
        denom = tl.sum(w * v)
        safe = tl.where(tl.abs(denom) > 1.0e-30, denom, 1.0)
        lam = tl.where(tl.abs(denom) > 1.0e-30, tl.sum(w * w) / safe, denom)
    else:
        lam = tl.sum(w * v)
    tl.store(LAM + batch * PAD + j, lam)


@libentry()
@triton.jit
def _eigh_sort_kernel(
    W_OUT,
    V_T,
    E_OUT,
    LAM,
    N_ACT,
    PAD: tl.constexpr,
):
    batch = tl.program_id(0)
    j = tl.program_id(1)
    cols = tl.arange(0, PAD)
    lam_vec = tl.load(LAM + batch * PAD + cols)
    lam_j = tl.load(LAM + batch * PAD + j)
    cond = (cols < N_ACT) & ((lam_vec < lam_j) | ((lam_vec == lam_j) & (cols < j)))
    rank = tl.sum(cond.to(tl.float32)).to(tl.int32)
    tl.store(W_OUT + batch * N_ACT + rank, lam_j)
    v = tl.load(V_T + batch * PAD * PAD + j * PAD + cols)
    m = cols < N_ACT
    tl.store(E_OUT + batch * N_ACT * N_ACT + rank * N_ACT + cols, v, mask=m)


@libentry()
@triton.jit
def _eigh_complex_pick_kernel(
    W_REAL,
    E_OUT,
    W_OUT,
    V_REAL,
    N,
    N_ACT,
    PAD_C: tl.constexpr,
):
    batch = tl.program_id(0)
    k = tl.program_id(1)
    rows = tl.arange(0, PAD_C)
    rs = tl.minimum(rows, N - 1)
    src_col = 2 * k
    row_base = E_OUT + batch * N_ACT * N_ACT + src_col * N_ACT
    x = tl.load(row_base + rs)
    y = tl.load(row_base + N + rs)
    out_base = V_REAL + batch * N * PAD_C * 2 + k * (PAD_C * 2) + rows[:, None] * 2
    tl.store(out_base, x[:, None])
    tl.store(out_base + 1, y[:, None])
    lam = tl.load(W_REAL + batch * N_ACT + src_col)
    tl.store(W_OUT + batch * N + k, lam)


# ---------------------------------------------------------------------------
# Host-side drivers
# ---------------------------------------------------------------------------


def _pad_for(n):
    if n <= 32:
        return 32
    if n <= 64:
        return 64
    return 128


def _launch_jacobi_padded(W_T, V_T, n_act, pad, batch, sweeps):
    b = _BLK_B if pad <= 64 else 2
    nblocks = pad // b
    kerns = _get_blk_kernels(pad, b)
    cross, intra = kerns["cross"], kerns["intra"]
    with torch_device_fn.device(W_T.device):
        for _ in range(sweeps):
            intra[(batch, nblocks)](W_T, V_T, pad, PAD=pad, num_warps=4)
            for r in range(nblocks - 1):
                cross[(batch, nblocks // 2)](
                    W_T,
                    V_T,
                    r,
                    pad,
                    PAD=pad,
                    NBLOCKS=nblocks,
                    num_warps=4,
                )


def _eigh_real_padded(A_flat, n, UPLO, compute_v):
    batch = A_flat.shape[0]
    pad = _pad_for(n)
    upper = UPLO == "U"
    W_T = torch.empty((batch, pad, pad), dtype=torch.float32, device=A_flat.device)
    V_T = torch.empty_like(W_T)
    with torch_device_fn.device(A_flat.device):
        _eigh_init_real_kernel[(batch, pad)](
            A_flat,
            W_T,
            V_T,
            n,
            pad,
            UPPER=upper,
            PAD=pad,
            num_warps=4,
        )
    sweeps = 7 if pad <= 64 else 6
    _launch_jacobi_padded(W_T, V_T, n, pad, batch, sweeps)
    LAM = torch.empty((batch, pad), dtype=torch.float32, device=A_flat.device)
    W_out = torch.empty((batch, n), dtype=torch.float32, device=A_flat.device)
    E_out = torch.empty((batch, n, n), dtype=torch.float32, device=A_flat.device)
    with torch_device_fn.device(A_flat.device):
        _eigh_eigenvalues_kernel[(batch, pad)](
            W_T, V_T, LAM, pad, PAD=pad, RATIO=True, num_warps=4
        )
        _eigh_sort_kernel[(batch, n)](W_out, V_T, E_out, LAM, n, PAD=pad, num_warps=4)
    return W_out, E_out


def _eigh_real_impl(A_flat, n, UPLO, compute_v):
    batch = A_flat.shape[0]
    if n in _REG_SWEEPS:
        upper = UPLO == "U"
        kern = _get_reg_kernel(n, upper)
        W = torch.empty((batch, n), dtype=torch.float32, device=A_flat.device)
        V = torch.empty((batch, n, n), dtype=torch.float32, device=A_flat.device)
        with torch_device_fn.device(A_flat.device):
            kern[(batch,)](
                A_flat,
                W,
                V,
                N=n,
                PAD=n,
                num_warps=4,
            )
        return W, V
    return _eigh_real_padded(A_flat, n, UPLO, compute_v)


def _eigh_complex_impl(A_flat, n, UPLO, compute_v):
    batch = A_flat.shape[0]
    upper = UPLO == "U"
    a_ri = A_flat.contiguous().view(torch.float32).reshape(batch, n, n, 2)
    real_n = 2 * n
    if real_n in _REG_SWEEPS:
        pad = real_n
        W_T = torch.empty((batch, pad, pad), dtype=torch.float32, device=A_flat.device)
        V_T = torch.empty_like(W_T)
        with torch_device_fn.device(A_flat.device):
            _eigh_init_complex_kernel[(batch, pad)](
                a_ri,
                W_T,
                V_T,
                n,
                pad,
                UPPER=upper,
                PAD=pad,
                num_warps=4,
            )
        kern = _get_reg_kernel(real_n, False)
        W_real = torch.empty((batch, real_n), dtype=torch.float32, device=A_flat.device)
        V_real = torch.empty(
            (batch, real_n, real_n), dtype=torch.float32, device=A_flat.device
        )
        with torch_device_fn.device(A_flat.device):
            kern[(batch,)](
                W_T,
                W_real,
                V_real,
                N=real_n,
                PAD=real_n,
                num_warps=4,
            )
        if not compute_v:
            return W_real[..., ::2].contiguous(), None
        W_c = torch.empty((batch, n), dtype=torch.float32, device=A_flat.device)
        pad_c = triton.next_power_of_2(n)
        v_buf = torch.empty(
            (batch, n, pad_c * 2), dtype=torch.float32, device=A_flat.device
        )
        with torch_device_fn.device(A_flat.device):
            _eigh_complex_pick_kernel[(batch, n)](
                W_real,
                V_real,
                W_c,
                v_buf,
                n,
                real_n,
                PAD_C=pad_c,
                num_warps=1,
            )
        v_c = v_buf.view(torch.complex64)[..., :n].transpose(-2, -1)
        return W_c, v_c

    pad = _pad_for(real_n)
    W_T = torch.empty((batch, pad, pad), dtype=torch.float32, device=A_flat.device)
    V_T = torch.empty_like(W_T)
    with torch_device_fn.device(A_flat.device):
        _eigh_init_complex_kernel[(batch, pad)](
            a_ri,
            W_T,
            V_T,
            n,
            pad,
            UPPER=upper,
            PAD=pad,
            num_warps=4,
        )
    sweeps = 7 if pad <= 64 else 6
    _launch_jacobi_padded(W_T, V_T, real_n, pad, batch, sweeps)
    LAM = torch.empty((batch, pad), dtype=torch.float32, device=A_flat.device)
    W_real = torch.empty((batch, real_n), dtype=torch.float32, device=A_flat.device)
    E_out = torch.empty(
        (batch, real_n, real_n), dtype=torch.float32, device=A_flat.device
    )
    with torch_device_fn.device(A_flat.device):
        _eigh_eigenvalues_kernel[(batch, pad)](
            W_T, V_T, LAM, pad, PAD=pad, RATIO=False, num_warps=4
        )
        _eigh_sort_kernel[(batch, real_n)](
            W_real, V_T, E_out, LAM, real_n, PAD=pad, num_warps=4
        )
    if not compute_v:
        return W_real[..., ::2].contiguous(), None
    W_c = torch.empty((batch, n), dtype=torch.float32, device=A_flat.device)
    pad_c = triton.next_power_of_2(n)
    v_buf = torch.empty(
        (batch, n, pad_c * 2), dtype=torch.float32, device=A_flat.device
    )
    with torch_device_fn.device(A_flat.device):
        _eigh_complex_pick_kernel[(batch, n)](
            W_real,
            E_out,
            W_c,
            v_buf,
            n,
            real_n,
            PAD_C=pad_c,
            num_warps=1,
        )
    v_c = v_buf.view(torch.complex64)[..., :n].transpose(-2, -1)
    return W_c, v_c


# ---------------------------------------------------------------------------
# Autograd entry and public API
# ---------------------------------------------------------------------------


class _EighBackward(torch.autograd.Function):
    """Autograd entry that gives ``linalg_eigh`` its first-order gradient."""

    @staticmethod
    def forward(ctx, A, UPLO, compute_v):
        eigenvalues, eigenvectors = linalg_eigh(A, UPLO=UPLO, compute_v=compute_v)
        ctx.save_for_backward(eigenvalues, eigenvectors)
        ctx.compute_v = compute_v
        return eigenvalues, eigenvectors

    @staticmethod
    def backward(ctx, grad_w, grad_v):
        w, v = ctx.saved_tensors
        if not ctx.compute_v:
            raise NotImplementedError(
                "linalg_eigh backward requires compute_v=True: the eigenvalue "
                "gradient is V diag(grad_w) V^H and the forward returned no V."
            )
        if w.is_complex() or v.is_complex():
            raise NotImplementedError(
                "linalg_eigh backward for complex input is not implemented: the "
                "eigenvectors are defined only up to a complex phase, so a "
                "general eigenvector gradient is ill-defined (native ATen raises "
                "the same contract error)."
            )
        if grad_v is not None and grad_v.numel() == 0:
            grad_v = None
        if grad_w is None and grad_v is None:
            return None, None, None
        return (
            _eigh_backward_launch(grad_w, grad_v, w, v),
            None,
            None,
        )


def linalg_eigh(A, UPLO="L", compute_v=True):
    """Eigenvalue decomposition of symmetric/Hermitian matrices on device."""
    logger.debug("GEMS_KUNLUNXIN LINALG_EIGH")

    if (
        torch.is_grad_enabled()
        and A.requires_grad
        and (A.is_floating_point() or A.is_complex())
    ):
        if A.is_complex():
            raise NotImplementedError(
                "linalg_eigh backward for complex input is not implemented: the "
                "eigenvectors are defined only up to a complex phase, so a "
                "general eigenvector gradient is ill-defined (native ATen raises "
                "the same contract error at backward time)."
            )
        return _EighBackward.apply(A, UPLO, compute_v)

    if A.ndim < 2 or A.shape[-1] != A.shape[-2]:
        raise ValueError(f"Input matrix must be square, got shape {A.shape}")

    n = A.shape[-1]
    batch_shape = A.shape[:-2]
    out_dtype = A.dtype
    is_complex = A.is_complex()

    empty_v = lambda: torch.empty((0,), dtype=out_dtype, device=A.device)

    if n < 2:
        diag = A.diagonal(dim1=-2, dim2=-1).clone()
        if is_complex:
            w_dtype = torch.float32 if out_dtype == torch.complex64 else torch.float64
            eigenvalues = diag.real.to(w_dtype)
        else:
            eigenvalues = diag.to(out_dtype)
        if not compute_v:
            return eigenvalues, empty_v()
        eye = torch.zeros((n, n), dtype=torch.float32, device=A.device)
        if n:
            eye[0, 0] = 1.0
        eye_shape = (*batch_shape, n, n)
        eigenvectors = eye.expand(eye_shape).contiguous().to(out_dtype)
        return eigenvalues, eigenvectors

    if not is_complex and out_dtype in (torch.float16, torch.bfloat16, torch.float64):
        A_work = A.to(torch.float32)
    elif is_complex and out_dtype != torch.complex64:
        A_work = A.to(torch.complex64)
    else:
        A_work = A
    if not A_work.is_contiguous():
        A_work = A_work.contiguous()

    if not is_complex and n == 2:
        A_flat = A_work.reshape(-1, 2, 2)
        batch = A_flat.shape[0]
        W = torch.empty((batch, 2), dtype=torch.float32, device=A.device)
        V = torch.empty((batch, 2, 2), dtype=torch.float32, device=A.device)
        with torch_device_fn.device(A.device):
            _eigh_2x2_uplo_kernel[(batch,)](
                A_flat, W, V, UPPER=(UPLO == "U"), num_warps=1
            )
        eigenvalues = W.reshape(*batch_shape, 2)
        if not compute_v:
            return eigenvalues.to(out_dtype), empty_v()
        eigenvectors = V.reshape(*batch_shape, 2, 2)
    elif not is_complex:
        A_flat = A_work.reshape(-1, n, n)
        W, V_cols = _eigh_real_impl(A_flat, n, UPLO, compute_v)
        eigenvalues = W.reshape(*batch_shape, n)
        if compute_v:
            eigenvectors = V_cols.transpose(-2, -1).reshape(*batch_shape, n, n)
        else:
            eigenvectors = empty_v()
    else:
        A_flat = A_work.reshape(-1, n, n)
        W, V_cols = _eigh_complex_impl(A_flat, n, UPLO, compute_v)
        eigenvalues = W.reshape(*batch_shape, n)
        if compute_v:
            eigenvectors = V_cols.reshape(*batch_shape, n, n)
        else:
            eigenvectors = empty_v()

    if is_complex:
        w_dtype = torch.float32 if out_dtype == torch.complex64 else torch.float64
        eigenvalues = eigenvalues.to(w_dtype)
        if compute_v:
            eigenvectors = eigenvectors.to(out_dtype)
    else:
        eigenvalues = eigenvalues.to(out_dtype)
        if compute_v:
            eigenvectors = eigenvectors.to(out_dtype)

    return eigenvalues, eigenvectors


def _linalg_eigh(inp, UPLO="L", compute_v=True):
    """Eigenvalue decomposition entry that honours ``compute_v``."""
    logger.debug("GEMS_KUNLUNXIN _LINALG_EIGH")
    w, v = linalg_eigh(inp, UPLO=UPLO, compute_v=compute_v)
    return w, v
