"""Triton implementation of cholesky_inverse (FlagGems Gems entry point).

``out = A^{-1}`` with ``A = W @ W.T`` and ``W`` the lower triangular working
factor read out of the input (``tril(self)`` for ``upper=False``,
``tril(self.T)`` for ``upper=True``).

Two shapes of the algorithm are used, both fully device-side:

* register-resident fused kernel (small ``N``): one program owns one whole
  matrix, inverts the ``W`` tile with the Newton/squaring iteration
  ``X <- 2X - X (W X)`` (exact after ``ceil(log2 N)`` steps because
  ``E = I - W X`` stays strictly lower triangular and is nilpotent), then
  forms ``out = X.T @ X``.
* blocked path (large ``N``): diagonal-block inverses, block-column
  substitution and a tiled ``X.T @ X`` in three kernels over a workspace.

All reductions are Triton kernels; no framework matmul or reduction is used.

Portability note discovered on this target: ``tl.where`` with a *broadcast*
``(BB, 1)`` condition is miscompiled, so every mask/selection below is built
from full 2-D tensors (no ``[:, None]``/``[None, :]`` vector broadcasting
inside ``where``).
"""

import logging

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)


@triton.jit
def _inv_tri_tile(w, dinv, BB: tl.constexpr, STEPS: tl.constexpr, FP64: tl.constexpr):
    """Newton/squaring inverse of the lower-triangular tile ``w``.

    ``dinv`` is a full 2-D tile holding ``1 / w_ii`` on the live diagonal and
    ``0`` elsewhere (padding included), so no lane ever divides by zero.
    """
    offs = tl.arange(0, BB)
    diagm = offs[:, None] == offs[None, :]
    x = tl.where(diagm, dinv, 0.0)
    for _ in tl.static_range(STEPS):
        if FP64:
            x = 2.0 * x - tl.dot(x, tl.dot(w, x))
        else:
            x = 2.0 * x - tl.dot(
                x, tl.dot(w, x, input_precision="ieee"), input_precision="ieee"
            )
    return x


@triton.jit
def _fused_chol_inv(
    Wp,
    Op,
    N,
    s_b,
    s_m,
    s_n,
    o_b,
    o_m,
    UPPER: tl.constexpr,
    BB: tl.constexpr,
    STEPS: tl.constexpr,
    FP64: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = tl.arange(0, BB)
    m = offs[:, None]
    nn = offs[None, :]
    rm = offs < N
    valid = rm[:, None] & rm[None, :]
    tri = m >= nn

    if UPPER:
        idx = pid * s_b + offs[None, :] * s_m + offs[:, None] * s_n
    else:
        idx = pid * s_b + offs[:, None] * s_m + offs[None, :] * s_n
    w = tl.load(Wp + idx, mask=valid & tri, other=0.0)
    if FP64:
        w = w.to(tl.float64)
    else:
        w = w.to(tl.float32)

    wd = tl.where(m == nn, tl.where(valid, w, 1.0), 1.0)
    dinv = tl.where(m == nn, tl.where(valid, 1.0 / wd, 0.0), 0.0)

    x = _inv_tri_tile(w, dinv, BB, STEPS, FP64)

    if FP64:
        out = tl.dot(tl.trans(x), x)
    else:
        out = tl.dot(tl.trans(x), x, input_precision="ieee")

    tl.store(Op + pid * o_b + offs[:, None] * o_m + offs[None, :], out, mask=valid)


@triton.jit
def _diag_inv_tiled(
    Wp,
    Xp,
    N,
    nb,
    s_b,
    s_m,
    s_n,
    t_b,
    t_m,
    UPPER: tl.constexpr,
    BB: tl.constexpr,
    STEPS: tl.constexpr,
    FP64: tl.constexpr,
):
    pid = tl.program_id(0)
    b = pid // nb
    j = pid % nb
    offs = tl.arange(0, BB)
    m = offs[:, None]
    nn = offs[None, :]
    rows = j * BB + offs
    rm = rows < N
    valid = rm[:, None] & rm[None, :]
    tri = m >= nn

    if UPPER:
        idx = b * s_b + rows[None, :] * s_m + rows[:, None] * s_n
    else:
        idx = b * s_b + rows[:, None] * s_m + rows[None, :] * s_n
    w = tl.load(Wp + idx, mask=valid & tri, other=0.0)
    if FP64:
        w = w.to(tl.float64)
    else:
        w = w.to(tl.float32)

    wd = tl.where(m == nn, tl.where(valid, w, 1.0), 1.0)
    dinv = tl.where(m == nn, tl.where(valid, 1.0 / wd, 0.0), 0.0)

    x = _inv_tri_tile(w, dinv, BB, STEPS, FP64)
    tl.store(Xp + b * t_b + rows[:, None] * t_m + rows[None, :], x, mask=valid)


@triton.jit
def _offdiag(
    Wp,
    Xp,
    N,
    nb,
    s_b,
    s_m,
    s_n,
    t_b,
    t_m,
    UPPER: tl.constexpr,
    BB: tl.constexpr,
    FP64: tl.constexpr,
):
    """Block-column substitution producing the strict-lower blocks of X.

    ``X[i,j] = -X[i,i] @ sum_{k=j}^{i-1} W[i,k] X[k,j]`` for ``i > j``.
    """
    pid = tl.program_id(0)
    b = pid // nb
    j = pid % nb
    offs = tl.arange(0, BB)
    jr = j * BB + offs
    jm = jr < N

    if FP64:
        zero_acc = tl.zeros((BB, BB), dtype=tl.float64)
    else:
        zero_acc = tl.zeros((BB, BB), dtype=tl.float32)

    for i in range(j + 1, nb):
        ir = i * BB + offs
        im = ir < N
        xii = tl.load(
            Xp + b * t_b + ir[:, None] * t_m + ir[None, :],
            mask=im[:, None] & im[None, :],
            other=0.0,
        )
        if FP64:
            xii = xii.to(tl.float64)
        acc = zero_acc
        for k in tl.range(j, i, num_stages=2):
            kr = k * BB + offs
            km = kr < N
            if UPPER:
                idx = b * s_b + kr[None, :] * s_m + ir[:, None] * s_n
            else:
                idx = b * s_b + ir[:, None] * s_m + kr[None, :] * s_n
            blk = tl.load(Wp + idx, mask=im[:, None] & km[None, :], other=0.0)
            xkj = tl.load(
                Xp + b * t_b + kr[:, None] * t_m + jr[None, :],
                mask=km[:, None] & jm[None, :],
                other=0.0,
            )
            if FP64:
                acc += tl.dot(blk.to(tl.float64), xkj.to(tl.float64))
            else:
                acc += tl.dot(blk.to(tl.float32), xkj, input_precision="ieee")
        if FP64:
            xij = -tl.dot(xii, acc)
        else:
            xij = -tl.dot(xii, acc, input_precision="ieee")
        tl.store(
            Xp + b * t_b + ir[:, None] * t_m + jr[None, :],
            xij,
            mask=im[:, None] & jm[None, :],
        )


@triton.jit
def _syrk(
    Xp,
    Op,
    N,
    nb,
    t_b,
    t_m,
    o_b,
    o_m,
    BB: tl.constexpr,
    FP64: tl.constexpr,
):
    """out = X.T @ X over block tiles; the lower block triangle fills both."""
    b = tl.program_id(0)
    bi = tl.program_id(1)
    bj = tl.program_id(2)
    if bj > bi:
        return

    offs = tl.arange(0, BB)
    ir = bi * BB + offs
    jr = bj * BB + offs
    im = ir < N
    jm = jr < N

    if FP64:
        acc = tl.zeros((BB, BB), dtype=tl.float64)
    else:
        acc = tl.zeros((BB, BB), dtype=tl.float32)

    for k in tl.range(bi, nb, num_stages=2):
        kr = k * BB + offs
        km = kr < N
        a = tl.load(
            Xp + b * t_b + kr[:, None] * t_m + ir[None, :],
            mask=km[:, None] & im[None, :],
            other=0.0,
        )
        c = tl.load(
            Xp + b * t_b + kr[:, None] * t_m + jr[None, :],
            mask=km[:, None] & jm[None, :],
            other=0.0,
        )
        if FP64:
            acc += tl.dot(tl.trans(a), c)
        else:
            acc += tl.dot(tl.trans(a), c, input_precision="ieee")

    tl.store(
        Op + b * o_b + ir[:, None] * o_m + jr[None, :],
        acc,
        mask=im[:, None] & jm[None, :],
    )
    if bi != bj:
        tl.store(
            Op + b * o_b + jr[:, None] * o_m + ir[None, :],
            tl.trans(acc),
            mask=jm[:, None] & im[None, :],
        )


@triton.jit
def _blk16(
    Wp, base, s_m, s_n, N, R: tl.constexpr, C: tl.constexpr, UPPER: tl.constexpr
):
    """Load the 16x16 block (R, C) of the lower working factor (0s above it)."""
    offs = tl.arange(0, 16)
    rows = R * 16 + offs
    cols = C * 16 + offs
    valid = (rows[:, None] < N) & (cols[None, :] < N)
    if UPPER:
        idx = base + cols[None, :] * s_m + rows[:, None] * s_n
    else:
        idx = base + rows[:, None] * s_m + cols[None, :] * s_n
    if R == C:
        m = rows[:, None] >= cols[None, :]
        return tl.load(Wp + idx, mask=valid & m, other=0.0)
    return tl.load(Wp + idx, mask=valid, other=0.0)


@triton.jit
def _dinv16(w, N, R: tl.constexpr):
    """Safe 1/diag for one 16x16 diagonal block (0 on padding, 0 off-diagonal)."""
    offs = tl.arange(0, 16)
    rows = R * 16 + offs
    valid = (rows[:, None] < N) & (rows[None, :] < N)
    diagm = offs[:, None] == offs[None, :]
    wd = tl.where(diagm, tl.where(valid, w, 1.0), 1.0)
    return tl.where(diagm, tl.where(valid, 1.0 / wd, 0.0), 0.0)


@triton.jit
def _dt(a, b):
    return tl.dot(a, b, input_precision="ieee")


@triton.jit
def _sq(a):
    return tl.dot(tl.trans(a), a, input_precision="ieee")


@triton.jit
def _store16(Op, obase, o_m, N, R: tl.constexpr, C: tl.constexpr, val):
    offs = tl.arange(0, 16)
    rows = R * 16 + offs
    cols = C * 16 + offs
    tl.store(
        Op + obase + rows[:, None] * o_m + cols[None, :],
        val,
        mask=(rows[:, None] < N) & (cols[None, :] < N),
    )


@triton.jit
def _fused_blk16(
    Wp,
    Op,
    N,
    s_b,
    s_m,
    s_n,
    o_b,
    o_m,
    UPPER: tl.constexpr,
    STEPS: tl.constexpr,
):
    """16x16-blocked single-launch inverse for 32 < N <= 64.

    ``out = X.T @ X`` with ``X = W^-1`` assembled from four 16x16 diagonal
    inverses plus 16 substitution dots, so the whole inverse costs ~0.57 MFLOP
    instead of the 6.8 MFLOP a 64x64 Newton chain needs. The upper triangle of
    the result is written as the transposed lower block, so it is bitwise
    symmetric like ``torch.cholesky_inverse``.
    """
    pid = tl.program_id(0)
    base = pid * s_b
    obase = pid * o_b

    w00 = _blk16(Wp, base, s_m, s_n, N, 0, 0, UPPER)
    w11 = _blk16(Wp, base, s_m, s_n, N, 1, 1, UPPER)
    w22 = _blk16(Wp, base, s_m, s_n, N, 2, 2, UPPER)
    w33 = _blk16(Wp, base, s_m, s_n, N, 3, 3, UPPER)
    w10 = _blk16(Wp, base, s_m, s_n, N, 1, 0, UPPER)
    w20 = _blk16(Wp, base, s_m, s_n, N, 2, 0, UPPER)
    w21 = _blk16(Wp, base, s_m, s_n, N, 2, 1, UPPER)
    w30 = _blk16(Wp, base, s_m, s_n, N, 3, 0, UPPER)
    w31 = _blk16(Wp, base, s_m, s_n, N, 3, 1, UPPER)
    w32 = _blk16(Wp, base, s_m, s_n, N, 3, 2, UPPER)

    d0 = _inv_tri_tile(w00, _dinv16(w00, N, 0), 16, STEPS, False)
    d1 = _inv_tri_tile(w11, _dinv16(w11, N, 1), 16, STEPS, False)
    d2 = _inv_tri_tile(w22, _dinv16(w22, N, 2), 16, STEPS, False)
    d3 = _inv_tri_tile(w33, _dinv16(w33, N, 3), 16, STEPS, False)

    x10 = -_dt(d1, _dt(w10, d0))
    x20 = -_dt(d2, _dt(w20, d0) + _dt(w21, x10))
    x21 = -_dt(d2, _dt(w21, d1))
    x30 = -_dt(d3, _dt(w30, d0) + _dt(w31, x10) + _dt(w32, x20))
    x31 = -_dt(d3, _dt(w31, d1) + _dt(w32, x21))
    x32 = -_dt(d3, _dt(w32, d2))

    o00 = _sq(d0) + _sq(x10) + _sq(x20) + _sq(x30)
    o11 = _sq(d1) + _sq(x21) + _sq(x31)
    o22 = _sq(d2) + _sq(x32)
    o33 = _sq(d3)
    o10 = _dt(tl.trans(d1), x10) + _dt(tl.trans(x21), x20) + _dt(tl.trans(x31), x30)
    o20 = _dt(tl.trans(d2), x20) + _dt(tl.trans(x32), x30)
    o21 = _dt(tl.trans(d2), x21) + _dt(tl.trans(x32), x31)
    o30 = _dt(tl.trans(d3), x30)
    o31 = _dt(tl.trans(d3), x31)
    o32 = _dt(tl.trans(d3), x32)

    _store16(Op, obase, o_m, N, 0, 0, o00)
    _store16(Op, obase, o_m, N, 1, 1, o11)
    _store16(Op, obase, o_m, N, 2, 2, o22)
    _store16(Op, obase, o_m, N, 3, 3, o33)
    _store16(Op, obase, o_m, N, 1, 0, o10)
    _store16(Op, obase, o_m, N, 0, 1, tl.trans(o10))
    _store16(Op, obase, o_m, N, 2, 0, o20)
    _store16(Op, obase, o_m, N, 0, 2, tl.trans(o20))
    _store16(Op, obase, o_m, N, 2, 1, o21)
    _store16(Op, obase, o_m, N, 1, 2, tl.trans(o21))
    _store16(Op, obase, o_m, N, 3, 0, o30)
    _store16(Op, obase, o_m, N, 0, 3, tl.trans(o30))
    _store16(Op, obase, o_m, N, 3, 1, o31)
    _store16(Op, obase, o_m, N, 1, 3, tl.trans(o31))
    _store16(Op, obase, o_m, N, 3, 2, o32)
    _store16(Op, obase, o_m, N, 2, 3, tl.trans(o32))


@triton.jit
def _fused_blk16x2(
    Wp,
    Op,
    N,
    s_b,
    s_m,
    s_n,
    o_b,
    o_m,
    UPPER: tl.constexpr,
    STEPS: tl.constexpr,
):
    """16x16-blocked single-launch inverse for 16 < N <= 32.

    22 dots of 16x16 (~90 KMAC) instead of the 11 dots of 32x32 (~360 KMAC) a
    32-wide Newton chain needs, and every operand stays register-resident.
    """
    pid = tl.program_id(0)
    base = pid * s_b
    obase = pid * o_b

    w00 = _blk16(Wp, base, s_m, s_n, N, 0, 0, UPPER)
    w11 = _blk16(Wp, base, s_m, s_n, N, 1, 1, UPPER)
    w10 = _blk16(Wp, base, s_m, s_n, N, 1, 0, UPPER)

    d0 = _inv_tri_tile(w00, _dinv16(w00, N, 0), 16, STEPS, False)
    d1 = _inv_tri_tile(w11, _dinv16(w11, N, 1), 16, STEPS, False)
    x10 = -_dt(d1, _dt(w10, d0))

    o00 = _sq(d0) + _sq(x10)
    o11 = _sq(d1)
    o10 = _dt(tl.trans(d1), x10)

    _store16(Op, obase, o_m, N, 0, 0, o00)
    _store16(Op, obase, o_m, N, 1, 1, o11)
    _store16(Op, obase, o_m, N, 1, 0, o10)
    _store16(Op, obase, o_m, N, 0, 1, tl.trans(o10))


@triton.jit
def _blk32(
    Wp, base, s_m, s_n, N, R: tl.constexpr, C: tl.constexpr, UPPER: tl.constexpr
):
    """Load the 32x32 block (R, C) of the lower working factor (0s above it)."""
    offs = tl.arange(0, 32)
    rows = R * 32 + offs
    cols = C * 32 + offs
    valid = (rows[:, None] < N) & (cols[None, :] < N)
    if UPPER:
        idx = base + cols[None, :] * s_m + rows[:, None] * s_n
    else:
        idx = base + rows[:, None] * s_m + cols[None, :] * s_n
    if R == C:
        m = rows[:, None] >= cols[None, :]
        return tl.load(Wp + idx, mask=valid & m, other=0.0)
    return tl.load(Wp + idx, mask=valid, other=0.0)


@triton.jit
def _dinv32(w, N, R: tl.constexpr):
    """Safe 1/diag for one 32x32 diagonal block (0 on padding, 0 off-diagonal)."""
    offs = tl.arange(0, 32)
    rows = R * 32 + offs
    valid = (rows[:, None] < N) & (rows[None, :] < N)
    diagm = offs[:, None] == offs[None, :]
    wd = tl.where(diagm, tl.where(valid, w, 1.0), 1.0)
    return tl.where(diagm, tl.where(valid, 1.0 / wd, 0.0), 0.0)


@triton.jit
def _store32(Op, obase, o_m, N, R: tl.constexpr, C: tl.constexpr, val):
    offs = tl.arange(0, 32)
    rows = R * 32 + offs
    cols = C * 32 + offs
    tl.store(
        Op + obase + rows[:, None] * o_m + cols[None, :],
        val,
        mask=(rows[:, None] < N) & (cols[None, :] < N),
    )


@triton.jit
def _fused_blk32x2(
    Wp,
    Op,
    N,
    s_b,
    s_m,
    s_n,
    o_b,
    o_m,
    UPPER: tl.constexpr,
    STEPS: tl.constexpr,
):
    """2x2 32-wide blocked single-launch inverse for 32 < N <= 64.

    Only 26 dots of 32x32 are needed (two diagonal Newton inverses of 10 dots
    each, 2 substitution dots and 4 block-syrk dots) versus 68 dots of 16x16
    for the four-block variant, and the dependent chain is much shorter.
    """
    pid = tl.program_id(0)
    base = pid * s_b
    obase = pid * o_b

    w00 = _blk32(Wp, base, s_m, s_n, N, 0, 0, UPPER)
    w11 = _blk32(Wp, base, s_m, s_n, N, 1, 1, UPPER)
    w10 = _blk32(Wp, base, s_m, s_n, N, 1, 0, UPPER)

    d0 = _inv_tri_tile(w00, _dinv32(w00, N, 0), 32, STEPS, False)
    d1 = _inv_tri_tile(w11, _dinv32(w11, N, 1), 32, STEPS, False)
    x10 = -_dt(d1, _dt(w10, d0))

    o00 = _sq(d0) + _sq(x10)
    o11 = _sq(d1)
    o10 = _dt(tl.trans(d1), x10)

    _store32(Op, obase, o_m, N, 0, 0, o00)
    _store32(Op, obase, o_m, N, 1, 1, o11)
    _store32(Op, obase, o_m, N, 1, 0, o10)
    _store32(Op, obase, o_m, N, 0, 1, tl.trans(o10))


def _next_pow2(x):
    p = 16
    while p < x:
        p *= 2
    return p


def _steps_for(x):
    s = 0
    v = 1
    while v < x:
        v *= 2
        s += 1
    return s


def _num_warps(bb):
    if bb <= 16:
        return 2
    if bb <= 32:
        return 4
    return 8


def cholesky_inverse(self, upper=False):
    logger.debug("GEMS_ILUVATAR CHOLESKY_INVERSE")
    if not isinstance(upper, bool):
        upper = bool(upper)
    if self.numel() == 0:
        return self

    n = int(self.shape[-1])
    if self.dim() <= 2:
        batch = 1
        s_b = 0
    else:
        sizes = tuple(int(x) for x in self.shape[:-2])
        strides = tuple(int(x) for x in self.stride()[:-2])
        batch = 1
        for s in sizes:
            batch *= s
        collapse = True
        for k in range(len(sizes) - 1):
            if strides[k] != sizes[k + 1] * strides[k + 1]:
                collapse = False
        if not collapse:
            flat = self.reshape(-1, n, n)
            return cholesky_inverse(flat, upper).reshape(self.shape)
        s_b = strides[0]

    s_m = int(self.stride(-2))
    s_n = int(self.stride(-1))
    fp64 = self.dtype == torch.float64

    out = torch.empty(self.shape, dtype=self.dtype, device=self.device)
    if batch == 0 or n == 0:
        return out

    o_b = n * n
    o_m = n

    if n <= 16:
        bb = _next_pow2(n)
        _fused_chol_inv[(batch,)](
            self,
            out,
            n,
            s_b,
            s_m,
            s_n,
            o_b,
            o_m,
            UPPER=upper,
            BB=bb,
            STEPS=_steps_for(n),
            FP64=fp64,
            num_warps=_num_warps(bb),
        )
        return out

    if n <= 32 and not fp64:
        _fused_blk16x2[(batch,)](
            self,
            out,
            n,
            s_b,
            s_m,
            s_n,
            o_b,
            o_m,
            UPPER=upper,
            STEPS=4,
            num_warps=2,
        )
        return out

    if n <= 64 and not fp64:
        _fused_blk32x2[(batch,)](
            self,
            out,
            n,
            s_b,
            s_m,
            s_n,
            o_b,
            o_m,
            UPPER=upper,
            STEPS=5,
            num_warps=4,
        )
        return out

    if n <= 64:
        bb = _next_pow2(n)
        _fused_chol_inv[(batch,)](
            self,
            out,
            n,
            s_b,
            s_m,
            s_n,
            o_b,
            o_m,
            UPPER=upper,
            BB=bb,
            STEPS=_steps_for(n),
            FP64=fp64,
            num_warps=_num_warps(bb),
        )
        return out

    # The measured per-iteration cost of the sequential tile loops is a
    # latency-bound dependence that is invariant to CTA count and to source
    # buffer, so the block count (and hence the iteration count, which is
    # quadratic in nb for _offdiag) matters far more than the tile width.
    # Widen the tile once the block count would otherwise exceed 4.
    bb = 64 if n > 128 else 32
    nb = (n + bb - 1) // bb
    ws = torch.empty((batch, n, n), dtype=torch.float32, device=self.device)
    t_b = n * n
    t_m = n
    nw = _num_warps(bb)
    _diag_inv_tiled[(batch * nb,)](
        self,
        ws,
        n,
        nb,
        s_b,
        s_m,
        s_n,
        t_b,
        t_m,
        UPPER=upper,
        BB=bb,
        STEPS=_steps_for(bb),
        FP64=False,
        num_warps=nw,
    )
    if nb > 1:
        _offdiag[(batch * nb,)](
            self,
            ws,
            n,
            nb,
            s_b,
            s_m,
            s_n,
            t_b,
            t_m,
            UPPER=upper,
            BB=bb,
            FP64=False,
            num_warps=nw,
        )
    _syrk[(batch, nb, nb)](
        ws,
        out,
        n,
        nb,
        t_b,
        t_m,
        o_b,
        o_m,
        BB=bb,
        FP64=False,
        num_warps=nw,
    )
    return out
