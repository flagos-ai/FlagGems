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
#
"""Backward kernels for ``triangular_solve``.

``aten::triangular_solve(B, A, upper, transpose, unitriangular)`` solves
``op(A) X = B`` with ``op(A) = A^T`` when ``transpose`` is set, and returns
``(X, M)`` where ``M`` is a clone of ``A`` (a third, independent output that
carries its own gradient). With upstream gradients ``gX`` and ``gM``:

``grad_B``
    ``op(A)^-T gX`` -- one triangular solve.

``grad_A``
    ``-tri(op(A)^-T (gX X^T)) + gM`` for ``transpose == False`` and
    ``-tri((X (op(A)^-T gX)^T)) + gM`` for ``transpose == True``, where ``tri``
    keeps the triangle of ``A`` that the forward actually reads. With
    ``unitriangular`` the diagonal of ``A`` is not part of the computation, so
    its contribution is dropped; the ``gM`` term always survives because ``M``
    is a verbatim copy of ``A``.

``grad_input_mask`` is *not* part of the Python-visible contract: the
``aten::triangular_solve`` schema is
``(Tensor self, Tensor A, bool upper, bool transpose, bool unitriangular) ->
(Tensor solution, Tensor cloned_coefficient)``. The flag only exists in ATen's
internal ``triangular_solve_backward`` helper, so the two-output schema above is
what this module implements.

There is no ``aten::triangular_solve_backward`` schema, so this module is not a
dispatcher entry. It is reached through ``TriangularSolveFunction`` in
``flag_gems.ops.triangular_solve``, whose gradients are the legacy
``torch.triangular_solve`` contract that the forward operator already exposes.
"""

import logging
from typing import Tuple

import torch
import triton
import triton.language as tl

from flag_gems.utils import libentry

logger = logging.getLogger(__name__)

__all__ = ["triangular_solve_backward"]

_SOLVE_CONFIGS = [
    triton.Config({"NB": 16, "BW": 1}, num_warps=4, num_stages=1),
    triton.Config({"NB": 16, "BW": 2}, num_warps=4, num_stages=1),
    triton.Config({"NB": 16, "BW": 4}, num_warps=4, num_stages=1),
    triton.Config({"NB": 16, "BW": 8}, num_warps=4),
    triton.Config({"NB": 16, "BW": 16}, num_warps=4),
    triton.Config({"NB": 16, "BW": 32}, num_warps=4),
    triton.Config({"NB": 16, "BW": 64}, num_warps=4),
    triton.Config({"NB": 32, "BW": 1}, num_warps=4, num_stages=1),
    triton.Config({"NB": 32, "BW": 2}, num_warps=4, num_stages=1),
    triton.Config({"NB": 32, "BW": 4}, num_warps=4, num_stages=1),
    triton.Config({"NB": 32, "BW": 8}, num_warps=4),
    triton.Config({"NB": 32, "BW": 16}, num_warps=4),
    triton.Config({"NB": 32, "BW": 16}, num_warps=8),
    triton.Config({"NB": 32, "BW": 32}, num_warps=4),
    triton.Config({"NB": 32, "BW": 32}, num_warps=8),
    triton.Config({"NB": 64, "BW": 16}, num_warps=4),
    triton.Config({"NB": 64, "BW": 32}, num_warps=8),
    triton.Config({"NB": 64, "BW": 64}, num_warps=8),
]

_GRADA_CONFIGS = [
    triton.Config({"BM": 32, "BN": 32, "BK": 16}, num_warps=4),
    triton.Config({"BM": 32, "BN": 64, "BK": 16}, num_warps=4),
    triton.Config({"BM": 64, "BN": 32, "BK": 16}, num_warps=4),
    triton.Config({"BM": 32, "BN": 32, "BK": 32}, num_warps=4),
    triton.Config({"BM": 64, "BN": 64, "BK": 16}, num_warps=4),
    triton.Config({"BM": 64, "BN": 64, "BK": 32}, num_warps=4),
    triton.Config({"BM": 64, "BN": 64, "BK": 32}, num_warps=8),
    triton.Config({"BM": 64, "BN": 128, "BK": 32}, num_warps=8),
    triton.Config({"BM": 128, "BN": 64, "BK": 32}, num_warps=8),
    triton.Config({"BM": 128, "BN": 128, "BK": 32}, num_warps=8),
]


def _next_pow2(x):
    x = int(x)
    return 1 << max(0, (x - 1).bit_length())


def _cdiv(a, b):
    return (a + b - 1) // b


# --------------------------------------------------------------------------- #
# device kernels
# --------------------------------------------------------------------------- #


@libentry()
@triton.autotune(configs=_SOLVE_CONFIGS, key=["n", "nrhs", "UPPER", "IS_F64"])
@triton.jit
def _solve_kernel(
    A,
    G,
    Y,
    n,
    nrhs,
    sab_a,
    sar_a,
    sac_a,
    sab_g,
    sar_g,
    sac_g,
    sab_y,
    UPPER: tl.constexpr,
    UNIT: tl.constexpr,
    IS_F64: tl.constexpr,
    NB: tl.constexpr,
    BW: tl.constexpr,
):
    """Solve ``A^T Y = G`` for one batch element; ``A`` reads as ``UPPER``.

    ``Y`` is transposed triangular, so passing ``A.mT`` (with its swapped
    strides) turns this into ``A Y = G``, which is what the ``transpose=True``
    forward needs.
    """
    pb = tl.program_id(0)
    pp = tl.program_id(1)
    dt = A.dtype.element_ty
    cols = pp * BW + tl.arange(0, BW)
    cmask = cols < nrhs
    rNB = tl.arange(0, NB)
    a_base = A + pb * sab_a
    g_base = G + pb * sab_g
    y_base = Y + pb * sab_y

    nblocks = tl.cdiv(n, NB)
    for s in range(0, nblocks):
        if UPPER:
            bi = s
        else:
            bi = nblocks - 1 - s
        i0 = bi * NB
        rows_i = i0 + rNB
        imask = rows_i < n

        # Fold the already-solved row blocks into this block's residual:
        # res[b, c] = G[i0+b, c] - sum_j A[j, i0+b] Y[j, c].
        # The rank-1 update walks the already-solved rows one at a time because
        # tl.dot on this backend silently miscomputes this tile layout.
        acc = tl.zeros((NB, BW), dtype=dt)
        if UPPER:
            k_lo = 0
            k_hi = bi
        else:
            k_lo = bi + 1
            k_hi = nblocks
        for bk in tl.range(k_lo, k_hi):
            j0 = bk * NB
            for kk in tl.range(0, NB):
                j = j0 + kk
                jok = j < n
                a_col = tl.load(
                    a_base + j * sar_a + rows_i * sac_a,
                    mask=imask & jok,
                    other=0.0,
                )
                w_row = tl.load(
                    y_base + j * nrhs + cols,
                    mask=cmask & jok,
                    other=0.0,
                )
                acc += a_col[:, None] * w_row[None, :]

        res = (
            tl.load(
                g_base + rows_i[:, None] * sar_g + cols[None, :] * sac_g,
                mask=imask[:, None] & cmask[None, :],
                other=0.0,
            )
            - acc
        )

        # In-block elimination by rank-1 residual updates.  ``res[b]`` is the
        # residual of unknown ``i0+b``: G row minus every already-known
        # contribution.  ``row_a[a] = A[i, i0+a]`` is a contiguous row of A, so
        # one fused multiply-add avoids the two block-wide reductions of the
        # naive form.  ``yloc`` keeps the solved rows; the update also zeroes
        # ``res[ti]``, and solved rows are never read again.
        yloc = tl.zeros((NB, BW), dtype=dt)
        for t in range(0, NB):
            if UPPER:
                i = i0 + t
            else:
                i = i0 + (NB - 1 - t)
            ti = i - i0
            ok = i < n
            row_a = tl.load(
                a_base + i * sar_a + rows_i * sac_a, mask=imask & ok, other=0.0
            )
            if UNIT:
                # A unitriangular solve never reads A's diagonal; it is one.
                diag = tl.full((), 1.0, dtype=dt)
            else:
                diag = tl.load(a_base + i * sar_a + i * sac_a, mask=ok, other=1.0)
            ri = tl.sum(
                tl.where(rNB[:, None] == ti, res, tl.zeros((NB, BW), dtype=dt)),
                axis=0,
            )
            wi = tl.where(ok, ri / diag, tl.zeros((BW,), dtype=dt))
            res = res - row_a[:, None] * wi[None, :]
            yloc = tl.where(rNB[:, None] == ti, wi[None, :], yloc)

        tl.store(
            y_base + rows_i[:, None] * nrhs + cols[None, :],
            yloc,
            mask=imask[:, None] & cmask[None, :],
        )


@libentry()
@triton.autotune(configs=_GRADA_CONFIGS, key=["n", "nrhs", "UPPER", "IS_F64"])
@triton.jit
def _grad_a_kernel(
    Y,
    X,
    GC,
    Out,
    n,
    nrhs,
    sab_y,
    sab_x,
    sar_x,
    sac_x,
    sab_g,
    sar_g,
    sac_g,
    UPPER: tl.constexpr,
    UNIT: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    IS_F64: tl.constexpr,
):
    """``out = tri(-(Y @ X^T)) + GC``, masked to ``A``'s own triangle.

    ``Y`` is ``grad_B``. With ``transpose == False`` this is
    ``-tri(grad_B @ X^T)``; with ``transpose == True`` the caller passes ``X``
    and ``grad_B`` swapped, which yields ``-tri(X @ grad_B^T)`` instead.

    ``UNIT`` drops the diagonal of the ``-Y @ X^T`` term: a unit diagonal is not
    a read input, so it receives no gradient from the solve. ``GC`` is added
    unconditionally because the cloned coefficient output is a plain copy.
    """
    pb = tl.program_id(0)
    pm = tl.program_id(1)
    pn = tl.program_id(2)
    dt = Y.dtype.element_ty
    trow = pm * BM + tl.arange(0, BM)
    tcol = pn * BN + tl.arange(0, BN)
    mm = trow < n
    nm = tcol < n
    gc = tl.load(
        GC + pb * sab_g + trow[:, None] * sar_g + tcol[None, :] * sac_g,
        mask=mm[:, None] & nm[None, :],
        other=0.0,
    )
    if UPPER:
        keep = tcol[None, :] >= trow[:, None]
    else:
        keep = tcol[None, :] <= trow[:, None]
    if UNIT:
        keep = keep & (tcol[None, :] != trow[:, None])

    # The triangular mask discards the whole rejected half of Y @ X^T.  A tile
    # lying entirely on the discarded side only needs grad_clone written back,
    # so skip its matmul.  The test uses only the (scalar) tile coordinates, so
    # it is a uniform branch taken by the whole program.
    if UPPER:
        skip = pn * BN + (BN - 1) < pm * BM
    else:
        skip = pn * BN > pm * BM + (BM - 1)
    if skip:
        res = gc
    else:
        acc = tl.zeros((BM, BN), dtype=dt)
        for k0 in range(0, nrhs, BK):
            offs_k = k0 + tl.arange(0, BK)
            kmask = offs_k < nrhs
            a = tl.load(
                Y + pb * sab_y + trow[:, None] * nrhs + offs_k[None, :],
                mask=mm[:, None] & kmask[None, :],
                other=0.0,
            )
            b = tl.load(
                X + pb * sab_x + tcol[None, :] * sar_x + offs_k[:, None] * sac_x,
                mask=kmask[:, None] & nm[None, :],
                other=0.0,
            )
            if IS_F64:
                acc += tl.dot(a, b, input_precision="ieee")
            else:
                acc = tl.dot(a, b, acc, input_precision="ieee")
        res = tl.where(keep, -acc, tl.zeros((BM, BN), dtype=dt)) + gc

    tl.store(
        Out + pb * (n * n) + trow[:, None] * n + tcol[None, :],
        res,
        mask=mm[:, None] & nm[None, :],
    )


@libentry()
@triton.jit
def _reduce_batch_kernel(
    IN,
    OUT,
    ncols,
    nrows,
    total_out,
    nreps,
    IN_BATCH: tl.constexpr,
    IN_STRIDES: tl.constexpr,
    IS_SUM: tl.constexpr,
    SUM_SIZES: tl.constexpr,
    SUM_STRIDES: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Sum ``IN`` (a full broadcast batch) down to ``OUT``'s batch shape.

    ``IN`` is ``(*in_batch, nrows, ncols)`` and ``OUT`` is ``(*out_batch,
    nrows, ncols)``: the trailing matrix is copied verbatim and only the batch
    axes are summed. ``IS_SUM[i]`` marks ``IN`` axis ``i`` as summed over (the
    output has size 1 there); ``SUM_SIZES`` / ``SUM_STRIDES`` enumerate those
    axes so the inner loop can walk their full Cartesian product.
    """
    pid = tl.program_id(0)
    o = pid * BLOCK + tl.arange(0, BLOCK)
    ok = o < total_out
    acc = tl.zeros((BLOCK,), dtype=IN.dtype.element_ty)
    tail = o % (nrows * ncols)
    t = o // (nrows * ncols)

    # Base address of this output element inside ``IN``. The output's batch
    # axes are a right-aligned subsequence of ``IN``'s, so walking ``IN`` from
    # the last batch axis backwards consumes ``t`` one digit at a time.
    off = tl.zeros((BLOCK,), dtype=tl.int64) + tail
    for i in tl.static_range(len(IN_BATCH) - 1, -1, -1):
        if not IS_SUM[i]:
            d_idx = t % IN_BATCH[i]
            t = t // IN_BATCH[i]
            off += d_idx * IN_STRIDES[i]

    # ``r`` walks every combination of the summed axes.
    for r in range(0, nreps):
        rem = r
        add = tl.zeros((BLOCK,), dtype=tl.int64)
        for i in tl.static_range(len(SUM_SIZES)):
            d_axis = rem % SUM_SIZES[i]
            rem = rem // SUM_SIZES[i]
            add += d_axis * SUM_STRIDES[i]
        acc += tl.load(IN + off + add, mask=ok, other=0.0)
    tl.store(OUT + o, acc.to(OUT.dtype.element_ty), mask=ok)


# --------------------------------------------------------------------------- #
# host wrapper
# --------------------------------------------------------------------------- #


def _batch_strides(shape, ncols):
    """Strides of a right-aligned batch, with ``ncols`` trailing elements."""

    strides = [0] * len(shape)
    stride = ncols
    for i in range(len(shape) - 1, -1, -1):
        strides[i] = stride
        stride *= max(int(shape[i]), 1)
    return tuple(strides)


def _reduce_leading(full, target_batch, ncols, dtype):
    """Sum a full-broadcast-batch gradient down to ``target_batch``.

    ``full`` is ``(*batch, rows, ncols)``, laid out contiguously, with ``batch``
    the full broadcast batch of the forward; ``target_batch`` is the (possibly
    shorter, right-aligned) batch of the operand whose gradient is wanted.
    """
    in_batch = tuple(int(v) for v in full.shape[:-2])
    out_batch = tuple(int(v) for v in target_batch)
    if in_batch == out_batch:
        return full

    # ``rows`` is the unreduced trailing matrix dimension.
    rows = int(full.shape[-2])
    padded = (1,) * (len(in_batch) - len(out_batch)) + out_batch
    in_strides = _batch_strides(in_batch, rows * ncols)
    sum_sizes = []
    sum_strides = []
    is_sum = []
    for size_in, size_out, stride in zip(in_batch, padded, in_strides):
        if size_in != size_out:
            if size_out != 1:
                raise RuntimeError(
                    "triangular_solve_backward: cannot reduce a batch axis of "
                    f"size {size_in} onto size {size_out}"
                )
            sum_sizes.append(size_in)
            sum_strides.append(stride)
            is_sum.append(True)
        else:
            is_sum.append(False)

    # Output element count includes the unreduced trailing matrix.
    total_out = 1
    for v in out_batch:
        total_out *= v
    total_out *= rows * ncols
    out = torch.empty((total_out,), dtype=dtype, device=full.device)
    block = 256
    nreps = 1
    for v in sum_sizes:
        nreps *= v
    _reduce_batch_kernel[(triton.cdiv(total_out, block),)](
        full,
        out,
        ncols,
        rows,
        total_out,
        nreps,
        IN_BATCH=in_batch,
        IN_STRIDES=in_strides,
        IS_SUM=tuple(is_sum),
        SUM_SIZES=tuple(sum_sizes),
        SUM_STRIDES=tuple(sum_strides),
        BLOCK=block,
    )
    return out.view(*out_batch, rows, ncols)


def triangular_solve_backward(
    grad_output: torch.Tensor,
    grad_clone: torch.Tensor,
    self: torch.Tensor,
    coefficient: torch.Tensor,
    solution: torch.Tensor,
    upper: bool = True,
    transpose: bool = False,
    unitriangular: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Gradients of ``torch.triangular_solve(B, A, upper, transpose, unitriangular)``.

    Args:
        grad_output: upstream gradient of the solution, ``(*batch, n, nrhs)``.
        grad_clone: upstream gradient of the cloned coefficient, ``(*batch, n, n)``.
        self: the right-hand side ``B``; its batch shape sets ``grad_B``'s shape.
        coefficient: the triangular matrix ``A``; sets ``grad_A``'s shape.
        solution: ``X`` from the forward, ``(*batch, n, nrhs)``.
        upper: whether ``A``'s triangle is the upper one.
        transpose: whether the forward solved ``A^T X = B``.
        unitriangular: whether the forward treated ``A``'s diagonal as ones.

    Returns:
        ``(grad_B, grad_A)``.
    """
    logger.debug("GEMS_ENFLAME_GCU400 TRIANGULAR_SOLVE_BACKWARD")

    A = coefficient
    G = grad_output
    X = solution
    if A.ndim < 2 or A.shape[-2] != A.shape[-1]:
        raise ValueError("triangular_solve_backward requires a square coefficient")
    n = int(A.shape[-1])
    nrhs = int(G.shape[-1])

    batch = tuple(int(v) for v in X.shape[:-2])
    b = 1
    for d in batch:
        b *= d

    dev = A.device
    dtype = A.dtype
    is_f64 = dtype == torch.float64

    # Broadcast both operands to the forward's batch and flatten it. A size-1
    # axis broadcasts, which is exactly the expand that the reduction undoes.
    def _flat(t, tail):
        # ``expand`` needs the batch axis spelled out explicitly (a single
        # flattened axis cannot be inferred from a multi-axis source batch).
        return t.expand(*batch, *tail).reshape(b, *tail).contiguous()

    A_full = _flat(A, (n, n))
    G3 = _flat(G, (n, nrhs))
    X3 = _flat(X, (n, nrhs))
    GC3 = _flat(grad_clone, (n, n))

    W = torch.empty((b, n, nrhs), device=dev, dtype=dtype)
    OutA = torch.empty((b, n, n), device=dev, dtype=dtype)

    # ``_solve_kernel`` computes ``K^T W = G`` with ``K`` read as ``UPPER``.
    # For ``transpose == False`` the answer is ``A^T W = G`` (``K = A``); for
    # ``transpose == True`` it is ``A W = G`` (``K = A^T``, so the triangle and
    # the strides swap).
    if transpose:
        A_solve = A_full.mT
        solve_upper = not upper
    else:
        A_solve = A_full
        solve_upper = upper
    solve_sab, solve_sar, solve_sac = A_solve.stride()

    _solve_kernel[lambda m: (b, _cdiv(nrhs, m["BW"]))](
        A_solve,
        G3,
        W,
        n,
        nrhs,
        solve_sab,
        solve_sar,
        solve_sac,
        G3.stride(0),
        G3.stride(1),
        G3.stride(2),
        W.stride(0),
        UPPER=bool(solve_upper),
        UNIT=bool(unitriangular),
        IS_F64=is_f64,
    )

    # ``grad_A``'s core term is ``-tri(W @ X^T)`` for the non-transposed solve
    # and ``-tri(X @ W^T)`` once ``A`` was transposed, which is the same matmul
    # with the two operands swapped.
    if transpose:
        lhs, rhs_mat = X3, W
    else:
        lhs, rhs_mat = W, X3
    _grad_a_kernel[lambda m: (b, _cdiv(n, m["BM"]), _cdiv(n, m["BN"]))](
        lhs,
        rhs_mat,
        GC3,
        OutA,
        n,
        nrhs,
        lhs.stride(0),
        rhs_mat.stride(0),
        rhs_mat.stride(1),
        rhs_mat.stride(2),
        GC3.stride(0),
        GC3.stride(1),
        GC3.stride(2),
        UPPER=bool(upper),
        UNIT=bool(unitriangular),
        IS_F64=is_f64,
    )

    grad_b_full = W.view(*batch, n, nrhs)
    grad_a_full = OutA.view(*batch, n, n)
    grad_b = _reduce_leading(grad_b_full, tuple(self.shape[:-2]), nrhs, dtype)
    grad_a = _reduce_leading(grad_a_full, tuple(A.shape[:-2]), n, dtype)
    return grad_b, grad_a
