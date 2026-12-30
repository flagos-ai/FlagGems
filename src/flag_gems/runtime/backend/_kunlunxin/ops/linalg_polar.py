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

"""Kunlunxin override for ``linalg_polar``.

The polar decomposition ``A = U H`` is computed with the Newton-Schulz
iteration on the scaled matrix ``X_0 = A / ||A||_F``:

    X_{k+1} = 1.5 X_k - 0.5 X_k (X_k^T X_k)

``X_0`` has spectral norm at most one, so the iteration converges to the
orthogonal polar factor ``U``; ``H`` follows as ``H = U^T A`` because ``U``
has orthonormal columns.  Two-column inputs use the closed form of
``H = sqrt(A^T A)``.

The iteration hands ``X^T X`` between kernels through global memory, one
program per matrix, and does no host-side linear algebra.
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.ops.contiguous import contiguous
from flag_gems.ops.linalg_polar import _check_out, _copy_kernel, _validate_input
from flag_gems.runtime import torch_device_fn

logger = logging.getLogger(__name__)


def _split_steps(n):
    """Newton-Schulz steps for the iterative schedule."""
    return 12 if n <= 2 else 11


@triton.jit
def _polar_prep_kernel(A, AP, X, m, n, BLOCK: tl.constexpr):
    """Zero-padded ``A`` and ``X_0 = A / ||A||_F`` (one program per matrix)."""
    pid = tl.program_id(0)
    rows = tl.arange(0, BLOCK)
    cols = tl.arange(0, BLOCK)
    mask = (rows[:, None] < m) & (cols[None, :] < n)
    a = tl.load(
        A + pid * m * n + rows[:, None] * n + cols[None, :], mask=mask, other=0.0
    )
    a = tl.where(mask, a, 0.0)
    inv = 1.0 / tl.maximum(tl.sqrt(tl.sum(a * a)), 1.0e-20)
    off = rows[:, None] * BLOCK + cols[None, :]
    tl.store(AP + pid * BLOCK * BLOCK + off, a, mask=mask)
    tl.store(X + pid * BLOCK * BLOCK + off, a * inv, mask=mask)


@triton.jit
def _polar_gram_kernel(X, Y, BLOCK: tl.constexpr):
    """``Y = X^T X`` (one ``tl.dot``, both operands loaded from memory)."""
    pid = tl.program_id(0)
    rows = tl.arange(0, BLOCK)
    cols = tl.arange(0, BLOCK)
    off = rows[:, None] * BLOCK + cols[None, :]
    x = tl.load(X + pid * BLOCK * BLOCK + off)
    y = tl.dot(tl.trans(x), x, allow_tf32=False)
    tl.store(Y + pid * BLOCK * BLOCK + off, y)


@triton.jit
def _polar_update_kernel(X, Y, XOUT, BLOCK: tl.constexpr):
    """``X <- 1.5 X - 0.5 X Y`` (one ``tl.dot``, both operands loaded)."""
    pid = tl.program_id(0)
    rows = tl.arange(0, BLOCK)
    cols = tl.arange(0, BLOCK)
    off = rows[:, None] * BLOCK + cols[None, :]
    x = tl.load(X + pid * BLOCK * BLOCK + off)
    y = tl.load(Y + pid * BLOCK * BLOCK + off)
    tl.store(
        XOUT + pid * BLOCK * BLOCK + off,
        x * 1.5 - tl.dot(x, y, allow_tf32=False) * 0.5,
    )


@triton.jit
def _polar_h_kernel(X, AP, UOUT, HOUT, m, n, BLOCK: tl.constexpr):
    """``U = X``, ``H = X^T A`` (one ``tl.dot``, both operands loaded)."""
    pid = tl.program_id(0)
    rows = tl.arange(0, BLOCK)
    cols = tl.arange(0, BLOCK)
    off = rows[:, None] * BLOCK + cols[None, :]
    mask = (rows[:, None] < m) & (cols[None, :] < n)
    x = tl.load(X + pid * BLOCK * BLOCK + off)
    a = tl.load(AP + pid * BLOCK * BLOCK + off)
    h = tl.dot(tl.trans(x), a, allow_tf32=False)
    tl.store(UOUT + pid * m * n + rows[:, None] * n + cols[None, :], x, mask=mask)
    tl.store(
        HOUT + pid * n * n + rows[:, None] * n + cols[None, :],
        h,
        mask=(rows[:, None] < n) & (cols[None, :] < n),
    )


@triton.jit
def _polar_2col_kernel(G, AP, UOUT, HOUT, m, BLOCK: tl.constexpr):
    """Closed-form polar decomposition for two-column matrices.

    ``G = A^T A`` is 2x2, so ``H = sqrt(G)`` and ``U = A H^{-1}`` have a
    closed form; the scalar entries of ``G`` are read from their static
    offsets in the padded tile.
    """
    pid = tl.program_id(0)
    base = pid * BLOCK * BLOCK
    a = tl.load(G + base)
    c = tl.load(G + base + 1)
    b = tl.load(G + base + BLOCK + 1)
    det = a * b - c * c
    s = tl.sqrt(tl.maximum(det, 0.0))
    sig = tl.sqrt(tl.maximum(a + b + 2.0 * s, 1.0e-20))
    h11 = (a + s) / sig
    h12 = c / sig
    h22 = (b + s) / sig
    ok = s > 1.0e-20
    inv_s = tl.where(ok, 1.0 / tl.maximum(s, 1.0e-20), 0.0)
    rows = tl.arange(0, BLOCK)
    a0 = tl.load(AP + base + rows * BLOCK)
    a1 = tl.load(AP + base + rows * BLOCK + 1)
    u0 = (h22 * a0 - h12 * a1) * inv_s
    u1 = (-h12 * a0 + h11 * a1) * inv_s
    msk = rows < m
    tl.store(UOUT + pid * m * 2 + rows * 2, u0, mask=msk)
    tl.store(UOUT + pid * m * 2 + rows * 2 + 1, u1, mask=msk)
    hb = pid * 4
    tl.store(HOUT + hb, tl.where(ok, h11, 0.0))
    tl.store(HOUT + hb + 1, tl.where(ok, h12, 0.0))
    tl.store(HOUT + hb + 2, tl.where(ok, h12, 0.0))
    tl.store(HOUT + hb + 3, tl.where(ok, h22, 0.0))


def _run_split(A2, U3, H3, batch, m, n, block, dev, steps):
    # Workspace: padded A, X, X2 and Y, zero-initialised so the padded lanes
    # read by the full-tile loads are zero.
    buf = torch.zeros((4, batch, block, block), device=dev, dtype=A2.dtype)
    AP, X, X2, Y = buf[0], buf[1], buf[2], buf[3]
    with torch_device_fn.device(dev):
        _polar_prep_kernel[(batch,)](
            A2, AP, X, m, n, BLOCK=block, num_warps=1, num_stages=1
        )
        if n == 2:
            _polar_gram_kernel[(batch,)](AP, Y, BLOCK=block, num_warps=1, num_stages=1)
            _polar_2col_kernel[(batch,)](
                Y, AP, U3, H3, m, BLOCK=block, num_warps=1, num_stages=1
            )
        else:
            cur, nxt = X, X2
            for _ in range(steps):
                _polar_gram_kernel[(batch,)](
                    cur, Y, BLOCK=block, num_warps=1, num_stages=1
                )
                _polar_update_kernel[(batch,)](
                    cur, Y, nxt, BLOCK=block, num_warps=1, num_stages=1
                )
                cur, nxt = nxt, cur
            _polar_h_kernel[(batch,)](
                cur, AP, U3, H3, m, n, BLOCK=block, num_warps=1, num_stages=1
            )


def _polar_newton(A, out_U=None, out_H=None):
    """Compute ``(U, H)`` for a contiguous ``(*, m, n)`` tensor with ``m >= n``.

    When contiguous ``out_U`` / ``out_H`` are supplied, the kernels write the
    polar factors directly into them.
    """
    orig_shape = A.shape
    m = A.shape[-2]
    n = A.shape[-1]
    if A.dim() == 2:
        A2 = A.unsqueeze(0)
    else:
        A2 = A.reshape(-1, m, n)
    batch = A2.shape[0]
    block = max(16, triton.next_power_of_2(m))
    dev = A.device

    if out_U is not None:
        U3 = out_U.reshape(batch, m, n)
        H3 = out_H.reshape(batch, n, n)
    else:
        U3 = torch.empty((batch, m, n), device=dev, dtype=A.dtype)
        H3 = torch.empty((batch, n, n), device=dev, dtype=A.dtype)

    _run_split(A2, U3, H3, batch, m, n, block, dev, _split_steps(n))

    if out_U is not None:
        return out_U, out_H
    U = U3.reshape(orig_shape)
    H = H3.reshape(*orig_shape[:-2], n, n)
    return U, H


def _linalg_polar_impl(A, out_U=None, out_H=None):
    _validate_input(A)
    n = A.shape[-1]
    U_shape = A.shape
    H_shape = (*A.shape[:-2], n, n)

    if out_U is not None:
        _check_out(A, out_U, "U")
        _check_out(A, out_H, "H")
        if out_U.shape != U_shape:
            out_U.resize_(U_shape)
        if out_H.shape != H_shape:
            out_H.resize_(H_shape)

    if A.numel() == 0:
        U = out_U
        H = out_H
        if U is None:
            U = torch.empty_like(A, memory_format=torch.contiguous_format)
            H = torch.empty(H_shape, dtype=A.dtype, device=A.device)
        return U, H

    Ac = contiguous(A)

    direct_out = out_U is not None and out_U.is_contiguous() and out_H.is_contiguous()
    if direct_out:
        return _polar_newton(Ac, out_U, out_H)

    U, H = _polar_newton(Ac)

    if out_U is not None:
        _copy_kernel(U, out0=out_U)
        _copy_kernel(H, out0=out_H)
        return out_U, out_H
    return contiguous(U), contiguous(H)


def linalg_polar(A):
    logger.debug("GEMS_KUNLUNXIN LINALG_POLAR")
    return _linalg_polar_impl(A)


def linalg_polar_out(A, *, U, H):
    logger.debug("GEMS_KUNLUNXIN LINALG_POLAR_OUT")
    return _linalg_polar_impl(A, U, H)


__all__ = ["linalg_polar", "linalg_polar_out"]
