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

"""Triton implementation of aten::cholesky_inverse.

Reference semantics:
    out = inverse(A) where A = L L^T (upper=False, L read from the lower
    triangle of ``self``) or A = U^T U (upper=True, U read from the upper
    triangle of ``self``).  The untouched triangle is ignored, exactly like
    LAPACK potri.  The result is a full symmetric positive definite matrix with
    the same shape/dtype/device as the input.  An empty input returns ``self``
    itself (Python object and storage identity).

Math:
    With L = self (lower) or L = self^T (upper), A = L L^T so
        A^-1 = L^-T L^-1 = Z^T Z,   Z = L^-1.
    Z is produced by forward substitution, row by row:
        z_i = (e_i - sum_{k<i} L[i,k] z_k) / L[i,i]
    and the Gram matrix X = sum_i z_i z_i^T is accumulated in the same loop,
    so a single kernel launch computes the whole inverse.
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.ops.cholesky_inverse import cholesky_inverse as default_cholesky_inverse
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(
    f'flag_gems.runtime.backend._mthreads.ops.{__name__.split(".")[-1]}'
)

_SUPPORTED_DTYPES = {torch.float32}


# ---------------------------------------------------------------------------
# Small/medium n: one program per matrix, whole tile resident in registers.
# ---------------------------------------------------------------------------
@libentry()
@triton.jit
def _chol_inv_tile(
    L_ptr,
    O_ptr,
    n,
    stride_b,
    stride_m,
    stride_n,
    BLOCK_N: tl.constexpr,
    COMPUTE_DTYPE: tl.constexpr,
    OUT_DTYPE: tl.constexpr,
):
    pid = tl.program_id(0)
    rows = tl.arange(0, BLOCK_N)
    cols = tl.arange(0, BLOCK_N)
    base = pid.to(tl.int64) * stride_b

    X = tl.zeros((BLOCK_N, BLOCK_N), dtype=COMPUTE_DTYPE)
    Z = tl.zeros((BLOCK_N, BLOCK_N), dtype=COMPUTE_DTYPE)

    for i in range(0, n):
        # Row i of L, strictly below the diagonal only.
        row = tl.load(
            L_ptr + base + i * stride_m + cols * stride_n,
            mask=cols < i,
            other=0.0,
        ).to(COMPUTE_DTYPE)
        lii = tl.load(L_ptr + base + i * (stride_m + stride_n)).to(COMPUTE_DTYPE)
        # sum_{k<i} L[i,k] * z_k
        s = tl.sum(row[:, None] * Z, axis=0)
        zi = (tl.where(cols == i, 1.0, 0.0).to(COMPUTE_DTYPE) - s) / lii
        Z = tl.where(rows[:, None] == i, zi[None, :], Z)
        X += zi[:, None] * zi[None, :]

    o_base = pid.to(tl.int64) * (n * n)
    off = o_base + rows[:, None] * n + cols[None, :]
    tl.store(
        O_ptr + off,
        X.to(OUT_DTYPE),
        mask=(rows[:, None] < n) & (cols[None, :] < n),
    )


# ---------------------------------------------------------------------------
# Large n: kernel 1 builds Z = L^-1 (scratch, full n x n, contiguous) in
# independent column panels; forward substitution is column separable.
# ---------------------------------------------------------------------------
@libentry()
@triton.jit
def _trinv_panel(
    L_ptr,
    Z_ptr,
    n,
    stride_b,
    stride_m,
    stride_n,
    BLOCK_N: tl.constexpr,
    BS: tl.constexpr,
    COMPUTE_DTYPE: tl.constexpr,
):
    pid = tl.program_id(0)
    pj = tl.program_id(1)
    rows = tl.arange(0, BLOCK_N)
    ccols = pj * BS + tl.arange(0, BS)
    base = pid.to(tl.int64) * stride_b
    z_base = pid.to(tl.int64) * n * n

    Zp = tl.zeros((BLOCK_N, BS), dtype=COMPUTE_DTYPE)
    for i in range(0, n):
        row = tl.load(
            L_ptr + base + i * stride_m + rows * stride_n,
            mask=rows < i,
            other=0.0,
        ).to(COMPUTE_DTYPE)
        lii = tl.load(L_ptr + base + i * (stride_m + stride_n)).to(COMPUTE_DTYPE)
        s = tl.sum(row[:, None] * Zp, axis=0)
        zi = (tl.where(ccols == i, 1.0, 0.0).to(COMPUTE_DTYPE) - s) / lii
        Zp = tl.where(rows[:, None] == i, zi[None, :], Zp)
        tl.store(Z_ptr + z_base + i * n + ccols, zi, mask=ccols < n)


# ---------------------------------------------------------------------------
# Large n: kernel 2 forms X = Z^T Z tile by tile.
# ---------------------------------------------------------------------------
@libentry()
@triton.jit
def _gram_block(
    Z_ptr,
    O_ptr,
    n,
    BS: tl.constexpr,
    BLOCK_I: tl.constexpr,
    COMPUTE_DTYPE: tl.constexpr,
    OUT_DTYPE: tl.constexpr,
):
    pid = tl.program_id(0)
    pr = tl.program_id(1)
    pc = tl.program_id(2)
    rows = pr * BS + tl.arange(0, BS)
    cols = pc * BS + tl.arange(0, BS)
    zb = pid.to(tl.int64) * n * n

    acc = tl.zeros((BS, BS), dtype=COMPUTE_DTYPE)
    for i0 in range(0, n, BLOCK_I):
        idx = i0 + tl.arange(0, BLOCK_I)
        m_i = idx < n
        a = tl.load(
            Z_ptr + zb + idx[:, None] * n + rows[None, :],
            mask=m_i[:, None] & (rows < n)[None, :],
            other=0.0,
        )
        b = tl.load(
            Z_ptr + zb + idx[:, None] * n + cols[None, :],
            mask=m_i[:, None] & (cols < n)[None, :],
            other=0.0,
        )
        acc += tl.sum(a[:, :, None] * b[:, None, :], axis=0)

    tl.store(
        O_ptr + pid.to(tl.int64) * n * n + rows[:, None] * n + cols[None, :],
        acc.to(OUT_DTYPE),
        mask=(rows < n)[:, None] & (cols < n)[None, :],
    )


def _next_pow2(v):
    p = 1
    while p < v:
        p *= 2
    return p


def cholesky_inverse(self, upper=False):
    logger.debug("GEMS_MTHREADS CHOLESKY_INVERSE")
    if (
        self.device.type != "musa"
        or self.dtype not in _SUPPORTED_DTYPES
        or self.numel() == 0
        or self.dim() < 2
        or self.shape[-2] != self.shape[-1]
        or (not self.is_contiguous() and not self.transpose(-1, -2).is_contiguous())
    ):
        return default_cholesky_inverse(self, upper=upper)

    x = self if not upper else self.transpose(-1, -2)

    n = x.shape[-1]
    stride_m = x.stride(-2)
    stride_n = x.stride(-1)
    if x.dim() >= 3:
        stride_b = x.stride(-3)
        B = 1
        for d in x.shape[:-2]:
            B *= d
    else:
        stride_b = 0
        B = 1

    out = torch.empty(x.shape, dtype=x.dtype, device=x.device)

    compute_dtype = tl.float32
    out_dtype = tl.float32

    with torch_device_fn.device(self.device):
        if n <= 64:
            block_n = _next_pow2(max(n, 1))
            # Keep the full small matrix resident; larger tiles need more warps.
            num_warps = 1 if block_n <= 16 else (2 if block_n <= 32 else 8)
            _chol_inv_tile[(B,)](
                x,
                out,
                n,
                stride_b,
                stride_m,
                stride_n,
                BLOCK_N=block_n,
                COMPUTE_DTYPE=compute_dtype,
                OUT_DTYPE=out_dtype,
                num_warps=num_warps,
            )
        else:
            block_n = _next_pow2(n)
            # A 16-column panel bounds register use during triangular substitution.
            bs = 16
            cb = (n + bs - 1) // bs
            z = torch.empty((B * n * n,), dtype=x.dtype, device=x.device)
            _trinv_panel[(B, cb)](
                x,
                z,
                n,
                stride_b,
                stride_m,
                stride_n,
                BLOCK_N=block_n,
                BS=bs,
                COMPUTE_DTYPE=compute_dtype,
                num_warps=4,
            )
            _gram_block[(B, cb, cb)](
                z,
                out,
                n,
                BS=bs,
                BLOCK_I=16,
                COMPUTE_DTYPE=compute_dtype,
                OUT_DTYPE=out_dtype,
                num_warps=2,
            )
    return out
