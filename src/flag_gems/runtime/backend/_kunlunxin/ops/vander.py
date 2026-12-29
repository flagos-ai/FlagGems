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

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

# Flat 1-D output tile sizes (see wiki kernel-vander-kunlunxin). The output is
# row-major [M, N] and each program owns a contiguous span of the flat buffer,
# so the store is a single block DMA instead of one short strided DMA per row.
_BLOCK_FLOAT = 4096
_BLOCK_DD = 2048
_BLOCK_INT = 1024
_BLOCK_COMPLEX = 2048


@triton.jit
def _vander_flat_kernel(
    x_ptr,
    out_ptr,
    total,
    x_stride,
    N: tl.constexpr,
    INCREASING: tl.constexpr,
    NBITS: tl.constexpr,
    BLOCK: tl.constexpr,
    COMPUTE_DTYPE: tl.constexpr,
):
    # out[row, col] = x[row] ** p, p = col (INCREASING) or N-1-col.
    # Binary exponentiation over the exponent bits keeps the rounding chain
    # logarithmic in p and handles zero / negative bases without a division.
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    mask = offs < total

    row = offs // N
    col = offs % N
    exp = col if INCREASING else (N - 1 - col)
    x = tl.load(x_ptr + row * x_stride, mask=mask, other=1.0).to(COMPUTE_DTYPE)

    acc = tl.full([BLOCK], 1.0, dtype=COMPUTE_DTYPE)
    base = x
    for i in tl.static_range(NBITS):
        bit = ((exp >> i) & 1) != 0
        acc = tl.where(bit, acc * base, acc)
        base = base * base

    tl.store(out_ptr + offs, acc.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _vander_flat_dd_kernel(
    x_ptr,
    out_ptr,
    total,
    x_stride,
    N: tl.constexpr,
    INCREASING: tl.constexpr,
    NBITS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # float32 path with a double-float (hi, lo) accumulator. Binary
    # exponentiation in plain float32 accumulates one rounding per step, which
    # is not enough for large exponents; carrying the residual of every product
    # (exact via fma) keeps ~48 bits and stores a correctly rounded float32.
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    mask = offs < total

    row = offs // N
    col = offs % N
    exp = col if INCREASING else (N - 1 - col)
    x = tl.load(x_ptr + row * x_stride, mask=mask, other=1.0).to(tl.float32)

    res_hi = tl.full([BLOCK], 1.0, dtype=tl.float32)
    res_lo = tl.zeros([BLOCK], dtype=tl.float32)
    base_hi = x
    base_lo = tl.zeros([BLOCK], dtype=tl.float32)
    for i in tl.static_range(NBITS):
        bit = ((exp >> i) & 1) != 0

        prod = res_hi * base_hi
        err = tl.math.fma(res_hi, base_hi, -prod)
        err = err + (res_hi * base_lo + res_lo * base_hi)
        hi = prod + err
        lo = err - (hi - prod)
        res_hi = tl.where(bit, hi, res_hi)
        res_lo = tl.where(bit, lo, res_lo)

        sq = base_hi * base_hi
        sq_err = tl.math.fma(base_hi, base_hi, -sq)
        sq_err = sq_err + 2.0 * base_hi * base_lo
        base_hi = sq + sq_err
        base_lo = sq_err - (base_hi - sq)

    tl.store(out_ptr + offs, res_hi, mask=mask)


@triton.jit
def _vander_flat_int_kernel(
    x_ptr,
    out_ptr,
    total,
    x_stride,
    N: tl.constexpr,
    INCREASING: tl.constexpr,
    NBITS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Exact int64 powers including two's-complement wrap-around, matching
    # ATen's int64 cumprod semantics.
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    mask = offs < total

    row = offs // N
    col = offs % N
    exp = col if INCREASING else (N - 1 - col)
    x = tl.load(x_ptr + row * x_stride, mask=mask, other=1).to(tl.int64)

    acc = tl.full([BLOCK], 1, dtype=tl.int64)
    base = x
    for i in tl.static_range(NBITS):
        bit = ((exp >> i) & 1) != 0
        acc = tl.where(bit, acc * base, acc)
        base = base * base

    tl.store(out_ptr + offs, acc, mask=mask)


@triton.jit
def _vander_flat_complex_kernel(
    xr_ptr,
    xi_ptr,
    outr_ptr,
    outi_ptr,
    total,
    x_stride,
    N: tl.constexpr,
    INCREASING: tl.constexpr,
    NBITS: tl.constexpr,
    BLOCK: tl.constexpr,
    COMPUTE_DTYPE: tl.constexpr,
):
    # Triton has no complex type: carry (re, im) separately and square with
    # (a+bi)^2 = (a^2-b^2, 2ab), avoiding the transcendentals that do not lower
    # on XPU3.
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    mask = offs < total

    row = offs // N
    col = offs % N
    exp = col if INCREASING else (N - 1 - col)
    xr = tl.load(xr_ptr + row * x_stride, mask=mask, other=1.0).to(COMPUTE_DTYPE)
    xi = tl.load(xi_ptr + row * x_stride, mask=mask, other=0.0).to(COMPUTE_DTYPE)

    resr = tl.full([BLOCK], 1.0, dtype=COMPUTE_DTYPE)
    resi = tl.zeros([BLOCK], dtype=COMPUTE_DTYPE)
    baser = xr
    basei = xi
    for i in tl.static_range(NBITS):
        bit = ((exp >> i) & 1) != 0
        nr = resr * baser - resi * basei
        ni = resr * basei + resi * baser
        resr = tl.where(bit, nr, resr)
        resi = tl.where(bit, ni, resi)
        sr = baser * baser - basei * basei
        si = 2.0 * baser * basei
        baser = sr
        basei = si

    tl.store(outr_ptr + offs, resr, mask=mask)
    tl.store(outi_ptr + offs, resi, mask=mask)


def _nbits(n):
    return max(1, int(n - 1).bit_length())


def vander(x, N=None, increasing=False):
    logger.debug("GEMS_KUNLUNXIN VANDER")

    if x.ndim != 1:
        raise RuntimeError("x must be a one-dimensional tensor.")

    if N is not None and N < 0:
        raise RuntimeError("N must be non-negative.")

    M = x.shape[0]
    if N is None:
        N = M

    if x.is_complex():
        out = torch.empty((M, N), dtype=x.dtype, device=x.device)
        if M == 0 or N == 0:
            return out
        xc = x.contiguous()
        xr = xc.real.contiguous()
        xi = xc.imag.contiguous()
        outr = torch.empty((M, N), dtype=xr.dtype, device=x.device)
        outi = torch.empty((M, N), dtype=xr.dtype, device=x.device)
        total = M * N
        compute_dtype = tl.float32 if xr.dtype == torch.float32 else tl.float64
        grid = (triton.cdiv(total, _BLOCK_COMPLEX),)
        _vander_flat_complex_kernel[grid](
            xr,
            xi,
            outr,
            outi,
            total,
            xr.stride(0),
            N=N,
            INCREASING=increasing,
            NBITS=_nbits(N),
            BLOCK=_BLOCK_COMPLEX,
            COMPUTE_DTYPE=compute_dtype,
        )
        out.real.copy_(outr)
        out.imag.copy_(outi)
        return out

    out_dtype = torch.promote_types(x.dtype, torch.long)
    out = torch.empty((M, N), dtype=out_dtype, device=x.device)
    if M == 0 or N == 0:
        return out

    total = M * N
    x_stride = x.stride(0)

    if x.dtype == torch.float32:
        grid = (triton.cdiv(total, _BLOCK_DD),)
        _vander_flat_dd_kernel[grid](
            x,
            out,
            total,
            x_stride,
            N=N,
            INCREASING=increasing,
            NBITS=_nbits(N),
            BLOCK=_BLOCK_DD,
        )
    elif x.is_floating_point():
        compute_dtype = tl.float64 if x.dtype == torch.float64 else tl.float32
        grid = (triton.cdiv(total, _BLOCK_FLOAT),)
        _vander_flat_kernel[grid](
            x,
            out,
            total,
            x_stride,
            N=N,
            INCREASING=increasing,
            NBITS=_nbits(N),
            BLOCK=_BLOCK_FLOAT,
            COMPUTE_DTYPE=compute_dtype,
        )
    else:
        grid = (triton.cdiv(total, _BLOCK_INT),)
        _vander_flat_int_kernel[grid](
            x,
            out,
            total,
            x_stride,
            N=N,
            INCREASING=increasing,
            NBITS=_nbits(N),
            BLOCK=_BLOCK_INT,
        )
    return out
