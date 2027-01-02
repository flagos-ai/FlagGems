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

from flag_gems.ops._fft_r2c import (
    _FAST_FFT_ENABLED,
    _STOCKHAM_MAX_N,
    _fft_bitrev_permute,
    _fft_stockham_stages,
    _fft_stockham_tables,
    _is_power_of_two,
)

logger = logging.getLogger(__name__)


@triton.jit
def _c2r_fft_pow2_kernel(
    z_ptr,
    out_ptr,
    cos_ptr,
    sin_ptr,
    scale,
    n_in,
    N: tl.constexpr,
    LOG2_N: tl.constexpr,
    HAS_SCALE: tl.constexpr,
):
    """One program per row real-output C2R for power-of-two output ``N``.

    A real length-``N`` output can be produced from a Hermitian-extended
    length-``N`` spectrum whose first ``N/2 + 1`` bins are the input.  Writing
    ``Zp`` for the input zero-padded to ``N``, the ATen (``norm=0``) result is::

        x[n] = 2 * Re(FFT(conj(Zp))[n]) - Re(Zp[0]) - Re(Zp[N/2]) * (-1)^n

    a single length-``N`` FFT plus an elementwise epilogue.  Inputs shorter than
    ``N/2 + 1`` (or longer, truncated at ``N/2 + 1``) follow the same formula
    with the missing bins taken as zero.
    """
    row = tl.program_id(0)
    M: tl.constexpr = N // 2
    kp = tl.minimum(n_in, M + 1)
    offs = tl.arange(0, N)
    valid = offs < kp
    row_in = z_ptr + row * 2 * n_in
    zr = tl.load(row_in + 2 * offs, mask=valid, other=0.0).to(tl.float32)
    zi = tl.load(row_in + 2 * offs + 1, mask=valid, other=0.0).to(tl.float32)
    z0 = tl.sum(tl.where(offs == 0, zr, 0.0))
    zM = tl.sum(tl.where(offs == M, zr, 0.0))
    re, im = _fft_stockham_stages(zr, -zi, cos_ptr, sin_ptr, N, LOG2_N)
    re, im = _fft_bitrev_permute(re, im, N, LOG2_N)
    sign = tl.where((offs & 1) == 0, 1.0, -1.0)
    x = 2.0 * re - z0 - zM * sign
    if HAS_SCALE:
        x = x * scale
    tl.store(out_ptr + row * N + offs, x)


@triton.jit
def _c2c_ifft_lastdim_kernel(
    x_ptr,
    out_ptr,
    N,
    BLOCK_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    IS_F64: tl.constexpr,
):
    pid = tl.program_id(0)
    nk = tl.cdiv(N, BLOCK_K)
    row = pid // nk
    k_tile = pid % nk

    k_offs = k_tile * BLOCK_K + tl.arange(0, BLOCK_K)
    k_mask = k_offs < N

    acc_dtype = tl.float64 if IS_F64 else tl.float32
    acc_re = tl.zeros([BLOCK_K], dtype=acc_dtype)
    acc_im = tl.zeros([BLOCK_K], dtype=acc_dtype)

    inv_n = (2.0 * 3.14159265358979323846) / N
    k_f = k_offs.to(acc_dtype)

    row_in = x_ptr + row * N * 2
    for n_start in range(0, N, BLOCK_N):
        n_offs = n_start + tl.arange(0, BLOCK_N)
        n_mask = n_offs < N
        x_re = tl.load(row_in + n_offs * 2, mask=n_mask, other=0.0).to(acc_dtype)
        x_im = tl.load(row_in + n_offs * 2 + 1, mask=n_mask, other=0.0).to(acc_dtype)
        n_f = n_offs.to(acc_dtype)
        angles = (k_f[:, None] * n_f[None, :]) * inv_n
        c = tl.cos(angles)
        s = tl.sin(angles)
        acc_re += tl.sum(x_re[None, :] * c - x_im[None, :] * s, axis=1)
        acc_im += tl.sum(x_re[None, :] * s + x_im[None, :] * c, axis=1)

    row_out = out_ptr + row * N * 2
    tl.store(row_out + k_offs * 2, acc_re, mask=k_mask)
    tl.store(row_out + k_offs * 2 + 1, acc_im, mask=k_mask)


@triton.jit
def _c2r_lastdim_kernel(
    x_ptr,
    out_ptr,
    N_IN,
    M_OUT,
    scale,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    IS_F64: tl.constexpr,
):
    pid = tl.program_id(0)
    nm = tl.cdiv(M_OUT, BLOCK_M)
    row = pid // nm
    m_tile = pid % nm

    m_offs = m_tile * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = m_offs < M_OUT

    acc_dtype = tl.float64 if IS_F64 else tl.float32
    acc = tl.zeros([BLOCK_M], dtype=acc_dtype)

    inv_m = (2.0 * 3.14159265358979323846) / M_OUT
    m_f = m_offs.to(acc_dtype)
    k_limit = M_OUT // 2 + 1
    is_even = (M_OUT % 2) == 0

    row_in = x_ptr + row * N_IN * 2
    for k_start in range(0, k_limit, BLOCK_K):
        k_offs = k_start + tl.arange(0, BLOCK_K)
        k_mask = (k_offs < k_limit) & (k_offs < N_IN)
        x_re = tl.load(row_in + k_offs * 2, mask=k_mask, other=0.0).to(acc_dtype)
        x_im = tl.load(row_in + k_offs * 2 + 1, mask=k_mask, other=0.0).to(acc_dtype)

        k_f = k_offs.to(acc_dtype)
        angles = (m_f[:, None] * k_f[None, :]) * inv_m
        c = tl.cos(angles)
        s = tl.sin(angles)
        term = x_re[None, :] * c - x_im[None, :] * s

        is_dc = k_offs == 0
        is_nyq = is_even & (k_offs == (M_OUT // 2))
        weight = tl.where(is_dc | is_nyq, 1.0, 2.0).to(acc_dtype)
        weight = tl.where(k_mask, weight, 0.0)
        acc += tl.sum(term * weight[None, :], axis=1)

    acc = acc * tl.full([BLOCK_M], scale, dtype=acc_dtype)
    row_out = out_ptr + row * M_OUT
    tl.store(row_out + m_offs, acc, mask=m_mask)


def _run_c2c_ifft_lastdim(x: torch.Tensor) -> torch.Tensor:
    N = x.shape[-1]
    is_f64 = x.dtype == torch.complex128
    fdt = torch.float64 if is_f64 else torch.float32
    if x.numel() == 0:
        return torch.empty_like(x)

    x_f = torch.view_as_real(x.contiguous()).contiguous()
    out_f = torch.empty(list(x.shape) + [2], dtype=fdt, device=x.device)
    rows = x.numel() // N
    block_n = min(64, max(16, triton.next_power_of_2(N)))
    block_k = min(32, max(8, triton.next_power_of_2(N)))
    nk = triton.cdiv(N, block_k)
    _c2c_ifft_lastdim_kernel[(rows * nk,)](
        x_f,
        out_f,
        N,
        BLOCK_K=block_k,
        BLOCK_N=block_n,
        IS_F64=is_f64,
        num_warps=4,
    )
    return torch.view_as_complex(out_f)


def _run_c2r_lastdim(x: torch.Tensor, last_dim_size: int, scale: float) -> torch.Tensor:
    n_in = x.shape[-1]
    is_f64 = x.dtype == torch.complex128
    out_dt = torch.float64 if is_f64 else torch.float32
    out_shape = list(x.shape[:-1]) + [last_dim_size]
    if x.numel() == 0 or last_dim_size == 0:
        return torch.empty(out_shape, dtype=out_dt, device=x.device)

    x_f = torch.view_as_real(x.contiguous()).contiguous()
    out = torch.empty(out_shape, dtype=out_dt, device=x.device)
    rows = x.numel() // n_in

    # Register-resident Stockham path for power-of-two output lengths (fp32).
    if (
        _FAST_FFT_ENABLED
        and not is_f64
        and _is_power_of_two(last_dim_size)
        and 4 <= last_dim_size <= _STOCKHAM_MAX_N
    ):
        cos_t, sin_t = _fft_stockham_tables(last_dim_size, False, x.device)
        _c2r_fft_pow2_kernel[(rows,)](
            x_f,
            out,
            cos_t,
            sin_t,
            scale,
            n_in,
            last_dim_size,
            last_dim_size.bit_length() - 1,
            scale != 1.0,
            num_warps=1,
        )
        return out

    block_m = min(32, max(8, triton.next_power_of_2(last_dim_size)))
    block_k = min(64, max(16, triton.next_power_of_2(n_in)))
    nm = triton.cdiv(last_dim_size, block_m)
    _c2r_lastdim_kernel[(rows * nm,)](
        x_f,
        out,
        n_in,
        last_dim_size,
        scale,
        BLOCK_M=block_m,
        BLOCK_K=block_k,
        IS_F64=is_f64,
        num_warps=4,
    )
    return out


def _apply_along_dim(x: torch.Tensor, d: int, fn) -> torch.Tensor:
    if d == x.ndim - 1:
        return fn(x)
    perm = [i for i in range(x.ndim) if i != d] + [d]
    inv_perm = [0] * x.ndim
    for i, p in enumerate(perm):
        inv_perm[p] = i
    y = fn(x.permute(perm).contiguous())
    return y.permute(inv_perm).contiguous()


def _fft_c2r(
    self: torch.Tensor,
    dim: list[int],
    normalization: int,
    last_dim_size: int,
) -> torch.Tensor:
    logger.debug("GEMS _FFT_C2R")
    if not self.is_complex():
        raise RuntimeError("_fft_c2r expects a complex input tensor")

    dims = [int(d) % self.ndim for d in dim]
    if len(dims) == 0:
        return self.real.contiguous()

    real_dim = dims[-1]
    cplx_dims = dims[:-1]
    m_out = int(last_dim_size)

    n_total = m_out
    for d in cplx_dims:
        n_total *= self.shape[d]

    if normalization == 0:
        scale = 1.0
    elif normalization == 1:
        scale = 1.0 / math.sqrt(n_total) if n_total > 0 else 1.0
    elif normalization == 2:
        scale = 1.0 / n_total if n_total > 0 else 1.0
    else:
        raise RuntimeError(f"Invalid normalization code: {normalization}")

    work = self
    for d in cplx_dims:
        work = _apply_along_dim(work, d, _run_c2c_ifft_lastdim)

    out = _apply_along_dim(work, real_dim, lambda t: _run_c2r_lastdim(t, m_out, scale))
    return out
