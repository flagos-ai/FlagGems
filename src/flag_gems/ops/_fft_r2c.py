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

logger = logging.getLogger(__name__)


@triton.jit
def _r2c_lastdim_kernel(
    x_ptr,
    out_ptr,
    N,
    K,
    scale,
    BLOCK_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    IS_F64: tl.constexpr,
):
    pid = tl.program_id(0)
    nk = tl.cdiv(K, BLOCK_K)
    row = pid // nk
    k_tile = pid % nk

    k_offs = k_tile * BLOCK_K + tl.arange(0, BLOCK_K)
    k_mask = k_offs < K

    acc_dtype = tl.float64 if IS_F64 else tl.float32
    acc_re = tl.zeros([BLOCK_K], dtype=acc_dtype)
    acc_im = tl.zeros([BLOCK_K], dtype=acc_dtype)

    inv_n = (-2.0 * 3.14159265358979323846) / N
    k_f = k_offs.to(acc_dtype)

    row_in = x_ptr + row * N
    for n_start in range(0, N, BLOCK_N):
        n_offs = n_start + tl.arange(0, BLOCK_N)
        n_mask = n_offs < N
        x_vals = tl.load(row_in + n_offs, mask=n_mask, other=0.0).to(acc_dtype)
        n_f = n_offs.to(acc_dtype)
        angles = (k_f[:, None] * n_f[None, :]) * inv_n
        c = tl.cos(angles)
        s = tl.sin(angles)
        acc_re += tl.sum(x_vals[None, :] * c, axis=1)
        acc_im += tl.sum(x_vals[None, :] * s, axis=1)

    scale_v = tl.full([BLOCK_K], scale, dtype=acc_dtype)
    acc_re = acc_re * scale_v
    acc_im = acc_im * scale_v

    row_out = out_ptr + row * K * 2
    tl.store(row_out + k_offs * 2, acc_re, mask=k_mask)
    tl.store(row_out + k_offs * 2 + 1, acc_im, mask=k_mask)


@triton.jit
def _c2c_fft_lastdim_kernel(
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

    inv_n = (-2.0 * 3.14159265358979323846) / N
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


def _run_r2c_lastdim(x: torch.Tensor, onesided: bool, scale: float) -> torch.Tensor:
    N = x.shape[-1]
    K = N // 2 + 1 if onesided else N
    is_f64 = x.dtype == torch.float64
    fdt = torch.float64 if is_f64 else torch.float32
    out_shape = list(x.shape[:-1]) + [K]
    if x.numel() == 0:
        cplx_dt = torch.complex128 if is_f64 else torch.complex64
        return torch.empty(out_shape, dtype=cplx_dt, device=x.device)

    x_contig = x.contiguous()
    out_f = torch.empty(out_shape + [2], dtype=fdt, device=x.device)
    rows = x_contig.numel() // N
    block_n = min(64, max(16, triton.next_power_of_2(N)))
    block_k = min(32, max(8, triton.next_power_of_2(K)))
    nk = triton.cdiv(K, block_k)
    _r2c_lastdim_kernel[(rows * nk,)](
        x_contig,
        out_f,
        N,
        K,
        scale,
        BLOCK_K=block_k,
        BLOCK_N=block_n,
        IS_F64=is_f64,
        num_warps=4,
    )
    return torch.view_as_complex(out_f)


def _run_c2c_fft_lastdim(x: torch.Tensor) -> torch.Tensor:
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
    _c2c_fft_lastdim_kernel[(rows * nk,)](
        x_f,
        out_f,
        N,
        BLOCK_K=block_k,
        BLOCK_N=block_n,
        IS_F64=is_f64,
        num_warps=4,
    )
    return torch.view_as_complex(out_f)


def _apply_along_dim(x: torch.Tensor, d: int, fn) -> torch.Tensor:
    if d == x.ndim - 1:
        return fn(x)
    perm = [i for i in range(x.ndim) if i != d] + [d]
    inv_perm = [0] * x.ndim
    for i, p in enumerate(perm):
        inv_perm[p] = i
    y = fn(x.permute(perm).contiguous())
    return y.permute(inv_perm).contiguous()


def _fft_r2c(
    self: torch.Tensor,
    dim: list[int],
    normalization: int,
    onesided: bool,
) -> torch.Tensor:
    logger.debug("GEMS _FFT_R2C")
    if self.is_complex():
        raise RuntimeError("_fft_r2c expects a real input tensor")

    dims = [int(d) % self.ndim for d in dim]
    if len(dims) == 0:
        cplx_dt = torch.complex128 if self.dtype == torch.float64 else torch.complex64
        return self.to(cplx_dt)

    n_total = 1
    for d in dims:
        n_total *= self.shape[d]

    if normalization == 0:
        scale = 1.0
    elif normalization == 1:
        scale = 1.0 / math.sqrt(n_total) if n_total > 0 else 1.0
    elif normalization == 2:
        scale = 1.0 / n_total if n_total > 0 else 1.0
    else:
        raise RuntimeError(f"Invalid normalization code: {normalization}")

    real_dim = dims[-1]
    cplx_dims = dims[:-1]

    out = _apply_along_dim(
        self, real_dim, lambda t: _run_r2c_lastdim(t, onesided, scale)
    )
    for d in cplx_dims:
        out = _apply_along_dim(out, d, _run_c2c_fft_lastdim)

    return out
