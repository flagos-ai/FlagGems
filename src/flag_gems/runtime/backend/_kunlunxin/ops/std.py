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

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import dim_compress, libentry
from flag_gems.utils.reduction_helpers import (
    accumulation_dtype,
    fill_scalar_,
    normalize_dims,
)
from flag_gems.utils.variance import (
    check_variance_dtype,
    sqrt_variance,
    variance_mean_from_shift,
    variance_shift,
)

logger = logging.getLogger(__name__)


_FLAT_CHUNK = 8192


@triton.jit
def _std_centered_moments(x, origin, mask, count):
    # Subtract an actual element before taking the mean; this preserves the
    # variation in a large-offset or constant input.
    centered = tl.where(mask, x - origin, 0.0)
    offset_mean = tl.sum(centered, axis=0) / count
    delta = centered - offset_mean
    m2 = tl.sum(tl.where(mask, delta * delta, 0.0), axis=0)
    return origin + offset_mean, m2


@libentry()
@triton.jit
def _std_flat_core_kernel(
    X, Tmp_mean, Tmp_m2, Tmp_direct, CHUNK: tl.constexpr, RETURN_MEAN: tl.constexpr
):
    cdtype: tl.constexpr = (
        tl.float64 if X.dtype.element_ty == tl.float64 else tl.float32
    )
    pid = tl.program_id(0)
    off = pid * CHUNK + tl.arange(0, CHUNK)
    x = tl.load(X + off).to(cdtype)
    if RETURN_MEAN:
        origin = variance_shift(tl.load(X).to(cdtype))
    else:
        origin = tl.load(X + pid * CHUNK).to(cdtype)
    centered = x - origin
    offset_mean = tl.sum(centered, axis=0) / CHUNK
    delta = centered - offset_mean
    if RETURN_MEAN:
        tl.store(Tmp_mean + pid, offset_mean)
        tl.store(Tmp_direct + pid, tl.sum(x, axis=0) / CHUNK)
    else:
        tl.store(Tmp_mean + pid, origin + offset_mean)
    tl.store(Tmp_m2 + pid, tl.sum(delta * delta, axis=0))


@libentry()
@triton.jit
def _std_flat_tail_kernel(
    X,
    Tmp_mean,
    Tmp_m2,
    Tmp_direct,
    start,
    NTAIL,
    TL: tl.constexpr,
    RETURN_MEAN: tl.constexpr,
):
    cdtype: tl.constexpr = (
        tl.float64 if X.dtype.element_ty == tl.float64 else tl.float32
    )
    off = tl.arange(0, TL)
    mask = off < NTAIL
    x = tl.load(X + start + off, mask=mask, other=0.0).to(cdtype)
    if RETURN_MEAN:
        origin = variance_shift(tl.load(X).to(cdtype))
        centered = tl.where(mask, x - origin, 0.0)
        offset_mean = tl.sum(centered, axis=0) / NTAIL
        delta = centered - offset_mean
        m2 = tl.sum(tl.where(mask, delta * delta, 0.0), axis=0)
        tl.store(Tmp_mean, offset_mean)
        tl.store(Tmp_direct, tl.sum(x, axis=0) / NTAIL)
    else:
        origin = tl.load(X + start).to(cdtype)
        mean, m2 = _std_centered_moments(x, origin, mask, NTAIL)
        tl.store(Tmp_mean, mean)
    tl.store(Tmp_m2, m2)


@libentry()
@triton.jit
def _std_flat_merge_kernel(
    X,
    Tmp_mean,
    Tmp_m2,
    Tmp_direct,
    Out,
    Mean,
    N,
    correction,
    nb,
    CHUNK: tl.constexpr,
    NLANES: tl.constexpr,
    RETURN_MEAN: tl.constexpr,
):
    cdtype: tl.constexpr = (
        tl.float64 if Tmp_mean.dtype.element_ty == tl.float64 else tl.float32
    )
    off = tl.arange(0, NLANES)
    mask = off < nb
    mean = tl.load(Tmp_mean + off, mask=mask, other=0.0).to(cdtype)
    m2 = tl.load(Tmp_m2 + off, mask=mask, other=0.0).to(cdtype)
    count = tl.where(mask, tl.minimum(CHUNK, N - off.to(tl.int64) * CHUNK), 0)
    weight = count.to(cdtype)
    origin = tl.load(Tmp_mean).to(cdtype)
    relative = tl.where(mask, mean - origin, 0.0)
    center = tl.sum(relative * (weight / N), axis=0)
    delta = tl.where(mask, relative - center, 0.0)
    variance = tl.sum(m2 + weight * delta * delta, axis=0)
    variance = variance / tl.maximum(N - correction, 0.0)
    if RETURN_MEAN:
        direct = tl.load(Tmp_direct + off, mask=mask, other=0.0).to(cdtype)
        direct_mean = tl.sum(direct * (weight / N), axis=0)
        mean = variance_mean_from_shift(
            variance_shift(tl.load(X).to(cdtype)), origin + center, direct_mean
        )
        tl.store(Out, variance.to(Out.dtype.element_ty))
        tl.store(Mean, mean.to(Mean.dtype.element_ty))
    else:
        tl.store(Out, sqrt_variance(variance).to(Out.dtype.element_ty))


@libentry()
@triton.jit(do_not_specialize=["correction"])
def _std_dim_row_kernel(
    Out,
    Mean,
    X,
    M,
    N,
    correction,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SINGLE_TILE: tl.constexpr,
    RETURN_MEAN: tl.constexpr,
):
    cdtype: tl.constexpr = (
        tl.float64 if X.dtype.element_ty == tl.float64 else tl.float32
    )
    pid = tl.program_id(0)
    rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)[:, None]
    row_mask = rows < M
    rows_c = tl.where(rows < M, rows, M - 1)
    origin = tl.load(X + rows_c * N, mask=row_mask, other=0.0).to(cdtype)
    if SINGLE_TILE:
        cols = tl.arange(0, BLOCK_N)[None, :]
        mask = row_mask & (cols < N)
        x = tl.load(X + rows_c * N + cols, mask=mask, other=0.0).to(cdtype)
        centered = tl.where(mask, x - origin, 0.0)
        offset_mean = tl.sum(centered, axis=1)[:, None] / N
        delta = centered - offset_mean
        m2 = tl.sum(tl.where(mask, delta * delta, 0.0), axis=1)[:, None]
    else:
        # Keep the original row and tile layout. Only a multi-tile row needs
        # a second read; its first pass forms the centered mean and its second
        # pass sums squared deviations without subtracting two large moments.
        acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=cdtype)
        for start_n in range(0, N, BLOCK_N):
            cols = start_n + tl.arange(0, BLOCK_N)[None, :]
            mask = row_mask & (cols < N)
            x = tl.load(X + rows_c * N + cols, mask=mask, other=0.0).to(cdtype)
            acc += tl.where(mask, x - origin, 0.0)
        offset_mean = tl.sum(acc, axis=1)[:, None] / N
        sq_acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=cdtype)
        for start_n in range(0, N, BLOCK_N):
            cols = start_n + tl.arange(0, BLOCK_N)[None, :]
            mask = row_mask & (cols < N)
            x = tl.load(X + rows_c * N + cols, mask=mask, other=0.0).to(cdtype)
            delta = (x - origin) - offset_mean
            sq_acc += tl.where(mask, delta * delta, 0.0)
        m2 = tl.sum(sq_acc, axis=1)[:, None]
    variance = m2 / tl.maximum(N - correction, 0.0)
    if RETURN_MEAN:
        tl.store(Out + rows, variance.to(Out.dtype.element_ty), row_mask)
        tl.store(
            Mean + rows, (origin + offset_mean).to(Mean.dtype.element_ty), row_mask
        )
    else:
        tl.store(Out + rows, sqrt_variance(variance).to(Out.dtype.element_ty), row_mask)


def _std_dim_dispatch(out, x_contiguous, M, N, effective_correction, mean=None):
    BLOCK_N = min(8192, triton.next_power_of_2(N))
    BLOCK_M = min(128, triton.next_power_of_2(M))
    with torch_device_fn.device(x_contiguous.device):
        grid = (triton.cdiv(M, BLOCK_M), 1, 1)
        _std_dim_row_kernel[grid](
            out,
            out if mean is None else mean,
            x_contiguous,
            M,
            N,
            effective_correction,
            BLOCK_M,
            BLOCK_N,
            SINGLE_TILE=N <= BLOCK_N,
            RETURN_MEAN=mean is not None,
        )


def _launch_std_flat(x, out, N, correction, mean=None):
    CHUNK = _FLAT_CHUNK
    nfull = N // CHUNK
    tail = N % CHUNK
    nb = nfull + (1 if tail else 0)
    dtype = accumulation_dtype(x.dtype)
    tmp_mean = torch.empty((nb,), dtype=dtype, device=x.device)
    tmp_m2 = torch.empty_like(tmp_mean)
    tmp_direct = torch.empty_like(tmp_mean) if mean is not None else tmp_mean
    with torch_device_fn.device(x.device):
        if nfull:
            _std_flat_core_kernel[(nfull, 1, 1)](
                x,
                tmp_mean,
                tmp_m2,
                tmp_direct,
                CHUNK,
                RETURN_MEAN=mean is not None,
                buffer_size_limit=2048,
            )
        if tail:
            _std_flat_tail_kernel[(1, 1, 1)](
                x,
                tmp_mean[nfull : nfull + 1],
                tmp_m2[nfull : nfull + 1],
                tmp_direct[nfull : nfull + 1],
                nfull * CHUNK,
                tail,
                triton.next_power_of_2(tail),
                RETURN_MEAN=mean is not None,
            )
        _std_flat_merge_kernel[(1, 1, 1)](
            x,
            tmp_mean,
            tmp_m2,
            tmp_direct,
            out,
            out if mean is None else mean,
            N,
            correction,
            nb,
            CHUNK,
            triton.next_power_of_2(nb),
            RETURN_MEAN=mean is not None,
        )


def std(x, dim=None, *, correction=None, keepdim=False):
    logger.debug("GEMS_KUNLUNXIN STD")
    # The shared FP32 two-value identity avoids rounding away the centered
    # residual in both the standard deviation and its gradient.
    if x.dtype == torch.float32:
        from flag_gems.ops.std import _std_pair_supported
        from flag_gems.ops.std import std as generic_std

        if _std_pair_supported(x, dim, correction):
            return generic_std(x, dim=dim, correction=correction, keepdim=keepdim)

    if x.is_complex() or (torch.is_grad_enabled() and x.requires_grad):
        from flag_gems.ops.std import std as generic_std

        return generic_std(x, dim=dim, correction=correction, keepdim=keepdim)
    check_variance_dtype(x.dtype, "std")
    dims = normalize_dims(x, dim)
    effective_correction = 1.0 if correction is None else float(correction)
    N = math.prod(x.shape[d] for d in dims)
    shape = [1 if d in dims else size for d, size in enumerate(x.shape)]
    final_shape = (
        shape if keepdim else [s for d, s in enumerate(shape) if d not in dims]
    )
    out = torch.empty(final_shape, dtype=x.dtype, device=x.device)
    if out.numel() == 0:
        return out
    if N == 0:
        return fill_scalar_(out, float("nan"))
    if len(dims) == x.ndim:
        _launch_std_flat(x.contiguous(), out, N, effective_correction)
    else:
        x_view = dim_compress(x, dims)
        _std_dim_dispatch(out.view(-1), x_view, out.numel(), N, effective_correction)
    return out
