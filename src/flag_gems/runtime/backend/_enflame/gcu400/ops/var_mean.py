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

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import dim_compress, libentry
from flag_gems.utils.reduction_helpers import normalize_dims
from flag_gems.utils.variance import (
    check_variance_dtype,
    variance_center_coordinates,
    variance_mean_from_shift,
    variance_shift,
    welford_combine,
)

from ..utils.config_utils import MAX_GRID_DIM

logger = logging.getLogger(__name__)

# Launch geometry for the dim-reduction path.
#   * The program tile is kept at 32768 elements: larger tiles spill and much
#     larger tiles fail to compile, smaller tiles leave the vector units idle.
#   * BLOCK_N bounds the number of accumulation steps per lane (N / BLOCK_N) and
#     BLOCK_M = 32768 / BLOCK_N therefore trades row parallelism for column
#     width. Measured on GCU400 the best split moves towards wider row tiles for
#     short reductions and towards wider column tiles for long reductions.
_DIM_PATH_ELEMS_PER_TILE = 32768
_DIM_PATH_BLOCK_M_CAP = 128
_DIM_PATH_MIN_BLOCK_N = 256
_DIM_PATH_MAX_BLOCK_N = 1024
_DIM_PATH_NUM_WARPS = 4


@libentry()
@triton.jit(do_not_specialize=["correction"])
def var_mean_kernel(
    X,
    Var,
    Mean,
    M,
    N,
    correction,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    num_stages: tl.constexpr = 1,
):
    pid_m = tl.program_id(0)
    step = tl.num_programs(0)
    num_tile = (M + BLOCK_M - 1) // BLOCK_M
    for tile_id in tl.range(pid_m, num_tile, step, num_stages=num_stages):
        m_offset = tile_id * BLOCK_M + tl.arange(0, BLOCK_M)
        row_mask = m_offset < M

        origin = variance_shift(
            tl.load(X + m_offset * N, row_mask, other=0.0).to(tl.float32)
        )
        _sum = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
        direct = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
        for col_off in tl.range(0, N, BLOCK_N):
            n_offset = col_off + tl.arange(0, BLOCK_N)
            offset = m_offset[:, None] * N + n_offset[None, :]
            mask = (m_offset[:, None] < M) & (n_offset[None, :] < N)
            x = tl.load(X + offset, mask, other=0.0).to(tl.float32)
            _sum += tl.where(mask, x - origin[:, None], 0.0)
            direct += x
        offset_mean = tl.sum(_sum, axis=1) / N
        mean = variance_mean_from_shift(origin, offset_mean, tl.sum(direct, axis=1) / N)
        _m2 = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
        for col_off in tl.range(0, N, BLOCK_N):
            n_offset = col_off + tl.arange(0, BLOCK_N)
            offset = m_offset[:, None] * N + n_offset[None, :]
            mask = (m_offset[:, None] < M) & (n_offset[None, :] < N)
            x = tl.load(X + offset, mask, other=0.0).to(tl.float32)
            delta = (x - origin[:, None]) - offset_mean[:, None]
            _m2 += tl.where(mask, delta * delta, 0.0)
        var = tl.sum(_m2, axis=1) / tl.maximum(N - correction, 0.0)

        tl.store(Mean + m_offset, mean, row_mask)
        tl.store(Var + m_offset, var, row_mask)


@libentry()
@triton.jit
def var_mean_global_kernel_1(
    X,
    Mid_sum,
    Mid_sum2,
    Mid_direct,
    M,
    BLOCK_SIZE: tl.constexpr,
    num_stages: tl.constexpr = 1,
):
    pid = tl.program_id(0)
    num_prog = tl.num_programs(0)
    num_tile = (M + BLOCK_SIZE - 1) // BLOCK_SIZE
    origin = variance_shift(tl.load(X).to(tl.float32))
    for tile_id in tl.range(pid, num_tile, num_prog, num_stages=num_stages):
        offset = tile_id * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offset < M
        x = tl.load(X + offset, mask=mask, other=0.0).to(tl.float32)
        count = tl.minimum(BLOCK_SIZE, M - tile_id * BLOCK_SIZE)
        centered = tl.where(mask, x - origin, 0.0)
        offset_mean = tl.sum(centered, axis=0) / count
        delta = centered - offset_mean
        m2 = tl.sum(tl.where(mask, delta * delta, 0.0), axis=0)
        tl.store(Mid_sum + tile_id, offset_mean)
        tl.store(Mid_sum2 + tile_id, m2)
        tl.store(Mid_direct + tile_id, tl.sum(x, axis=0) / count)


@libentry()
@triton.jit(do_not_specialize=["correction"])
def var_mean_global_kernel_2(
    X,
    Mid_sum,
    Mid_sum2,
    Mid_direct,
    Var,
    Mean,
    N,
    correction,
    MID_SIZE,
    BLOCK_SIZE: tl.constexpr,
    BLOCK_MID: tl.constexpr,
):
    offset = tl.arange(0, BLOCK_MID)
    mask = offset < MID_SIZE
    partial_sum = tl.load(Mid_sum + offset, mask=mask, other=0.0).to(tl.float32)
    partial_sum2 = tl.load(Mid_sum2 + offset, mask=mask, other=0.0).to(tl.float32)

    count = tl.where(
        mask, tl.minimum(BLOCK_SIZE, N - offset.to(tl.int64) * BLOCK_SIZE), 0
    ).to(tl.float32)
    offset_mean, _, m2 = tl.reduce(
        (partial_sum, count, partial_sum2), axis=0, combine_fn=welford_combine
    )
    direct = tl.load(Mid_direct + offset, mask=mask, other=0.0).to(tl.float32)
    mean = variance_mean_from_shift(
        variance_shift(tl.load(X).to(tl.float32)),
        offset_mean,
        tl.sum(direct * (count / N)),
    )
    var = m2 / tl.maximum(N - correction, 0.0)

    tl.store(Mean, mean)
    tl.store(Var, var)


def _dim_path_geometry(reduction_len):
    """Pick (BLOCK_N, BLOCK_M) for a reduction of length ``reduction_len``.

    Short reductions are covered by a single column tile so that no accumulate
    loop is entered at all. For longer ones the column tile is widened up to
    ``_DIM_PATH_MAX_BLOCK_N``, which cuts the per-lane accumulate depth to about
    1/16 of the reduction length, and BLOCK_M absorbs the remaining tile budget.
    """
    if reduction_len <= _DIM_PATH_MIN_BLOCK_N:
        block_n = triton.next_power_of_2(reduction_len)
    else:
        block_n = min(
            _DIM_PATH_MAX_BLOCK_N,
            max(_DIM_PATH_MIN_BLOCK_N, triton.next_power_of_2(reduction_len) // 16),
        )
    block_m = max(
        1,
        min(_DIM_PATH_BLOCK_M_CAP, _DIM_PATH_ELEMS_PER_TILE // block_n),
    )
    return block_n, block_m


def var_mean(x, dim=None, *, correction=None, keepdim=False):
    logger.debug("GEMS_ENFLAME_GCU400 VAR_MEAN")
    check_variance_dtype(x.dtype, "var_mean")
    if x.numel() == 0 or x.dtype == torch.float64:
        from flag_gems.ops.var_mean import _var_mean_forward

        return _var_mean_forward(x, dim, correction=correction, keepdim=keepdim)
    if correction is None:
        correction = 1.0

    dim = normalize_dims(x, dim)
    if len(dim) == x.ndim:
        shape = [1] * x.ndim
        N = x.numel()
        var = torch.empty(shape, dtype=x.dtype, device=x.device)
        mean = torch.empty(shape, dtype=x.dtype, device=x.device)

        block_size = 32 * 64
        if N < 24 * 16 * 1024:
            block_size = 16 * 1024
        elif N >= 24 * 32 * 1024 and N < 24 * 64 * 1024:
            block_size = 32 * 1024
        elif N >= 24 * 64 * 1024:
            block_size = 64 * 1024

        mid_size = triton.cdiv(N, block_size)
        block_mid = triton.next_power_of_2(mid_size)
        num_stages = 1
        if mid_size > 4 * 24:
            num_stages = 3

        mid_sum = torch.empty([mid_size], dtype=torch.float32, device=x.device)
        mid_sum2 = torch.empty([mid_size], dtype=torch.float32, device=x.device)
        mid_direct = torch.empty_like(mid_sum2)
        x = x.contiguous()

        grid_size = min(mid_size, 8)

        with torch_device_fn.device(x.device):
            var_mean_global_kernel_1[(grid_size, 1, 1)](
                x,
                mid_sum,
                mid_sum2,
                mid_direct,
                N,
                BLOCK_SIZE=block_size,
                num_stages=num_stages,
                num_warps=1,
            )
            var_mean_global_kernel_2[(1, 1, 1)](
                x,
                mid_sum,
                mid_sum2,
                mid_direct,
                var,
                mean,
                N,
                correction,
                mid_size,
                BLOCK_SIZE=block_size,
                BLOCK_MID=block_mid,
                num_warps=1,
            )
    else:
        shape = list(x.shape)
        x = dim_compress(x, dim)
        N = 1
        for i in dim:
            N *= shape[i]
            shape[i] = 1
        M = x.numel() // N
        var = torch.empty(shape, dtype=x.dtype, device=x.device)
        mean = torch.empty(shape, dtype=x.dtype, device=x.device)

        BLOCK_N, BLOCK_M = _dim_path_geometry(N)

        num_stages = 1

        grid_m = min(triton.cdiv(M, BLOCK_M), MAX_GRID_DIM)

        with torch_device_fn.device(x.device):
            var_mean_kernel[(grid_m,)](
                x,
                var,
                mean,
                M,
                N,
                correction,
                BLOCK_M=BLOCK_M,
                BLOCK_N=BLOCK_N,
                num_stages=num_stages,
                num_warps=_DIM_PATH_NUM_WARPS,
            )

    if not keepdim:
        var = var.squeeze(dim=dim)
        mean = mean.squeeze(dim=dim)
    return var, mean


_MAX_BWD_BLOCK = 4096
_MAX_BWD_GRID = 65535


def _bwd_next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


def _bwd_tile(n):
    return min(_MAX_BWD_BLOCK, max(16, _bwd_next_pow2(n)))


@triton.jit
def _vm_bwd_coefficients(
    gv, gm, N, correction: tl.constexpr, ACC64: tl.constexpr, EMPTY_DIMS: tl.constexpr
):
    dtype: tl.constexpr = tl.float64 if ACC64 else tl.float32
    gv = gv.to(dtype)
    gm = gm.to(dtype)
    n = tl.full((), N, dtype)
    extent = tl.full((), 1, dtype) if EMPTY_DIMS else n
    dof = extent - tl.full((), correction, dtype)
    return gv, (2.0 * gv) / dof, gm / n


@triton.jit
def _vm_bwd_row_kernel(
    x_ptr,
    out_ptr,
    gv_ptr,
    gm_ptr,
    N,
    ROWS,
    correction: tl.constexpr,
    BLOCK_K: tl.constexpr,
    EXACT: tl.constexpr,
    I64: tl.constexpr,
    ACC64: tl.constexpr,
    DEGEN: tl.constexpr,
    EMPTY_DIMS: tl.constexpr,
):
    # Grid is clamped to 65535, so each program strides over rows.
    pid = tl.program_id(0)
    step = tl.num_programs(0)
    et = out_ptr.dtype.element_ty
    for row in tl.range(pid, ROWS, step):
        if I64:
            base = row.to(tl.int64) * N
        else:
            base = row * N

        gv, a, c0 = _vm_bwd_coefficients(
            tl.load(gv_ptr + row),
            tl.load(gm_ptr + row),
            N,
            correction,
            ACC64,
            EMPTY_DIMS,
        )

        # Keep the mean in coordinates relative to a safe row origin.
        # Reconstructing the rounded absolute FP32 mean loses the residual
        # that the variance gradient needs for a large common offset.
        raw_origin = tl.load(x_ptr + base)
        origin = raw_origin.to(tl.float64) if ACC64 else raw_origin.to(tl.float32)
        if DEGEN:
            # Preserve ATen's existing nonpositive-dof equality convention.
            origin = tl.full((), 0.0, tl.float64 if ACC64 else tl.float32)
        else:
            origin = variance_shift(origin)
        if EXACT:
            cols = tl.arange(0, BLOCK_K)
            raw = tl.load(x_ptr + base + cols)
            raw_x = raw.to(tl.float64) if ACC64 else raw.to(tl.float32)
            x = raw_x - origin
            offset_mean = tl.sum(x, 0) / N
            if not DEGEN:
                origin, offset_mean = variance_center_coordinates(
                    origin, offset_mean, tl.sum(raw_x, 0) / N
                )
                x = raw_x - origin
            if DEGEN:
                res = gv * tl.where(x == offset_mean, float("nan"), float("inf"))
            else:
                res = a * (x - offset_mean) + c0
            tl.store(out_ptr + base + cols, res.to(et))
        else:
            if ACC64:
                acc = tl.zeros([BLOCK_K], dtype=tl.float64)
            else:
                acc = tl.zeros([BLOCK_K], dtype=tl.float32)
            if not DEGEN:
                direct_acc = tl.zeros(
                    [BLOCK_K], dtype=tl.float64 if ACC64 else tl.float32
                )
            for k0 in range(0, N, BLOCK_K):
                cols = k0 + tl.arange(0, BLOCK_K)
                raw = tl.load(x_ptr + base + cols, mask=cols < N, other=0.0)
                raw_x = raw.to(tl.float64) if ACC64 else raw.to(tl.float32)
                acc = acc + tl.where(cols < N, raw_x - origin, 0.0)
                if not DEGEN:
                    direct_acc = direct_acc + tl.where(cols < N, raw_x, 0.0)
            offset_mean = tl.sum(acc, 0) / N
            if not DEGEN:
                origin, offset_mean = variance_center_coordinates(
                    origin, offset_mean, tl.sum(direct_acc, 0) / N
                )
            for k0 in range(0, N, BLOCK_K):
                cols = k0 + tl.arange(0, BLOCK_K)
                mask = cols < N
                raw = tl.load(x_ptr + base + cols, mask=mask, other=0.0)
                x = (raw.to(tl.float64) if ACC64 else raw.to(tl.float32)) - origin
                if DEGEN:
                    res = gv * tl.where(x == offset_mean, float("nan"), float("inf"))
                else:
                    res = a * (x - offset_mean) + c0
                tl.store(out_ptr + base + cols, res.to(et), mask=mask)


@triton.jit
def _vm_bwd_gen_kernel(
    x_ptr,
    out_ptr,
    gv_ptr,
    gm_ptr,
    N,
    GROUPS,
    correction: tl.constexpr,
    BLOCK_K: tl.constexpr,
    NKEEP: tl.constexpr,
    NRED: tl.constexpr,
    KEEP_SHAPE: tl.constexpr,
    KEEP_STRIDE: tl.constexpr,
    RED_SHAPE: tl.constexpr,
    RED_STRIDE: tl.constexpr,
    ACC64: tl.constexpr,
    DEGEN: tl.constexpr,
    EMPTY_DIMS: tl.constexpr,
):
    pid = tl.program_id(0)
    step = tl.num_programs(0)
    et = out_ptr.dtype.element_ty
    for j in tl.range(pid, GROUPS, step):
        gv, a, c0 = _vm_bwd_coefficients(
            tl.load(gv_ptr + j), tl.load(gm_ptr + j), N, correction, ACC64, EMPTY_DIMS
        )

        # Reversed so the row-major decode matches grad_var's group ordering.
        base = 0
        rem = j
        for i in tl.static_range(NKEEP):
            s = KEEP_SHAPE[i]
            st = KEEP_STRIDE[i]
            base = base + (rem % s).to(tl.int64) * st
            rem = rem // s

        # Keep the mean in coordinates relative to a safe row origin.
        # Reconstructing the rounded absolute FP32 mean loses the residual
        # that the variance gradient needs for a large common offset.
        raw_origin = tl.load(x_ptr + base)
        origin = raw_origin.to(tl.float64) if ACC64 else raw_origin.to(tl.float32)
        if DEGEN:
            # Preserve ATen's existing nonpositive-dof equality convention.
            origin = tl.full((), 0.0, tl.float64 if ACC64 else tl.float32)
        else:
            origin = variance_shift(origin)
        if ACC64:
            acc = tl.zeros([BLOCK_K], dtype=tl.float64)
        else:
            acc = tl.zeros([BLOCK_K], dtype=tl.float32)
        if not DEGEN:
            direct_acc = tl.zeros([BLOCK_K], dtype=tl.float64 if ACC64 else tl.float32)
        for k0 in range(0, N, BLOCK_K):
            t = k0 + tl.arange(0, BLOCK_K)
            rt = t
            off = base + tl.zeros([BLOCK_K], dtype=tl.int64)
            for i in tl.static_range(NRED):
                s = RED_SHAPE[i]
                st = RED_STRIDE[i]
                off = off + (rt % s).to(tl.int64) * st
                rt = rt // s
            raw = tl.load(x_ptr + off, mask=t < N, other=0.0)
            raw_x = raw.to(tl.float64) if ACC64 else raw.to(tl.float32)
            acc = acc + tl.where(t < N, raw_x - origin, 0.0)
            if not DEGEN:
                direct_acc = direct_acc + tl.where(t < N, raw_x, 0.0)

        offset_mean = tl.sum(acc, 0) / N
        if not DEGEN:
            origin, offset_mean = variance_center_coordinates(
                origin, offset_mean, tl.sum(direct_acc, 0) / N
            )

        for k0 in range(0, N, BLOCK_K):
            t = k0 + tl.arange(0, BLOCK_K)
            rt = t
            off = base + tl.zeros([BLOCK_K], dtype=tl.int64)
            for i in tl.static_range(NRED):
                s = RED_SHAPE[i]
                st = RED_STRIDE[i]
                off = off + (rt % s).to(tl.int64) * st
                rt = rt // s
            m = t < N
            raw = tl.load(x_ptr + off, mask=m, other=0.0)
            xv = (raw.to(tl.float64) if ACC64 else raw.to(tl.float32)) - origin
            if DEGEN:
                res = gv * tl.where(xv == offset_mean, float("nan"), float("inf"))
            else:
                res = a * (xv - offset_mean) + c0
            tl.store(out_ptr + off, res.to(et), mask=m)


def var_mean_backward(
    grad_var: torch.Tensor,
    grad_mean: torch.Tensor,
    self: torch.Tensor,
    dim=None,
    correction: float = 1.0,
    keepdim: bool = False,
) -> torch.Tensor:
    logger.debug("GEMS_ENFLAME_GCU400 VAR_MEAN_BACKWARD")
    x = self
    ndim = x.ndim
    shape = list(x.shape)

    empty_dims = isinstance(dim, (tuple, list)) and not dim
    red = sorted(normalize_dims(x, dim))
    red_set = set(red)
    keep = [d for d in range(ndim) if d not in red_set]

    N = 1
    for d in red:
        N *= shape[d]

    out = torch.empty_like(x)
    if out.numel() == 0:
        return out
    gv = grad_var.contiguous().reshape(-1)
    gm = grad_mean.contiguous().reshape(-1)

    corr = 1.0 if correction is None else float(correction)
    acc64 = x.dtype == torch.float64
    degen = (dim is None or ndim == 0) and (N - corr) <= 0

    # View layouts with holes or stride 0 get dense copies so strides are valid.
    if x.stride() != out.stride():
        x = x.contiguous()
        out = torch.empty_like(x)

    p = len(red)
    if x.is_contiguous() and red == list(range(ndim - p, ndim)):
        block = _bwd_tile(N)
        rows = out.numel() // N
        _vm_bwd_row_kernel[(min(rows, _MAX_BWD_GRID),)](
            x,
            out,
            gv,
            gm,
            N,
            rows,
            corr,
            BLOCK_K=block,
            EXACT=block == N,
            I64=bool(out.numel() >= 2**31),
            ACC64=acc64,
            DEGEN=degen,
            EMPTY_DIMS=empty_dims,
            num_warps=4,
        )
        return out

    keep_shape = tuple(shape[d] for d in reversed(keep))
    keep_stride = tuple(x.stride(d) for d in reversed(keep))
    red_shape = tuple(shape[d] for d in red)
    red_stride = tuple(x.stride(d) for d in red)
    groups = out.numel() // N

    _vm_bwd_gen_kernel[(min(groups, _MAX_BWD_GRID),)](
        x,
        out,
        gv,
        gm,
        N,
        groups,
        corr,
        BLOCK_K=_bwd_tile(N) if N <= 1024 else 1024,
        NKEEP=len(keep),
        NRED=len(red),
        KEEP_SHAPE=keep_shape,
        KEEP_STRIDE=keep_stride,
        RED_SHAPE=red_shape,
        RED_STRIDE=red_stride,
        ACC64=acc64,
        DEGEN=degen,
        EMPTY_DIMS=empty_dims,
        num_warps=4,
    )
    return out
