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
from flag_gems.utils.reduction_helpers import (
    contiguous_cast,
    fill_scalar_,
    normalize_dims,
)
from flag_gems.utils.variance import (
    check_variance_dtype,
    variance_mean_from_shift,
    variance_shift,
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
    cdtype: tl.constexpr = (
        tl.float64 if X.dtype.element_ty == tl.float64 else tl.float32
    )
    for tile_id in tl.range(pid_m, num_tile, step, num_stages=num_stages):
        m_offset = tile_id * BLOCK_M + tl.arange(0, BLOCK_M)
        row_mask = m_offset < M
        safe_m = tl.minimum(m_offset, M - 1)
        origin = tl.load(X + safe_m * N).to(cdtype)
        origin = variance_shift(origin)

        mean_res = tl.zeros([BLOCK_M], dtype=cdtype)
        m2 = tl.zeros([BLOCK_M], dtype=cdtype)
        count_acc = tl.zeros([BLOCK_M], dtype=cdtype)
        direct_acc = tl.zeros([BLOCK_M], dtype=cdtype)
        for col_off in tl.range(0, N, BLOCK_N, num_stages=num_stages):
            n_offset = col_off + tl.arange(0, BLOCK_N)
            col_mask = n_offset < N
            offset = safe_m[:, None] * N + n_offset[None, :]
            mask = row_mask[:, None] & col_mask[None, :]
            x = tl.load(X + offset, mask=mask, other=0.0).to(cdtype)
            centered = tl.where(mask, x - origin[:, None], 0.0)
            cnt = tl.sum(col_mask.to(cdtype), axis=0)
            chunk_mean = tl.sum(centered, axis=1) / cnt
            delta = tl.where(mask, centered - chunk_mean[:, None], 0.0)
            chunk_m2 = tl.sum(delta * delta, axis=1)
            direct = tl.sum(tl.where(mask, x, 0.0), axis=1)

            new_count = count_acc + cnt
            diff = chunk_mean - mean_res
            mean_res = mean_res + diff * cnt / new_count
            m2 = m2 + chunk_m2 + diff * diff * count_acc * cnt / new_count
            count_acc = new_count
            direct_acc = direct_acc + direct

        mean = variance_mean_from_shift(origin, mean_res, direct_acc / N)
        var = m2 / tl.maximum(N - correction, 0.0)

        tl.store(Mean + m_offset, mean, row_mask)
        tl.store(Var + m_offset, var, row_mask)


@libentry()
@triton.jit
def var_mean_global_kernel_1(
    X,
    Mid_mean,
    Mid_m2,
    Mid_count,
    Mid_direct,
    M,
    BLOCK_SIZE: tl.constexpr,
    num_stages: tl.constexpr = 1,
):
    pid = tl.program_id(0)
    num_prog = tl.num_programs(0)
    num_tile = (M + BLOCK_SIZE - 1) // BLOCK_SIZE
    cdtype: tl.constexpr = (
        tl.float64 if X.dtype.element_ty == tl.float64 else tl.float32
    )
    shift = variance_shift(tl.load(X).to(cdtype))
    for tile_id in tl.range(pid, num_tile, num_prog, num_stages=num_stages):
        offset = tile_id * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offset < M
        x = tl.load(X + offset, mask=mask, other=0.0).to(cdtype)
        centered = tl.where(mask, x - shift, 0.0)
        count = tl.sum(mask.to(cdtype), axis=0)
        average = tl.sum(centered, axis=0) / count
        delta = tl.where(mask, centered - average, 0.0)
        m2 = tl.sum(delta * delta, axis=0)
        direct = tl.sum(tl.where(mask, x, 0.0), axis=0)
        tl.store(Mid_mean + tile_id, average)
        tl.store(Mid_m2 + tile_id, m2)
        tl.store(Mid_count + tile_id, count)
        tl.store(Mid_direct + tile_id, direct)


@libentry()
@triton.jit(do_not_specialize=["correction"])
def var_mean_global_kernel_2(
    X,
    Mid_mean,
    Mid_m2,
    Mid_count,
    Mid_direct,
    Var,
    Mean,
    N,
    correction,
    MID_SIZE,
    BLOCK_MID: tl.constexpr,
):
    cdtype: tl.constexpr = (
        tl.float64 if X.dtype.element_ty == tl.float64 else tl.float32
    )
    offset = tl.arange(0, BLOCK_MID)
    mask = offset < MID_SIZE
    average = tl.load(Mid_mean + offset, mask=mask, other=0.0).to(cdtype)
    m2 = tl.load(Mid_m2 + offset, mask=mask, other=0.0).to(cdtype)
    count = tl.load(Mid_count + offset, mask=mask, other=0.0).to(cdtype)
    direct = tl.load(Mid_direct + offset, mask=mask, other=0.0).to(cdtype)

    offset_mean = tl.sum(average * count, axis=0) / N
    delta = average - offset_mean
    nvar = tl.sum(m2 + count * delta * delta, axis=0)
    direct_mean = tl.sum(direct, axis=0) / N
    shift = variance_shift(tl.load(X).to(cdtype))
    mean = variance_mean_from_shift(shift, offset_mean, direct_mean)
    var = nvar / tl.maximum(N - correction, 0.0)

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


def _var_mean_fwd_bridge(ctx, x, dim, correction, keepdim, forward_impl):
    ctx.dim = dim
    ctx.correction = correction
    ctx.keepdim = keepdim
    ctx.save_for_backward(x)
    return forward_impl(x, dim, correction=correction, keepdim=keepdim)


def _var_mean_bwd_bridge(ctx, grad_var, grad_mean):
    from .var_mean_backward import var_mean_backward

    (x,) = ctx.saved_tensors
    return (
        var_mean_backward(grad_var, grad_mean, x, ctx.dim, ctx.correction, ctx.keepdim),
        None,
        None,
        None,
        None,
    )


class VarMeanFunction(torch.autograd.Function):
    forward = staticmethod(_var_mean_fwd_bridge)
    backward = staticmethod(_var_mean_bwd_bridge)


def var_mean(x, dim=None, *, correction=None, keepdim=False):
    logger.debug("GEMS_ENFLAME_GCU400 VAR_MEAN")
    check_variance_dtype(x.dtype, "var_mean")
    if correction is None:
        correction = 1.0
    if torch.is_grad_enabled() and x.requires_grad:
        return VarMeanFunction.apply(x, dim, correction, keepdim, _var_mean_forward)
    return _var_mean_forward(x, dim, correction=correction, keepdim=keepdim)


var_mean.attaches_autograd = True


def _var_mean_forward(x, dim, *, correction, keepdim):
    ndim = x.ndim
    dims = normalize_dims(x, dim)
    inner_shape = [1 if d in dims else s for d, s in enumerate(x.shape)]
    if keepdim:
        out_shape = inner_shape
    else:
        out_shape = [s for d, s in enumerate(inner_shape) if d not in dims]

    N = 1
    for d in dims:
        N *= x.shape[d]

    var = torch.empty(out_shape, dtype=x.dtype, device=x.device)
    mean = torch.empty(out_shape, dtype=x.dtype, device=x.device)
    if var.numel() == 0:
        return var, mean
    if N == 0:
        with torch_device_fn.device(x.device):
            fill_scalar_(var, float("nan"))
            fill_scalar_(mean, float("nan"))
        return var, mean

    acc_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32

    if len(dims) == ndim:
        x = contiguous_cast(x)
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

        mid_mean = torch.empty([mid_size], dtype=acc_dtype, device=x.device)
        mid_m2 = torch.empty([mid_size], dtype=acc_dtype, device=x.device)
        mid_count = torch.empty([mid_size], dtype=acc_dtype, device=x.device)
        mid_direct = torch.empty([mid_size], dtype=acc_dtype, device=x.device)

        grid_size = min(mid_size, 8)

        with torch_device_fn.device(x.device):
            var_mean_global_kernel_1[(grid_size, 1, 1)](
                x,
                mid_mean,
                mid_m2,
                mid_count,
                mid_direct,
                N,
                BLOCK_SIZE=block_size,
                num_stages=num_stages,
                num_warps=1,
            )
            var_mean_global_kernel_2[(1, 1, 1)](
                x,
                mid_mean,
                mid_m2,
                mid_count,
                mid_direct,
                var,
                mean,
                N,
                correction,
                mid_size,
                BLOCK_MID=block_mid,
                num_warps=1,
            )
    else:
        M = var.numel()
        x = dim_compress(x, dims)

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
def _vm_bwd_coefficients(gv, gm, N, correction: tl.constexpr, ACC64: tl.constexpr):
    dtype: tl.constexpr = tl.float64 if ACC64 else tl.float32
    gv = gv.to(dtype)
    gm = gm.to(dtype)
    n = tl.full((), N, dtype)
    dof = n - tl.full((), correction, dtype)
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
            tl.load(gv_ptr + row), tl.load(gm_ptr + row), N, correction, ACC64
        )

        if EXACT:
            cols = tl.arange(0, BLOCK_K)
            raw = tl.load(x_ptr + base + cols)
            x = raw.to(tl.float64) if ACC64 else raw.to(tl.float32)
            mean = tl.sum(x, 0) / N
            if DEGEN:
                res = gv * tl.where(x == mean, float("nan"), float("inf"))
            else:
                res = a * (x - mean) + c0
            tl.store(out_ptr + base + cols, res.to(et))
        else:
            if ACC64:
                acc = tl.zeros([BLOCK_K], dtype=tl.float64)
            else:
                acc = tl.zeros([BLOCK_K], dtype=tl.float32)
            for k0 in range(0, N, BLOCK_K):
                cols = k0 + tl.arange(0, BLOCK_K)
                raw = tl.load(x_ptr + base + cols, mask=cols < N, other=0.0)
                acc = acc + (raw.to(tl.float64) if ACC64 else raw.to(tl.float32))
            mean = tl.sum(acc, 0) / N
            for k0 in range(0, N, BLOCK_K):
                cols = k0 + tl.arange(0, BLOCK_K)
                mask = cols < N
                raw = tl.load(x_ptr + base + cols, mask=mask, other=0.0)
                x = raw.to(tl.float64) if ACC64 else raw.to(tl.float32)
                if DEGEN:
                    res = gv * tl.where(x == mean, float("nan"), float("inf"))
                else:
                    res = a * (x - mean) + c0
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
):
    pid = tl.program_id(0)
    step = tl.num_programs(0)
    et = out_ptr.dtype.element_ty
    for j in tl.range(pid, GROUPS, step):
        gv, a, c0 = _vm_bwd_coefficients(
            tl.load(gv_ptr + j), tl.load(gm_ptr + j), N, correction, ACC64
        )

        # Reversed so the row-major decode matches grad_var's group ordering.
        base = 0
        rem = j
        for i in tl.static_range(NKEEP):
            s = KEEP_SHAPE[i]
            st = KEEP_STRIDE[i]
            base = base + (rem % s).to(tl.int64) * st
            rem = rem // s

        if ACC64:
            acc = tl.zeros([BLOCK_K], dtype=tl.float64)
        else:
            acc = tl.zeros([BLOCK_K], dtype=tl.float32)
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
            acc = acc + (raw.to(tl.float64) if ACC64 else raw.to(tl.float32))

        mean = tl.sum(acc, 0) / N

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
            xv = raw.to(tl.float64) if ACC64 else raw.to(tl.float32)
            if DEGEN:
                res = gv * tl.where(xv == mean, float("nan"), float("inf"))
            else:
                res = a * (xv - mean) + c0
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

    if ndim == 0 or dim is None:
        red = list(range(ndim))
    elif isinstance(dim, int):
        red = [dim % ndim]
    else:
        red = sorted({int(d) % ndim for d in dim})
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
    degen = dim is None and (N - corr) <= 0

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
        num_warps=4,
    )
    return out
