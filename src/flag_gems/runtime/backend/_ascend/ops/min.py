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

import importlib
import logging
import math
from collections import namedtuple

import torch
import triton
import triton.language as tl

from flag_gems import runtime
from flag_gems.ops.min import (  # noqa: F401 — re-export for test introspection
    _global_plan,
)
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils import triton_lang_extension as ext
from flag_gems.utils.limits import get_dtype_max

logger = logging.getLogger(__name__)
MAX_GRID_DIM = 65535
MinResult = namedtuple("min", ["values", "indices"])
_FAST_FLOAT_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_generic_min = importlib.import_module("flag_gems.ops.min")


@libentry()
@triton.jit
def min_kernel_1(
    inp,
    mid,
    M,
    BLOCK_SIZE: tl.constexpr,
):
    pid = ext.program_id(0).to(tl.int64)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    inp_ptrs = inp + offset
    mask = offset < M
    max_value = get_dtype_max(inp.type.element_ty)
    inp_val = tl.load(inp_ptrs, mask=mask, other=max_value)
    min_val = tl.min(inp_val)
    mid_ptr = mid + pid
    tl.store(mid_ptr, min_val)


@libentry()
@triton.jit
def min_kernel_2(mid, out, mid_size, BLOCK_MID: tl.constexpr):
    offset = tl.arange(0, BLOCK_MID)
    mid_ptrs = mid + offset
    mask = offset < mid_size
    max_value = get_dtype_max(mid.type.element_ty)
    mid_val = tl.load(mid_ptrs, mask=mask, other=max_value)
    min_val = tl.min(mid_val)
    tl.store(out, min_val)


@libentry()
@triton.jit
def min_kernel_persist(inp, mid, M, BLOCK_SIZE: tl.constexpr):
    pid = ext.program_id(0)
    nprog = ext.num_programs(0)
    lane = tl.arange(0, BLOCK_SIZE)
    max_value = get_dtype_max(inp.type.element_ty)
    acc = tl.full([BLOCK_SIZE], max_value, tl.float32)
    for blk in range(pid, tl.cdiv(M, BLOCK_SIZE), nprog):
        offset = blk * BLOCK_SIZE + lane
        mask = offset < M
        inp_val = tl.load(inp + offset, mask=mask, other=max_value).to(tl.float32)
        acc = tl.minimum(acc, inp_val)
    tl.store(mid + pid, tl.min(acc).to(mid.dtype.element_ty))


def heur_block_n(args):
    return triton.next_power_of_2(args["N"])


@libentry()
@triton.autotune(
    configs=runtime.get_tuned_config("min"),
    key=[
        "M",
        "N",
    ],
)
@triton.jit
def min_kernel(
    inp,
    out_value,
    out_index,
    M,
    N,
    K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = ext.program_id(0).to(tl.int64)
    pid_k = ext.program_id(1).to(tl.int64)
    num_pid_m = tl.num_programs(0).to(tl.int64)
    num_pid_k = tl.num_programs(1).to(tl.int64)

    dtype = inp.type.element_ty
    acc_type = tl.float32 if dtype is tl.bfloat16 else dtype
    max_value = get_dtype_max(dtype)

    for m_start in range(pid_m * BLOCK_M, M, num_pid_m * BLOCK_M):
        m_offset = m_start + tl.arange(0, BLOCK_M)
        mask1 = m_offset < M
        for k_offset in range(pid_k, K, num_pid_k):
            min_values = tl.full([BLOCK_M], dtype=acc_type, value=max_value)
            argmin_values = tl.full([BLOCK_M], dtype=tl.int64, value=0)
            for start_n in range(0, N, BLOCK_N):
                n_offset = (start_n + tl.arange(0, BLOCK_N)).to(tl.int64)
                offset = m_offset[:, None] * N * K + n_offset[None, :] * K + k_offset
                mask = (m_offset[:, None] < M) & (n_offset[None, :] < N)
                inp_ptrs = inp + offset
                inp_vals = tl.load(inp_ptrs, mask=mask, other=max_value)
                if dtype is tl.int64:
                    inp_vals = tl.where(mask, inp_vals, max_value)
                local_min, local_argmin = tl.min(
                    inp_vals,
                    1,
                    return_indices=True,
                    return_indices_tie_break_left=True,
                )
                update = local_min < min_values
                min_values = tl.where(update, local_min, min_values)
                argmin_values = tl.where(update, start_n + local_argmin, argmin_values)

            offset_index = m_offset * K + k_offset
            out_value_ptrs = out_value + offset_index
            out_index_ptrs = out_index + offset_index
            tl.store(out_value_ptrs, min_values, mask=mask1)
            tl.store(out_index_ptrs, argmin_values, mask=mask1)


@triton.jit
def _min_outer_kernel(
    inp,
    out_value,
    out_index,
    M,
    N,
    K,
    R: tl.constexpr,
    BC: tl.constexpr,
):
    """Reduction over a non-inner dimension: each program owns R adjacent
    k-columns and walks the N reduction dimension in BC-sized chunks, loading
    [R, BC] tiles, with grid-stride loops over (M, cdiv(K, R)) so launches
    never exceed Ascend's 65535 grid limit."""
    pid_m_start = tl.program_id(0).to(tl.int64)
    pid_k_start = tl.program_id(1).to(tl.int64)
    nprog_m = tl.num_programs(0).to(tl.int64)
    nprog_k = tl.num_programs(1).to(tl.int64)
    k_blocks = tl.cdiv(K, R)
    max_value: tl.constexpr = float("inf")

    for pid_m in range(pid_m_start, M, nprog_m):
        base = pid_m * N * K
        for pid_k in range(pid_k_start, k_blocks, nprog_k):
            k0 = pid_k * R + tl.arange(0, R)
            km = k0 < K
            best = tl.full([R], max_value, tl.float32)
            besti = tl.zeros([R], tl.int64)
            for n0 in range(0, N, BC):
                ns = n0 + tl.arange(0, BC)
                mask = km[:, None] & (ns[None, :] < N)
                v = tl.load(
                    inp + base + ns[None, :].to(tl.int64) * K + k0[:, None],
                    mask=mask,
                    other=0,
                ).to(tl.float32)
                v = tl.where(mask, v, max_value)
                lmin, larg = tl.min(
                    v, 1, return_indices=True, return_indices_tie_break_left=True
                )
                upd = lmin < best
                best = tl.where(upd, lmin, best)
                besti = tl.where(upd, (n0 + larg).to(tl.int64), besti)
            out_off = pid_m * K + k0
            tl.store(out_value + out_off, best.to(out_value.dtype.element_ty), mask=km)
            tl.store(out_index + out_off, besti, mask=km)


@triton.jit
def _min_inner_kernel(
    inp,
    out_value,
    out_index,
    M,
    N,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    nprog = tl.num_programs(0).to(tl.int64)
    max_value: tl.constexpr = float("inf")
    for m0 in range(pid * BLOCK_M, M, nprog * BLOCK_M):
        m = m0 + tl.arange(0, BLOCK_M)
        m_mask = m < M
        best = tl.full([BLOCK_M], max_value, tl.float32)
        besti = tl.zeros([BLOCK_M], tl.int64)
        for c0 in range(0, N, BLOCK_N):
            c = c0 + tl.arange(0, BLOCK_N)
            mask = m_mask[:, None] & (c[None, :] < N)
            v = tl.load(
                inp + m[:, None] * N + c[None, :],
                mask=mask,
                other=0,
            ).to(tl.float32)
            v = tl.where(mask, v, max_value)
            lmin, larg = tl.min(
                v, 1, return_indices=True, return_indices_tie_break_left=True
            )
            upd = lmin < best
            best = tl.where(upd, lmin, best)
            besti = tl.where(upd, (c0 + larg).to(tl.int64), besti)
        tl.store(out_value + m, best.to(out_value.dtype.element_ty), mask=m_mask)
        tl.store(out_index + m, besti, mask=m_mask)


def _min_impl(inp):
    M = inp.numel()
    if M == 0:
        raise RuntimeError(
            "min(): Expected reduction dim to be specified for input.numel() == 0."
        )
    if not inp.is_contiguous():
        inp = inp.contiguous()
    dtype = inp.dtype
    if M <= 16384:
        block_size = triton.next_power_of_2(M)
        mid = torch.empty((1,), dtype=dtype, device=inp.device)
        out = torch.empty([], dtype=dtype, device=inp.device)
        with torch_device_fn.device(inp.device):
            min_kernel_1[(1,)](inp, mid, M, block_size)
            min_kernel_2[(1,)](mid, out, 1, 1)
        return out
    if dtype in _FAST_FLOAT_DTYPES:
        # Persistent first stage: a single tile of 16384 overflows the UB for
        # multi-buffer on Ascend; 4096-element tiles with one program per vector
        # core measured 1.5x of ATen for a 1M tensor.
        block_size = 4096
        cores = 48
        try:
            props = torch.npu.get_device_properties(inp.device)
            cores = int(getattr(props, "vector_core_num", 0) or 0) or 48
        except Exception:
            pass
        mid_size = triton.cdiv(M, block_size)
        if mid_size > cores:
            mid_size = cores
        block_mid = triton.next_power_of_2(mid_size)
        mid = torch.empty((mid_size,), dtype=dtype, device=inp.device)
        out = torch.empty([], dtype=dtype, device=inp.device)
        with torch_device_fn.device(inp.device):
            min_kernel_persist[(mid_size,)](inp, mid, M, block_size)
            min_kernel_2[(1,)](mid, out, mid_size, block_mid)
        return out
    block_size = triton.next_power_of_2(math.ceil(math.sqrt(M)))
    mid_size = triton.cdiv(M, block_size)
    block_mid = triton.next_power_of_2(mid_size)
    mid = torch.empty((mid_size,), dtype=dtype, device=inp.device)
    out = torch.empty([], dtype=dtype, device=inp.device)
    with torch_device_fn.device(inp.device):
        min_kernel_1[(mid_size, 1, 1)](inp, mid, M, block_size)
        min_kernel_2[(1, 1, 1)](mid, out, mid_size, block_mid)
    return out


def _min_dim_impl(inp, dim=None, keepdim=False):
    assert dim >= -inp.ndim and dim < inp.ndim, "Invalid dim"
    shape = inp.shape
    dim = dim % inp.ndim
    N = shape[dim]
    M = math.prod(shape[:dim])
    K = math.prod(shape[dim + 1 :])
    if inp.numel() == 0:
        # Native torch.min on this device returns zeros (and index 0) for a
        # reduction over an empty dim, and empty results for an empty spectator
        # dim; the old code divided by zero here.
        shape_list = list(shape)
        shape_list[dim] = 1
        out_value = torch.zeros(shape_list, dtype=inp.dtype, device=inp.device)
        out_index = torch.zeros(shape_list, dtype=torch.int64, device=inp.device)
        if not keepdim:
            out_value = torch.squeeze(out_value, dim)
            out_index = torch.squeeze(out_index, dim)
        return MinResult(values=out_value, indices=out_index)

    inp = inp.contiguous()

    shape_list = list(shape)
    shape_list[dim] = 1
    out_value = torch.empty(shape_list, dtype=inp.dtype, device=inp.device)
    out_index = torch.empty(shape_list, dtype=torch.int64, device=inp.device)

    if not keepdim:
        out_value = torch.squeeze(out_value, dim)
        out_index = torch.squeeze(out_index, dim)

    if inp.dtype in _FAST_FLOAT_DTYPES:
        with torch_device_fn.device(inp.device):
            if K == 1:
                bm = 8
                bn = triton.next_power_of_2(N)
                if bn > 2048:
                    bn = 2048
                grid_m = triton.cdiv(M, bm)
                grid_m = grid_m if grid_m <= MAX_GRID_DIM else MAX_GRID_DIM
                _min_inner_kernel[(grid_m,)](
                    inp, out_value, out_index, M, N, BLOCK_M=bm, BLOCK_N=bn
                )
            else:
                r = triton.next_power_of_2(K)
                if r > 128:
                    r = 128
                bc = 64
                k_blocks = triton.cdiv(K, r)
                axis0 = M if M <= MAX_GRID_DIM else MAX_GRID_DIM
                max_axis1 = MAX_GRID_DIM // axis0
                axis1 = k_blocks if k_blocks <= max_axis1 else max_axis1
                axis1 = axis1 if axis1 >= 1 else 1
                _min_outer_kernel[(axis0, axis1)](
                    inp, out_value, out_index, M, N, K, R=r, BC=bc
                )
        return MinResult(values=out_value, indices=out_index)

    def grid(meta):
        axis0 = triton.cdiv(M, meta["BLOCK_M"])
        axis0 = axis0 if axis0 <= MAX_GRID_DIM else MAX_GRID_DIM
        axis0 = axis0 if axis0 >= 1 else 1
        max_axis1 = MAX_GRID_DIM // axis0
        axis1 = K if K <= max_axis1 else max_axis1
        axis1 = axis1 if axis1 >= 1 else 1
        return (
            axis0,
            axis1,
        )

    with torch_device_fn.device(inp.device):
        min_kernel[grid](inp, out_value, out_index, M, N, K)
    return MinResult(values=out_value, indices=out_index)


def _min_backward_global(grad_output, inp, result):
    n_elements = inp.numel()
    out = torch.empty(inp.shape, dtype=inp.dtype, device=inp.device)
    if n_elements == 0:
        return out
    source = inp if inp.is_contiguous() else inp.contiguous()
    count_grid, count_block, fill_grid, fill_block, wide = _global_plan(n_elements)
    partials = torch.empty(count_grid, dtype=torch.int32, device=inp.device)
    with torch_device_fn.device(inp.device):
        _generic_min.min_backward_global_count_kernel[(count_grid,)](
            source,
            result,
            partials,
            n_elements,
            NUM_PROGRAMS=count_grid,
            BLOCK_SIZE=count_block,
            INT64_OFFSET=wide,
        )
        _generic_min.min_backward_global_fill_kernel[(fill_grid,)](
            source,
            grad_output,
            result,
            partials,
            out,
            n_elements,
            NUM_PARTIALS=count_grid,
            BLOCK_SIZE=fill_block,
            INT64_OFFSET=wide,
        )
    return out


class MinFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inp):
        inp = inp.contiguous()
        result = _min_impl(inp)
        ctx.save_for_backward(inp, result)
        return result

    @staticmethod
    def backward(ctx, grad_output):
        if grad_output is None:
            return None
        inp, result = ctx.saved_tensors
        return _min_backward_global(grad_output, inp, result)


class MinDimFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inp, dim, keepdim):
        inp = inp.contiguous()
        values, indices = _min_dim_impl(inp, dim, keepdim)
        ctx.save_for_backward(inp, indices)
        ctx.dim = dim
        ctx.mark_non_differentiable(indices)
        return values, indices

    @staticmethod
    def backward(ctx, grad_values, grad_indices):
        if grad_values is None:
            return None, None, None
        inp, indices = ctx.saved_tensors
        return (
            _generic_min._min_backward_dim(grad_values, inp, indices, ctx.dim),
            None,
            None,
        )


def min(inp):
    logger.debug("GEMS_ASCEND MIN")
    if torch.is_grad_enabled() and inp.requires_grad and inp.is_floating_point():
        return MinFunction.apply(inp)
    return _min_impl(inp)


def min_dim(inp, dim=None, keepdim=False):
    logger.debug("GEMS_ASCEND MIN_DIM")
    if torch.is_grad_enabled() and inp.requires_grad and inp.is_floating_point():
        values, indices = MinDimFunction.apply(inp, dim, keepdim)
        return MinResult(values=values, indices=indices)
    return _min_dim_impl(inp, dim=dim, keepdim=keepdim)
