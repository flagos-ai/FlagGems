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

from flag_gems import runtime
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry, libtuner
from flag_gems.utils import triton_lang_extension as ext
from flag_gems.utils.complex_reduction import complex_reduction
from flag_gems.utils.reduction_helpers import (
    accumulation_dtype,
    compress_dims,
    contiguous_cast,
    copy_to,
    fill_scalar_,
    normalize_dims,
    prepare_out,
    reduction_dtype,
)

logger = logging.getLogger(__name__)


@triton.jit
def _sum_accumulate(acc, value):
    if tl.constexpr(acc.dtype == tl.int1):
        # Across tiles, i1 addition would cancel two true values.
        return acc | value
    else:
        return acc + value


@triton.jit
def _sum_tile(value, axis: tl.constexpr, keep_dims: tl.constexpr = False):
    if tl.constexpr(value.dtype == tl.int1):
        # Normalize partial and final results before storing to bool.
        return tl.sum(value.to(tl.int32), axis=axis, keep_dims=keep_dims) != 0
    else:
        return tl.sum(value, axis=axis, keep_dims=keep_dims)


@libentry()
@triton.jit
def sum_kernel_1(
    inp,
    mid,
    M,
    BLOCK_SIZE: tl.constexpr,
):
    if tl.constexpr(inp.dtype.element_ty == tl.float16) or tl.constexpr(
        inp.dtype.element_ty == tl.bfloat16
    ):
        cdtype = tl.float32
    else:
        cdtype = inp.dtype.element_ty

    pid = ext.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    inp_ptrs = inp + offset
    mask = offset < M

    inp_val = tl.load(inp_ptrs, mask=mask, other=0).to(cdtype)
    sum_val = _sum_tile(inp_val, 0)
    mid_ptr = mid + pid
    tl.store(mid_ptr, sum_val)


@libentry()
@triton.jit
def sum_kernel_2(mid, out, mid_size, BLOCK_MID: tl.constexpr):
    if tl.constexpr(mid.dtype.element_ty == tl.float16) or tl.constexpr(
        mid.dtype.element_ty == tl.bfloat16
    ):
        cdtype = tl.float32
    else:
        cdtype = mid.dtype.element_ty

    offset = tl.arange(0, BLOCK_MID)
    mid_ptrs = mid + offset
    mask = offset < mid_size
    mid_val = tl.load(mid_ptrs, mask=mask, other=0).to(cdtype)
    sum_val = _sum_tile(mid_val, 0)
    tl.store(out, sum_val)


@triton.jit
def _sum_backward_kernel(
    grad,
    out,
    size,
    SHAPE: tl.constexpr,
    STRIDE: tl.constexpr,
    INNER_SIZE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < size
    src_offset = tl.full((BLOCK,), 0, tl.int64)
    for i in tl.static_range(len(SHAPE)):
        src_offset += ((offsets // INNER_SIZE[i]) % SHAPE[i]) * STRIDE[i]
    value = tl.load(grad + src_offset, mask=mask, other=0)
    tl.store(out + offsets, value, mask=mask)


def _sum_input_grad(ctx, grad_output):
    grad = torch.empty(
        ctx.input_shape, dtype=ctx.input_dtype, device=grad_output.device
    )
    expanded = grad_output.reshape(ctx.keep_shape).expand(ctx.input_shape)
    size = ctx.input_shape.numel()
    if size:
        _sum_backward_kernel[(triton.cdiv(size, 256),)](
            expanded,
            grad,
            size,
            tuple(ctx.input_shape),
            tuple(expanded.stride()),
            tuple(
                math.prod(ctx.input_shape[i + 1 :]) for i in range(len(ctx.input_shape))
            ),
            BLOCK=256,
        )
    return grad


class _Sum(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inp, dtype, forward_impl):
        ctx.input_shape = inp.shape
        ctx.input_dtype = inp.dtype
        ctx.keep_shape = [1] * inp.ndim
        if forward_impl is not None:
            return forward_impl(inp, dtype=dtype)
        return _sum_impl(inp, dtype=dtype)

    @staticmethod
    def backward(ctx, grad_output):
        return _sum_input_grad(ctx, grad_output), None, None


def _normalize_sum_dims(inp, dim):
    if dim is None or (isinstance(dim, (tuple, list)) and len(dim) == 0):
        return list(range(inp.ndim))
    dims = [dim] if isinstance(dim, int) else list(dim)
    if any(not isinstance(d, int) for d in dims):
        raise TypeError("sum() expects an integer or a list of integers for dim")
    if inp.ndim == 0:
        if any(d not in (0, -1) for d in dims):
            raise IndexError("Dimension out of range for a scalar tensor")
        return []
    if len(set(dims)) != len(dims):
        raise RuntimeError(f"dim {dims[0]} appears multiple times in the list of dims")
    normalized = []
    for d in dims:
        if d < -inp.ndim or d >= inp.ndim:
            raise IndexError(
                f"Dimension out of range (expected to be in range of "
                f"[{-inp.ndim}, {inp.ndim - 1}], but got {d})"
            )
        normalized.append(d % inp.ndim)
    return normalized


class _SumDim(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inp, dim, keepdim, dtype, forward_impl):
        dims = _normalize_sum_dims(inp, dim)
        ctx.input_shape = inp.shape
        ctx.input_dtype = inp.dtype
        ctx.keep_shape = [1 if d in dims else size for d, size in enumerate(inp.shape)]
        if forward_impl is not None:
            if len(set(dims)) != len(dims):
                raise RuntimeError(
                    f"dim {dims[0]} appears multiple times in the list of dims"
                )
            # The vendor full-reduction route distinguishes an omitted dimension
            # from an explicit list, even when both reduce every dimension.
            return forward_impl(inp, dim if inp.ndim else None, keepdim, dtype=dtype)
        return _sum_dim_impl(inp, dims, keepdim, dtype=dtype)

    @staticmethod
    def backward(ctx, grad_output):
        return _sum_input_grad(ctx, grad_output), None, None, None, None


def _sum_needs_autograd(inp, dtype):
    return (
        torch.is_grad_enabled()
        and inp.requires_grad
        and not inp.is_complex()
        and (dtype is None or not dtype.is_complex)
    )


def sum(inp, *, dtype=None):
    logger.debug("GEMS SUM")
    if _sum_needs_autograd(inp, dtype):
        return _Sum.apply(inp, dtype, None)
    return _sum_impl(inp, dtype=dtype)


def _sum_impl(inp, *, dtype=None):
    if inp.is_complex() or (dtype is not None and dtype.is_complex):
        return complex_reduction(inp, None, False, dtype=dtype, operation="sum")
    dtype = reduction_dtype(inp, dtype)
    inp = contiguous_cast(inp, dtype)
    M = inp.numel()
    out = torch.empty([], dtype=dtype, device=inp.device)
    if M == 0:
        return fill_scalar_(out, 0)
    block_size = triton.next_power_of_2(math.ceil(math.sqrt(M)))
    mid_size = triton.cdiv(M, block_size)
    block_mid = triton.next_power_of_2(mid_size)
    mid = torch.empty((mid_size,), dtype=accumulation_dtype(dtype), device=inp.device)
    with torch_device_fn.device(inp.device):
        sum_kernel_1[(mid_size,)](inp, mid, M, block_size)
        sum_kernel_2[(1,)](mid, out, mid_size, block_mid)
    return out


def sum_out(inp, *, dtype=None, out):
    # aten.sum.out is the generated out variant of sum.default: its result
    # dtype comes from the functional call. sum.IntList_out has a different
    # structured meta contract and may infer dtype from out.
    if dtype is None:
        dtype = inp.dtype
        if not (dtype.is_floating_point or dtype.is_complex):
            dtype = torch.int64
    if inp.is_complex() or dtype.is_complex:
        return complex_reduction(
            inp, None, False, dtype=dtype, operation="sum", out=out
        )
    if out.dtype != dtype or out.device != inp.device:
        raise RuntimeError("sum out must match the requested dtype and input device")
    # Compute first so resizing an aliased output cannot invalidate the input.
    result = sum(inp, dtype=dtype)
    prepare_out(out, (), dtype, inp.device)
    return copy_to(out, result)


@libentry()
@triton.heuristics(runtime.get_heuristic_config("softmax_non_inner"))
@triton.jit
def sum_dim_kernel_non_inner(
    output_ptr,
    input_ptr,
    M,
    N,
    K,
    TILE_N: tl.constexpr,
    TILE_K: tl.constexpr,
    ONE_TILE_PER_CTA: tl.constexpr,
    USE_INT64: tl.constexpr = False,
):
    if tl.constexpr(input_ptr.dtype.element_ty == tl.float16) or tl.constexpr(
        input_ptr.dtype.element_ty == tl.bfloat16
    ):
        cdtype = tl.float32
    else:
        cdtype = input_ptr.dtype.element_ty

    pid_m = ext.program_id(0)
    pid_k = ext.program_id(1)
    if USE_INT64:
        pid_m = pid_m.to(tl.int64)
        pid_k = pid_k.to(tl.int64)

    k_offsets = pid_k * TILE_K + tl.arange(0, TILE_K)[None, :]
    if USE_INT64:
        k_offsets = k_offsets.to(tl.int64)

    if ONE_TILE_PER_CTA:
        # A singleton column can make the bool layout replicate the entire
        # reduction across every lane. Express it as a strided vector instead.
        bool_column: tl.constexpr = TILE_K == 1 and cdtype == tl.int1
        if bool_column:
            n_offsets = tl.arange(0, TILE_N)
            k_offsets = pid_k
        else:
            n_offsets = tl.arange(0, TILE_N)[:, None]
        if USE_INT64:
            n_offsets = n_offsets.to(tl.int64)
        inp_offset = pid_m * N * K + n_offsets * K + k_offsets
        mask = (n_offsets < N) & (k_offsets < K)
        input_ptrs = input_ptr + inp_offset
        inp = tl.load(input_ptrs, mask=mask, other=0).to(cdtype)
        out = _sum_tile(inp, axis=0, keep_dims=not bool_column)
        out_offset = pid_m * K + k_offsets
        output_ptrs = output_ptr + out_offset
        tl.store(output_ptrs, out, mask=k_offsets < K)
    else:
        sum = tl.zeros([TILE_N, TILE_K], dtype=cdtype)

        # specialization does not improve performance inn this example, as tested
        for start_n in range(0, N, TILE_N):
            n_offsets = start_n + tl.arange(0, TILE_N)[:, None]
            if USE_INT64:
                n_offsets = n_offsets.to(tl.int64)
            inp_offsets = pid_m * N * K + n_offsets * K + k_offsets
            mask = (n_offsets < N) & (k_offsets < K)
            inp = tl.load(input_ptr + inp_offsets, mask=mask, other=0).to(cdtype)
            sum = _sum_accumulate(sum, inp)
        out = _sum_tile(sum, axis=0, keep_dims=True)
        out_offset = pid_m * K + k_offsets
        output_ptrs = output_ptr + out_offset
        tl.store(output_ptrs, out, mask=k_offsets < K)


@libentry()
@triton.heuristics(runtime.get_heuristic_config("softmax_inner"))
@triton.jit
def sum_dim_kernel_inner(
    output_ptr,
    input_ptr,
    M,
    N,
    TILE_N: tl.constexpr,
    ONE_TILE_PER_CTA: tl.constexpr,
):
    if tl.constexpr(input_ptr.dtype.element_ty == tl.float16) or tl.constexpr(
        input_ptr.dtype.element_ty == tl.bfloat16
    ):
        cdtype = tl.float32
    else:
        cdtype = input_ptr.dtype.element_ty

    pid_m = ext.program_id(0)
    if ONE_TILE_PER_CTA:
        n_offsets = tl.arange(0, TILE_N)
        inp_offset = pid_m * N + n_offsets
        input_ptrs = input_ptr + inp_offset
        mask = n_offsets < N
        inp = tl.load(input_ptrs, mask=mask, other=0).to(cdtype)
        out = _sum_tile(inp, axis=0)
        out_offset = pid_m
        output_ptrs = output_ptr + out_offset
        tl.store(output_ptrs, out)
    else:
        sum = tl.zeros(
            [
                TILE_N,
            ],
            dtype=cdtype,
        )
        for start_n in range(0, N, TILE_N):
            n_offsets = start_n + tl.arange(0, TILE_N)
            inp_offsets = pid_m * N + n_offsets
            mask = n_offsets < N
            inp = tl.load(input_ptr + inp_offsets, mask=mask, other=0).to(cdtype)
            sum = _sum_accumulate(sum, inp)
        out = _sum_tile(sum, axis=0)
        out_offset = pid_m
        output_ptrs = output_ptr + out_offset
        tl.store(output_ptrs, out)


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("naive_reduction"),
    key=["M", "N"],
)
@triton.jit
def sum_dim_kernel(
    inp,
    out,
    M,
    N,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    if tl.constexpr(inp.dtype.element_ty == tl.float16) or tl.constexpr(
        inp.dtype.element_ty == tl.bfloat16
    ):
        cdtype = tl.float32
    else:
        cdtype = inp.dtype.element_ty

    # Map the program id to the row of inp it should compute.
    pid = ext.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)[:, None]
    inp = inp + pid * N
    out = out + pid
    row_mask = pid < M

    _sum = tl.zeros([BLOCK_M, BLOCK_N], dtype=cdtype)
    for off in range(0, N, BLOCK_N):
        cols = off + tl.arange(0, BLOCK_N)[None, :]
        col_mask = cols < N
        mask = row_mask & col_mask

        a = tl.load(inp + cols, mask, other=0).to(cdtype)
        _sum = _sum_accumulate(_sum, a)
    sum = _sum_tile(_sum, axis=1)[:, None]
    tl.store(out, sum, row_mask)


def sum_dim_comm(inp, dim=None, keepdim=False, *, dtype=None, out=None):
    requested_dtype = out.dtype if dtype is None and out is not None else dtype
    if inp.is_complex() or (requested_dtype is not None and requested_dtype.is_complex):
        return complex_reduction(
            inp, dim, keepdim, dtype=requested_dtype, operation="sum", out=out
        )
    dtype = reduction_dtype(
        inp, out.dtype if dtype is None and out is not None else dtype
    )
    if out is not None and (out.dtype != dtype or out.device != inp.device):
        raise RuntimeError("sum out must match the requested dtype and input device")
    dims = normalize_dims(inp, dim)
    if len(dims) == inp.ndim:
        result = _sum_impl(inp, dtype=dtype)
        if keepdim:
            result = result.reshape([1] * inp.ndim)
        if out is not None:
            prepare_out(out, result.shape, dtype, inp.device)
            return copy_to(out, result)
        return result
    shape = list(inp.shape)
    for d in dims:
        shape[d] = 1
    final_shape = (
        shape if keepdim else [s for i, s in enumerate(shape) if i not in dims]
    )
    # Kernels write a contiguous reduction result. A strided out is copied by a
    # stride-aware Triton kernel after the complete reduction.
    direct = (
        out is not None and out.is_contiguous() and not torch._C._is_alias_of(inp, out)
    )
    if direct:
        prepare_out(out, final_shape, dtype, inp.device)
        work = out
    else:
        if out is not None and (out.dtype != dtype or out.device != inp.device):
            raise RuntimeError(
                "sum out must match the requested dtype and input device"
            )
        work = torch.empty(final_shape, dtype=dtype, device=inp.device)
    N = math.prod(inp.shape[d] for d in dims)
    if work.numel() == 0:
        pass
    elif N == 0:
        fill_scalar_(work, 0)
    else:
        inp = contiguous_cast(inp, dtype)
        with torch_device_fn.device(inp.device):
            if len(dims) == 1:
                d = dims[0]
                M = math.prod(inp.shape[:d])
                K = math.prod(inp.shape[d + 1 :])
                if K == 1:
                    sum_dim_kernel_inner[(M,)](work, inp, M, N)
                else:
                    grid = lambda meta: (M, triton.cdiv(K, meta["TILE_K"]))
                    sum_dim_kernel_non_inner[grid](
                        work,
                        inp,
                        M,
                        N,
                        K,
                        USE_INT64=M * N * K >= (1 << 31),
                    )
            else:
                inp = compress_dims(inp, dims)
                M = work.numel()
                grid = lambda meta: (triton.cdiv(M, meta["BLOCK_M"]),)
                sum_dim_kernel[grid](inp, work, M, N)
    if out is not None and work is not out:
        prepare_out(out, final_shape, dtype, inp.device)
        return copy_to(out, work)
    return work


def sum_dim(inp, dim=None, keepdim=False, *, dtype=None):
    if _sum_needs_autograd(inp, dtype):
        return _SumDim.apply(inp, dim, keepdim, dtype, None)
    return _sum_dim_impl(inp, dim, keepdim, dtype=dtype)


def _sum_dim_impl(inp, dim=None, keepdim=False, *, dtype=None):
    logger.debug("GEMS SUM_DIM")
    dim = _normalize_sum_dims(inp, dim)
    return sum_dim_comm(inp, dim, keepdim, dtype=dtype)


def sum_dim_out(inp, dim=None, keepdim=False, *, dtype=None, out):
    logger.debug("GEMS SUM_DIM_OUT")
    return sum_dim_comm(inp, dim, keepdim, dtype=dtype, out=out)
