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
from flag_gems.ops.contiguous import contiguous
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils import triton_lang_extension as ext
from flag_gems.utils.device_info import get_sm_count
from flag_gems.utils.limits import get_dtype_max

logger = logging.getLogger(__name__)


@triton.jit
def _argmin_combine(left, left_index, right, right_index):
    left_nan = left != left
    right_nan = right != right
    lower = (left < right) | (left_nan & ~right_nan)
    equal = (left == right) | (left_nan & right_nan)
    take_left = lower | (equal & (left_index <= right_index))
    return tl.where(take_left, left, right), tl.where(
        take_left, left_index, right_index
    )


@triton.jit
def _argmin_with_index(values, positions, axis: tl.constexpr):
    if values.dtype.is_floating():
        if values.dtype == tl.float16 or values.dtype == tl.bfloat16:
            values = values.to(tl.float32)
        positions = tl.broadcast_to(positions, values.shape)
        minimum, index = tl.reduce((values, positions), axis, _argmin_combine)
    else:
        minimum, index = tl.min(
            values, axis, return_indices=True, return_indices_tie_break_left=True
        )
    return minimum, index


@libentry()
@triton.jit
def argmin_kernel_1(
    inp,
    mid_value,
    mid_index,
    M,
    BLOCK_SIZE: tl.constexpr,
):
    pid = ext.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    inp_ptrs = inp + offset
    mask = offset < M

    max_value = get_dtype_max(inp.type.element_ty)
    inp_val = tl.load(inp_ptrs, mask=mask, other=max_value)
    min_val, min_index = _argmin_with_index(inp_val, tl.arange(0, BLOCK_SIZE), 0)
    min_index = min_index + pid * BLOCK_SIZE
    mid_value_ptr = mid_value + pid
    min_index_ptr = mid_index + pid
    tl.store(mid_value_ptr, min_val)
    tl.store(min_index_ptr, min_index)


@libentry()
@triton.jit
def argmin_kernel_2(
    mid_value,
    mid_index,
    out,
    mid_size,
    BLOCK_MID: tl.constexpr,
):
    offset = tl.arange(0, BLOCK_MID)
    mid_ptrs = mid_value + offset
    mask = offset < mid_size
    max_value = get_dtype_max(mid_value.type.element_ty)
    mid_val = tl.load(mid_ptrs, mask=mask, other=max_value)
    _, index_val = _argmin_with_index(mid_val, offset, 0)
    mid_index_ptrs = mid_index + index_val
    out_val = tl.load(mid_index_ptrs)
    tl.store(out, out_val)


def _collapsed_stride(shape, strides):
    unit_stride = None
    expected = None
    for size, actual in zip(reversed(shape), reversed(strides)):
        if size <= 1:
            continue
        if unit_stride is None:
            unit_stride = actual
            expected = actual
        if actual != expected:
            return None
        expected *= size
    return 0 if unit_stride is None else unit_stride


def heur_block_n(args):
    return min(4096, triton.next_power_of_2(args["N"]))


@triton.jit
def _argmin_1d_with_nan(vals, offs, IS_FP: tl.constexpr, BLOCK_N: tl.constexpr):
    min_val, min_idx = tl.min(
        vals, axis=0, return_indices=True, return_indices_tie_break_left=True
    )
    if IS_FP:
        is_nan = vals != vals
        has_nan = tl.max(is_nan.to(tl.int32), axis=0) != 0
        if has_nan:
            nan_idx = tl.min(tl.where(is_nan, offs, BLOCK_N), axis=0)
            min_val = tl.full((), float("nan"), dtype=vals.dtype)
            min_idx = nan_idx
    return min_val, min_idx


@libentry()
@triton.jit(do_not_specialize=["STRIDE_OUTER", "STRIDE_REDUCE"])
def _argmin_split_stage1_kernel(
    inp,
    mid_val,
    mid_idx,
    N,
    STRIDE_OUTER,
    STRIDE_REDUCE,
    chunk_size,
    num_splits,
    UNIT_REDUCE_STRIDE: tl.constexpr,
    IS_FP: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = ext.program_id(0).to(tl.int64)
    split = ext.program_id(1).to(tl.int64)
    start = split * chunk_size
    end = tl.minimum(start + chunk_size, N)
    row_base = inp + row * STRIDE_OUTER

    dtype = inp.type.element_ty
    acc_type = tl.float32 if (dtype == tl.float16 or dtype == tl.bfloat16) else dtype
    if IS_FP:
        pad_val = float("inf")
    else:
        pad_val = get_dtype_max(dtype)

    best_val = tl.full((), pad_val, dtype=acc_type)
    best_idx = tl.full((), start, dtype=tl.int64)
    found_nan = tl.full((), 0, dtype=tl.int32)

    offs = tl.arange(0, BLOCK_N)
    n_elems = (end - start).to(tl.int32)
    for off in range(0, n_elems, BLOCK_N):
        if found_nan == 0:
            cols = start + off + offs
            mask = cols < end
            if UNIT_REDUCE_STRIDE:
                ptrs = row_base + cols
            else:
                ptrs = row_base + cols * STRIDE_REDUCE
            vals = tl.load(ptrs, mask=mask, other=pad_val)
            if dtype == tl.float16 or dtype == tl.bfloat16:
                vals = vals.to(tl.float32)
            local_min, local_idx = _argmin_1d_with_nan(vals, offs, IS_FP, BLOCK_N)
            local_pos = start + off + local_idx.to(tl.int64)
            if IS_FP:
                local_is_nan = local_min != local_min
                update = (local_min < best_val) | local_is_nan | (off == 0)
                best_val = tl.where(update, local_min, best_val)
                best_idx = tl.where(update, local_pos, best_idx)
                found_nan = tl.where(local_is_nan, 1, found_nan)
            else:
                update = (local_min < best_val) | (off == 0)
                best_val = tl.where(update, local_min, best_val)
                best_idx = tl.where(update, local_pos, best_idx)

    out_off = row * num_splits + split
    tl.store(mid_val + out_off, best_val)
    tl.store(mid_idx + out_off, best_idx)


@libentry()
@triton.jit
def _argmin_split_stage2_kernel(
    mid_val,
    mid_idx,
    out_index,
    num_splits,
    IS_FP: tl.constexpr,
    BLOCK_SPLITS: tl.constexpr,
):
    row = ext.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_SPLITS)
    mask = offs < num_splits
    dtype = mid_val.type.element_ty
    if IS_FP:
        pad_val = float("inf")
    else:
        pad_val = get_dtype_max(dtype)
    vals = tl.load(mid_val + row * num_splits + offs, mask=mask, other=pad_val)
    _, win_split = _argmin_1d_with_nan(vals, offs, IS_FP, BLOCK_SPLITS)
    win_idx = tl.load(mid_idx + row * num_splits + win_split.to(tl.int64))
    tl.store(out_index + row, win_idx)


@libentry()
@triton.jit(do_not_specialize=["STRIDE_OUTER", "STRIDE_REDUCE"])
def _argmin_inner_1row_kernel(
    inp,
    out_index,
    N,
    STRIDE_OUTER,
    STRIDE_REDUCE,
    UNIT_REDUCE_STRIDE: tl.constexpr,
    IS_FP: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = ext.program_id(0).to(tl.int64)
    row_base = inp + row * STRIDE_OUTER

    dtype = inp.type.element_ty
    acc_type = tl.float32 if (dtype == tl.float16 or dtype == tl.bfloat16) else dtype
    if IS_FP:
        pad_val = float("inf")
    else:
        pad_val = get_dtype_max(dtype)

    best_val = tl.full((), pad_val, dtype=acc_type)
    best_idx = tl.full((), 0, dtype=tl.int64)
    found_nan = tl.full((), 0, dtype=tl.int32)

    offs = tl.arange(0, BLOCK_N)
    for off in range(0, N, BLOCK_N):
        if found_nan == 0:
            cols = off + offs.to(tl.int64)
            mask = cols < N
            if UNIT_REDUCE_STRIDE:
                ptrs = row_base + cols
            else:
                ptrs = row_base + cols * STRIDE_REDUCE
            vals = tl.load(ptrs, mask=mask, other=pad_val)
            if dtype == tl.float16 or dtype == tl.bfloat16:
                vals = vals.to(tl.float32)
            local_min, local_idx = _argmin_1d_with_nan(vals, offs, IS_FP, BLOCK_N)
            local_pos = off + local_idx.to(tl.int64)
            if IS_FP:
                local_is_nan = local_min != local_min
                update = (local_min < best_val) | local_is_nan | (off == 0)
                best_val = tl.where(update, local_min, best_val)
                best_idx = tl.where(update, local_pos, best_idx)
                found_nan = tl.where(local_is_nan, 1, found_nan)
            else:
                update = (local_min < best_val) | (off == 0)
                best_val = tl.where(update, local_min, best_val)
                best_idx = tl.where(update, local_pos, best_idx)

    tl.store(out_index + row, best_idx)


@libentry()
@triton.heuristics(runtime.get_heuristic_config("argmin"))
@triton.jit(do_not_specialize=["STRIDE_OUTER", "STRIDE_REDUCE"])
def argmin_kernel_opt_k1(
    inp,
    out_index,
    M,
    N,
    STRIDE_OUTER,
    STRIDE_REDUCE,
    UNIT_REDUCE_STRIDE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = ext.program_id(0)
    m_offset = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)

    dtype = inp.type.element_ty
    acc_type = tl.float32 if dtype == tl.float16 or dtype == tl.bfloat16 else dtype
    max_val = get_dtype_max(dtype)

    min_vals = tl.full([BLOCK_M], dtype=acc_type, value=max_val)
    argmin_vals = tl.full([BLOCK_M], dtype=tl.int64, value=0)
    for start_n in range(0, N, BLOCK_N):
        n_offset = tl.arange(0, BLOCK_N).to(tl.int64) + start_n
        row = m_offset[:, None].to(tl.int64) * STRIDE_OUTER
        if UNIT_REDUCE_STRIDE:
            offset = row + n_offset[None, :]
        else:
            offset = row + n_offset[None, :] * STRIDE_REDUCE
        mask = (m_offset[:, None] < M) & (n_offset[None, :] < N)
        inp_vals = tl.load(inp + offset, mask=mask, other=max_val)

        local_min, local_argmin = _argmin_with_index(
            inp_vals, tl.arange(0, BLOCK_N)[None, :], 1
        )
        update = (local_min < min_vals) | (
            (local_min != local_min) & (min_vals == min_vals)
        )
        min_vals = tl.where(update, local_min, min_vals)
        argmin_vals = tl.where(update, start_n + local_argmin, argmin_vals)

    out_ptr = out_index + m_offset
    tl.store(out_ptr, argmin_vals, mask=m_offset < M)


@libentry()
@triton.autotune(
    configs=runtime.get_tuned_config("argmin_split_k"), key=["M", "N", "K"]
)
@triton.jit
def argmin_split_K_kernel_merged(
    inp,
    out_index,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    dtype: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = ext.program_id(0)
    pid_k = ext.program_id(1)

    m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)[:, None]  # (BLOCK_M, 1)
    k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)[None, :]  # (1, BLOCK_K)

    m_mask = m < M
    k_mask = k < K
    mk_mask = m_mask & k_mask

    compute_dtype = tl.float32 if dtype == tl.float16 or dtype == tl.bfloat16 else dtype
    max_val = get_dtype_max(compute_dtype)

    global_min = tl.full((BLOCK_M, BLOCK_K), max_val, dtype=compute_dtype)
    global_argmin = tl.full((BLOCK_M, BLOCK_K), 0, dtype=tl.int64)

    for start_n in range(0, N, BLOCK_N):
        n = tl.arange(0, BLOCK_N).to(tl.int64) + start_n
        n_mask = n < N

        offset = (
            m.to(tl.int64) * N * K + n[:, None, None].to(tl.int64) * K + k.to(tl.int64)
        )

        inp_vals = tl.load(
            inp + offset,
            mask=(m_mask & n_mask[:, None, None] & k_mask[None, :, :]),
            other=max_val,
        )
        inp_vals = inp_vals.to(compute_dtype)

        local_min, local_argmin = _argmin_with_index(
            inp_vals, tl.arange(0, BLOCK_N)[:, None, None], 0
        )
        local_argmin += start_n

        mask = (local_min < global_min) | (
            (local_min != local_min) & (global_min == global_min)
        )
        global_min = tl.where(mask, local_min, global_min)
        global_argmin = tl.where(mask, local_argmin, global_argmin)

    out_offset = m.to(tl.int64) * K + k.to(tl.int64)  # (BLOCK_M, BLOCK_K)
    tl.store(out_index + out_offset, global_argmin, mask=mk_mask)


@libentry()
@triton.heuristics(runtime.get_heuristic_config("argmin"))
@triton.jit
def argmin_kernel(
    inp,
    out_index,
    M,
    N,
    K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    # set offset
    pid_m = ext.program_id(0)
    pid_k = ext.program_id(1)
    m_offset = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)

    dtype = inp.type.element_ty
    acc_type = tl.float32 if dtype == tl.float16 or dtype == tl.bfloat16 else dtype
    max_value = get_dtype_max(dtype)
    min_values = tl.full([BLOCK_M], dtype=acc_type, value=max_value)
    argmin_values = tl.full([BLOCK_M], dtype=tl.int64, value=0)
    for start_n in range(0, N, BLOCK_N):
        n_offset = tl.arange(0, BLOCK_N).to(tl.int64) + start_n
        offset = (
            m_offset[:, None].to(tl.int64) * N * K
            + n_offset[None, :].to(tl.int64) * K
            + pid_k
        )
        mask = (m_offset[:, None] < M) & (n_offset[None, :] < N)
        inp_ptrs = inp + offset
        inp_vals = tl.load(inp_ptrs, mask=mask, other=max_value)
        # tl.bfloat is promoted to tl.float32 by tl.min
        local_min, local_argmin = _argmin_with_index(
            inp_vals, tl.arange(0, BLOCK_N)[None, :], 1
        )
        # if return indices is not supported, call a tl.argmin in addition
        # local_argmin = tl.argmin(inp_vals, 1)
        update = (local_min < min_values) | (
            (local_min != local_min) & (min_values == min_values)
        )
        min_values = tl.where(update, local_min, min_values)
        argmin_values = tl.where(update, start_n + local_argmin, argmin_values)

    offset_index = m_offset * K + pid_k
    out_index_ptrs = out_index + offset_index
    mask1 = m_offset < M
    tl.store(out_index_ptrs, argmin_values, mask=mask1)


def _prepare_argmin(inp, dim, *, require_contiguous=True):
    rank = inp.ndim
    if inp.is_complex() or inp.dtype == torch.bool:
        raise RuntimeError("argmin does not support bool or complex tensors")
    if dim is not None:
        if dim < -max(rank, 1) or dim >= max(rank, 1):
            raise IndexError("Dimension out of range")
        dim %= max(rank, 1)
        if not rank:
            dim = None
        elif inp.shape[dim] == 0:
            raise IndexError(
                f"argmin(): Expected reduction dim {dim} to have non-zero size."
            )
    if dim is None and inp.numel() == 0:
        raise IndexError(
            "argmin(): Expected reduction dim to be specified for input.numel() == 0."
        )
    if require_contiguous and not inp.is_contiguous():
        inp = contiguous(inp)
    return inp, dim


def argmin(inp, dim=None, keepdim=False, *, dtype=None):
    logger.debug("GEMS ARGMIN")
    inp, dim = _prepare_argmin(inp, dim, require_contiguous=False)
    if dim is None:
        if not inp.is_contiguous():
            inp = contiguous(inp)
        M = inp.numel()
        if dtype is None:
            dtype = inp.dtype
        block_size = triton.next_power_of_2(math.ceil(math.sqrt(M)))
        mid_size = triton.cdiv(M, block_size)
        block_mid = triton.next_power_of_2(mid_size)

        mid_value = torch.empty((mid_size,), dtype=dtype, device=inp.device)
        mid_index = torch.empty((mid_size,), dtype=torch.int64, device=inp.device)
        if keepdim:
            shape = list(inp.shape)
            for i in range(0, inp.dim()):
                shape[i] = 1
            out = torch.empty(shape, dtype=torch.int64, device=inp.device)
        else:
            out = torch.empty([], dtype=torch.int64, device=inp.device)

        with torch_device_fn.device(inp.device):
            argmin_kernel_1[(mid_size, 1, 1)](
                inp,
                mid_value,
                mid_index,
                M,
                block_size,
            )
            argmin_kernel_2[(1, 1, 1)](
                mid_value,
                mid_index,
                out,
                mid_size,
                block_mid,
            )
        return out
    else:
        shape = inp.shape
        dim = dim % inp.ndim
        N = shape[dim]
        M = math.prod(shape[:dim])
        K = math.prod(shape[dim + 1 :])

        shape_list = list(shape)
        shape_list[dim] = 1
        out_index = torch.empty(shape_list, dtype=torch.int64, device=inp.device)
        if not keepdim:
            out_index = torch.squeeze(out_index, dim)
        if out_index.numel() == 0:
            return out_index

        grid = lambda meta: (
            triton.cdiv(M, meta["BLOCK_M"]),
            K,
        )
        if K == 1:
            stride_outer = _collapsed_stride(shape[:dim], inp.stride()[:dim])
            if stride_outer is None:
                inp = contiguous(inp)
                stride_outer = N
            stride_reduce = inp.stride(dim)
            sm_count = get_sm_count()
            min_chunk = 4096 if M < 2 * sm_count else 32768
            num_splits = (
                min(triton.cdiv(4 * sm_count, M), min(256, N // min_chunk))
                if (M > 0 and N >= 16384)
                else 1
            )
            with torch_device_fn.device(inp.device):
                if num_splits >= 2:
                    chunk_size = triton.cdiv(N, num_splits)
                    num_splits = triton.cdiv(N, chunk_size)
                    acc_dtype = (
                        torch.float32
                        if inp.dtype in (torch.float16, torch.bfloat16)
                        else inp.dtype
                    )
                    mid_val = torch.empty(
                        (M, num_splits), dtype=acc_dtype, device=inp.device
                    )
                    mid_idx = torch.empty(
                        (M, num_splits), dtype=torch.int64, device=inp.device
                    )
                    _argmin_split_stage1_kernel[(M, num_splits)](
                        inp,
                        mid_val,
                        mid_idx,
                        N,
                        stride_outer,
                        stride_reduce,
                        chunk_size,
                        num_splits,
                        UNIT_REDUCE_STRIDE=(stride_reduce == 1),
                        IS_FP=inp.is_floating_point(),
                        BLOCK_N=4096,
                        num_warps=8,
                    )
                    _argmin_split_stage2_kernel[(M,)](
                        mid_val,
                        mid_idx,
                        out_index,
                        num_splits,
                        IS_FP=inp.is_floating_point(),
                        BLOCK_SPLITS=triton.next_power_of_2(num_splits),
                        num_warps=1 if num_splits <= 32 else 2,
                    )
                elif N >= 1024:
                    block_n = min(4096, triton.next_power_of_2(N))
                    _argmin_inner_1row_kernel[(M,)](
                        inp,
                        out_index,
                        N,
                        stride_outer,
                        stride_reduce,
                        UNIT_REDUCE_STRIDE=(stride_reduce == 1),
                        IS_FP=inp.is_floating_point(),
                        BLOCK_N=block_n,
                        num_warps=8 if block_n >= 4096 else 4,
                    )
                elif inp.dtype != torch.int32 and inp.dtype != torch.int16:
                    argmin_kernel_opt_k1[grid](
                        inp,
                        out_index,
                        M,
                        N,
                        stride_outer,
                        stride_reduce,
                        stride_reduce == 1,
                    )
                else:
                    if not inp.is_contiguous():
                        inp = contiguous(inp)
                    argmin_kernel[grid](
                        inp,
                        out_index,
                        M,
                        N,
                        K,
                    )

        else:
            if not inp.is_contiguous():
                inp = contiguous(inp)
            torch2triton_dtype = {
                torch.float16: tl.float16,
                torch.bfloat16: tl.bfloat16,
                torch.float32: tl.float32,
            }
            # general support for other (N, K)
            if (
                (N % 64 == 0 or N == 512)
                and (K % 32 == 0)
                and M % 8 == 0
                and inp.dtype in torch2triton_dtype
            ):
                triton_dtype = torch2triton_dtype[inp.dtype]
                # use default paramerter to calcualte grid
                grid_for_split_K = lambda meta: (
                    triton.cdiv(M, meta["BLOCK_M"]),
                    triton.cdiv(K, meta["BLOCK_K"]),
                )
                with torch_device_fn.device(inp.device):
                    argmin_split_K_kernel_merged[grid_for_split_K](
                        inp,
                        out_index,
                        M,
                        N,
                        K,
                        dtype=triton_dtype,
                    )
            else:
                with torch_device_fn.device(inp.device):
                    argmin_kernel[grid](
                        inp,
                        out_index,
                        M,
                        N,
                        K,
                    )

        return out_index
