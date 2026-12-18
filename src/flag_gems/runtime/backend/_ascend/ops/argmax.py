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
from flag_gems.utils import libentry
from flag_gems.utils import triton_lang_extension as ext
from flag_gems.utils.limits import get_dtype_min

logger = logging.getLogger(__name__)


@libentry()
@triton.jit
def argmax_kernel_1(
    inp,
    mid_value,
    mid_index,
    M,
    BLOCK_SIZE: tl.constexpr,
    IS_FLOAT: tl.constexpr,
):
    pid = ext.program_id(0)
    local_offset = tl.arange(0, BLOCK_SIZE)
    offset = pid * BLOCK_SIZE + local_offset
    inp_ptrs = inp + offset
    mask = offset < M
    dtype = inp.type.element_ty
    min_value = get_dtype_min(dtype)
    inp_val = tl.load(inp_ptrs, mask=mask, other=min_value)
    max_val, max_index = tl.max(
        inp_val, axis=0, return_indices=True, return_indices_tie_break_left=True
    )
    if IS_FLOAT:
        val_cmp = (
            inp_val if tl.constexpr(dtype == tl.float64) else inp_val.to(tl.float32)
        )
        is_nan = val_cmp != val_cmp  # noqa: PLR0124
        nan_idx = tl.min(tl.where(is_nan, local_offset, BLOCK_SIZE), axis=0)
        has_nan = nan_idx < BLOCK_SIZE
        if tl.constexpr(dtype == tl.float64):
            max_val = tl.where(has_nan, float("nan"), max_val)
        else:
            max_val = tl.where(has_nan, float("nan"), max_val.to(tl.float32)).to(dtype)
        max_index = tl.where(has_nan, nan_idx, max_index)
    max_index = max_index.to(tl.int64) + pid.to(tl.int64) * BLOCK_SIZE
    mid_value_ptr = mid_value + pid
    max_index_ptr = mid_index + pid
    tl.store(mid_value_ptr, max_val)
    tl.store(max_index_ptr, max_index)


@libentry()
@triton.jit
def argmax_kernel_2(
    mid_value,
    mid_index,
    out,
    mid_size,
    BLOCK_MID: tl.constexpr,
    IS_FLOAT: tl.constexpr,
):
    offset = tl.arange(0, BLOCK_MID)
    mid_ptrs = mid_value + offset
    mask = offset < mid_size
    dtype = mid_value.type.element_ty
    min_value = get_dtype_min(dtype)
    mid_val = tl.load(mid_ptrs, mask=mask, other=min_value)
    index_val = tl.argmax(mid_val, axis=0)
    if IS_FLOAT:
        val_cmp = (
            mid_val if tl.constexpr(dtype == tl.float64) else mid_val.to(tl.float32)
        )
        is_nan = val_cmp != val_cmp  # noqa: PLR0124
        nan_idx = tl.min(tl.where(is_nan, offset, BLOCK_MID), axis=0)
        index_val = tl.where(nan_idx < BLOCK_MID, nan_idx, index_val)
    mid_index_ptrs = mid_index + index_val
    out_val = tl.load(mid_index_ptrs)
    tl.store(out, out_val)


@libentry()
@triton.heuristics(runtime.get_heuristic_config("argmax"))
@triton.jit
def argmax_kernel(
    inp,
    out_index,
    M,
    N,
    K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    IS_FLOAT: tl.constexpr,
):
    pid_m = ext.program_id(0)
    pid_k = ext.program_id(1)

    m_offset = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)

    dtype = inp.type.element_ty
    acc_type = tl.float32 if dtype is tl.bfloat16 else dtype
    min_value = get_dtype_min(dtype)
    max_values = tl.full([BLOCK_M], dtype=acc_type, value=min_value)
    argmax_values = tl.full([BLOCK_M], dtype=tl.int64, value=0)
    if IS_FLOAT:
        seen_nan = tl.zeros([BLOCK_M], dtype=tl.int32)
    for start_n in range(0, N, BLOCK_N):
        local_n = tl.arange(0, BLOCK_N)
        n_offset = start_n + local_n
        offset = m_offset[:, None] * N * K + n_offset[None, :] * K + pid_k
        mask = (m_offset[:, None] < M) & (n_offset[None, :] < N)
        inp_ptrs = inp + offset
        inp_vals = tl.load(inp_ptrs, mask=mask, other=min_value)
        local_max, local_argmax = tl.max(
            inp_vals, 1, return_indices=True, return_indices_tie_break_left=True
        )
        local_max_acc = local_max.to(acc_type)
        if IS_FLOAT:
            val_cmp = (
                inp_vals.to(tl.float32)
                if tl.constexpr(dtype == tl.bfloat16)
                else inp_vals
            )
            is_nan = val_cmp != val_cmp  # noqa: PLR0124
            nan_idx = tl.min(tl.where(is_nan, local_n[None, :], BLOCK_N), axis=1)
            tile_has_nan = nan_idx < BLOCK_N
            not_seen_nan = seen_nan == 0
            first_nan = tile_has_nan & not_seen_nan
            update = not_seen_nan & (~tile_has_nan) & (local_max_acc > max_values)
            max_values = tl.where(update, local_max_acc, max_values)
            argmax_values = tl.where(
                first_nan,
                (start_n + nan_idx).to(tl.int64),
                tl.where(update, (start_n + local_argmax).to(tl.int64), argmax_values),
            )
            seen_nan = tl.where(tile_has_nan, 1, seen_nan)
        else:
            update = local_max_acc > max_values
            max_values = tl.where(update, local_max_acc, max_values)
            argmax_values = tl.where(
                update, (start_n + local_argmax).to(tl.int64), argmax_values
            )

    offset_index = m_offset * K + pid_k
    out_index_ptrs = out_index + offset_index
    mask1 = m_offset < M
    tl.store(out_index_ptrs, argmax_values, mask=mask1)


def argmax(inp, dim=None, keepdim=False, *, dtype=None):
    logger.debug("GEMS_ASCEND ARGMAX")
    if dim is None:
        M = inp.numel()
        if dtype is None:
            dtype = inp.dtype
        inp = inp.contiguous()
        block_size = triton.next_power_of_2(math.ceil(math.sqrt(M)))
        mid_size = triton.cdiv(M, block_size)
        block_mid = triton.next_power_of_2(mid_size)

        mid_value = torch.empty((mid_size,), dtype=dtype, device=inp.device)
        mid_index = torch.empty((mid_size,), dtype=torch.int64, device=inp.device)
        out = torch.empty([], dtype=torch.int64, device=inp.device)

        with torch_device_fn.device(inp.device):
            argmax_kernel_1[(mid_size, 1, 1)](
                inp,
                mid_value,
                mid_index,
                M,
                block_size,
                IS_FLOAT=inp.is_floating_point(),
            )
            argmax_kernel_2[(1, 1, 1)](
                mid_value,
                mid_index,
                out,
                mid_size,
                block_mid,
                IS_FLOAT=mid_value.is_floating_point(),
            )
        if keepdim:
            out = out.reshape([1] * inp.ndim)
        return out
    else:
        assert dim >= -inp.ndim and dim < inp.ndim, "Invalid dim"
        shape = inp.shape
        dim = dim % inp.ndim
        if inp.numel() == 0:
            out_shape = list(shape)
            if keepdim:
                out_shape[dim] = 1
            else:
                del out_shape[dim]
            return torch.zeros(out_shape, dtype=torch.int64, device=inp.device)
        N = shape[dim]
        M = math.prod(shape[:dim])
        K = inp.numel() // M // N

        inp = inp.contiguous()

        shape_list = list(shape)
        shape_list[dim] = 1
        out_index = torch.empty(shape_list, dtype=torch.int64, device=inp.device)
        if not keepdim:
            out_index = torch.squeeze(out_index, dim)
        grid = lambda meta: (
            triton.cdiv(M, meta["BLOCK_M"]),
            K,
        )
        with torch_device_fn.device(inp.device):
            argmax_kernel[grid](
                inp,
                out_index,
                M,
                N,
                K,
                IS_FLOAT=inp.is_floating_point(),
            )

        return out_index
