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
from flag_gems.utils import libentry
from flag_gems.utils import triton_lang_extension as ext
from flag_gems.utils.limits import get_dtype_max

logger = logging.getLogger(__name__)


# Same reduction scheme as argmax.py in this directory.
@triton.jit
def argmin_minimum_nan(a, b):
    return tl.minimum(a, b, tl.PropagateNan.ALL)


@triton.jit
def argmin_reduce(values, indices):
    # NaN wins over any number and ties keep the lowest index, matching torch.
    if values.dtype.is_floating():
        minimum = tl.reduce(values, 0, argmin_minimum_nan)
        equal = (values == minimum) | ((values != values) & (minimum != minimum))
    else:
        minimum = tl.min(values, 0)
        equal = values == minimum
    index = tl.min(tl.where(equal, indices, get_dtype_max(indices.dtype)), 0)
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
    for pid in range(ext.program_id(0), tl.cdiv(M, BLOCK_SIZE), ext.num_programs(0)):
        offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        max_value = get_dtype_max(inp.type.element_ty)
        inp_val = tl.load(inp + offset, mask=offset < M, other=max_value)
        min_val, min_index = argmin_reduce(inp_val, offset)
        tl.store(mid_value + pid, min_val)
        tl.store(mid_index + pid, min_index)


@libentry()
@triton.jit
def argmin_kernel_2(
    mid_value,
    mid_index,
    out,
    mid_size,
    BLOCK_MID: tl.constexpr,
):
    max_value = get_dtype_max(mid_value.type.element_ty)
    best_value = tl.full((), max_value, mid_value.dtype.element_ty)
    best_index = tl.full((), 0, tl.int64)
    for start in range(0, mid_size, BLOCK_MID):
        offset = start + tl.arange(0, BLOCK_MID)
        values = tl.load(mid_value + offset, mask=offset < mid_size, other=max_value)
        value, index = argmin_reduce(values, offset)
        update = (value < best_value) | ((value != value) & (best_value == best_value))
        update = update | (start == 0)
        original_index = tl.load(mid_index + index)
        best_value = tl.where(update, value, best_value)
        best_index = tl.where(update, original_index, best_index)
    tl.store(out, best_index)


@libentry()
@triton.autotune(
    configs=[
        triton.Config({"BLOCK_M": 1, "BLOCK_N": 512}),
        triton.Config({"BLOCK_M": 4, "BLOCK_N": 256}),
        triton.Config({"BLOCK_M": 8, "BLOCK_N": 128}),
    ],
    key=["M", "N", "K"],
)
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
    pid_m = ext.program_id(0)
    pid_k = ext.program_id(1)

    m_offset = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)

    dtype = inp.type.element_ty
    acc_type = tl.float32 if dtype is tl.bfloat16 else dtype
    max_value = get_dtype_max(dtype)
    min_values = tl.full([BLOCK_M], dtype=acc_type, value=max_value)
    argmin_values = tl.full([BLOCK_M], dtype=tl.int64, value=0)
    for start_n in range(0, N, BLOCK_N):
        n_offset = start_n + tl.arange(0, BLOCK_N)
        offset = m_offset[:, None] * N * K + n_offset[None, :] * K + pid_k
        mask = m_offset[:, None] < M and n_offset[None, :] < N
        inp_ptrs = inp + offset
        inp_vals = tl.load(inp_ptrs, mask=mask, other=max_value)
        local_min, local_argmin = tl.min(
            inp_vals, 1, return_indices=True, return_indices_tie_break_left=True
        )
        update = local_min < min_values
        min_values = tl.where(update, local_min, min_values)
        argmin_values = tl.where(update, start_n + local_argmin, argmin_values)

    offset_index = m_offset * K + pid_k
    out_index_ptrs = out_index + offset_index
    mask1 = m_offset < M
    tl.store(out_index_ptrs, argmin_values, mask=mask1)


def argmin(inp, dim=None, keepdim=False, *, dtype=None):
    logger.debug("GEMS_ASCEND ARGMIN")
    if inp.dtype == torch.bfloat16:
        result = argmin(inp.to(torch.float32), dim=dim, keepdim=keepdim, dtype=dtype)
        return result
    if dim is None:
        M = inp.numel()
        if dtype is None:
            dtype = inp.dtype
        block_size = min(1024, triton.next_power_of_2(math.ceil(math.sqrt(M))))
        mid_size = triton.cdiv(M, block_size)
        block_mid = min(1024, triton.next_power_of_2(mid_size))

        mid_value = torch.empty((mid_size,), dtype=dtype, device=inp.device)
        mid_index = torch.empty((mid_size,), dtype=torch.int64, device=inp.device)
        out = torch.empty([], dtype=torch.int64, device=inp.device)

        with torch_device_fn.device(inp.device):
            argmin_kernel_1[(min(mid_size, 65535),)](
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
        if keepdim:
            out = out.reshape([1] * inp.ndim)
        return out
    else:
        assert dim >= -inp.ndim and dim < inp.ndim, "Invalid dim"
        shape = inp.shape
        dim = dim % inp.ndim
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
            argmin_kernel[grid](
                inp,
                out_index,
                M,
                N,
                K,
            )

        return out_index
