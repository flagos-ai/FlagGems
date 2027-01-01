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
from functools import lru_cache

import torch
import triton
import triton.language as tl

from flag_gems import runtime
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import dim_compress, libentry
from flag_gems.utils import triton_lang_extension as ext
from flag_gems.utils.kernel_utils import PreparedLaunch

logger = logging.getLogger(__name__)


@libentry()
@triton.jit
def count_nonzero_kernel_1(x_ptr, out_ptr, numel, BLOCK_SIZE: tl.constexpr):
    pid = ext.program_id(0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < numel
    x = tl.load(x_ptr + offsets, mask=mask, other=0)
    is_nonzero = (x != 0).to(tl.int32)
    nonzero_count = tl.sum(is_nonzero, axis=0)
    tl.atomic_add(out_ptr, nonzero_count)


@libentry()
@triton.autotune(configs=runtime.get_tuned_config("count_nonzero"), key=["numel"])
@triton.jit
def count_nonzero_kernel(x_ptr, out_ptr, N, numel, BLOCK_SIZE: tl.constexpr):
    n_workers = ext.num_programs(0)
    pid = ext.program_id(0)

    n_tasks = tl.cdiv(numel, N)
    tasks_per_worker = tl.cdiv(n_tasks, n_workers)

    for task_index in range(tasks_per_worker):
        task_id = pid + task_index * n_workers
        task_valid = task_id < n_tasks
        nonzero_count = tl.full((), value=0, dtype=out_ptr.dtype.element_ty)
        for start_n in range(0, N, BLOCK_SIZE):
            cols_offsets = start_n + tl.arange(0, BLOCK_SIZE)
            offset = task_id * N + cols_offsets
            mask = task_valid & (offset < numel) & (cols_offsets < N)
            x = tl.load(x_ptr + offset, mask=mask, other=0)
            is_nonzero = (x != 0).to(tl.int64)
            nonzero_count += tl.sum(is_nonzero)

        tl.store(out_ptr + task_id, nonzero_count, mask=task_valid)


@libentry()
@triton.autotune(configs=runtime.get_tuned_config("count_nonzero"), key=["numel"])
@triton.jit
def count_nonzero_combin_kernel_1(x_ptr, out_ptr, N, numel, BLOCK_SIZE: tl.constexpr):
    pid_x = ext.program_id(0)
    nonzero_count = tl.full((), value=0, dtype=out_ptr.dtype.element_ty)
    for start_n in range(0, N, BLOCK_SIZE):
        cols_offsets = start_n + tl.arange(0, BLOCK_SIZE)
        offset = pid_x * N + cols_offsets
        mask = (offset < numel) & (cols_offsets < N)
        x = tl.load(x_ptr + offset, mask=mask, other=0)
        nonzero_count += tl.sum(x)
    tl.store(out_ptr + pid_x, nonzero_count)


@libentry()
@triton.jit
def count_nonzero_combin_kernel(
    x_ptr, combin_ptr, N, combin_N, numel, BLOCK_SIZE: tl.constexpr
):
    pid_x = ext.program_id(0)
    pid_y = ext.program_id(1)
    cols_offsets = pid_y * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    offset = pid_x * N + cols_offsets
    mask = (offset < numel) & (cols_offsets < N)
    x = tl.load(x_ptr + offset, mask=mask, other=0)
    is_nonzero = (x != 0).to(tl.int64)
    nonzero_count = tl.sum(is_nonzero)
    tl.store(combin_ptr + pid_x * combin_N + pid_y, nonzero_count)


@lru_cache(maxsize=16)
def _is_910b2(device):
    return "910B2" in torch_device_fn.get_device_name(device)


@triton.jit
def _count_rows_kernel(x, out, width, BLOCK: tl.constexpr):
    row = ext.program_id(0)
    col = tl.arange(0, BLOCK)
    values = tl.load(x + row * width + col, mask=col < width, other=0)
    # The local count fits in int32. Widen only the scalar result.
    count = tl.sum((values != 0).to(tl.int32), axis=0)
    tl.store(out + row, count.to(tl.int64))


@lru_cache(maxsize=128)
def _row_plan(device, dtype, rows, width):
    # Device and dtype are part of the specialization, even for equal shapes.
    return PreparedLaunch(
        _count_rows_kernel, rows, (width, triton.next_power_of_2(width))
    )


def _count_rows(x):
    width = x.shape[-1]
    rows = x.numel() // width
    out = torch.empty(x.shape[:-1], dtype=torch.int64, device=x.device)
    with torch_device_fn.device(x.device):
        if x.data_ptr() % 16 or out.data_ptr() % 16:
            _count_rows_kernel[(rows,)](x, out, width, triton.next_power_of_2(width))
        else:
            _row_plan(x.device, x.dtype, rows, width)(x, out)
    return out


def count_nonzero(x, dim=None):
    logger.debug("GEMS_ASCEND COUNT_NONZERO")
    if (
        x.ndim >= 2
        and dim in (-1, x.ndim - 1)
        and 512 <= x.shape[-1] <= 8192
        and 1 <= x.numel() // x.shape[-1] <= 4096
        and x.dtype in (torch.int32, torch.float32)
        and x.device.type == "npu"
        and x.layout == torch.strided
        and x.is_contiguous()
        and _is_910b2(x.device.index)
    ):
        return _count_rows(x)
    if dim is not None and x.ndim == 0:
        assert dim in (-1, 0), "Invalid dim"
        dim = None

    if dim is not None:
        assert dim >= -x.ndim and dim < x.ndim, "Invalid dim"
        dim = dim % x.ndim
        shape = x.shape
        numel = x.numel()
        if numel == 0:
            out_shape = list(shape)
            del out_shape[dim]
            return torch.zeros(out_shape, dtype=torch.int64, device=x.device)
        BLOCK_SIZE = 8192
        x = dim_compress(x, dim)
        x = x.contiguous().flatten()
        combin_shape = list(shape)
        combin_shape[dim] = triton.cdiv(combin_shape[dim], BLOCK_SIZE)
        if combin_shape[dim] != 1:
            combin = torch.zeros(combin_shape, dtype=torch.int64, device=x.device)
            grid = (triton.cdiv(numel, shape[dim]), combin_shape[dim], 1)
            count_nonzero_combin_kernel[grid](
                x, combin, shape[dim], combin_shape[dim], numel, BLOCK_SIZE
            )
            x = combin
            shape = x.shape
            numel = x.numel()
            out_shape = list(shape)
            del out_shape[dim]
            out = torch.zeros(out_shape, dtype=torch.int64, device=x.device)
            grid = lambda meta: (triton.cdiv(numel, shape[dim]),)
            count_nonzero_combin_kernel_1[grid](x, out, shape[dim], numel)
            return out
        out_shape = list(shape)
        del out_shape[dim]
        out = torch.zeros(out_shape, dtype=torch.int64, device=x.device)

        def grid(meta):
            axis0 = triton.cdiv(numel, shape[dim])
            axis0 = axis0 if axis0 < 240 else 240
            return (axis0,)

        count_nonzero_kernel[grid](x, out, shape[dim], numel)
        return out
    else:
        x = x.contiguous().flatten()
        numel = x.numel()
        if numel == 0:
            return torch.zeros((), dtype=torch.int64, device=x.device)

        out = torch.zeros(1, dtype=torch.int32, device=x.device)

        BLOCK_SIZE = 8192
        grid = lambda meta: (triton.cdiv(numel, meta["BLOCK_SIZE"]),)

        count_nonzero_kernel_1[grid](x, out, numel, BLOCK_SIZE=BLOCK_SIZE)

        return out[0].to(torch.int64)
