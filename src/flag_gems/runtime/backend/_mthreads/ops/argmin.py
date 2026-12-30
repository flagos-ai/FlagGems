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

import builtins
import logging
import math

import torch
import triton
import triton.language as tl

from flag_gems.ops.argmin import _argmin_with_index, _collapsed_stride, _prepare_argmin
from flag_gems.ops.contiguous import contiguous
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils import triton_lang_extension as ext
from flag_gems.utils.limits import get_dtype_max

logger = logging.getLogger(__name__)

# Favor wider column tiles for long rows and more rows per block for tall shapes.
ARGMIN_REDUCTION_CONFIGS = [
    triton.Config({"BLOCK_M": 32, "BLOCK_N": 64}, num_warps=4, num_stages=1),
    triton.Config({"BLOCK_M": 32, "BLOCK_N": 128}, num_warps=8, num_stages=1),
    triton.Config({"BLOCK_M": 64, "BLOCK_N": 128}, num_warps=8, num_stages=2),
    triton.Config({"BLOCK_M": 32, "BLOCK_N": 256}, num_warps=8, num_stages=2),
    triton.Config({"BLOCK_M": 16, "BLOCK_N": 256}, num_warps=4, num_stages=2),
    triton.Config({"BLOCK_M": 16, "BLOCK_N": 512}, num_warps=8, num_stages=2),
    triton.Config({"BLOCK_M": 64, "BLOCK_N": 64}, num_warps=4, num_stages=1),
]


def _prune_reduction_configs(configs, nargs, **meta):
    n = nargs["N_BUCKET"]
    if n <= 128:
        max_block_n = 128
    elif n <= 2048:
        max_block_n = 256
    else:
        max_block_n = 512
    return [cfg for cfg in configs if cfg.kwargs["BLOCK_N"] <= max_block_n]


def _flatten_dim(shape, dim):
    dim = dim % len(shape)
    n = shape[dim]
    inner = math.prod(shape[dim + 1 :]) if dim + 1 < len(shape) else 1
    outer = math.prod(shape[:dim]) if dim > 0 else 1
    return dim, n, inner, outer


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
    mask = offset < M

    max_value = get_dtype_max(inp.type.element_ty)
    inp_val = tl.load(inp + offset, mask=mask, other=max_value, cache_modifier=".cg")
    min_val, min_index = _argmin_with_index(inp_val, tl.arange(0, BLOCK_SIZE), 0)
    tl.store(mid_value + pid, min_val)
    tl.store(mid_index + pid, min_index + pid * BLOCK_SIZE)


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
    mask = offset < mid_size
    max_value = get_dtype_max(mid_value.type.element_ty)
    mid_val = tl.load(mid_value + offset, mask=mask, other=max_value)
    _, index_val = _argmin_with_index(mid_val, offset, 0)
    out_val = tl.load(mid_index + index_val)
    tl.store(out, out_val)


@libentry()
@triton.autotune(
    configs=ARGMIN_REDUCTION_CONFIGS,
    key=["M_BUCKET", "N_BUCKET", "UNIT_REDUCE_STRIDE"],
    warmup=8,
    rep=40,
    prune_configs_by={"early_config_prune": _prune_reduction_configs},
)
@triton.jit(
    do_not_specialize=[
        "M",
        "N",
        "INNER",
        "STRIDE_OUTER",
        "STRIDE_INNER",
        "STRIDE_REDUCE",
    ]
)
def argmin_kernel(
    inp,
    out_index,
    M,
    N,
    INNER,
    STRIDE_OUTER,
    STRIDE_INNER,
    STRIDE_REDUCE,
    M_BUCKET,
    N_BUCKET,
    UNIT_REDUCE_STRIDE,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = ext.program_id(0)
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rows = rows.to(tl.int64)
    row_mask = rows < M

    outer_idx = rows // INNER
    inner_idx = rows % INNER
    base_ptr = inp + outer_idx * STRIDE_OUTER + inner_idx * STRIDE_INNER

    dtype = inp.type.element_ty
    acc_type = tl.float32 if dtype == tl.float16 or dtype == tl.bfloat16 else dtype
    max_value = get_dtype_max(dtype)
    min_values = tl.full([BLOCK_M], dtype=acc_type, value=max_value)
    argmin_values = tl.full([BLOCK_M], dtype=tl.int64, value=0)

    for start_n in range(0, N, BLOCK_N):
        n_offset = tl.arange(0, BLOCK_N).to(tl.int64) + start_n
        mask = row_mask[:, None] & (n_offset[None, :] < N)
        inp_ptrs = base_ptr[:, None] + n_offset[None, :] * STRIDE_REDUCE
        inp_vals = tl.load(inp_ptrs, mask=mask, other=max_value, cache_modifier=".cg")
        local_min, local_argmin = _argmin_with_index(
            inp_vals, tl.arange(0, BLOCK_N)[None, :], 1
        )
        local_argmin = local_argmin.to(tl.int64)
        update = (local_min < min_values) | (
            (local_min != local_min) & (min_values == min_values)
        )
        min_values = tl.where(update, local_min, min_values)
        argmin_values = tl.where(
            update, (start_n + local_argmin).to(tl.int64), argmin_values
        )

    out_index_ptrs = out_index + rows
    tl.store(out_index_ptrs, argmin_values, mask=row_mask)


def argmin(inp, dim=None, keepdim=False, *, dtype=None):
    logger.debug("GEMS_MTHREADS ARGMIN")
    inp, dim = _prepare_argmin(inp, dim, require_contiguous=False)

    if dim is None:
        if not inp.is_contiguous():
            inp = contiguous(inp)
        M = inp.numel()
        if dtype is None:
            dtype = inp.dtype
        block_size = triton.next_power_of_2(math.ceil(math.sqrt(M)))
        block_size = builtins.min(block_size * 4, 4096, triton.next_power_of_2(M))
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

        num_warps_block = builtins.min(8, max(1, block_size // 128))
        num_warps_mid = builtins.min(8, max(1, block_mid // 128))

        with torch_device_fn.device(inp.device):
            argmin_kernel_1[(mid_size, 1, 1)](
                inp,
                mid_value,
                mid_index,
                M,
                block_size,
                num_warps=num_warps_block,
                num_stages=2,
            )
            argmin_kernel_2[(1, 1, 1)](
                mid_value,
                mid_index,
                out,
                mid_size,
                block_mid,
                num_warps=num_warps_mid,
                num_stages=2,
            )
        return out

    dim = dim % inp.ndim

    shape = list(inp.shape)
    dim, N, inner, outer = _flatten_dim(shape, dim)
    M = outer * inner
    out_index = torch.empty((M,), dtype=torch.int64, device=inp.device)
    if M == 0:
        out_shape = shape[:dim] + ([1] if keepdim else []) + shape[dim + 1 :]
        return out_index.view(out_shape)

    strides = inp.stride()
    stride_outer = _collapsed_stride(shape[:dim], strides[:dim])
    stride_inner = _collapsed_stride(shape[dim + 1 :], strides[dim + 1 :])
    if stride_outer is None or stride_inner is None:
        inp = contiguous(inp)
        strides = inp.stride()
        stride_inner = 1
        stride_outer = N * inner
    stride_reduce = strides[dim]
    # Reuse the existing pruning boundaries across shape changes.
    n_bucket = 128 if N <= 128 else (2048 if N <= 2048 else 4096)
    m_bucket = 32 if M <= 32 else 128
    grid = lambda meta: (triton.cdiv(M, meta["BLOCK_M"]),)
    with torch_device_fn.device(inp.device):
        argmin_kernel[grid](
            inp,
            out_index,
            M,
            N,
            max(inner, 1),
            stride_outer,
            stride_inner,
            stride_reduce,
            m_bucket,
            n_bucket,
            stride_reduce == 1,
        )

    out_shape = shape.copy()
    out_shape[dim] = 1
    out_index = out_index.view(out_shape)
    if not keepdim:
        out_index = torch.squeeze(out_index, dim)
    return out_index


__all__ = ["argmin"]
