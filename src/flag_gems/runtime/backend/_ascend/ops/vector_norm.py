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
from flag_gems.utils import dim_compress, libentry, tl_extra_shim
from flag_gems.utils import triton_lang_extension as ext
from flag_gems.utils.codegen_config_utils import get_codegen_config

logger = logging.getLogger(__name__)

# Cap the launch grid at the backend's program budget (on Ascend the vector
# core count); the row-reduction kernels grid-stride over row blocks so large
# shapes stay under the coreDim limit.
_MAX_GRID = get_codegen_config().max_grid_size[0]


try:
    pow = tl.extra.ascend.libdevice.pow
except (AttributeError, ImportError):
    pow = tl_extra_shim.pow


@libentry()
@triton.autotune(configs=runtime.get_tuned_config("vector_norm"), key=["M", "N"])
@triton.jit
def l2_norm_kernel(X, Out, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    num_blocks = tl.cdiv(M, BLOCK_M)
    for block in range(tl.program_id(0), num_blocks, tl.num_programs(0)):
        pid = block.to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)[:, None]
        X_tile = X + pid * N
        Out_tile = Out + pid
        row_mask = pid < M

        _sum = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
        for off in range(0, N, BLOCK_N):
            cols = off + tl.arange(0, BLOCK_N)[None, :]
            col_mask = cols < N
            mask = row_mask and col_mask

            a = tl.load(X_tile + cols, mask, other=0.0).to(tl.float32)
            _sum += a * a
        total = tl.sum(_sum, axis=1)

        out = tl.sqrt(total)[:, None]
        tl.store(Out_tile, out, row_mask)


@libentry()
@triton.jit
def l2_norm_kernel_1(X, Mid, M, BLOCK_SIZE: tl.constexpr, BLOCK_SIZE_SUB: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)

    total_sum = 0.0

    for off in range(0, BLOCK_SIZE, BLOCK_SIZE_SUB):
        offsets = pid * BLOCK_SIZE + off + tl.arange(0, BLOCK_SIZE_SUB)
        mask = offsets < M
        x = tl.load(X + offsets, mask=mask, other=0.0).to(tl.float32)
        total_sum += tl.sum(x * x)

    tl.store(Mid + pid, total_sum)


@libentry()
@triton.jit
def l2_norm_kernel_2(
    Mid, Out, MID_SIZE, BLOCK_MID: tl.constexpr, BLOCK_MID_SUB: tl.constexpr
):
    pid = tl.program_id(0).to(tl.int64)

    total_sum = 0.0

    for off in range(0, MID_SIZE, BLOCK_MID_SUB):
        offsets = pid * MID_SIZE + off + tl.arange(0, BLOCK_MID_SUB)
        mask = offsets < MID_SIZE
        x = tl.load(Mid + offsets, mask=mask, other=0.0).to(tl.float32)
        total_sum += tl.sum(x)
    out = tl.sqrt(total_sum)
    tl.store(Out, out)


@libentry()
@triton.autotune(configs=runtime.get_tuned_config("vector_norm"), key=["M", "N"])
@triton.jit
def max_norm_kernel(X, Out, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    num_blocks = tl.cdiv(M, BLOCK_M)
    for block in range(tl.program_id(0), num_blocks, tl.num_programs(0)):
        pid = block.to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)[:, None]
        X_tile = X + pid * N
        Out_tile = Out + pid
        row_mask = pid < M

        _max = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
        for off in range(0, N, BLOCK_N):
            cols = off + tl.arange(0, BLOCK_N)[None, :]
            col_mask = cols < N
            mask = row_mask and col_mask

            a = tl.load(X_tile + cols, mask, other=0.0).to(tl.float32)
            _max = tl.maximum(tl.abs(a), _max)

        m = tl.max(_max, axis=1)
        out = m[:, None]
        tl.store(Out_tile, out, row_mask)


@libentry()
@triton.jit
def max_norm_kernel_1(X, Mid, M, BLOCK_SIZE: tl.constexpr):
    pid = ext.program_id(0).to(tl.int64)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    X = X + offset
    Mid = Mid + pid
    mask = offset < M

    x = tl.load(X, mask=mask, other=0.0).to(tl.float32)
    mid = tl.max(tl.abs(x))
    tl.store(Mid, mid)


@libentry()
@triton.jit
def max_norm_kernel_2(Mid, Out, MID_SIZE, BLOCK_MID: tl.constexpr):
    offset = tl.arange(0, BLOCK_MID)
    Mid = Mid + offset
    mask = offset < MID_SIZE
    mid = tl.load(Mid, mask=mask, other=0.0).to(tl.float32)
    out = tl.max(mid)
    tl.store(Out, out)


@libentry()
@triton.autotune(configs=runtime.get_tuned_config("vector_norm"), key=["M", "N"])
@triton.jit
def min_norm_kernel(X, Out, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    num_blocks = tl.cdiv(M, BLOCK_M)
    for block in range(tl.program_id(0), num_blocks, tl.num_programs(0)):
        pid = block.to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)[:, None]
        X_tile = X + pid * N
        Out_tile = Out + pid
        row_mask = pid < M

        _min = tl.full([BLOCK_M, BLOCK_N], value=float("inf"), dtype=tl.float32)
        for off in range(0, N, BLOCK_N):
            cols = off + tl.arange(0, BLOCK_N)[None, :]
            col_mask = cols < N
            mask = row_mask and col_mask

            a = tl.load(X_tile + cols, mask, other=float("inf")).to(tl.float32)
            _min = tl.minimum(tl.abs(a), _min)

        m = tl.min(_min, axis=1)
        out = m[:, None]
        tl.store(Out_tile, out, row_mask)


@libentry()
@triton.jit
def min_norm_kernel_1(X, Mid, M, BLOCK_SIZE: tl.constexpr):
    pid = ext.program_id(0).to(tl.int64)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    X = X + offset
    Mid = Mid + pid
    mask = offset < M

    x = tl.load(X, mask=mask, other=float("inf")).to(tl.float32)
    mid = tl.min(tl.abs(x))
    tl.store(Mid, mid)


@libentry()
@triton.jit
def min_norm_kernel_2(Mid, Out, MID_SIZE, BLOCK_MID: tl.constexpr):
    offset = tl.arange(0, BLOCK_MID)
    Mid = Mid + offset
    mask = offset < MID_SIZE
    mid = tl.load(Mid, mask=mask, other=float("inf")).to(tl.float32)
    out = tl.min(mid)
    tl.store(Out, out)


@libentry()
@triton.autotune(configs=runtime.get_tuned_config("vector_norm"), key=["M", "N"])
@triton.jit
def l0_norm_kernel(X, Out, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    num_blocks = tl.cdiv(M, BLOCK_M)
    for block in range(tl.program_id(0), num_blocks, tl.num_programs(0)):
        pid = block * BLOCK_M + tl.arange(0, BLOCK_M)[:, None]
        X_tile = X + pid * N
        Out_tile = Out + pid
        row_mask = pid < M

        _sum = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
        for off in range(0, N, BLOCK_N):
            cols = off + tl.arange(0, BLOCK_N)[None, :]
            col_mask = cols < N
            mask = row_mask and col_mask

            a = tl.load(X_tile + cols, mask, other=0).to(tl.float32)
            _sum += tl.where(a != 0, 1, 0)
        total = tl.sum(_sum, axis=1)
        out = total[:, None]
        tl.store(Out_tile, out, row_mask)


@libentry()
@triton.jit
def l0_norm_kernel_1(X, Mid, M, BLOCK_SIZE: tl.constexpr):
    pid = ext.program_id(0).to(tl.int64)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    X = X + offset
    Mid = Mid + pid
    mask = offset < M

    x = tl.load(X, mask=mask, other=0.0).to(tl.float32)
    cnt = (x != 0).to(tl.float32)
    mid = tl.sum(cnt)
    tl.store(Mid, mid)


@libentry()
@triton.jit
def l0_norm_kernel_2(Mid, Out, MID_SIZE, BLOCK_MID: tl.constexpr):
    offset = tl.arange(0, BLOCK_MID)
    Mid = Mid + offset
    mask = offset < MID_SIZE
    mid = tl.load(Mid, mask=mask, other=0.0).to(tl.float32)
    out = tl.sum(mid)
    tl.store(Out, out)


@libentry()
@triton.autotune(configs=runtime.get_tuned_config("vector_norm"), key=["M", "N"])
@triton.jit(do_not_specialize=["ord"])
def v_norm_kernel(X, Out, M, N, ord, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    num_blocks = tl.cdiv(M, BLOCK_M)
    ord_f = ord.to(tl.float32)
    for block in range(tl.program_id(0), num_blocks, tl.num_programs(0)):
        pid = block.to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)[:, None]
        X_tile = X + pid * N
        Out_tile = Out + pid
        row_mask = pid < M

        _sum = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
        for off in range(0, N, BLOCK_N):
            cols = off + tl.arange(0, BLOCK_N)[None, :]
            col_mask = cols < N
            mask = row_mask & col_mask

            a = tl.load(X_tile + cols, mask, other=0.0).to(tl.float32)
            # Masked lanes load as 0.0; for negative orders pow(0, ord) is +inf
            # and would corrupt the reduction (issue #4600), so exclude them.
            _sum += tl.where(mask, pow(tl.abs(a), ord_f), 0.0)
        total = tl.sum(_sum, axis=1)
        out = pow(total, (1 / ord).to(tl.float32))[:, None]
        tl.store(Out_tile, out, row_mask)


@libentry()
@triton.jit(do_not_specialize=["ord"])
def l1_norm_kernel_1(X, Mid, ord, M, BLOCK_SIZE: tl.constexpr):
    pid = ext.program_id(0).to(tl.int64)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    X = X + offset
    Mid = Mid + pid
    mask = offset < M

    x = tl.load(X, mask=mask, other=0.0).to(tl.float32)
    # Masked lanes load as 0.0; for negative orders pow(0, ord) is +inf
    # and would corrupt the reduction (issue #4600), so exclude them.
    ord_f = ord.to(tl.float32)
    mid = tl.sum(tl.where(mask, pow(tl.abs(x), ord_f), 0.0))
    tl.store(Mid, mid)


@libentry()
@triton.jit(do_not_specialize=["ord"])
def l1_norm_kernel_2(Mid, Out, ord, MID_SIZE, BLOCK_MID: tl.constexpr):
    offset = tl.arange(0, BLOCK_MID)
    Mid = Mid + offset
    mask = offset < MID_SIZE
    mid = tl.load(Mid, mask=mask, other=0.0).to(tl.float32)
    out = pow(tl.sum(mid), (1 / ord).to(tl.float32))
    tl.store(Out, out)


def vector_norm(x, ord=2, dim=None, keepdim=False, dtype=None):
    logger.debug("GEMS_ASCEND VECTOR_NORM")
    if dtype is not None:
        dtype = torch.dtype(dtype)
    else:
        dtype = x.dtype
    if dtype not in [torch.float16, torch.float32, torch.bfloat16]:
        raise NotImplementedError(f"vector_norm not implemented for {dtype}")

    compute_dtype = dtype
    if dtype == torch.float16 and x.dtype != torch.float32:
        # fp16 inputs: keep x in fp16 and let the kernels cast loads to fp32,
        # avoiding an extra full-tensor upcast pass before the reduction.
        compute_dtype = torch.float32

    with torch_device_fn.device(x.device):
        if (not dim) or len(dim) == x.ndim:
            dim = list(range(x.ndim))
            shape = [1] * x.ndim
            x = dim_compress(x, dim)
            M = x.numel()

            MAX_BLOCK_SIZE = 32768
            BLOCK_SIZE = min(
                triton.next_power_of_2(math.ceil(math.sqrt(M))), MAX_BLOCK_SIZE
            )
            MID_SIZE = triton.cdiv(M, BLOCK_SIZE)
            BLOCK_MID = triton.next_power_of_2(MID_SIZE)
            if BLOCK_MID >= 512:
                BLOCK_MID_SUB = 512
            else:
                BLOCK_MID_SUB = 1
            mid = torch.empty([MID_SIZE], dtype=compute_dtype, device=x.device)
            out = torch.empty(shape, dtype=compute_dtype, device=x.device)
            if ord == 2:
                l2_norm_kernel_1[(MID_SIZE,)](x, mid, M, BLOCK_SIZE, BLOCK_MID_SUB)
                l2_norm_kernel_2[(1,)](mid, out, MID_SIZE, BLOCK_MID, BLOCK_MID_SUB)
            elif ord == float("inf"):
                max_norm_kernel_1[(MID_SIZE,)](x, mid, M, BLOCK_SIZE)
                max_norm_kernel_2[(1,)](mid, out, MID_SIZE, BLOCK_MID)
            elif ord == -float("inf"):
                min_norm_kernel_1[(MID_SIZE,)](x, mid, M, BLOCK_SIZE)
                min_norm_kernel_2[(1,)](mid, out, MID_SIZE, BLOCK_MID)
            elif ord == 0:
                l0_norm_kernel_1[(MID_SIZE,)](x, mid, M, BLOCK_SIZE)
                l0_norm_kernel_2[(1,)](mid, out, MID_SIZE, BLOCK_MID)
            else:
                l1_norm_kernel_1[(MID_SIZE,)](x, mid, ord, M, BLOCK_SIZE)
                l1_norm_kernel_2[(1,)](mid, out, ord, MID_SIZE, BLOCK_MID)
        else:
            shape = list(x.shape)
            dim = [d % x.ndim for d in dim]
            x = dim_compress(x, dim)
            N = 1
            for i in dim:
                N *= shape[i]
                shape[i] = 1
            M = x.numel() // N
            out = torch.empty(shape, dtype=compute_dtype, device=x.device)
            grid = lambda META: (min(triton.cdiv(M, META["BLOCK_M"]), _MAX_GRID),)
            if ord == 2:
                l2_norm_kernel[grid](x, out, M, N)
            elif ord == float("inf"):
                max_norm_kernel[grid](x, out, M, N)
            elif ord == -float("inf"):
                min_norm_kernel[grid](x, out, M, N)
            elif ord == 0:
                l0_norm_kernel[grid](x, out, M, N)
            else:
                v_norm_kernel[grid](x, out, M, N, ord)
    if not keepdim:
        out = out.squeeze(dim=dim)
    if compute_dtype != dtype:
        out = out.to(dtype)
    return out
