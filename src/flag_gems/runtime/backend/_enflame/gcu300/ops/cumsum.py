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
from flag_gems.ops.cumsum import cumsum_wrapper as generic_cumsum_wrapper
from flag_gems.runtime import device, torch_device_fn
from flag_gems.utils import get_device_properties, libentry, libtuner

from ..utils.config_utils import MAX_GRID_DIM

device = device.name
logger = logging.getLogger(__name__)


@libentry()
@triton.jit(do_not_specialize=["n_elements", "part_num"])
def scan_part_sum_kernel(
    inp,
    out,
    partial_sum,
    n_elements,
    part_num,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offset < n_elements

    inp_ptrs = inp + offset
    inp_vals = tl.load(inp_ptrs, mask=mask)
    if (
        tl.constexpr(inp_vals.dtype.is_int64())
        | tl.constexpr(inp_vals.dtype.is_uint64())
    ) | tl.constexpr(inp_vals.dtype.is_fp64()):
        inp_vals = inp_vals
    elif tl.constexpr(inp_vals.dtype.is_int()):
        inp_vals = inp_vals.to(tl.int32)
    else:
        inp_vals = inp_vals.to(tl.float32)
    result = tl.cumsum(inp_vals, axis=0)

    part_sum_via_sum = tl.sum(inp_vals)

    out_ptrs = out + offset
    tl.store(out_ptrs, result, mask=mask)

    partial_sum_ptrs = partial_sum + pid
    tl.store(partial_sum_ptrs, part_sum_via_sum)


@libentry()
@triton.jit(do_not_specialize=["n_elements", "part_num"])
def add_base_sum_kernel(
    out,
    partial_sum,
    n_elements,
    part_num,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offset < n_elements

    out_ptrs = out + offset
    out_vals = tl.load(out_ptrs, mask=mask)

    if pid > 0:
        partial_sum_ptrs = partial_sum + pid - 1
        last_part_sum_via_sum = tl.load(partial_sum_ptrs)

        final_vals = out_vals + last_part_sum_via_sum
        tl.store(out_ptrs, final_vals.to(out_vals.dtype), mask=mask)


@libentry()
@triton.jit(do_not_specialize=["part_num"])
def scan_part_sum_abc_kernel(
    inp,
    out,
    partial_sum,
    A,
    B,
    C,
    grid_a,
    part_num,
    BLOCK_SIZE: tl.constexpr,
):
    pid_a = tl.program_id(0)
    pid_b = tl.program_id(1)
    pid_c = tl.program_id(2)

    a_idx = pid_a
    while a_idx < A:
        b_idx = pid_b * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        c_idx = pid_c

        offset = a_idx * B * C + b_idx * C + c_idx
        base_part_offset = a_idx * part_num * C + c_idx
        part_offset = base_part_offset + pid_b * C

        mask = b_idx < B
        inp_ptrs = inp + offset
        inp_vals = tl.load(inp_ptrs, mask=mask)
        if (
            tl.constexpr(inp_vals.dtype.is_int64())
            | tl.constexpr(inp_vals.dtype.is_uint64())
        ) | tl.constexpr(inp_vals.dtype.is_fp64()):
            inp_vals = inp_vals
        elif tl.constexpr(inp_vals.dtype.is_int()):
            inp_vals = inp_vals.to(tl.int32)
        else:
            inp_vals = inp_vals.to(tl.float32)
        result = tl.cumsum(inp_vals, axis=0)

        part_sum_via_sum = tl.sum(inp_vals)

        out_ptrs = out + offset
        tl.store(out_ptrs, result, mask=mask)

        partial_sum_ptrs = partial_sum + part_offset
        tl.store(partial_sum_ptrs, part_sum_via_sum)

        a_idx += grid_a


def keep(conf):
    BLOCK_M = conf.kwargs["BLOCK_M"]
    BLOCK_N = conf.kwargs["BLOCK_N"]
    if BLOCK_M * BLOCK_N < 2048:
        return False
    if BLOCK_M * BLOCK_N > 128 * 1024:
        return False
    return True


@libentry()
@libtuner(
    configs=list(filter(keep, runtime.get_tuned_config("naive_reduction"))),
    key=["M", "N"],
)
@triton.jit
def cumsum_kernel_dim_low(
    inp,
    out,
    M,
    N,
    BLOCK_M: tl.constexpr = 128,
    BLOCK_N: tl.constexpr = 128,
    num_stages: tl.constexpr = 1,
):
    # Map the program id to the row of X it should compute.
    step = tl.num_programs(0)
    pid_m = tl.program_id(0)
    num_tile = (M + BLOCK_M - 1) // BLOCK_M
    for tile_id in tl.range(pid_m, num_tile, step):
        m_offset = tile_id * BLOCK_M + tl.arange(0, BLOCK_M)
        n_offset_0 = tl.arange(0, BLOCK_N)
        offset_0 = m_offset[:, None] * N + n_offset_0[None, :]
        # set mask
        mask_0 = (m_offset[:, None] < M) & (n_offset_0[None, :] < N)
        inp_ptrs_0 = inp + offset_0
        inp_vals_0 = tl.load(inp_ptrs_0, mask_0, other=0.0)
        if (
            tl.constexpr(inp_vals_0.dtype.is_int64())
            | tl.constexpr(inp_vals_0.dtype.is_uint64())
        ) | tl.constexpr(inp_vals_0.dtype.is_fp64()):
            inp_vals_0 = inp_vals_0
        elif tl.constexpr(inp_vals_0.dtype.is_int()):
            inp_vals_0 = inp_vals_0.to(tl.int32)
        else:
            inp_vals_0 = inp_vals_0.to(tl.float32)
        result0 = tl.cumsum(inp_vals_0, axis=1)
        out_ptrs_0 = out + offset_0
        tl.store(out_ptrs_0, result0, mask_0)
        if N > BLOCK_N:
            part_sum = tl.sum(inp_vals_0, axis=1)
            for i in tl.range(BLOCK_N, N, BLOCK_N, num_stages=num_stages):
                n_offset = i + tl.arange(0, BLOCK_N)
                offset = m_offset[:, None] * N + n_offset[None, :]
                # set mask
                mask = (m_offset[:, None] < M) & (n_offset[None, :] < N)
                inp_ptrs = inp + offset
                inp_vals = tl.load(inp_ptrs, mask, other=0.0)
                if (
                    tl.constexpr(inp_vals.dtype.is_int64())
                    | tl.constexpr(inp_vals.dtype.is_uint64())
                ) | tl.constexpr(inp_vals.dtype.is_fp64()):
                    inp_vals = inp_vals
                elif tl.constexpr(inp_vals.dtype.is_int()):
                    inp_vals = inp_vals.to(tl.int32)
                else:
                    inp_vals = inp_vals.to(tl.float32)
                result = tl.cumsum(inp_vals, axis=1) + part_sum[:, None]
                part_sum = tl.sum(inp_vals, axis=1) + part_sum
                out_ptrs = out + offset
                tl.store(out_ptrs, result, mask)


@libentry()
@libtuner(
    configs=list(filter(keep, runtime.get_tuned_config("naive_reduction"))),
    key=["M", "N"],
)
@triton.jit
def cumsum_kernel_dim_high(
    inp,
    out,
    M,
    N,
    BLOCK_M: tl.constexpr = 128,
    BLOCK_N: tl.constexpr = 128,
    num_stages: tl.constexpr = 1,
):
    # Map the program id to the row of X it should compute.
    pid_n = tl.program_id(0)
    step = tl.num_programs(0)
    num_tile = (N + BLOCK_N - 1) // BLOCK_N
    for tile_id_n in tl.range(pid_n, num_tile, step):
        n_offset = tile_id_n * BLOCK_N + tl.arange(0, BLOCK_N)
        m_offset_0 = tl.arange(0, BLOCK_M)
        offset_0 = m_offset_0[:, None] * N + n_offset[None, :]
        mask_0 = (m_offset_0[:, None] < M) & (n_offset[None, :] < N)
        inp_ptrs_0 = inp + offset_0
        inp_vals_0 = tl.load(inp_ptrs_0, mask_0, other=0.0)
        if (
            tl.constexpr(inp_vals_0.dtype.is_int64())
            | tl.constexpr(inp_vals_0.dtype.is_uint64())
        ) | tl.constexpr(inp_vals_0.dtype.is_fp64()):
            inp_vals_0 = inp_vals_0
        elif tl.constexpr(inp_vals_0.dtype.is_int()):
            inp_vals_0 = inp_vals_0.to(tl.int32)
        else:
            inp_vals_0 = inp_vals_0.to(tl.float32)
        result0 = tl.cumsum(inp_vals_0, axis=0)
        out_ptrs_0 = out + offset_0
        tl.store(out_ptrs_0, result0, mask_0)
        if M > BLOCK_M:
            part_sum = tl.sum(inp_vals_0, axis=0)
            for i in tl.range(BLOCK_M, M, BLOCK_M, num_stages=num_stages):
                m_offset = i + tl.arange(0, BLOCK_M)
                offset = m_offset[:, None] * N + n_offset[None, :]
                # set mask
                mask = (m_offset[:, None] < M) & (n_offset[None, :] < N)
                inp_ptrs = inp + offset
                inp_vals = tl.load(inp_ptrs, mask, other=0.0)
                if (
                    tl.constexpr(inp_vals.dtype.is_int64())
                    | tl.constexpr(inp_vals.dtype.is_uint64())
                ) | tl.constexpr(inp_vals.dtype.is_fp64()):
                    inp_vals = inp_vals
                elif tl.constexpr(inp_vals.dtype.is_int()):
                    inp_vals = inp_vals.to(tl.int32)
                else:
                    inp_vals = inp_vals.to(tl.float32)
                result = tl.cumsum(inp_vals, axis=0) + part_sum[None, :]
                part_sum = tl.sum(inp_vals, axis=0) + part_sum
                out_ptrs = out + offset
                tl.store(out_ptrs, result, mask)


@libentry()
@libtuner(
    configs=list(filter(keep, runtime.get_tuned_config("naive_reduction"))),
    key=["M", "N"],
)
@triton.jit
def cumsum_kernel_dim_mid(
    inpIn,
    outIn,
    B,
    M,
    N,
    BLOCK_M: tl.constexpr = 2048,
    BLOCK_N: tl.constexpr = 4,
    num_stages: tl.constexpr = 3,
):
    pid_b = tl.program_id(1)
    pid_n = tl.program_id(0)
    step = tl.num_programs(1)
    for tile_id_b in tl.range(pid_b, B, step):
        b_offset = tile_id_b * M * N
        inp = inpIn + b_offset
        out = outIn + b_offset
        n_offset = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        m_offset_0 = tl.arange(0, BLOCK_M)
        offset_0 = m_offset_0[:, None] * N + n_offset[None, :]
        # set mask
        mask_0 = (m_offset_0[:, None] < M) & (n_offset[None, :] < N)
        inp_ptrs_0 = inp + offset_0
        inp_vals_0 = tl.load(inp_ptrs_0, mask=mask_0, other=0.0)
        if (
            tl.constexpr(inp_vals_0.dtype.is_int64())
            | tl.constexpr(inp_vals_0.dtype.is_uint64())
        ) | tl.constexpr(inp_vals_0.dtype.is_fp64()):
            inp_vals_0 = inp_vals_0
        elif tl.constexpr(inp_vals_0.dtype.is_int()):
            inp_vals_0 = inp_vals_0.to(tl.int32)
        else:
            inp_vals_0 = inp_vals_0.to(tl.float32)
        result0 = tl.cumsum(inp_vals_0, axis=0)
        out_ptrs_0 = out + offset_0
        tl.store(out_ptrs_0, result0, mask_0)
        if M > BLOCK_M:
            part_sum = tl.sum(inp_vals_0, axis=0)
            for i in tl.range(BLOCK_M, M, BLOCK_M, num_stages=num_stages):
                m_offset = i + tl.arange(0, BLOCK_M)
                offset = m_offset[:, None] * N + n_offset[None, :]
                # set mask
                mask = (m_offset[:, None] < M) & (n_offset[None, :] < N)
                inp_ptrs = inp + offset
                inp_vals = tl.load(inp_ptrs, mask, other=0.0)
                if (
                    tl.constexpr(inp_vals.dtype.is_int64())
                    | tl.constexpr(inp_vals.dtype.is_uint64())
                ) | tl.constexpr(inp_vals.dtype.is_fp64()):
                    inp_vals = inp_vals
                elif tl.constexpr(inp_vals.dtype.is_int()):
                    inp_vals = inp_vals.to(tl.int32)
                else:
                    inp_vals = inp_vals.to(tl.float32)
                result = tl.cumsum(inp_vals, axis=0) + part_sum[None, :]
                part_sum = tl.sum(inp_vals, axis=0) + part_sum
                out_ptrs = out + offset
                tl.store(out_ptrs, result, mask)


@libentry()
@triton.jit(do_not_specialize=["part_num"])
def add_base_sum_abc_kernel(
    out,
    partial_sum,
    A,
    B,
    C,
    grid_a,
    part_num,
    BLOCK_SIZE: tl.constexpr,
):
    pid_a = tl.program_id(0)
    pid_b = tl.program_id(1)
    pid_c = tl.program_id(2)

    a_idx = pid_a
    while a_idx < A:
        b_idx = pid_b * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        c_idx = pid_c

        base_offset = a_idx * B * C + c_idx
        offset = base_offset + b_idx * C
        base_part_offset = a_idx * part_num * C + c_idx
        last_part_offset = base_part_offset + (pid_b - 1) * C

        mask = b_idx < B
        out_ptrs = out + offset
        out_vals = tl.load(out_ptrs, mask=mask)

        if pid_b > 0:
            partial_sum_ptrs = partial_sum + last_part_offset
            last_part_sum_via_sum = tl.load(partial_sum_ptrs)

            final_vals = out_vals + last_part_sum_via_sum
            tl.store(out_ptrs, final_vals.to(out_vals.dtype), mask=mask)

        a_idx += grid_a


def scan_then_fan_col(inp, out, n_ele, dtype):
    # TODO(all): tune on target board
    BLOCK_SIZE = 16384
    if n_ele <= 1024 * 4:
        BLOCK_SIZE = triton.next_power_of_2(n_ele)
    part_num = math.ceil(n_ele / BLOCK_SIZE)
    partial_sum = torch.empty(part_num, dtype=dtype, device=inp.device)

    grid = (part_num,)
    with torch_device_fn.device(inp.device):
        scan_part_sum_kernel[grid](inp, out, partial_sum, n_ele, part_num, BLOCK_SIZE)

    if part_num >= 2:
        scan_then_fan_col(partial_sum, partial_sum, part_num, dtype)
        with torch_device_fn.device(inp.device):
            add_base_sum_kernel[grid](out, partial_sum, n_ele, part_num, BLOCK_SIZE)


def scan_then_fan(inp, out, A, B, C, dtype):
    # TODO(all): tune on target board
    print("hi xingixng A", A)
    BLOCK_SIZE = 1024
    if B <= 1024 * 64:
        BLOCK_SIZE = triton.next_power_of_2(B)
    part_num = math.ceil(B / BLOCK_SIZE)
    partial_sum = torch.empty(A, part_num, C, dtype=dtype, device=inp.device)

    grid_a = min(A, MAX_GRID_DIM)
    grid = (grid_a, part_num, C)
    with torch_device_fn.device(inp.device):
        scan_part_sum_abc_kernel[grid](
            inp, out, partial_sum, A, B, C, grid_a, part_num, BLOCK_SIZE
        )

    if part_num >= 2:
        scan_then_fan(partial_sum, partial_sum, A, part_num, C, dtype)
        with torch_device_fn.device(inp.device):
            add_base_sum_abc_kernel[grid](
                out, partial_sum, A, B, C, grid_a, part_num, BLOCK_SIZE
            )


def cumsum_wrapper(inp, dim=1, dtype=None, out=None):
    # Preserve the native tuned floating scan only for its original metadata
    # contract. Integer promotion, scalar axes, explicit conversion, resized or
    # overlapping outputs use the shared validated scan and output contract.
    if (
        not inp.is_floating_point()
        or not inp.ndim
        or not isinstance(dim, int)
        or not -inp.ndim <= dim < inp.ndim
        or (dtype is not None and dtype != inp.dtype)
        or (
            out is not None
            and (
                out.dtype != inp.dtype
                or out.device != inp.device
                or out.shape != inp.shape
                or (out is not inp and torch._C._is_alias_of(inp, out))
            )
        )
    ):
        return generic_cumsum_wrapper(inp, dim, dtype, out)
    # The native high/low/mid kernels expect dense input and output, and
    # the native singleton shortcut returns its input rather than out.
    if (
        inp.shape[dim] == 1
        or not inp.is_contiguous()
        or (out is not None and (not out.is_contiguous() or out is inp))
    ):
        return generic_cumsum_wrapper(inp, dim, dtype, out)
    assert dim >= -inp.ndim and dim < inp.ndim, "Invalid dim"
    if inp.dtype == torch.bool:
        inp = inp.to(torch.int32)
        if dtype is None:
            dtype = torch.int32
    if inp.dtype == torch.int64:
        inp = inp.to(torch.int32)
    if dtype == torch.int64:
        dtype = torch.int32
    # Empty tensor: return early to avoid zero-size divisions in the
    # dim paths below (issue #4602), matching torch.cumsum semantics.
    if inp.numel() == 0:
        if out is None:
            out = torch.empty_like(inp, dtype=dtype)
        return out
    # print("cumsum_wrapper dim:", dim)
    shape = inp.shape
    dim = dim % inp.ndim
    # print("cumsum_wrapper2 dim:", dim)
    # M = 1
    # N = shape[dim]
    # for i in range(dim):
    #     M *= shape[i]
    # inp = inp.contiguous()
    # K = inp.numel() // M // N

    # if dtype is None:
    #     dtype = inp.dtype
    #     if dtype is torch.bool:
    #         dtype = torch.int32
    # if out is None:
    #     out = torch.empty_like(inp, dtype=dtype)

    # compute_dtype = out.dtype
    # if inp.dtype == torch.float16 or inp.dtype == torch.bfloat16:
    #     compute_dtype = torch.float32

    # if M == 1 and K == 1:
    #     scan_then_fan_col(inp, out, N, compute_dtype)
    # else:
    #     scan_then_fan(inp, out, M, N, K, compute_dtype)
    # return out
    if shape[dim] == 1:
        return inp
    if out is None:
        out = torch.empty_like(inp, dtype=dtype)
    if dim == 0:
        M = inp.shape[0]
        N = inp.numel() // M
        grid = lambda meta: (min(triton.cdiv(N, meta["BLOCK_N"]), 24),)
        with torch_device_fn.device(inp.device):
            cumsum_kernel_dim_high[grid](inp, out, M, N)
    elif dim == inp.ndim - 1:
        N = inp.shape[inp.ndim - 1]
        M = inp.numel() // N
        grid = lambda meta: (min(triton.cdiv(M, meta["BLOCK_M"]), 24),)
        with torch_device_fn.device(inp.device):
            cumsum_kernel_dim_low[grid](inp, out, M, N)
    else:
        B = 1
        for i in range(0, dim):
            B *= inp.shape[i]
        M = inp.shape[dim]
        N = 1
        for i in range(dim + 1, inp.ndim):
            N *= inp.shape[i]
        if N == 1:
            N = M
            M = B
            grid = lambda meta: (min(triton.cdiv(M, meta["BLOCK_M"]), 24),)
            with torch_device_fn.device(inp.device):
                cumsum_kernel_dim_low[grid](inp, out, M, N)
            return out
        grid = lambda meta: (triton.cdiv(N, meta["BLOCK_N"]), min(B, 24), 1)
        with torch_device_fn.device(inp.device):
            cumsum_kernel_dim_mid[grid](inp, out, B, M, N)
    return out


def cumsum(inp, dim=1, *, dtype=None):
    logger.debug("GEMS_ENFLAME_GCU300 CUMSUM")
    return cumsum_wrapper(inp, dim, dtype)


def cumsum_out(inp, dim=1, *, dtype=None, out):
    logger.debug("GEMS_ENFLAME_GCU300 CUMSUM_OUT")
    return cumsum_wrapper(inp, dim, dtype, out)


@libentry()
@triton.jit(do_not_specialize=["K"])
def normed_cumsum_kernel(inp, out, K, BLOCK: tl.constexpr):
    row_start = tl.program_id(0) * K
    row_off = tl.arange(0, BLOCK)
    x = tl.load(inp + row_start + row_off, mask=row_off < K, other=0)
    if x.dtype.is_fp16():
        x = x.to(tl.float32)
    y_sum = tl.sum(x, 0)
    y = tl.cumsum(x, 0)
    y = y / y_sum
    tl.store(out + row_start + row_off, y, mask=row_off < K)


@libentry()
@triton.jit(
    do_not_specialize=[
        "r",
        "t",
        "R",
        "K",
        "r_stride",
        "out_r_stride",
    ]
)
def block_cumsum_kernel(
    inp,
    out,
    sums,
    r,
    t,
    R,
    K,
    r_stride,
    k_stride,
    out_r_stride,
    out_k_stride,
    OUTPUT_SUMS: tl.constexpr,
    NORMALIZE: tl.constexpr,
    HAS_OUT_LAYOUT: tl.constexpr,
    TILE: tl.constexpr,
):
    # One CTA processes a (r, t*tile) chunk
    # rows = [ grid.y, grid.y + r )
    # cols = [ grid.x * t * tile, (grid.x + 1) * t * tile )
    gridx = tl.program_id(0)
    gridy = tl.program_id(1)
    n_chunks = tl.num_programs(0)

    # gcu300: don't support int64
    # gridx = tl.program_id(0).to(tl.int64)
    # gridy = tl.program_id(1).to(tl.int64)
    gridx = tl.program_id(0)
    gridy = tl.program_id(1)
    n_chunks = tl.num_programs(0)

    for row in range(gridy * r, min((gridy + 1) * r, R)):
        curr_cumsum = tl.zeros((1,), tl.float32)
        row_offset = row * r_stride
        cols = gridx * t * TILE + tl.arange(0, TILE)
        for ti in range(0, t):
            cols_offset = cols * k_stride
            x = tl.load(inp + row_offset + cols_offset, mask=cols < K, other=0)
            if x.dtype.is_fp16() | x.dtype.is_bf16():
                x = x.to(tl.float32)
            tile_sum = tl.sum(x, 0)[None]
            tile_cumsum = tl.cumsum(x, 0) + curr_cumsum
            curr_cumsum += tile_sum
            if HAS_OUT_LAYOUT:
                cols_offset = cols * out_k_stride
                row_offset = row * out_r_stride
            tl.store(out + row_offset + cols_offset, tile_cumsum, mask=cols < K)
            if OUTPUT_SUMS:
                tl.store(sums + row * n_chunks + gridx[None], curr_cumsum)
            cols += TILE
        if NORMALIZE:
            cols = gridx * t * TILE + tl.arange(0, TILE)
            for _ in range(0, t):
                cols_offset = cols * k_stride
                if HAS_OUT_LAYOUT:
                    cols_offset = cols * out_k_stride
                    row_offset = row * out_r_stride
                x = tl.load(out + row_offset + cols_offset, mask=cols < K, other=0)
                if x.dtype.is_fp16() | x.dtype.is_bf16():
                    x = x.to(tl.float32)
                x = x / curr_cumsum
                tl.store(out + row_offset + cols_offset, x, mask=cols < K)
                cols += TILE


@libentry()
@triton.jit(
    do_not_specialize=[
        "r",
        "t",
        "R",
        "K",
        "r_stride",
        "out_r_stride",
    ]
)
def block_update_kernel(
    inp,
    base,
    rscale_ptr,
    out,
    r,
    t,
    R,
    K,
    r_stride,
    k_stride,
    out_r_stride,
    out_k_stride,
    rscale_stride,
    HAS_OUT_LAYOUT: tl.constexpr,
    TILE: tl.constexpr,
):
    # One CTA processes a (r, t*tile) chunk
    # rows = [ grid.y, grid.y + r )
    # cols = [ grid.x * t * tile, (grid.x + 1) * t * tile )
    gridx = tl.program_id(0)
    gridy = tl.program_id(1)
    n_gridx = tl.num_programs(1)

    base += gridy * n_gridx + gridx
    rscale_ptr += gridy * rscale_stride

    for row in range(gridy, min(gridy + r, R)):
        d = tl.load(base)
        rscale = tl.load(rscale_ptr)
        base += gridx
        rscale_ptr += rscale_stride
        row_offset = row * r_stride
        cols = gridx * t * TILE + tl.arange(0, TILE)
        for _ in range(0, t):
            cols_offset = cols * k_stride
            x = tl.load(inp + row_offset + cols_offset, mask=cols < K, other=0)
            x += d
            x /= rscale
            if HAS_OUT_LAYOUT:
                cols_offset = cols * out_k_stride
                row_offset = row * out_r_stride
            tl.store(out + row_offset + cols_offset, x, mask=cols < K)
            cols += TILE


GRID_Y_LIMIT = 255


def normed_cumsum(inp, dim=-1):
    logger.debug("GEMS_ENFLAME_GCU300 NORMED_CUMSUM")
    assert inp.dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64)
    dim = dim % inp.ndim
    N = inp.numel()
    K = inp.size(dim)
    # inp = inp.contiguous()
    # First and last dims are easier to handle, but transpose the middle dim to the last
    ranked_dims = sorted(range(inp.ndim), key=lambda i: inp.stride(i), reverse=True)
    is_mid_dim = dim not in (ranked_dims[0], ranked_dims[-1])
    if is_mid_dim:
        inp = inp.transpose(dim, -1).contiguous()
        dim = -1
    out = torch.empty_like(inp)
    with torch_device_fn.device(inp.device.index):
        # Pass one, scan a (batch, n_tiles * TILE) sized block within each cta
        num_sms = get_device_properties(device).multi_processor_count
        TILE = 2048
        # Each row is split into n_chunks of chunks where each chunk is compised of
        # n_tiles of tiles. Different chunks are assigned to different ctas.
        n_rows = N // K
        n_chunks = min(triton.cdiv(num_sms, n_rows), triton.cdiv(K, TILE))
        n_tiles = triton.cdiv(triton.cdiv(K, TILE), n_chunks)
        k_stride = inp.stride(dim)
        r_stride = inp.size(dim) if k_stride == 1 else 1
        if n_rows > GRID_Y_LIMIT:
            batch = triton.cdiv(n_rows, GRID_Y_LIMIT)
            n_batch = triton.cdiv(n_rows, batch)
        else:
            batch = 1
            n_batch = n_rows

        grid = (n_chunks, n_batch)
        if n_chunks == 1:
            block_cumsum_kernel[grid](
                inp,
                out,
                0,
                batch,
                n_tiles,
                n_rows,
                K,
                r_stride,
                k_stride,
                r_stride,
                k_stride,
                OUTPUT_SUMS=False,
                NORMALIZE=True,
                HAS_OUT_LAYOUT=False,
                TILE=TILE,
            )
            return out

        if inp.dtype != torch.float64:
            acc_dtype = torch.float32
        sums = torch.empty((n_rows, n_chunks), dtype=acc_dtype, device=device)
        cumsums = torch.empty_like(sums)
        block_cumsum_kernel[grid](
            inp,
            out,
            sums,
            batch,
            n_tiles,
            n_rows,
            K,
            r_stride,
            k_stride,
            r_stride,
            k_stride,
            OUTPUT_SUMS=True,
            NORMALIZE=False,
            HAS_OUT_LAYOUT=False,
            TILE=TILE,
        )
        # Pass two, scan partial cumsums
        block_cumsum_kernel[(1, n_batch)](
            sums,
            cumsums,
            0,
            batch,
            1,
            n_rows,
            n_chunks,
            n_chunks,
            1,
            n_chunks,
            1,
            OUTPUT_SUMS=False,
            NORMALIZE=False,
            HAS_OUT_LAYOUT=True,
            TILE=TILE,
        )
        # print(sums)
        rscale = cumsums[..., -1]
        block_update_kernel[grid](
            out,
            cumsums - sums,
            rscale,
            out,
            batch,
            n_tiles,
            n_rows,
            K,
            r_stride,
            k_stride,
            r_stride,
            k_stride,
            n_chunks,
            HAS_OUT_LAYOUT=False,
            TILE=TILE,
        )
        return out
