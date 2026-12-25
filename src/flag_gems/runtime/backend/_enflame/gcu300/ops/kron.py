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

from ..utils.config_utils import MAX_GRID_DIM

logger = logging.getLogger(__name__)


def prepare_tensor_for_kron(tensor_a, tensor_b):
    a_shape = list(tensor_a.shape)
    b_shape = list(tensor_b.shape)

    if tensor_a.numel() == 0 or tensor_b.numel() == 0:
        if not a_shape:
            a_shape = [0]
        if not b_shape:
            b_shape = [0]

        if len(a_shape) > len(b_shape):
            b_shape = [1] * (len(a_shape) - len(b_shape)) + b_shape
        elif len(b_shape) > len(a_shape):
            a_shape = [1] * (len(b_shape) - len(a_shape)) + a_shape

        out_shape = tuple(a * b for a, b in zip(a_shape, b_shape))
        return tensor_a.reshape(*a_shape), tensor_b.reshape(*b_shape), out_shape

    if len(a_shape) < 2:
        a_shape = [1] * (2 - len(a_shape)) + a_shape
    if len(b_shape) < 2:
        b_shape = [1] * (2 - len(b_shape)) + b_shape

    if len(a_shape) > len(b_shape):
        b_shape = [1] * (len(a_shape) - len(b_shape)) + b_shape
    elif len(b_shape) > len(a_shape):
        a_shape = [1] * (len(b_shape) - len(a_shape)) + a_shape

    out_shape = tuple(a * b for a, b in zip(a_shape, b_shape))
    return tensor_a.reshape(*a_shape), tensor_b.reshape(*b_shape), out_shape


def calculate_indices(batch_idx, shape_a, shape_b):
    a_batch_dims = shape_a[:-2] or (1,)
    b_batch_dims = shape_b[:-2] or (1,)
    out_batch_dims = tuple(a * b for a, b in zip(a_batch_dims, b_batch_dims))

    out_indices = []
    remaining = batch_idx
    for dim_size in out_batch_dims[::-1]:
        out_indices.insert(0, remaining % dim_size)
        remaining //= dim_size

    a_idx = b_idx = 0
    for out_idx, (a_dim, b_dim) in zip(out_indices, zip(a_batch_dims, b_batch_dims)):
        a_idx = a_idx * a_dim + (out_idx // b_dim)
        b_idx = b_idx * b_dim + (out_idx % b_dim)

    return a_idx, b_idx


@triton.autotune(configs=runtime.get_tuned_config("kron"), key=["M", "N"])
@triton.jit
def kron_stride_constant_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    map_ptr,
    batch_size: tl.int64,
    M: tl.int64,
    N: tl.int64,
    M1: tl.int64,
    M2: tl.int64,
    N1: tl.int64,
    N2: tl.int64,
    a_stride_0: tl.constexpr,
    a_stride_1: tl.constexpr,
    b_stride_0: tl.constexpr,
    b_stride_1: tl.constexpr,
    c_stride_0: tl.constexpr,
    c_stride_1: tl.constexpr,
    a_batch_stride: tl.constexpr,
    b_batch_stride: tl.constexpr,
    c_batch_stride: tl.int64,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    ENABLE_I64: tl.constexpr,
):
    pid_base = tl.program_id(0)
    num_programs = tl.num_programs(0)

    # block counts derived from the autotuned BLOCK_* (constexprs) — no need
    # to know the chosen config on the host.
    num_tiles_m = tl.cdiv(M, BLOCK_M)
    num_tiles_n = tl.cdiv(N, BLOCK_N)
    num_blocks_per_batch = num_tiles_m * num_tiles_n
    total_tiles = batch_size * num_blocks_per_batch

    # grid-stride-loop over the flattened (batch, tile_m, tile_n) space so the
    # launch grid.x can be capped well below gcu300's 65535 limit regardless
    # of how large batch_size * cdiv(M,BM) * cdiv(N,BN) grows.
    for pid in range(pid_base, total_tiles, num_programs):
        batch_id = pid // num_blocks_per_batch
        local_pid = pid % num_blocks_per_batch
        block_m = local_pid // num_tiles_n
        block_n = local_pid % num_tiles_n

        offs_m = block_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = block_n * BLOCK_N + tl.arange(0, BLOCK_N)

        mask = (offs_m[:, None] < M) & (offs_n[None, :] < N) & (batch_id < batch_size)

        offset = batch_id * 2
        is_valid = batch_id < batch_size
        a_batch_idx = tl.load(map_ptr + offset, mask=is_valid)
        b_batch_idx = tl.load(map_ptr + offset + 1, mask=is_valid)

        a_row = offs_m[:, None] // M2
        a_col = offs_n[None, :] // N2
        b_row = offs_m[:, None] % M2
        b_col = offs_n[None, :] % N2

        a_idx = a_batch_idx * a_batch_stride + a_row * a_stride_0 + a_col * a_stride_1
        b_idx = b_batch_idx * b_batch_stride + b_row * b_stride_0 + b_col * b_stride_1

        a = tl.load(a_ptr + a_idx, mask=mask)
        b = tl.load(b_ptr + b_idx, mask=mask)
        c = a * b

        c_idx = (
            batch_id * c_batch_stride
            + offs_m[:, None] * c_stride_0
            + offs_n[None, :] * c_stride_1
        )
        tl.store(c_ptr + c_idx, c, mask=mask)


@triton.autotune(configs=runtime.get_tuned_config("kron"), key=["M", "N"])
@triton.jit
def kron_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    map_ptr,
    batch_size: tl.int32,
    M: tl.int32,
    N: tl.int32,
    M1: tl.int32,
    M2: tl.int32,
    N1: tl.int32,
    N2: tl.int32,
    a_stride_0: tl.int32,
    a_stride_1: tl.int32,
    b_stride_0: tl.int32,
    b_stride_1: tl.int32,
    c_stride_0: tl.int32,
    c_stride_1: tl.int32,
    a_batch_stride: tl.int32,
    b_batch_stride: tl.int32,
    c_batch_stride: tl.int64,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    ENABLE_I64: tl.constexpr,
):
    pid_base = tl.program_id(0)
    num_programs = tl.num_programs(0)

    # block counts derived from the autotuned BLOCK_* (constexprs) — no need
    # to know the chosen config on the host.
    num_tiles_m = tl.cdiv(M, BLOCK_M)
    num_tiles_n = tl.cdiv(N, BLOCK_N)
    num_blocks_per_batch = num_tiles_m * num_tiles_n
    total_tiles = batch_size * num_blocks_per_batch

    # grid-stride-loop over the flattened (batch, tile_m, tile_n) space so the
    # launch grid.x can be capped well below gcu300's 65535 limit regardless
    # of how large batch_size * cdiv(M,BM) * cdiv(N,BN) grows.
    for pid in range(pid_base, total_tiles, num_programs):
        batch_id = pid // num_blocks_per_batch
        local_pid = pid % num_blocks_per_batch
        block_m = local_pid // num_tiles_n
        block_n = local_pid % num_tiles_n

        offs_m = block_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = block_n * BLOCK_N + tl.arange(0, BLOCK_N)

        mask = (offs_m[:, None] < M) & (offs_n[None, :] < N) & (batch_id < batch_size)

        offset = batch_id * 2
        is_valid = batch_id < batch_size
        a_batch_idx = tl.load(map_ptr + offset, mask=is_valid)
        b_batch_idx = tl.load(map_ptr + offset + 1, mask=is_valid)

        a_row = offs_m[:, None] // M2
        a_col = offs_n[None, :] // N2
        b_row = offs_m[:, None] % M2
        b_col = offs_n[None, :] % N2

        a_idx = a_batch_idx * a_batch_stride + a_row * a_stride_0 + a_col * a_stride_1
        b_idx = b_batch_idx * b_batch_stride + b_row * b_stride_0 + b_col * b_stride_1

        a = tl.load(a_ptr + a_idx, mask=mask)
        b = tl.load(b_ptr + b_idx, mask=mask)
        c = a * b

        c_idx = (
            batch_id * c_batch_stride
            + offs_m[:, None] * c_stride_0
            + offs_n[None, :] * c_stride_1
        )
        tl.store(c_ptr + c_idx, c, mask=mask)


def kron(A, B):
    logger.debug("GEMS_ENFLAME_GCU300 KRON")
    if A.dim() == 0 and B.dim() == 0:
        return A * B

    if A.numel() == 0 or B.numel() == 0:
        A_prepared, B_prepared, out_shape = prepare_tensor_for_kron(A, B)
        output_dtype = torch.promote_types(A.dtype, B.dtype)
        return torch.empty(out_shape, device=A.device, dtype=output_dtype)

    if A.dim() == 0:
        return A.unsqueeze(0) * B
    if B.dim() == 0:
        return A * B.unsqueeze(0)

    A_prepared, B_prepared, out_shape = prepare_tensor_for_kron(A, B)
    M1, N1 = A_prepared.shape[-2:]
    M2, N2 = B_prepared.shape[-2:]
    M, N = M1 * M2, N1 * N2

    batch_size = math.prod(out_shape[:-2]) if out_shape[:-2] else 1

    output_dtype = torch.promote_types(A.dtype, B.dtype)

    if output_dtype == torch.int64:
        output_dtype = torch.int32
    elif output_dtype == torch.uint64:
        output_dtype = torch.uint32

    C = torch.empty(out_shape, device=A.device, dtype=output_dtype)

    C_reshaped = C.view(-1, M, N)
    A_view = A_prepared.reshape(-1, M1, N1)
    B_view = B_prepared.reshape(-1, M2, N2)

    if not A_view.is_contiguous():
        A_view = A_view.contiguous()
    if not B_view.is_contiguous():
        B_view = B_view.contiguous()

    batch_indices = torch.empty(batch_size * 2, device=A.device, dtype=torch.int32)
    for i in range(batch_size):
        a_idx, b_idx = calculate_indices(i, A_prepared.shape, B_prepared.shape)
        batch_indices[i * 2] = a_idx
        batch_indices[i * 2 + 1] = b_idx

    a_batch_stride = M1 * N1
    b_batch_stride = M2 * N2
    c_batch_stride = M * N
    # Pass strides as python ints so Triton can widen c_batch_stride to int64
    # when M*N exceeds int32 (large kron shapes).
    a_batch_stride = int(a_batch_stride)
    b_batch_stride = int(b_batch_stride)
    c_batch_stride = int(c_batch_stride)
    FlagOfNotUseDMA = False
    FlagOfNotUseDMA |= torch.any(torch.tensor(A_view.stride()) <= 0)
    FlagOfNotUseDMA |= (
        lambda s: len(s) >= 2
        and not all(
            (max(a, b) % min(a, b) == 0 and a != b)
            for i, a in enumerate(s)
            for b in s[i + 1 :]
        )
    )([x for x in A_view.stride() if x != 0])
    FlagOfNotUseDMA |= torch.any(torch.tensor(B_view.stride()) <= 0)
    FlagOfNotUseDMA |= (
        lambda s: len(s) >= 2
        and not all(
            (max(a, b) % min(a, b) == 0 and a != b)
            for i, a in enumerate(s)
            for b in s[i + 1 :]
        )
    )([x for x in B_view.stride() if x != 0])
    FlagOfNotUseDMA |= torch.any(torch.tensor(C_reshaped.stride()) <= 0)
    FlagOfNotUseDMA |= (
        lambda s: len(s) >= 2
        and not all(
            (max(a, b) % min(a, b) == 0 and a != b)
            for i, a in enumerate(s)
            for b in s[i + 1 :]
        )
    )([x for x in C_reshaped.stride() if x != 0])
    with torch_device_fn.device(A.device):
        # The kernels virtualize the (batch, tile_m, tile_n) launch space with a
        # grid-stride-loop, so we only need a bounded number of CTAs to cover an
        # arbitrarily large total tile count.  Cap grid.x well under gcu300's
        # 65535 hardware limit (MAX_GRID_DIM = 128 is already very conservative).
        grid = lambda meta: (
            min(
                MAX_GRID_DIM,
                batch_size
                * triton.cdiv(M, meta["BLOCK_M"])
                * triton.cdiv(N, meta["BLOCK_N"]),
            ),
        )
        if FlagOfNotUseDMA:
            kron_stride_constant_kernel[grid](
                A_view,
                B_view,
                C_reshaped,
                batch_indices,
                batch_size,
                M,
                N,
                M1,
                M2,
                N1,
                N2,
                A_view.stride(1),
                A_view.stride(2),
                B_view.stride(1),
                B_view.stride(2),
                C_reshaped.stride(1),
                C_reshaped.stride(2),
                a_batch_stride,
                b_batch_stride,
                c_batch_stride,
                ENABLE_I64=True,
            )
        else:
            kron_kernel[grid](
                A_view,
                B_view,
                C_reshaped,
                batch_indices,
                batch_size,
                M,
                N,
                M1,
                M2,
                N1,
                N2,
                A_view.stride(1),
                A_view.stride(2),
                B_view.stride(1),
                B_view.stride(2),
                C_reshaped.stride(1),
                C_reshaped.stride(2),
                a_batch_stride,
                b_batch_stride,
                c_batch_stride,
                ENABLE_I64=True,
            )

    if A.dim() <= 1 and B.dim() <= 1:
        return C.reshape(-1)

    return C
