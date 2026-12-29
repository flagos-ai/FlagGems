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
from functools import lru_cache

import torch
import triton
import triton.language as tl

from flag_gems import runtime
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils.argmax_utils import (
    argmax_chunk_kernel,
    argmax_column_finalize_kernel,
    argmax_column_kernel,
    argmax_global_strided,
    argmax_pair,
    argmax_row_finalize_kernel,
    argmax_row_kernel,
    argmax_validate_dim,
    argmax_zero_kernel,
)
from flag_gems.utils.limits import get_dtype_max, get_dtype_min

logger = logging.getLogger(__name__)


@lru_cache(maxsize=16)
def _is_c588(device):
    return "C588" in torch_device_fn.get_device_name(device)


@triton.jit
def _ordered_fp32_key(value):
    bits = value.to(tl.uint32, bitcast=True)
    magnitude = bits & 0x7FFFFFFF
    # Both argmax and argmin consider both zeros equal and return the first NaN.
    bits = tl.where(magnitude == 0, 0, bits)
    ordered = tl.where((bits & 0x80000000) != 0, ~bits, bits ^ 0x80000000)
    return tl.where(magnitude > 0x7F800000, 0xFFFFFFFF, ordered).to(tl.uint32)


@libentry()
@triton.jit
def _wide_argmax_tiles(
    input_ptr,
    scratch_ptr,
    width,
    tiles,
    rows,
    BLOCK: tl.constexpr,
    MINIMUM: tl.constexpr,
):
    tile = tl.program_id(0)
    row = tl.program_id(1)
    col = tile * BLOCK + tl.arange(0, BLOCK)
    value = tl.load(input_ptr + row * width + col, col < width, other=0).to(tl.float32)
    if MINIMUM:
        value = -value
    key = tl.where(col < width, _ordered_fp32_key(value), 0)
    largest, first = tl.max(
        key, 0, return_indices=True, return_indices_tie_break_left=True
    )
    tl.store(scratch_ptr.to(tl.pointer_type(tl.uint32)) + row * tiles + tile, largest)
    tl.store(scratch_ptr + (row + rows) * tiles + tile, tile * BLOCK + first)


@libentry()
@triton.jit
def _wide_argmax_finish(
    scratch_ptr,
    output_ptr,
    tiles,
    rows,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    tile = tl.arange(0, BLOCK)
    key = tl.load(
        scratch_ptr.to(tl.pointer_type(tl.uint32)) + row * tiles + tile,
        tile < tiles,
        other=0,
    )
    winner = tl.argmax(key, 0, tie_break_left=True)
    index = tl.load(scratch_ptr + (row + rows) * tiles + winner)
    tl.store(output_ptr + row, index.to(tl.int64))


def _wide_argmax(inp, keepdim, *, minimum=False):
    block = 2048
    width = inp.shape[-1]
    rows = inp.numel() // width
    tiles = triton.cdiv(width, block)
    scratch = torch.empty((2 * rows, tiles), dtype=torch.int32, device=inp.device)
    shape = (*inp.shape[:-1], 1) if keepdim else inp.shape[:-1]
    out = torch.empty(shape, dtype=torch.int64, device=inp.device)
    with torch_device_fn.device(inp.device):
        _wide_argmax_tiles[(tiles, rows)](
            inp, scratch, width, tiles, rows, block, minimum, num_warps=4
        )
        _wide_argmax_finish[(rows,)](
            scratch, out, tiles, rows, triton.next_power_of_2(tiles), num_warps=4
        )
    return out


@libentry()
@triton.heuristics(runtime.get_heuristic_config("argmax_non_inner"))
@triton.jit
def argmax_small_non_inner_kernel(
    inp,
    out,
    M,
    N,
    K,
    TILE_K: tl.constexpr,
    TILE_N: tl.constexpr,
    ONE_TILE_PER_CTA: tl.constexpr,
):
    # The wide column kernel has more launches for these tiles. A pair reduction
    # keeps the shared small-column path while preserving first-NaN semantics.
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)
    k_offset = pid_k * TILE_K + tl.arange(0, TILE_K)
    k_mask = k_offset < K
    value_dtype: tl.constexpr = inp.dtype.element_ty
    if value_dtype == tl.float16 or value_dtype == tl.bfloat16:
        value_dtype = tl.float32
    minimum = get_dtype_min(value_dtype)
    index_max = get_dtype_max(tl.int32)

    if ONE_TILE_PER_CTA:
        n_offset = tl.arange(0, TILE_N)
        mask = (n_offset[:, None] < N) & k_mask[None, :]
        values = tl.load(
            inp + pid_m * N * K + n_offset[:, None] * K + k_offset[None, :],
            mask,
            other=minimum,
        ).to(value_dtype)
        indices = tl.broadcast_to(
            tl.where(n_offset[:, None] < N, n_offset[:, None], index_max),
            (TILE_N, TILE_K),
        ).to(tl.int32)
        _, local_index = tl.reduce((values, indices), 0, argmax_pair)
        tl.store(out + pid_m * K + k_offset, local_index, mask=k_mask)
    else:
        max_values = tl.full((TILE_K,), minimum, value_dtype)
        max_indices = tl.full((TILE_K,), index_max, tl.int32)
        for start_n in range(0, N, TILE_N):
            n_offset = start_n + tl.arange(0, TILE_N)
            mask = (n_offset[:, None] < N) & k_mask[None, :]
            values = tl.load(
                inp + pid_m * N * K + n_offset[:, None] * K + k_offset[None, :],
                mask,
                other=minimum,
            ).to(value_dtype)
            indices = tl.broadcast_to(
                tl.where(n_offset[:, None] < N, n_offset[:, None], index_max),
                (TILE_N, TILE_K),
            ).to(tl.int32)
            tile_value, tile_index = tl.reduce((values, indices), 0, argmax_pair)
            max_values, max_indices = argmax_pair(
                max_values, max_indices, tile_value, tile_index
            )
        tl.store(out + pid_m * K + k_offset, max_indices, mask=k_mask)


@libentry()
@triton.jit
def argmax_contiguous_copy_kernel(
    inp,
    out,
    size,
    SHAPE: tl.constexpr,
    STRIDES: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Materialize strided views without a host-side PyTorch compute operation.
    pid = tl.program_id(0).to(tl.int64)
    offsets = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    remaining = offsets
    physical = tl.zeros((BLOCK,), tl.int64)
    for axis in tl.static_range(len(SHAPE) - 1, -1, -1):
        coord = remaining % SHAPE[axis]
        remaining = remaining // SHAPE[axis]
        physical += coord * STRIDES[axis]
    mask = offsets < size
    tl.store(out + offsets, tl.load(inp + physical, mask), mask)


def argmax_make_contiguous(inp):
    out = torch.empty_like(inp, memory_format=torch.contiguous_format)
    size = inp.numel()
    if size == 0:
        return out
    block = min(4096, triton.next_power_of_2(size))
    with torch_device_fn.device(inp.device):
        argmax_contiguous_copy_kernel[(triton.cdiv(size, block),)](
            inp,
            out,
            size,
            tuple(inp.shape),
            tuple(inp.stride()),
            block,
            num_warps=4,
        )
    return out


def argmax_rows(inp, out, rows, n, k, stride_m, stride_n, stride_k):
    """rows = M*K; offset(row) = (row//K)*stride_m+(row%K)*stride_k."""
    # Large one-CTA rows spill on MetaX; split them through the chunk path.
    if n <= 32768:
        block = triton.next_power_of_2(n)
        block_rows = 16 if n <= 32 else (4 if n <= 1024 else 1)
        # MetaX C550 has 64-thread warps and a 512-thread CTA limit.
        warps = 4 if n <= 8192 else 8
        argmax_row_kernel[(triton.cdiv(rows, block_rows),)](
            inp,
            out,
            rows,
            n,
            k,
            stride_m,
            stride_n,
            stride_k,
            block,
            block_rows,
            num_warps=warps,
        )
        return
    num_sms = torch_device_fn.get_device_properties(inp.device).multi_processor_count
    chunk_warps = 4
    if rows == 1 and n > 2097152:
        half = inp.dtype in (torch.float16, torch.bfloat16)
        block = 4096 if half else 8192
        chunk_warps = 4 if half else 8
        splits = min(triton.cdiv(n, block), 16384, 128 * num_sms)
    # Treat a nearly complete CTA wave as full across Hopper SM-count variants.
    elif 32 * rows < 31 * num_sms:
        block = 1024 if n <= 131072 and rows <= 4 else (4096 if n <= 2097152 else 2048)
        splits = min(
            triton.cdiv(n, block),
            max(1, triton.cdiv(512 if rows <= 32 else 8 * num_sms, rows)),
        )
        if n >= 67108864:
            splits = min(2048, 16 * num_sms)
    else:
        block = 2048
        waves = 8 if 8 * rows < 9 * num_sms else (24 if rows >= 3 * num_sms else 16)
        splits = min(
            16,
            triton.cdiv(n, 8192),
            max(triton.cdiv(n, 65536), triton.cdiv(waves * num_sms, rows)),
        )
    chunk = triton.cdiv(n, block * splits) * block
    splits = triton.cdiv(n, chunk)
    if splits == 1:
        argmax_chunk_kernel[(rows, 1)](
            inp,
            out,
            out,
            n,
            k,
            stride_m,
            stride_n,
            stride_k,
            block,
            splits,
            chunk,
            num_warps=chunk_warps,
        )
    else:
        dtype = (
            torch.float32 if inp.dtype in (torch.float16, torch.bfloat16) else inp.dtype
        )
        values = torch.empty((rows, splits), device=inp.device, dtype=dtype)
        index_dtype = torch.int64 if n > 2147483647 else torch.int32
        indices = torch.empty((rows, splits), device=inp.device, dtype=index_dtype)
        argmax_chunk_kernel[(rows, splits)](
            inp,
            values,
            indices,
            n,
            k,
            stride_m,
            stride_n,
            stride_k,
            block,
            splits,
            chunk,
            num_warps=chunk_warps,
        )
        finish_rows = 1 if rows == 1 else 4
        argmax_row_finalize_kernel[(triton.cdiv(rows, finish_rows),)](
            values,
            indices,
            out,
            rows,
            splits,
            triton.next_power_of_2(splits),
            finish_rows,
            num_warps=8 if rows == 1 and splits > 4096 else 4,
        )


def _argmax_global_strided_config(inp):
    size = inp.numel()
    block = min(4096, triton.next_power_of_2(size))
    return min(4096, triton.cdiv(size, block)), block


def argmax(inp, dim=None, keepdim=False, *, dtype=None):
    logger.debug("GEMS_METAX ARGMAX")
    if (
        dtype is None
        and inp.ndim >= 2
        and 128000 <= inp.shape[-1] <= 262144
        and 1 <= inp.numel() // inp.shape[-1] <= 32
        and dim in (-1, inp.ndim - 1)
        and inp.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and inp.is_contiguous()
        and inp.is_cuda
        and _is_c588(inp.device.index)
    ):
        return _wide_argmax(inp, keepdim)
    dim = argmax_validate_dim(inp, dim)
    if inp.ndim == 0:
        out = torch.empty((), dtype=torch.int64, device=inp.device)
        with torch_device_fn.device(inp.device):
            argmax_zero_kernel[(1,)](out, 1, 512, num_warps=4)
        return out
    if dim is not None and inp.shape[dim] == 1:
        out_shape = list(inp.shape)
        if keepdim:
            out_shape[dim] = 1
        else:
            del out_shape[dim]
        out = torch.empty(out_shape, dtype=torch.int64, device=inp.device)
        if out.numel() == 0:
            return out
        with torch_device_fn.device(inp.device):
            argmax_zero_kernel[(triton.cdiv(out.numel(), 512),)](
                out, out.numel(), 512, num_warps=4
            )
        return out
    if dim is None:
        n = inp.numel()
        out_shape = [1] * inp.ndim if keepdim else []
        m, k, stride_m, stride_n, stride_k = 1, 1, n, 1, 1
        inner = True
    else:
        n = inp.shape[dim]
        out_shape = list(inp.shape)
        if keepdim:
            out_shape[dim] = 1
        else:
            del out_shape[dim]
        m = math.prod(inp.shape[:dim])
        k = math.prod(inp.shape[dim + 1 :])
        stride_m, stride_n, stride_k = n * k, k, 1
        inner = k == 1
        if not inp.is_contiguous():
            # Collapse only adjacent output axes that share one linear stride.
            # Their logical order is retained, including broadcast and slice views.
            groups = []
            for axis in reversed(range(inp.ndim)):
                if axis == dim or inp.shape[axis] == 1:
                    continue
                size, stride = inp.shape[axis], inp.stride(axis)
                if groups and stride == groups[-1][0] * groups[-1][1]:
                    groups[-1] = (size * groups[-1][0], groups[-1][1])
                else:
                    groups.append((size, stride))
            groups.reverse()
            stride_n = inp.stride(dim)
            if len(groups) <= 1:
                size, stride = groups[0] if groups else (1, 1)
                if stride_n <= stride or stride == 0:
                    m, k, stride_m, stride_k = size, 1, stride, 1
                    inner = True
                else:
                    m, k, stride_m, stride_k = 1, size, 0, stride
                    inner = False
            elif len(groups) == 2:
                (m, stride_m), (k, stride_k) = groups
                inner = stride_n <= stride_k
            else:
                inp = argmax_make_contiguous(inp)
                stride_m, stride_n, stride_k = n * k, k, 1

    out = torch.empty(out_shape, dtype=torch.int64, device=inp.device)
    if out.numel() == 0:
        return out
    with torch_device_fn.device(inp.device):
        if n == 1 or stride_n == 0:
            argmax_zero_kernel[(triton.cdiv(out.numel(), 512),)](
                out, out.numel(), 512, num_warps=4
            )
        elif dim is None and not inp.is_contiguous():
            # The strided global implementation preserves logical flatten indices.
            target_splits, block = _argmax_global_strided_config(inp)
            argmax_global_strided(
                inp,
                out,
                target_splits=target_splits,
                block=block,
                max_grid=4096,
            )
        elif inp.is_contiguous() and k > 1 and n <= 256 and inp.numel() <= 2_000_000:
            grid = lambda meta: (m, triton.cdiv(k, meta["TILE_K"]))
            argmax_small_non_inner_kernel[grid](inp, out, m, n, k)
        elif inner or (n > 65536 and k <= 4 and m * k < 16):
            # Few narrow columns share the stride-aware row path and its cheaper launches.
            argmax_rows(inp, out, m * k, n, k, stride_m, stride_n, stride_k)
        else:
            num_sms = torch_device_fn.get_device_properties(
                inp.device
            ).multi_processor_count
            split_cap = 512
            if k <= 4:
                tile_n = (
                    triton.next_power_of_2(n)
                    if m >= 128 and n <= 8192
                    else min(triton.next_power_of_2(n), 1024)
                )
                tile_k = triton.next_power_of_2(k)
            elif k >= 65536 and 32 < n <= 512:
                # Wide outputs already fill the GPU; stream N without partials.
                tile_n = 16
                tile_k = min(
                    256,
                    max(64, triton.next_power_of_2(triton.cdiv(m * k, 8 * num_sms))),
                )
                split_cap = 1
            elif n > 256 and k >= 256 and m * triton.cdiv(k, 128) >= 16 * num_sms:
                tile_n, tile_k, split_cap = 32, 128, 1
            elif n <= 256:
                tile_n = triton.next_power_of_2(n)
                tile_k = 16 if k < 1024 else 64
                if n <= 32 and k >= 65536:
                    tile_k = min(1024, max(64, 4096 // tile_n))
            elif m >= 64 and k <= 128:
                tile_n, tile_k = 512, min(triton.next_power_of_2(k), 64)
            else:
                tile_n = 256
                tile_k = 32 if m * triton.cdiv(k, 32) >= triton.cdiv(num_sms, 2) else 16
            # Looping large tiles increases live registers and reduces occupancy.
            column_ctas = m * triton.cdiv(k, tile_k)
            if tile_n * tile_k <= 8192:
                split_cap = min(split_cap, triton.cdiv(16 * num_sms, column_ctas))
            # Bound workspace and the final reduction for very long columns.
            chunk = triton.cdiv(n, tile_n * split_cap) * tile_n
            split = triton.cdiv(n, chunk)
            index64 = n > 0x7FFFFFFF
            max_offset = (m - 1) * stride_m + (n - 1) * stride_n + (k - 1) * stride_k
            offset64 = max_offset > 0x7FFFFFFF
            if split > 1:
                value_dtype = (
                    torch.float32
                    if inp.dtype in (torch.float16, torch.bfloat16)
                    else inp.dtype
                )
                values = torch.empty(
                    (m, split, k), dtype=value_dtype, device=inp.device
                )
                indices = torch.empty(
                    (m, split, k),
                    dtype=torch.int64 if index64 else torch.int32,
                    device=inp.device,
                )
            else:
                values = indices = out
            argmax_column_kernel[(m * triton.cdiv(k, tile_k) * split,)](
                inp,
                values,
                indices,
                out,
                m,
                n,
                k,
                tile_n,
                tile_k,
                split,
                stride_m,
                stride_n,
                stride_k,
                chunk,
                index64,
                offset64,
                num_warps=4,
            )
            if split > 1:
                final_tile_k = 32 if split <= 64 else min(16, triton.next_power_of_2(k))
                argmax_column_finalize_kernel[(m * triton.cdiv(k, final_tile_k),)](
                    values,
                    indices,
                    out,
                    m,
                    k,
                    split,
                    triton.next_power_of_2(split),
                    final_tile_k,
                    index64,
                    num_warps=4,
                )
    return out
