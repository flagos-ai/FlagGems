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

import functools
import logging
import math

import torch
import triton
import triton.language as tl

from flag_gems.ops.argmax import argmax as _generic_argmax
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils.argmax_utils import argmax_global_strided as _argmax_global_strided
from flag_gems.utils.argmax_utils import argmax_pair as _argmax_pair
from flag_gems.utils.argmax_utils import argmax_reduce as _argmax_reduce
from flag_gems.utils.limits import get_dtype_min

logger = logging.getLogger(__name__)

_SUPPORTED_DTYPES = (
    torch.uint8,
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
    torch.float16,
    torch.bfloat16,
    torch.float32,
    torch.float64,
)
_PPU_SM_FALLBACK = 64
_PPU_TARGET_CTAS_PER_SM = 16
_PPU_MAX_STRIDED_SPLITS = 8192
_PPU_MAX_ELEMENTS_PER_SPLIT = 1 << 17
_STRIDED_BLOCK = 1024
_DENSE_STRIDED_BLOCK = 2048
_DENSE_STRIDED_BLOCK_SIZE = 1 << 27


@functools.lru_cache(maxsize=8)
def _cached_num_sms(device_index):
    try:
        props = torch_device_fn.get_device_properties(device_index)
        return max(1, int(props.multi_processor_count))
    except Exception:
        return _PPU_SM_FALLBACK


def _num_sms(device):
    return _cached_num_sms(device.index if device.index is not None else 0)


def _global_strided_config(inp):
    size = inp.numel()
    block = (
        _DENSE_STRIDED_BLOCK
        if inp.is_contiguous() and size >= _DENSE_STRIDED_BLOCK_SIZE
        else _STRIDED_BLOCK
    )
    target_splits = max(
        _PPU_TARGET_CTAS_PER_SM * _num_sms(inp.device),
        triton.cdiv(size, _PPU_MAX_ELEMENTS_PER_SPLIT),
    )
    return min(_PPU_MAX_STRIDED_SPLITS, target_splits), block


@libentry()
@triton.jit
def _argmax_row_kernel(inp, out, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    native_dtype: tl.constexpr = inp.dtype.element_ty
    value_dtype: tl.constexpr = native_dtype
    native_minimum = get_dtype_min(native_dtype)
    if value_dtype == tl.float16 or value_dtype == tl.bfloat16:
        value_dtype = tl.float32
    if (
        value_dtype == tl.int1
        or value_dtype == tl.uint8
        or value_dtype == tl.int8
        or value_dtype == tl.int16
    ):
        value_dtype = tl.int32
    sentinel: tl.constexpr = 0x7FFFFFFF
    best_value = tl.full((), native_minimum, native_dtype).to(value_dtype)
    best_index = tl.full((), sentinel, tl.int32)
    base = row.to(tl.int64) * N

    for start in tl.range(0, N, BLOCK):
        col = start + lane
        mask = col < N
        values = tl.load(inp + base + col, mask=mask, other=native_minimum).to(
            value_dtype
        )
        indices = tl.where(mask, col, sentinel)
        tile_value, tile_index = tl.reduce((values, indices), 0, _argmax_pair)
        best_value, best_index = _argmax_pair(
            best_value, best_index, tile_value, tile_index
        )

    tl.store(out + row, best_index)


@libentry()
@triton.jit
def _argmax_block_kernel(
    inp,
    out,
    M,
    N,
    INNER,
    STRIDE_OUTER,
    STRIDE_REDUCE,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    rows = tl.program_id(0).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
    row_mask = rows < M
    outer = rows // INNER
    inner = rows % INNER
    base = inp + outer * STRIDE_OUTER + inner

    native_dtype: tl.constexpr = inp.dtype.element_ty
    value_dtype: tl.constexpr = native_dtype
    native_minimum = get_dtype_min(native_dtype)
    if value_dtype == tl.float16 or value_dtype == tl.bfloat16:
        value_dtype = tl.float32
    if (
        value_dtype == tl.int1
        or value_dtype == tl.uint8
        or value_dtype == tl.int8
        or value_dtype == tl.int16
    ):
        value_dtype = tl.int32
    sentinel: tl.constexpr = 0x7FFFFFFF
    best_values = tl.full([BLOCK_M], native_minimum, native_dtype).to(value_dtype)
    best_indices = tl.full([BLOCK_M], sentinel, tl.int32)

    for start in tl.range(0, N, BLOCK_N):
        n_offset = start + tl.arange(0, BLOCK_N)
        mask = row_mask[:, None] & (n_offset[None, :] < N)
        pointers = base[:, None] + n_offset[None, :].to(tl.int64) * STRIDE_REDUCE
        values = tl.load(pointers, mask=mask, other=native_minimum).to(value_dtype)
        indices = tl.where(mask, n_offset[None, :], sentinel)
        tile_values, tile_indices = _argmax_reduce(values, indices, 1)
        best_values, best_indices = _argmax_pair(
            best_values, best_indices, tile_values, tile_indices
        )

    tl.store(out + rows, best_indices, row_mask)


@libentry()
@triton.jit
def _argmax_axis_strided_kernel(
    inp,
    out,
    OUT_SIZE,
    N,
    OUT_SHAPE: tl.constexpr,
    OUT_STRIDES: tl.constexpr,
    REDUCE_STRIDE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    INDEX64: tl.constexpr,
):
    rows = tl.program_id(0).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
    row_mask = rows < OUT_SIZE
    remaining = rows
    base = tl.zeros([BLOCK_M], tl.int64)
    for axis in tl.static_range(len(OUT_SHAPE) - 1, -1, -1):
        coordinate = remaining % OUT_SHAPE[axis]
        remaining = remaining // OUT_SHAPE[axis]
        base += coordinate * OUT_STRIDES[axis]

    native_dtype: tl.constexpr = inp.dtype.element_ty
    value_dtype: tl.constexpr = native_dtype
    native_minimum = get_dtype_min(native_dtype)
    if value_dtype == tl.float16 or value_dtype == tl.bfloat16:
        value_dtype = tl.float32
    if (
        value_dtype == tl.int1
        or value_dtype == tl.uint8
        or value_dtype == tl.int8
        or value_dtype == tl.int16
    ):
        value_dtype = tl.int32
    index_dtype: tl.constexpr = tl.int64 if INDEX64 else tl.int32
    sentinel: tl.constexpr = 0x7FFFFFFFFFFFFFFF if INDEX64 else 0x7FFFFFFF
    best_values = tl.full([BLOCK_M], native_minimum, native_dtype).to(value_dtype)
    best_indices = tl.full([BLOCK_M], sentinel, index_dtype)

    for start in tl.range(0, N, BLOCK_N):
        n_offset = start + tl.arange(0, BLOCK_N)
        mask = row_mask[:, None] & (n_offset[None, :] < N)
        pointers = base[:, None] + n_offset[None, :].to(tl.int64) * REDUCE_STRIDE
        values = tl.load(pointers + inp, mask=mask, other=native_minimum).to(
            value_dtype
        )
        indices = tl.where(mask, n_offset[None, :], sentinel).to(index_dtype)
        tile_values, tile_indices = _argmax_reduce(values, indices, 1)
        best_values, best_indices = _argmax_pair(
            best_values, best_indices, tile_values, tile_indices
        )

    tl.store(out + rows, best_indices, row_mask)


def _argmax_axis_strided(inp, dim, out):
    out_axes = [axis for axis in range(inp.ndim) if axis != dim]
    out_shape = tuple(inp.shape[axis] for axis in out_axes)
    out_strides = tuple(inp.stride(axis) for axis in out_axes)
    out_size = out.numel()
    n = inp.shape[dim]
    reduce_stride = inp.stride(dim)
    block_m = max(1, min(16, triton.next_power_of_2(out_size)))
    max_block_n = 128 if reduce_stride in (0, 1) else 512
    block_n = min(max_block_n, triton.next_power_of_2(n))
    index64 = n > 0x7FFFFFFF

    with torch_device_fn.device(inp.device):
        _argmax_axis_strided_kernel[(triton.cdiv(out_size, block_m),)](
            inp,
            out,
            out_size,
            n,
            out_shape,
            out_strides,
            reduce_stride,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            INDEX64=index64,
            num_warps=8 if block_n >= 128 else 4,
        )


def _output_shape(inp, dim, keepdim):
    if dim is None:
        return [1] * inp.ndim if keepdim else []
    shape = list(inp.shape)
    if keepdim:
        shape[dim] = 1
    else:
        del shape[dim]
    return shape


def argmax(inp, dim=None, keepdim=False, *, dtype=None):
    logger.debug("GEMS_THEAD ARGMAX")
    ndim = inp.ndim

    if inp.dtype == torch.bool:
        raise RuntimeError("argmax(): does not support bool input")
    if inp.dtype.is_complex:
        raise RuntimeError("argmax(): does not support complex input")

    if dim is not None:
        original_dim = dim
        if ndim == 0:
            if original_dim not in (0, -1):
                raise IndexError(
                    "Dimension out of range (expected to be in range of [-1, 0], "
                    f"but got {original_dim})"
                )
            return torch.zeros([], dtype=torch.int64, device=inp.device)
        if original_dim < -ndim or original_dim >= ndim:
            raise IndexError(
                f"Dimension out of range (expected to be in range of "
                f"[{-ndim}, {ndim - 1}], but got {original_dim})"
            )
        dim %= ndim

    if dim is None:
        if inp.numel() == 0:
            raise IndexError(
                "argmax(): Expected reduction dim to be specified for "
                "input.numel() == 0."
            )
        n = inp.numel()
    else:
        n = inp.shape[dim]
        if n == 0:
            raise IndexError(
                f"argmax(): Expected reduction dim {dim} to have non-zero size."
            )

    out_shape = _output_shape(inp, dim, keepdim)
    if inp.numel() == 0:
        return torch.empty(out_shape, dtype=torch.int64, device=inp.device)
    if n == 1:
        return torch.zeros(out_shape, dtype=torch.int64, device=inp.device)
    if inp.dtype not in _SUPPORTED_DTYPES:
        return _generic_argmax(inp, dim=dim, keepdim=keepdim, dtype=dtype)

    if dim is None:
        out = torch.empty(out_shape, dtype=torch.int64, device=inp.device)
        target_splits, block = _global_strided_config(inp)
        _argmax_global_strided(inp, out, target_splits=target_splits, block=block)
        return out

    if ndim == 1 and n > 0x7FFFFFFF:
        out = torch.empty(out_shape, dtype=torch.int64, device=inp.device)
        target_splits, block = _global_strided_config(inp)
        _argmax_global_strided(inp, out, target_splits=target_splits, block=block)
        return out

    if not inp.is_contiguous() or n > 0x7FFFFFFF:
        out = torch.empty(out_shape, dtype=torch.int64, device=inp.device)
        _argmax_axis_strided(inp, dim, out)
        return out

    m = math.prod(inp.shape[:dim]) if dim else 1
    k = math.prod(inp.shape[dim + 1 :]) if dim + 1 < ndim else 1

    out = torch.empty(out_shape, dtype=torch.int64, device=inp.device)
    with torch_device_fn.device(inp.device):
        if k == 1:
            block = min(8192, triton.next_power_of_2(n))
            _argmax_row_kernel[(m,)](
                inp,
                out,
                n,
                BLOCK=block,
                num_warps=8 if block >= 4096 else 4,
            )
        else:
            rows = m * k
            block_m = 16 if k <= 128 else 32
            block_n = min(256, triton.next_power_of_2(n))
            _argmax_block_kernel[(triton.cdiv(rows, block_m),)](
                inp,
                out,
                rows,
                n,
                k,
                n * k,
                k,
                BLOCK_M=block_m,
                BLOCK_N=block_n,
                num_warps=4,
            )
    return out


__all__ = ["argmax"]
