# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import math

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils.limits import get_dtype_max, get_dtype_min

_STRIDED_BLOCK = 1024
_MAX_STRIDED_GRID = 65535


def argmax_validate_dim(inp, dim):
    if dim is None:
        if inp.numel() == 0:
            raise IndexError(
                "argmax(): Expected reduction dim to be specified for input.numel() == 0."
            )
        return None

    ndim = inp.ndim
    if ndim == 0:
        if dim not in (0, -1):
            raise IndexError(
                "Dimension out of range (expected to be in range of [-1, 0], "
                f"but got {dim})"
            )
        return 0
    if dim < -ndim or dim >= ndim:
        raise IndexError(
            "Dimension out of range (expected to be in range of "
            f"[{-ndim}, {ndim - 1}], but got {dim})"
        )
    dim %= ndim
    if inp.shape[dim] == 0:
        raise IndexError(
            f"argmax(): Expected reduction dim {dim} to have non-zero size."
        )
    return dim


@triton.jit
def argmax_maximum_nan(a, b):
    return tl.maximum(a, b, tl.PropagateNan.ALL)


@triton.jit
def argmax_pair(a, ai, b, bi):
    replace = b > a
    tied = b == a
    if a.dtype.is_floating():
        replace = replace | ((b != b) & (a == a))
        tied = tied | ((b != b) & (a != a))
    replace = replace | (tied & (bi < ai))
    return tl.where(replace, b, a), tl.where(replace, bi, ai)


@triton.jit
def argmax_reduce(values, indices, AXIS: tl.constexpr):
    if values.dtype.is_floating():
        maximum = tl.reduce(values, AXIS, argmax_maximum_nan)
        expanded = tl.expand_dims(maximum, AXIS)
        equal = (values == expanded) | ((values != values) & (expanded != expanded))
    else:
        maximum = tl.max(values, AXIS)
        equal = values == tl.expand_dims(maximum, AXIS)
    index = tl.min(tl.where(equal, indices, get_dtype_max(indices.dtype)), AXIS)
    return maximum, index


@libentry()
@triton.jit
def argmax_row_kernel(
    inp,
    out,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    SM: tl.constexpr,
    SN: tl.constexpr,
    SK: tl.constexpr,
    B: tl.constexpr,
    R: tl.constexpr,
):
    pid = tl.program_id(0)
    if M > 0x7FFFFFFF - R:
        pid = pid.to(tl.int64)
    row = pid * R + tl.arange(0, R)
    if N > 0x7FFFFFFF - B:
        col = tl.arange(0, B).to(tl.int64)
    else:
        col = tl.arange(0, B)
    offset = (row // K).to(tl.int64) * SM + (row % K).to(tl.int64) * SK
    minimum = get_dtype_min(inp.dtype.element_ty)
    values = tl.load(
        inp + offset[:, None] + col[None, :].to(tl.int64) * SN,
        (row[:, None] < M) & (col[None, :] < N),
        other=minimum,
    )
    if values.dtype == tl.float16 or values.dtype == tl.bfloat16:
        values = values.to(tl.float32)
    index_dtype: tl.constexpr = tl.int64 if N > 0x7FFFFFFF else tl.int32
    index_max: tl.constexpr = 0x7FFFFFFFFFFFFFFF if N > 0x7FFFFFFF else 0x7FFFFFFF
    indices = tl.broadcast_to(tl.where(col < N, col, index_max)[None, :], (R, B)).to(
        index_dtype
    )
    # A joint reduction keeps large row tiles within the register budget.
    if B >= 32768:
        _, index = tl.reduce((values, indices), 1, argmax_pair)
    else:
        _, index = argmax_reduce(values, indices, 1)
    tl.store(out + row, index, row < M)


@libentry()
@triton.jit
def argmax_chunk_kernel(
    inp,
    values_ptr,
    indices_ptr,
    N: tl.constexpr,
    K: tl.constexpr,
    SM: tl.constexpr,
    SN: tl.constexpr,
    SK: tl.constexpr,
    B: tl.constexpr,
    S: tl.constexpr,
    CHUNK: tl.constexpr,
):
    row = tl.program_id(0)
    chunk = tl.program_id(1)
    lane = tl.arange(0, B)
    offset = (row // K).to(tl.int64) * SM + (row % K).to(tl.int64) * SK
    dtype: tl.constexpr = inp.dtype.element_ty
    if dtype == tl.float16 or dtype == tl.bfloat16:
        dtype = tl.float32
    minimum = get_dtype_min(dtype)
    if N > 0x7FFFFFFF - CHUNK - B:
        chunk = chunk.to(tl.int64)
        lane = lane.to(tl.int64)
    col = chunk * CHUNK + lane
    index_dtype: tl.constexpr = tl.int64 if N > 0x7FFFFFFF else tl.int32
    index_max: tl.constexpr = 0x7FFFFFFFFFFFFFFF if N > 0x7FFFFFFF else 0x7FFFFFFF
    values = tl.load(inp + offset + col.to(tl.int64) * SN, col < N, other=minimum).to(
        dtype
    )
    indices = tl.where(col < N, col, index_max).to(index_dtype)
    for start in range(1, tl.cdiv(CHUNK, B)):
        col = chunk * CHUNK + start * B + lane
        x = tl.load(inp + offset + col.to(tl.int64) * SN, col < N, other=minimum).to(
            dtype
        )
        current = tl.where(col < N, col, index_max).to(index_dtype)
        # Each lane visits increasing indices, so an equal value keeps its index.
        replace = x > values
        if dtype.is_floating():
            replace = replace | ((x != x) & (values == values))
        values = tl.where(replace, x, values)
        indices = tl.where(replace, current, indices)
    value, index = argmax_reduce(values, indices, 0)
    if S > 1:
        tl.store(values_ptr + row.to(tl.int64) * S + chunk, value)
        tl.store(indices_ptr + row.to(tl.int64) * S + chunk, index)
    else:
        tl.store(indices_ptr + row, index)


@libentry()
@triton.jit
def argmax_row_finalize_kernel(
    values_ptr,
    indices_ptr,
    out,
    M: tl.constexpr,
    S: tl.constexpr,
    B: tl.constexpr,
    R: tl.constexpr,
):
    pid = tl.program_id(0)
    if M > 0x7FFFFFFF - R:
        pid = pid.to(tl.int64)
    rows = pid * R + tl.arange(0, R)
    col = tl.arange(0, B)
    mask = (rows[:, None] < M) & (col[None, :] < S)
    values = tl.load(
        values_ptr + rows[:, None].to(tl.int64) * S + col[None, :],
        mask,
        other=get_dtype_min(values_ptr.dtype.element_ty),
    )
    indices = tl.load(
        indices_ptr + rows[:, None].to(tl.int64) * S + col[None, :],
        mask,
        other=get_dtype_max(indices_ptr.dtype.element_ty),
    )
    _, index = argmax_reduce(values, indices, 1)
    tl.store(out + rows, index, rows < M)


@libentry()
@triton.jit
def argmax_column_kernel(
    inp,
    values_ptr,
    indices_ptr,
    out,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    SPLIT: tl.constexpr,
    SM: tl.constexpr,
    SN: tl.constexpr,
    SK: tl.constexpr,
    CHUNK: tl.constexpr,
    INDEX64: tl.constexpr,
    OFFSET64: tl.constexpr,
):
    # A flat grid avoids CUDA's 65535 limit on grid Y and Z.
    pid = tl.program_id(0)
    m = pid % M
    tile = pid // M
    block_k = tile % triton.cdiv(K, BK)
    if K > 0x7FFFFFFF - BK:
        block_k = block_k.to(tl.int64)
        k_lane = tl.arange(0, BK).to(tl.int64)
    else:
        k_lane = tl.arange(0, BK)
    kk = block_k * BK + k_lane
    s = tile // triton.cdiv(K, BK)
    if N > 0x7FFFFFFF - CHUNK - BN:
        start = s.to(tl.int64) * CHUNK
        scan_lane = tl.arange(0, BN).to(tl.int64)
    else:
        start = s * CHUNK
        scan_lane = tl.arange(0, BN)
    index_dtype: tl.constexpr = tl.int64 if INDEX64 else tl.int32
    sentinel: tl.constexpr = 0x7FFFFFFFFFFFFFFF if INDEX64 else 0x7FFFFFFF
    value_dtype: tl.constexpr = inp.dtype.element_ty
    if value_dtype == tl.float16 or value_dtype == tl.bfloat16:
        value_dtype = tl.float32
    minimum = get_dtype_min(value_dtype)
    nn = start + scan_lane
    if OFFSET64:
        base_offset = m.to(tl.int64) * SM + kk[None, :].to(tl.int64) * SK
        offset = base_offset + nn[:, None].to(tl.int64) * SN
    else:
        base_offset = m * SM + kk[None, :] * SK
        offset = base_offset + nn[:, None] * SN
    values = tl.load(
        inp + offset, (nn[:, None] < N) & (kk[None, :] < K), other=minimum
    ).to(value_dtype)
    indices = tl.broadcast_to(
        tl.where(nn[:, None] < N, nn[:, None], sentinel), (BN, BK)
    ).to(index_dtype)
    for tile in range(1, triton.cdiv(CHUNK, BN)):
        nn = start + tile * BN + scan_lane
        if OFFSET64:
            offset = base_offset + nn[:, None].to(tl.int64) * SN
        else:
            offset = base_offset + nn[:, None] * SN
        val = tl.load(
            inp + offset, (nn[:, None] < N) & (kk[None, :] < K), other=minimum
        ).to(value_dtype)
        # Later tiles have larger indices, so equal values retain the prior winner.
        replace = val > values
        if value_dtype.is_floating():
            replace = replace | ((val != val) & (values == values))
        values = tl.where(replace, val, values)
        indices = tl.where(replace, nn[:, None], indices)
    value, index = tl.reduce((values, indices), 0, argmax_pair)
    if SPLIT == 1:
        tl.store(out + m.to(tl.int64) * K + kk, index, kk < K)
    else:
        offset = (m.to(tl.int64) * SPLIT + s) * K + kk
        tl.store(values_ptr + offset, value, kk < K)
        tl.store(indices_ptr + offset, index, kk < K)


@libentry()
@triton.jit
def argmax_column_finalize_kernel(
    values_ptr,
    indices_ptr,
    out,
    M: tl.constexpr,
    K: tl.constexpr,
    SPLIT: tl.constexpr,
    BS: tl.constexpr,
    BK: tl.constexpr,
    INDEX64: tl.constexpr,
):
    # A flat grid avoids CUDA's 65535 limit on grid Y and Z.
    pid = tl.program_id(0)
    m = pid % M
    block_k = pid // M
    if K > 0x7FFFFFFF - BK:
        block_k = block_k.to(tl.int64)
        k_lane = tl.arange(0, BK).to(tl.int64)
    else:
        k_lane = tl.arange(0, BK)
    k = block_k * BK + k_lane
    s = tl.arange(0, BS)
    mask = (s[:, None] < SPLIT) & (k[None, :] < K)
    offset = (m.to(tl.int64) * SPLIT + s[:, None]) * K + k[None, :]
    value = tl.load(
        values_ptr + offset, mask, other=get_dtype_min(values_ptr.dtype.element_ty)
    )
    sentinel: tl.constexpr = 0x7FFFFFFFFFFFFFFF if INDEX64 else 0x7FFFFFFF
    index = tl.load(indices_ptr + offset, mask, other=sentinel)
    _, ids = tl.reduce((value, index), 0, argmax_pair)
    tl.store(out + m.to(tl.int64) * K + k, ids, k < K)


@libentry()
@triton.jit
def argmax_zero_kernel(out, size, BLOCK: tl.constexpr):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    tl.store(out + offsets, 0, offsets < size)


def _partial_dtype(dtype):
    if dtype in (torch.float16, torch.bfloat16):
        return torch.float32
    if dtype in (torch.bool, torch.uint8, torch.int8, torch.int16):
        return torch.int32
    return dtype


@libentry()
@triton.jit
def argmax_strided_partial_kernel(
    inp,
    partial_values,
    partial_indices,
    out,
    size,
    SHAPE: tl.constexpr,
    STRIDES: tl.constexpr,
    LOGICAL_STRIDES: tl.constexpr,
    DENSE: tl.constexpr,
    CHUNK: tl.constexpr,
    HAS_SPLIT: tl.constexpr,
    INDEX64: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    if INDEX64:
        pid = pid.to(tl.int64)
    start = pid * CHUNK
    lane = tl.arange(0, BLOCK).to(tl.int64)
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
    best_values = tl.full([BLOCK], native_minimum, native_dtype).to(value_dtype)
    best_indices = tl.full([BLOCK], sentinel, index_dtype)

    for tile in tl.range(0, CHUNK, BLOCK):
        scan = start + tile + lane
        if DENSE:
            logical = scan
            physical = scan
        else:
            remaining = scan
            logical = tl.zeros([BLOCK], index_dtype)
            physical = tl.zeros([BLOCK], tl.int64)
            for axis in tl.static_range(len(SHAPE) - 1, -1, -1):
                coordinate = remaining % SHAPE[axis]
                remaining = remaining // SHAPE[axis]
                logical += coordinate * LOGICAL_STRIDES[axis]
                physical += coordinate.to(tl.int64) * STRIDES[axis]
        mask = scan < size
        values = tl.load(inp + physical, mask=mask, other=native_minimum).to(
            value_dtype
        )
        indices = tl.where(mask, logical, sentinel).to(index_dtype)
        best_values, best_indices = argmax_pair(
            best_values, best_indices, values, indices
        )

    value, index = tl.reduce((best_values, best_indices), 0, argmax_pair)
    if HAS_SPLIT:
        tl.store(partial_values + pid, value)
        tl.store(partial_indices + pid, index)
    else:
        tl.store(out, index)


@libentry()
@triton.jit
def argmax_strided_finalize_kernel(
    partial_values,
    partial_indices,
    out,
    size,
    INDEX64: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.arange(0, BLOCK)
    sentinel: tl.constexpr = 0x7FFFFFFFFFFFFFFF if INDEX64 else 0x7FFFFFFF
    values = tl.load(
        partial_values + offsets,
        offsets < size,
        other=get_dtype_min(partial_values.dtype.element_ty),
    )
    indices = tl.load(partial_indices + offsets, offsets < size, other=sentinel)
    _, index = tl.reduce((values, indices), 0, argmax_pair)
    tl.store(out, index)


def argmax_global_strided(
    inp,
    out,
    *,
    target_splits,
    block=_STRIDED_BLOCK,
    max_grid=_MAX_STRIDED_GRID,
):
    dims = [d for d in range(inp.ndim) if inp.shape[d] > 1 and inp.stride(d) != 0]
    dims.sort(key=lambda d: inp.stride(d), reverse=True)
    shape = tuple(inp.shape[d] for d in dims)
    strides = tuple(inp.stride(d) for d in dims)
    logical_strides = tuple(math.prod(inp.shape[d + 1 :]) for d in dims)
    dense = inp.is_contiguous()
    size = math.prod(shape) if shape else 1
    block = min(block, max(32, triton.next_power_of_2(size)))
    splits = min(max(1, target_splits), max_grid, triton.cdiv(size, block))
    chunk = triton.cdiv(size, block * splits) * block
    splits = triton.cdiv(size, chunk)
    index64 = inp.numel() > 0x7FFFFFFF

    if splits > 1:
        partial_values = torch.empty(
            (splits,), dtype=_partial_dtype(inp.dtype), device=inp.device
        )
        partial_indices = torch.empty(
            (splits,),
            dtype=torch.int64 if index64 else torch.int32,
            device=inp.device,
        )
    else:
        partial_values = partial_indices = out

    with torch_device_fn.device(inp.device):
        argmax_strided_partial_kernel[(splits,)](
            inp,
            partial_values,
            partial_indices,
            out,
            size,
            shape,
            strides,
            logical_strides,
            DENSE=dense,
            CHUNK=chunk,
            HAS_SPLIT=splits > 1,
            INDEX64=index64,
            BLOCK=block,
            num_warps=4,
        )
        if splits > 1:
            argmax_strided_finalize_kernel[(1,)](
                partial_values,
                partial_indices,
                out,
                splits,
                INDEX64=index64,
                BLOCK=triton.next_power_of_2(splits),
                num_warps=4,
            )


__all__ = [
    "argmax_chunk_kernel",
    "argmax_column_finalize_kernel",
    "argmax_column_kernel",
    "argmax_global_strided",
    "argmax_maximum_nan",
    "argmax_pair",
    "argmax_reduce",
    "argmax_row_finalize_kernel",
    "argmax_row_kernel",
    "argmax_strided_finalize_kernel",
    "argmax_strided_partial_kernel",
    "argmax_validate_dim",
    "argmax_zero_kernel",
]
