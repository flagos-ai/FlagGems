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
    "argmax_global_strided",
    "argmax_maximum_nan",
    "argmax_pair",
    "argmax_reduce",
]
