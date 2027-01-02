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

"""GCU400 complex reduction entry that keeps integer cast-before-reduce in int32.

The shared complex reduction accumulates non-floating result dtypes in int64,
which hits unlinkable int64 reduction symbols and wide i64-to-i8 truncation on
this backend. Integer targets are cast and accumulated in int32 here.
"""

import math
import warnings

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils.complex_reduction import _copy_reduction_result
from flag_gems.utils.complex_reduction import (
    complex_reduction as _shared_complex_reduction,
)
from flag_gems.utils.reduction_helpers import normalize_dims, prepare_out

_COMPONENT_TRITON_DTYPE = {
    torch.complex32: tl.float16,
    torch.complex64: tl.float32,
    torch.complex128: tl.float64,
}
_TARGET_TRITON_DTYPE = {
    torch.uint8: tl.uint8,
    torch.int8: tl.int8,
    torch.int16: tl.int16,
    torch.int32: tl.int32,
}
_BLOCK_M = 4
_BLOCK_N = 256
_MAX_GRID = 48


@triton.jit
def _complex_int_offset(index, SHAPE: tl.constexpr, STRIDES: tl.constexpr):
    offset = tl.full(index.shape, 0, tl.int64)
    remaining = index
    for d in tl.static_range(len(SHAPE) - 1, -1, -1):
        coordinate = remaining % SHAPE[d]
        remaining = remaining // SHAPE[d]
        offset += coordinate * STRIDES[d]
    return offset


@triton.jit
def _cast_int_component(real, TARGET_DTYPE: tl.constexpr):
    if TARGET_DTYPE == tl.uint8:
        return real.to(tl.int32).to(tl.uint8).to(tl.int32)
    else:
        return real.to(TARGET_DTYPE).to(tl.int32)


@triton.jit
def _int_product(a, b):
    return a * b


@libentry()
@triton.jit
def _complex_int_reduce_kernel(
    source,
    target,
    M,
    N,
    ROW_SHAPE: tl.constexpr,
    ROW_STRIDES: tl.constexpr,
    RED_SHAPE: tl.constexpr,
    RED_STRIDES: tl.constexpr,
    INPUT_NEG: tl.constexpr,
    PRODUCT: tl.constexpr,
    TARGET_DTYPE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    step = tl.num_programs(0)
    num_tile = (M + BLOCK_M - 1) // BLOCK_M
    row_base = tl.arange(0, BLOCK_M)
    col_base = tl.arange(0, BLOCK_N)
    for tile_id in tl.range(pid, num_tile, step):
        rows = tile_id * BLOCK_M + row_base
        row_valid = rows < M
        row_off = _complex_int_offset(rows, ROW_SHAPE, ROW_STRIDES)
        if PRODUCT:
            acc = tl.full([BLOCK_M], 1, tl.int32)
        else:
            acc = tl.full([BLOCK_M], 0, tl.int32)
        for col_start in tl.range(0, N, BLOCK_N):
            cols = col_start + col_base
            col_valid = cols < N
            col_off = _complex_int_offset(cols, RED_SHAPE, RED_STRIDES)
            offsets = row_off[:, None] + col_off[None, :]
            valid = row_valid[:, None] & col_valid[None, :]
            real = tl.load(source + 2 * offsets, mask=valid, other=0.0)
            if INPUT_NEG:
                real = -real
            values = _cast_int_component(real, TARGET_DTYPE)
            if PRODUCT:
                values = tl.where(valid, values, 1)
                acc = acc * tl.reduce(values, axis=1, combine_fn=_int_product)
            else:
                values = tl.where(valid, values, 0)
                acc += tl.sum(values, axis=1)
        tl.store(target + rows, acc.to(TARGET_DTYPE), mask=row_valid)


def _integer_complex_reduction(inp, dim, keepdim, dtype, operation, out):
    warnings.warn(
        "Casting complex values to real discards the imaginary part",
        UserWarning,
        stacklevel=3,
    )
    dims = sorted(normalize_dims(inp, dim))
    spectators = [d for d in range(inp.ndim) if d not in dims]
    row_shape = tuple(inp.shape[d] for d in spectators)
    row_strides = tuple(inp.stride(d) for d in spectators)
    red_shape = tuple(inp.shape[d] for d in dims)
    red_strides = tuple(inp.stride(d) for d in dims)
    M = math.prod(row_shape)
    N = math.prod(red_shape)
    shape = (
        tuple(1 if d in dims else inp.shape[d] for d in range(inp.ndim))
        if keepdim
        else row_shape
    )
    result = torch.empty(shape, dtype=dtype, device=inp.device)
    if M and N:
        source = triton.reinterpret(inp, _COMPONENT_TRITON_DTYPE[inp.dtype])
        block_m = _BLOCK_M
        block_n = min(triton.next_power_of_2(N), _BLOCK_N)
        grid = min(_MAX_GRID, triton.cdiv(M, block_m))
        with torch_device_fn.device(inp.device):
            _complex_int_reduce_kernel[(grid,)](
                source,
                result,
                M,
                N,
                row_shape,
                row_strides,
                red_shape,
                red_strides,
                INPUT_NEG=inp.is_neg(),
                PRODUCT=operation == "prod",
                TARGET_DTYPE=_TARGET_TRITON_DTYPE[dtype],
                BLOCK_M=block_m,
                BLOCK_N=block_n,
                num_warps=1,
            )
    elif M:
        result.fill_(1 if operation == "prod" else 0)
    if out is None:
        return result
    prepare_out(out, shape, dtype, inp.device)
    if M and out.numel():
        with torch_device_fn.device(inp.device):
            _copy_reduction_result[(triton.cdiv(M, 256),)](
                result,
                out,
                M,
                tuple(shape),
                tuple(out.stride()),
                COMPLEX=False,
                OUTPUT_CONJ=False,
                OUTPUT_NEG=out.is_neg(),
                BLOCK=256,
                num_warps=4,
            )
    return out


def complex_reduction(inp, dim, keepdim, *, dtype, operation, out=None):
    target_dtype = inp.dtype if dtype is None else dtype
    if operation == "mean" and not (
        target_dtype.is_floating_point or target_dtype.is_complex
    ):
        raise RuntimeError("mean dtype must be floating point or complex")
    if (
        inp.is_complex()
        and operation in ("sum", "prod")
        and target_dtype in _TARGET_TRITON_DTYPE
    ):
        return _integer_complex_reduction(
            inp, dim, keepdim, target_dtype, operation, out
        )
    return _shared_complex_reduction(
        inp, dim, keepdim, dtype=dtype, operation=operation, out=out
    )
