# Copyright 2026, The FlagOS Contributors.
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

import triton
import triton.language as tl

from flag_gems.ops.prod import linear_offset, reduce_mul


@triton.jit
def _product_any_zeros(ZEROS, OUT, ROWS: tl.constexpr, BLOCK: tl.constexpr):
    # The global branch is part of ATen's product VJP contract even if only
    # one row contains zeros. Reduce independently from the prefix/suffix scan
    # to keep XPU reduction geometries separate and avoid host synchronization.
    index = tl.arange(0, BLOCK)
    has_zeros = tl.full((BLOCK,), 0, tl.int32)
    for start in range(0, ROWS, BLOCK):
        row = start + index
        count = tl.load(ZEROS + row, row < ROWS, other=0)
        has_zeros = tl.maximum(has_zeros, (count > 0).to(tl.int32))
    tl.store(OUT, tl.max(has_zeros, 0))


@triton.jit
def _product_gradient_short_row(
    X,
    G,
    Y,
    ZEROS,
    ANY_ZEROS,
    OUT,
    N: tl.constexpr,
    OSH: tl.constexpr,
    RSH: tl.constexpr,
    XOS: tl.constexpr,
    XRS: tl.constexpr,
    GOS: tl.constexpr,
    OOS: tl.constexpr,
    ORS: tl.constexpr,
    ROWS: tl.constexpr,
    GLOBAL: tl.constexpr,
    REDUCE_BLOCK: tl.constexpr,
):
    # One program owns one output. A scalar pointer/store and 1-D reductions
    # avoid the XPU layout conversion between a reducing 2-D tile and a
    # non-reducing output vector. There is no inter-program scratch.
    if ROWS == 1:
        row = tl.full((), 0, tl.int32)
        out_col = tl.program_id(0).to(tl.int64)
    else:
        row = tl.program_id(0)
        out_col = tl.program_id(1).to(tl.int64)
    xb = linear_offset(row, OSH, XOS)
    gb = linear_offset(row, OSH, GOS)
    ob = linear_offset(row, OSH, OOS)
    out_offset = ob + linear_offset(out_col, RSH, ORS)
    dtype: tl.constexpr = X.dtype.element_ty
    zeros = tl.load(ZEROS + row)
    any_zeros = zeros > 0 if ROWS == 1 else tl.load(ANY_ZEROS) != 0
    g = tl.load(G + gb).to(tl.float32)
    # XPU lowers the vector reductions in the top-level program body.
    # A runtime if around tt.reduce is unsupported by this backend.
    col = tl.arange(0, REDUCE_BLOCK).to(tl.int64)
    safe_col = tl.minimum(col, N - 1)
    x = tl.load(X + xb + linear_offset(safe_col, RSH, XRS)).to(tl.float32)
    valid = col < N
    left_values = tl.where(valid & (col < out_col), x, 1.0)
    right_values = tl.where(valid & (col > out_col), x, 1.0)
    left = tl.reduce(left_values, 0, reduce_mul).to(dtype).to(tl.float32)
    right = tl.reduce(right_values, 0, reduce_mul).to(dtype).to(tl.float32)
    derivative = (left * right).to(dtype).to(tl.float32)
    zero_result = g * derivative
    if GLOBAL:
        zero_result = tl.where(zeros > 1, 0.0, zero_result)

    y = tl.load(Y + row).to(tl.float32)
    value = tl.load(X + xb + linear_offset(out_col, RSH, XRS)).to(tl.float32)
    denominator = tl.where(any_zeros, 1.0, value)
    ratio = (y / denominator).to(dtype).to(tl.float32)
    result = tl.where(any_zeros, zero_result, g * ratio)
    tl.store(OUT + out_offset, result)


@triton.jit
def _product_tile_products(
    X,
    ZEROS,
    ANY_ZEROS,
    PRODUCTS,
    N: tl.constexpr,
    OSH: tl.constexpr,
    RSH: tl.constexpr,
    XOS: tl.constexpr,
    XRS: tl.constexpr,
    ROWS: tl.constexpr,
    CHUNKS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    tile = tl.program_id(1)
    any_zeros = tl.load(ZEROS + row) > 0 if ROWS == 1 else tl.load(ANY_ZEROS) != 0
    xb = linear_offset(row, OSH, XOS)
    # Keep the reduction in a top-level zero-trip loop on XPU. No tile
    # products need materialization when every row is nonzero.
    for _ in range(tl.where(any_zeros, 1, 0)):
        col = tile * BLOCK + tl.arange(0, BLOCK)
        safe_col = tl.minimum(col, N - 1)
        x = tl.load(X + xb + linear_offset(safe_col, RSH, XRS)).to(tl.float32)
        x = tl.where(col < N, x, 1.0)
        value = tl.reduce(x, 0, reduce_mul)
        tl.store(PRODUCTS + row * CHUNKS + tile, value)


@triton.jit
def _product_gradient_long_rows(
    X,
    G,
    Y,
    ZEROS,
    ANY_ZEROS,
    PRODUCTS,
    OUT,
    N: tl.constexpr,
    OSH: tl.constexpr,
    RSH: tl.constexpr,
    XOS: tl.constexpr,
    XRS: tl.constexpr,
    GOS: tl.constexpr,
    OOS: tl.constexpr,
    ORS: tl.constexpr,
    ROWS: tl.constexpr,
    CHUNKS: tl.constexpr,
    GLOBAL: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    tile = tl.program_id(1)
    xb = linear_offset(row, OSH, XOS)
    gb = linear_offset(row, OSH, GOS)
    ob = linear_offset(row, OSH, OOS)
    zeros = tl.load(ZEROS + row)
    any_zeros = zeros > 0 if ROWS == 1 else tl.load(ANY_ZEROS) != 0
    g = tl.load(G + gb).to(tl.float32)
    y = tl.load(Y + row).to(tl.float32)
    dtype: tl.constexpr = X.dtype.element_ty
    start = tile * BLOCK
    index = tl.arange(0, BLOCK)
    col = start + index
    safe_col = tl.minimum(col, N - 1)
    x = tl.load(X + xb + linear_offset(safe_col, RSH, XRS)).to(tl.float32)
    x = tl.where(col < N, x, 1.0)
    if not any_zeros:
        ratio = (y / x).to(dtype).to(tl.float32)
        tl.store(OUT + ob + linear_offset(col, RSH, ORS), g * ratio, col < N)
    enabled = any_zeros
    if GLOBAL:
        if zeros > 1:
            tl.store(OUT + ob + linear_offset(col, RSH, ORS), 0, col < N)
        enabled = enabled & (zeros <= 1)

    if ROWS == 1:
        # A separate kernel produced FP32 tile products. Reuse them in the
        # original prefix/suffix directions, then compute each tile's exclusive
        # local product using same-geometry 1D reductions and one scalar store.
        # This avoids XPU's incorrect associative-scan tail lowering.
        left_carry = tl.full((), 1.0, tl.float32)
        right_carry = tl.full((), 1.0, tl.float32)
        for chunk in range(tl.where(enabled, CHUNKS, 0)):
            left_value = tl.load(PRODUCTS + row * CHUNKS + chunk)
            reverse = CHUNKS - 1 - chunk
            right_value = tl.load(PRODUCTS + row * CHUNKS + reverse)
            left_carry = left_carry * tl.where(chunk < tile, left_value, 1.0)
            right_carry = right_carry * tl.where(reverse > tile, right_value, 1.0)

        for local in range(tl.where(enabled, tl.minimum(N - start, BLOCK), 0)):
            left = tl.reduce(tl.where(index < local, x, 1.0), 0, reduce_mul)
            right = tl.reduce(tl.where(index > local, x, 1.0), 0, reduce_mul)
            left = (left_carry * left).to(dtype).to(tl.float32)
            right = (right_carry * right).to(dtype).to(tl.float32)
            derivative = (left * right).to(dtype).to(tl.float32)
            offset = ob + linear_offset(start + local, RSH, ORS)
            tl.store(OUT + offset, g * derivative)


@triton.jit
def _product_gradient_long_batched_zero(
    X,
    G,
    ANY_ZEROS,
    PRODUCTS,
    OUT,
    N: tl.constexpr,
    OSH: tl.constexpr,
    RSH: tl.constexpr,
    XOS: tl.constexpr,
    XRS: tl.constexpr,
    GOS: tl.constexpr,
    OOS: tl.constexpr,
    ORS: tl.constexpr,
    CHUNKS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    out_col = tl.program_id(1).to(tl.int64) + tl.program_id(2).to(
        tl.int64
    ) * tl.num_programs(1)
    enabled = (tl.load(ANY_ZEROS) != 0) & (out_col < N)
    # The launch has exactly one valid output per program; the final
    # physical block can contain inactive programs, which need no work.
    col = tl.minimum(out_col, N - 1)
    tile = col // BLOCK
    local = col % BLOCK
    xb = linear_offset(row, OSH, XOS)
    gb = linear_offset(row, OSH, GOS)
    ob = linear_offset(row, OSH, OOS)
    dtype: tl.constexpr = X.dtype.element_ty

    left_carry = tl.full((), 1.0, tl.float32)
    right_carry = tl.full((), 1.0, tl.float32)
    for chunk in range(tl.where(enabled, CHUNKS, 0)):
        reverse = CHUNKS - 1 - chunk
        left_value = tl.load(PRODUCTS + row * CHUNKS + chunk)
        right_value = tl.load(PRODUCTS + row * CHUNKS + reverse)
        left_carry *= tl.where(chunk < tile, left_value, 1.0)
        right_carry *= tl.where(reverse > tile, right_value, 1.0)

    # Repeated vector reductions inside a runtime loop produced incorrect
    # batched tail results on XPU. Each program executes both same-geometry
    # reductions exactly once, or skips the zero path entirely.
    for _ in range(tl.where(enabled, 1, 0)):
        index = tl.arange(0, BLOCK)
        cols = tile * BLOCK + index
        safe_col = tl.minimum(cols, N - 1)
        x = tl.load(X + xb + linear_offset(safe_col, RSH, XRS)).to(tl.float32)
        valid = cols < N
        left = tl.reduce(tl.where(valid & (index < local), x, 1.0), 0, reduce_mul)
        right = tl.reduce(tl.where(valid & (index > local), x, 1.0), 0, reduce_mul)
        left = (left_carry * left).to(dtype).to(tl.float32)
        right = (right_carry * right).to(dtype).to(tl.float32)
        derivative = (left * right).to(dtype).to(tl.float32)
        g = tl.load(G + gb).to(tl.float32)
        offset = ob + linear_offset(col, RSH, ORS)
        tl.store(OUT + offset, g * derivative)
