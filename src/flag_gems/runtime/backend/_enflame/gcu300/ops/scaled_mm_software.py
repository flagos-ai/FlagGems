# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Software E4M3FN matrix multiplication for the Enflame GCU300 target."""

import triton
import triton.experimental.tle.language as tle
import triton.language as tl

_MAX_GRID_X = 65535
_MAX_GRID_YZ = 255


def _gcu_grids(tiles):
    max_tiles = _MAX_GRID_X * _MAX_GRID_YZ**2
    for offset in range(0, tiles, max_tiles):
        remaining = min(tiles - offset, max_tiles)
        grid_yz = triton.cdiv(remaining, _MAX_GRID_X)
        grid_y = min(grid_yz, _MAX_GRID_YZ)
        grid_z = triton.cdiv(grid_yz, grid_y)
        yield offset, (triton.cdiv(remaining, grid_y * grid_z), grid_y, grid_z)


@triton.jit
def _gcu_program_id(PITCHED_GRID: tl.constexpr, TILE_OFFSET: tl.constexpr):
    pid = tl.program_id(0)
    if PITCHED_GRID:
        pid = pid.to(tl.int64) + (
            tl.program_id(1) + tl.program_id(2) * tl.num_programs(1)
        ).to(tl.int64) * tl.num_programs(0)
        pid += TILE_OFFSET
    return pid


@triton.jit
def _decode_e4m3fn(raw):
    byte = raw.to(tl.uint16)
    mag = byte & 127
    normal = (mag << 7) + 8192
    unit = tl.full((), 0.001953125, tl.float16)
    small = (mag.to(tl.float16) * unit).to(tl.uint16, bitcast=True)
    half = tl.where(mag == 127, 0x7E00, tl.where(mag < 8, small, normal)).to(tl.uint16)
    signed = half | ((byte & 128) << 8)
    return signed.to(tl.float16, bitcast=True)


@triton.jit
def _encode_e4m3fn(value):
    bits = value.to(tl.uint32, bitcast=True)
    exponent = ((bits >> 23) & 255).to(tl.int32)
    fraction = bits & 0x7FFFFF
    shift = tl.minimum(20 + tl.maximum(121 - exponent, 0), 31).to(tl.uint32)
    significand = fraction | 0x800000
    unit = tl.full((), 1, tl.uint32) << shift
    rounded = significand >> shift
    remainder = significand & (unit - 1)
    half = unit >> 1
    up = (remainder > half) | ((remainder == half) & ((rounded & 1) != 0))
    code = (tl.maximum(exponent - 121, 0).to(tl.uint32) << 3) + rounded + up
    is_nan = (exponent == 255) & (fraction != 0)
    code = tl.where(is_nan, 127, tl.minimum(code, 126))
    return (code | ((bits >> 24) & 0x80)).to(tl.uint8)


@triton.jit
def _epilogue(
    acc,
    scale_a,
    scale_b,
    bias,
    cols,
    n,
    k: tl.constexpr,
    bias_stride: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    FP8_OUTPUT: tl.constexpr,
):
    # CUDA returns zeros for an empty K before applying scales or bias.
    value = acc
    if k > 0:
        value *= tl.load(scale_a) * tl.load(scale_b)
        if HAS_BIAS:
            value += tl.load(bias + cols.to(tl.int64) * bias_stride, cols < n, other=0)
    if FP8_OUTPUT:
        value = _encode_e4m3fn(value)
    return value


@triton.jit
def _scaled_mv(
    a,
    b,
    scale_a,
    scale_b,
    bias,
    out,
    n: tl.constexpr,
    k: tl.constexpr,
    am: tl.constexpr,
    ak: tl.constexpr,
    bk: tl.constexpr,
    bn: tl.constexpr,
    om: tl.constexpr,
    on: tl.constexpr,
    bias_stride: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    FP8_OUTPUT: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    TILE_OFFSET: tl.constexpr = 0,
):
    tiles: tl.constexpr = (n + BLOCK_N - 1) // BLOCK_N
    pitched_grid: tl.constexpr = tiles > 65535
    if not pitched_grid:
        row = tl.program_id(1).to(tl.int64)
    else:
        row = tl.full((), 0, tl.int64)
    cols = _gcu_program_id(pitched_grid, TILE_OFFSET) * BLOCK_N + tl.arange(0, BLOCK_N)
    inner = tl.arange(0, BLOCK_K).to(tl.int64)
    pa = a + row * am + inner[None, :] * ak
    pb = b + cols[:, None].to(tl.int64) * bn + inner[None, :] * bk
    acc = tl.full((BLOCK_N, BLOCK_K), 0.0, tl.float32)
    for it in range(tl.cdiv(k, BLOCK_K)):
        if not pitched_grid and k % BLOCK_K == 0 and n % BLOCK_N == 0:
            x = tle.load(pa)
            y = tle.load(pb)
        else:
            active = inner[None, :] < k - it * BLOCK_K
            x = tle.load(pa, active, other=0)
            y = tle.load(pb, (cols[:, None] < n) & active, other=0)
        acc += _decode_e4m3fn(x).to(tl.float32) * _decode_e4m3fn(y).to(tl.float32)
        pa += BLOCK_K * ak
        pb += BLOCK_K * bk
    value = _epilogue(
        tl.sum(acc, axis=1),
        scale_a,
        scale_b,
        bias,
        cols,
        n,
        k,
        bias_stride,
        HAS_BIAS,
        FP8_OUTPUT,
    )
    tl.store(out + row * om + cols.to(tl.int64) * on, value, cols < n)


@triton.jit
def _scaled_mm(
    a,
    b,
    scale_a,
    scale_b,
    bias,
    out,
    m: tl.constexpr,
    n: tl.constexpr,
    k: tl.constexpr,
    am: tl.constexpr,
    ak: tl.constexpr,
    bk: tl.constexpr,
    bn: tl.constexpr,
    om: tl.constexpr,
    on: tl.constexpr,
    bias_stride: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    FP8_OUTPUT: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    TILE_OFFSET: tl.constexpr = 0,
):
    row_tiles: tl.constexpr = (m + BLOCK_M - 1) // BLOCK_M
    tiles: tl.constexpr = row_tiles * ((n + BLOCK_N - 1) // BLOCK_N)
    pitched_grid: tl.constexpr = tiles > 65535
    pid = _gcu_program_id(pitched_grid, TILE_OFFSET)
    rows = (pid % row_tiles) * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = (pid // row_tiles) * BLOCK_N + tl.arange(0, BLOCK_N)
    inner = tl.arange(0, BLOCK_K).to(tl.int64)
    pa = a + rows[:, None].to(tl.int64) * am + inner[None, :] * ak
    pb = b + inner[:, None] * bk + cols[None, :].to(tl.int64) * bn
    acc = tl.full((BLOCK_M, BLOCK_N), 0.0, tl.float32)
    for it in range(tl.cdiv(k, BLOCK_K)):
        if (
            not pitched_grid
            and m % BLOCK_M == 0
            and n % BLOCK_N == 0
            and k % BLOCK_K == 0
        ):
            x = tle.load(pa)
            y = tle.load(pb)
        else:
            active = inner[None, :] < k - it * BLOCK_K
            x = tle.load(pa, (rows[:, None] < m) & active, other=0)
            y = tle.load(
                pb, (cols[None, :] < n) & (inner[:, None] < k - it * BLOCK_K), other=0
            )
        lhs = _decode_e4m3fn(x)
        rhs = _decode_e4m3fn(y)
        acc = tl.dot(lhs, rhs, acc, out_dtype=tl.float32)
        pa += BLOCK_K * ak
        pb += BLOCK_K * bk
    value = _epilogue(
        acc, scale_a, scale_b, bias, cols, n, k, bias_stride, HAS_BIAS, FP8_OUTPUT
    )
    ptr = out + rows[:, None].to(tl.int64) * om + cols[None, :].to(tl.int64) * on
    tl.store(ptr, value, (rows[:, None] < m) & (cols[None, :] < n))


def launch_scaled_mm(a, b, scale_a, scale_b, bias, out, *, fp8_output):
    m, k = a.shape
    n = b.size(1)
    operands = (a, b, scale_a, scale_b, scale_a if bias is None else bias, out)
    layout = (
        *a.stride(),
        *b.stride(),
        *out.stride(),
        0 if bias is None else bias.stride(0),
        bias is not None,
        fp8_output,
    )
    if m == 1:
        block_n, block_k = 2, 512
        tiles = triton.cdiv(n, block_n)
        for offset, grid in _gcu_grids(tiles):
            _scaled_mv[grid](
                *operands,
                *(n, k, *layout, block_n, block_k, offset),
                num_warps=1,
                num_stages=1,
            )
        return

    block_m, block_n, block_k = 64, 32, 64
    tiles = triton.cdiv(m, block_m) * triton.cdiv(n, block_n)
    for offset, grid in _gcu_grids(tiles):
        _scaled_mm[grid](
            *operands,
            *(m, n, k, *layout, block_m, block_n, block_k, offset),
            num_warps=4,
            num_stages=2,
        )
