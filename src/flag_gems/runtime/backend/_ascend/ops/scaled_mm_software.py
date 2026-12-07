# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Packed E4M3FN scaled GEMM for Ascend 910C."""

import torch
import triton
import triton.experimental.tle.language as tle
import triton.language as tl

from flag_gems.ops.scaled_mm_software import _decode_e4m3fn, _epilogue


@triton.jit
def _encode_e4m3fn(value):
    # BiSheng cannot lower the unsigned shifts in the shared encoder on 910C.
    # Mask off the sign before shifting so the arithmetic stays nonnegative.
    bits = value.to(tl.int32, bitcast=True)
    magnitude = bits & 0x7FFFFFFF
    exponent = (magnitude >> 23) - 120
    shift = tl.minimum(20 + tl.maximum(1 - exponent, 0), 30)
    significand = (magnitude & 0x7FFFFF) | 0x800000
    unit = tl.full((), 1, tl.int32) << shift
    rounded = significand >> shift
    remainder = significand & (unit - 1)
    half = unit >> 1
    round_up = (remainder > half) | ((remainder == half) & ((rounded & 1) != 0))
    code = ((tl.maximum(exponent, 1) - 1) << 3) + rounded + round_up
    code = tl.where(magnitude > 0x7F800000, 0x7F, tl.minimum(code, 0x7E))
    return (code | ((bits >> 24) & 0x80)).to(tl.uint8)


@triton.jit
def _aligned_gemv(
    a,
    b,
    scale_a,
    scale_b,
    out,
    n: tl.constexpr,
    k: tl.constexpr,
    block_n: tl.constexpr,
    block_k: tl.constexpr,
):
    cols = tl.program_id(0) * block_n + tl.arange(0, block_n)
    inner = tl.arange(0, block_k).to(tl.int64)
    pa = a + inner[None, :]
    pb = b + cols[:, None].to(tl.int64) * k + inner[None, :]
    acc = tl.full((block_n, block_k), 0.0, tl.float32)
    for _ in range(tl.cdiv(k, block_k)):
        x = _decode_e4m3fn(tle.load(pa)).to(tl.float32)
        y = _decode_e4m3fn(tle.load(pb)).to(tl.float32)
        acc += x * y
        pa += block_k
        pb += block_k
    value = _epilogue(
        tl.sum(acc, axis=1), scale_a, scale_b, scale_a, cols, n, k, 0, False, False
    )
    tl.store(out + cols.to(tl.int64), value)


@triton.jit
def _aligned_gemm(
    a,
    b,
    scale_a,
    scale_b,
    out,
    n: tl.constexpr,
    k: tl.constexpr,
    block_m: tl.constexpr,
    block_n: tl.constexpr,
    block_k: tl.constexpr,
):
    rows = tl.arange(0, block_m).to(tl.int64)
    cols = tl.program_id(0) * (2 * block_n) + tl.arange(0, block_n)
    more_cols = cols + block_n
    inner = tl.arange(0, block_k).to(tl.int64)
    pa = a + rows[:, None] * k + inner[None, :]
    pb = b + cols[:, None].to(tl.int64) * k + inner[None, :]
    pb2 = b + more_cols[:, None].to(tl.int64) * k + inner[None, :]
    acc = tl.full((block_m, block_n), 0.0, tl.float32)
    acc2 = tl.full((block_m, block_n), 0.0, tl.float32)
    for _ in range(tl.cdiv(k, block_k)):
        # Reuse the decoded left tile across two column tiles. Each right
        # tile can feed the Cube before the next one is decoded.
        lhs = _decode_e4m3fn(tle.load(pa))
        rhs = tl.trans(_decode_e4m3fn(tle.load(pb)))
        acc = tl.dot(lhs, rhs, acc, out_dtype=tl.float32)
        rhs2 = tl.trans(_decode_e4m3fn(tle.load(pb2)))
        acc2 = tl.dot(lhs, rhs2, acc2, out_dtype=tl.float32)
        pa += block_k
        pb += block_k
        pb2 += block_k
    value = _epilogue(acc, scale_a, scale_b, scale_a, cols, n, k, 0, False, False)
    value2 = _epilogue(
        acc2, scale_a, scale_b, scale_a, more_cols, n, k, 0, False, False
    )
    row_ptr = out + rows[:, None] * n
    tl.store(row_ptr + cols[None, :].to(tl.int64), value)
    tl.store(row_ptr + more_cols[None, :].to(tl.int64), value2)


@triton.jit
def _vector_product(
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
    block_m: tl.constexpr,
    block_n: tl.constexpr,
    block_k: tl.constexpr,
    programs: tl.constexpr,
):
    lane = tl.arange(0, block_m * block_n * block_k)
    inner_offset = lane % block_k
    row_offset = lane // (block_n * block_k)
    col_offset = (lane // block_k) % block_n
    out_lane = tl.arange(0, block_m * block_n)
    row_tiles: tl.constexpr = tl.cdiv(m, block_m)
    col_tiles: tl.constexpr = tl.cdiv(n, block_n)
    for pid in range(tl.program_id(0), row_tiles * col_tiles, programs):
        row_start = (pid // col_tiles) * block_m
        col_start = (pid % col_tiles) * block_n
        rows = row_start + row_offset
        cols = col_start + col_offset
        acc = tl.full((block_m * block_n * block_k,), 0.0, tl.float32)
        for it in range(tl.cdiv(k, block_k)):
            inner = it * block_k + inner_offset
            pa = a + rows.to(tl.int64) * am + inner.to(tl.int64) * ak
            pb = b + cols.to(tl.int64) * bn + inner.to(tl.int64) * bk
            # Keep address calculations and loads one-dimensional. In
            # particular, BiSheng can mislower the rank-2 strided K loads.
            if m % block_m == 0 and n % block_n == 0 and k % block_k == 0:
                x = tle.load(pa)
                y = tle.load(pb)
            else:
                x = tle.load(pa, (rows < m) & (inner < k), other=0)
                y = tle.load(pb, (cols < n) & (inner < k), other=0)
            lhs = _decode_e4m3fn(x).to(tl.float32)
            rhs = _decode_e4m3fn(y).to(tl.float32)
            acc += lhs * rhs
        total = tl.sum(tl.reshape(acc, (block_m * block_n, block_k)), axis=1)
        out_rows = row_start + out_lane // block_n
        out_cols = col_start + out_lane % block_n
        value = _epilogue(
            total,
            scale_a,
            scale_b,
            bias,
            out_cols,
            n,
            k,
            bias_stride,
            HAS_BIAS,
            False,
        )
        if FP8_OUTPUT:
            value = _encode_e4m3fn(value)
        po = out + out_rows.to(tl.int64) * om + out_cols.to(tl.int64) * on
        tl.store(po, value, (out_rows < m) & (out_cols < n))


def launch_scaled_mm(a, b, scale_a, scale_b, bias, out, *, fp8_output):
    m, k = a.shape
    n = b.size(1)
    if (
        m in (1, 128)
        and k == n == 4096
        and bias is None
        and out.dtype == torch.bfloat16
        and a.stride() == (k, 1)
        and b.stride() == (1, k)
        and out.stride() == (n, 1)
        and all(value.data_ptr() % 32 == 0 for value in (a, b, out))
    ):
        operands = (a, b, scale_a, scale_b, out)
        if m == 1:
            _aligned_gemv[(n // 8, 1, 1)](
                *operands, *(n, k, 8, 512), num_warps=1, num_stages=1
            )
        else:
            _aligned_gemm[(n // 256, 1, 1)](
                *operands,
                *(n, k, 128, 128, 128),
                num_warps=4,
                num_stages=2,
                multibuffer=False,
            )
        return

    # Smaller or differently laid-out problems stay on the vector cores.
    # This route does not allocate Cube/Vector exchange buffers in device memory.
    block_m, block_n, block_k = (4, 8, 64)
    if k and (a.stride(1) != 1 or b.stride(0) != 1):
        block_m, block_n = (1, 4)
    block_m = min(block_m, triton.next_power_of_2(m))
    block_k = min(block_k, triton.next_power_of_2(max(k, 16)))
    programs = min(48, triton.cdiv(m, block_m) * triton.cdiv(n, block_n))
    _vector_product[(programs, 1, 1)](
        *(a, b, scale_a, scale_b, scale_a if bias is None else bias, out),
        *(
            m,
            n,
            k,
            *a.stride(),
            *b.stride(),
            *out.stride(),
            0 if bias is None else bias.stride(0),
            bias is not None,
            fp8_output,
            block_m,
            block_n,
            block_k,
            programs,
        ),
        num_warps=1,
        num_stages=1,
    )
