# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Scaled matrix multiplication on packed E4M3FN storage."""

import torch
import triton
import triton.language as tl


@triton.jit
def _decode_e4m3fn(raw):
    # The bit pattern reinterpreted as FP16 represents the value at 2**-8
    # scale. Widen before rescaling to preserve the FP8 subnormal range.
    byte = raw.to(tl.uint16)
    magnitude = byte & 0x7F
    bits = tl.where(magnitude == 0x7F, 0x7E00, magnitude << 7).to(tl.uint16)
    small = (bits | ((byte & 0x80) << 8)).to(tl.float16, bitcast=True)
    return (small.to(tl.float32) * 256.0).to(tl.float16)


@triton.jit
def _encode_e4m3fn(value):
    bits = value.to(tl.uint32, bitcast=True)
    magnitude = bits & 0x7FFFFFFF
    exponent = (magnitude >> 23).to(tl.int32) - 120
    # Round once, including for subnormals, with ties to even.
    shift = tl.minimum(20 + tl.maximum(1 - exponent, 0), 31).to(tl.uint32)
    significand = (magnitude & 0x7FFFFF) | 0x800000
    unit = tl.full((), 1, tl.uint32) << shift
    rounded = significand >> shift
    remainder = significand & (unit - 1)
    half = unit >> 1
    round_up = (remainder > half) | ((remainder == half) & ((rounded & 1) != 0))
    code = ((tl.maximum(exponent, 1) - 1).to(tl.uint32) << 3) + rounded + round_up
    # Scaled GEMM uses finite saturation, with a separate encoding for NaN.
    code = tl.where(magnitude > 0x7F800000, 0x7F, tl.minimum(code, 0x7E))
    return (code | ((bits >> 24) & 0x80)).to(tl.uint8)


@triton.jit
def _scaled_mm_e4m3fn_kernel(
    a,
    b,
    scale_a,
    scale_b,
    bias,
    out,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    AM: tl.constexpr,
    AK: tl.constexpr,
    BK: tl.constexpr,
    BN: tl.constexpr,
    OM: tl.constexpr,
    ON: tl.constexpr,
    ROW_A: tl.constexpr,
    ROW_B: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    FP8_OUT: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    rows = (tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
    cols = (tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
    inner = tl.arange(0, BLOCK_K).to(tl.int64)
    ap = a + rows[:, None] * AM + inner[None, :] * AK
    bp = b + inner[:, None] * BK + cols[None, :] * BN
    acc = tl.full((BLOCK_M, BLOCK_N), 0.0, tl.float32)
    for tile in range(tl.cdiv(K, BLOCK_K)):
        active = inner < K - tile * BLOCK_K
        lhs = tl.load(ap, (rows[:, None] < M) & active[None, :], other=0)
        rhs = tl.load(bp, active[:, None] & (cols[None, :] < N), other=0)
        acc = tl.dot(_decode_e4m3fn(lhs), _decode_e4m3fn(rhs), acc)
        ap += BLOCK_K * AK
        bp += BLOCK_K * BK

    value = acc
    if K > 0:
        sa = (
            tl.load(scale_a + rows, rows < M, other=0)[:, None]
            if ROW_A
            else tl.load(scale_a)
        )
        sb = (
            tl.load(scale_b + cols, cols < N, other=0)[None, :]
            if ROW_B
            else tl.load(scale_b)
        )
        value *= sa * sb
        if HAS_BIAS:
            value += tl.load(bias + cols, cols < N, other=0)[None, :]
    if FP8_OUT:
        value = _encode_e4m3fn(value)
    dst = out + rows[:, None] * OM + cols[None, :] * ON
    tl.store(dst, value, (rows[:, None] < M) & (cols[None, :] < N))


def launch_e4m3fn_scaled_mm(a, b, scale_a, scale_b, bias, out, *, row_a, row_b):
    """Decode packed values in tiles and write to the caller's output."""
    m, k = a.shape
    n = b.shape[1]
    fp8_out = out.dtype == torch.float8_e4m3fn
    block_m = max(16, min(128, triton.next_power_of_2(m)))
    block_n, block_k = 32, 128
    _scaled_mm_e4m3fn_kernel[(triton.cdiv(m, block_m), triton.cdiv(n, block_n))](
        a.view(torch.uint8),
        b.view(torch.uint8),
        scale_a,
        scale_b,
        bias,
        out.view(torch.uint8) if fp8_out else out,
        m,
        n,
        k,
        *a.stride(),
        *b.stride(),
        *out.stride(),
        row_a,
        row_b,
        bias is not None,
        fp8_out,
        block_m,
        block_n,
        block_k,
        num_warps=4,
        num_stages=2,
    )
