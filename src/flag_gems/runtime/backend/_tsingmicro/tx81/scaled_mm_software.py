# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Packed E4M3FN scaled GEMM for TsingMicro TX8110."""

import triton
import triton.language as tl
from triton.experimental.tle.language import dsa
from triton.language import core

from flag_gems.ops.scaled_mm_software import _epilogue


@core.builtin
def _half_to_int16(value, _semantic=None):
    # The standard cast inserts FP32 conversion before fptosi. TX8110 can
    # convert these exactly representable integer-valued FP16 lanes directly.
    dtype = value.type.with_element_ty(tl.int16)
    builder = _semantic.builder
    return _semantic.tensor(
        builder.create_fp_to_si(value.handle, dtype.to_ir(builder)), dtype
    )


@triton.jit
def _decode_scaled_bits(packed):
    signed = packed.to(tl.int8, bitcast=True).to(tl.float16)
    center = tl.full((), 62.5, tl.float16)
    inverse_byte_range = tl.full((), 1.0 / 128, tl.float16)
    round_bias = tl.full((), 1536.0, tl.float16)
    byte_range = tl.full((), 128.0, tl.float16)
    # Rounding at the FP16 bias yields -1 for signed bytes below -1,
    # +1 for 127, and zero otherwise. This places the sign and both NaN
    # payloads directly in the binary16 word while retaining signed zero.
    fraction = (signed - center) * inverse_byte_range
    correction = (fraction + round_bias) - round_bias
    word = (signed + correction * byte_range) * byte_range
    return _half_to_int16(word)


@triton.jit
def _scaled_mm(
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
    BIAS_STRIDE: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    FP8_OUTPUT: tl.constexpr,
    WIDE_OFFSETS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    inner = tl.arange(0, BLOCK_K)
    if WIDE_OFFSETS:
        rows, cols, inner = rows.to(tl.int64), cols.to(tl.int64), inner.to(tl.int64)
    acc = tl.full((BLOCK_M, BLOCK_N), 0.0, tl.float32)
    for part in dsa.pipeline(0, tl.cdiv(K, BLOCK_K), num_stages=1):
        k = inner + part * BLOCK_K
        lhs = a + rows[:, None] * AM + k[None, :] * AK
        rhs = b + cols[:, None] * BN + k[None, :] * BK
        if M % BLOCK_M == 0 and N % BLOCK_N == 0 and K % BLOCK_K == 0:
            x = tl.load(lhs)
            y = tl.load(rhs)
        else:
            active = k[None, :] < K
            x = tl.load(lhs, (rows[:, None] < M) & active, other=0)
            y = tl.load(rhs, (cols[:, None] < N) & active, other=0)
        left_bits = _decode_scaled_bits(x)
        right_bits = _decode_scaled_bits(y)
        # Placing the bitcasts together lets FlagTree share their SPM barrier.
        left = left_bits.to(tl.float16, bitcast=True)
        right = right_bits.to(tl.float16, bitcast=True)
        acc += tl.dot(left, tl.trans(right), out_dtype=tl.float32)

    # The decoded operands share a 2**-8 factor, including their subnormals.
    value = _epilogue(
        acc * 65536.0,
        scale_a,
        scale_b,
        bias,
        cols,
        N,
        K,
        BIAS_STRIDE,
        HAS_BIAS,
        FP8_OUTPUT,
    )
    ptr = out + rows[:, None] * OM + cols[None, :] * ON
    if M % BLOCK_M == 0 and N % BLOCK_N == 0:
        tl.store(ptr, value)
    else:
        tl.store(ptr, value, (rows[:, None] < M) & (cols[None, :] < N))


def launch_scaled_mm(a, b, scale_a, scale_b, bias, out, *, fp8_output):
    m, k = a.shape
    n = b.size(1)
    if not m or not n:
        return
    packed = (
        k == 4096
        and n % 128 == 0
        and a.stride() == (k, 1)
        and b.stride() == (1, k)
        and out.stride() == (n, 1)
    )
    if packed and m == 1:
        bm, bn, bk, warps = 1, 64, 1024, 1
    elif packed and m == 128:
        bm, bn, bk, warps = 128, 128, 512, 4
    else:
        bm, bn, bk, warps = 16, 32, 128, 1
    wide_offsets = any(
        sum(size * stride for size, stride in zip(tensor.shape, tensor.stride()))
        >= 2**31
        for tensor in (a, b, out)
    )
    layout = (
        m,
        n,
        k,
        *a.stride(),
        *b.stride(),
        *out.stride(),
        0 if bias is None else bias.stride(0),
        bias is not None,
        fp8_output,
        wide_offsets,
        bm,
        bn,
        bk,
    )
    grid = (triton.cdiv(m, bm), triton.cdiv(n, bn), 1)
    operands = (
        a,
        b,
        scale_a,
        scale_b,
        scale_a if bias is None else bias,
        out,
    )
    _scaled_mm[grid](
        *operands, *layout, num_warps=warps, num_stages=1, enable_fp_fusion=False
    )
