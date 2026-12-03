# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""FlagTree E4M3FN GEMM on T-Head PPU."""

import triton
import triton.experimental.tle.language as tle
import triton.language as tl

from flag_gems.ops.scaled_mm_software import _epilogue
from flag_gems.ops.scaled_mm_software_tle import launch_vector


@triton.jit
def _decode_packed_e4m3fn(raw):
    # Unpack four E4M3FN bytes into two pairs of FP16 values at 2**-8 scale.
    # Magnitude 0x7f needs the extra exponent bit for an FP16 NaN.
    return tl.inline_asm_elementwise(
        asm="""{
        .reg .b32 lo, hi, carry, magnitude, sign;
        and.b32 magnitude, $2, 0x7f7f7f7f;
        and.b32 sign, $2, 0x80808080;
        shr.u32 hi, magnitude, 1;
        and.b32 hi, hi, 0x3f3f3f3f;
        add.u32 carry, magnitude, 0x01010101;
        and.b32 carry, carry, 0x80808080;
        shr.u32 carry, carry, 1;
        or.b32 hi, hi, carry;
        or.b32 hi, hi, sign;
        shl.b32 lo, $2, 7;
        and.b32 lo, lo, 0x80808080;
        prmt.b32 $0, lo, hi, 0x5140;
        prmt.b32 $1, lo, hi, 0x7362;
        }""",
        constraints="=r,=r,r",
        args=[raw],
        dtype=tl.float16,
        is_pure=True,
        pack=4,
    )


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
    WIDE_OFFSETS: tl.constexpr,
):
    index_t: tl.constexpr = tl.int64 if WIDE_OFFSETS else tl.int32
    pid = tl.program_id(0).to(index_t)
    row_tiles = tl.cdiv(m, BLOCK_M)
    rows = (pid % row_tiles) * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = (pid // row_tiles) * BLOCK_N + tl.arange(0, BLOCK_N)
    inner = tl.arange(0, BLOCK_K).to(index_t)
    lhs = a + rows[:, None] * am + inner[None, :] * ak
    rhs = b + cols[:, None] * bn + inner[None, :] * bk

    # Computing B.T @ A.T gives this target a faster matrix layout.
    acc = tl.full((BLOCK_N, BLOCK_M), 0.0, tl.float32)
    for it in range(tl.cdiv(k, BLOCK_K)):
        if m % BLOCK_M == 0 and n % BLOCK_N == 0 and k % BLOCK_K == 0:
            x = tle.load(lhs)
            y = tle.load(rhs)
        else:
            active = inner[None, :] < k - it * BLOCK_K
            x = tle.load(lhs, (rows[:, None] < m) & active, other=0)
            y = tle.load(rhs, (cols[:, None] < n) & active, other=0)
        acc = tl.dot(
            _decode_packed_e4m3fn(y),
            tl.trans(_decode_packed_e4m3fn(x)),
            acc,
            out_dtype=tl.float32,
        )
        lhs += BLOCK_K * ak
        rhs += BLOCK_K * bk
    # Undo both 2**-8 scales after accumulating all K tiles in FP32.
    value = _epilogue(
        tl.trans(acc) * 65536.0,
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
    ptr = out + rows[:, None] * om + cols[None, :] * on
    tl.store(ptr, value, (rows[:, None] < m) & (cols[None, :] < n))


def launch_scaled_mm(a, b, scale_a, scale_b, bias, out, *, fp8_output):
    m, k = a.shape
    if m < 16:
        return launch_vector(a, b, scale_a, scale_b, bias, out, fp8_output=fp8_output)
    n = b.size(1)
    block_m, block_n, block_k = 64, 128, 64
    row_tiles, col_tiles = triton.cdiv(m, block_m), triton.cdiv(n, block_n)
    grid = (row_tiles * col_tiles, 1, 1)
    # Bound even the masked tile offsets in the final iteration. Small
    # problem extents with large strides can also need 64-bit indexing.
    rows, cols, inner = row_tiles * block_m, col_tiles * block_n, k + block_k
    am, ak = a.stride()
    bk, bn = b.stride()
    om, on = out.stride()
    wide_offsets = (
        max(
            rows * am + inner * ak,
            inner * bk + cols * bn,
            rows * om + cols * on,
            rows,
            cols,
            inner,
        )
        >= 2**31
    )
    operands = (a, b, scale_a, scale_b, scale_a if bias is None else bias, out)
    constexprs = (
        m,
        n,
        k,
        am,
        ak,
        bk,
        bn,
        om,
        on,
        0 if bias is None else bias.stride(0),
        bias is not None,
        fp8_output,
        block_m,
        block_n,
        block_k,
        wide_offsets,
    )
    _scaled_mm[grid](*operands, *constexprs, num_warps=4, num_stages=2)
