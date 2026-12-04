# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Packed E4M3FN GEMM for aligned dense MetaX C550 operands."""

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from flag_gems.ops.scaled_mm_software import _decode_e4m3fn, _epilogue
from flag_gems.ops.scaled_mm_software_tle import launch_vector


@triton.jit
def _decode_pair(word):
    # Each halfword contains one raw FP8 byte. Reinterpret the magnitude
    # as binary16 scaled by 2**-8, then map each E4M3FN NaN to a half NaN.
    magnitudes = word & 0x007F007F
    nan = ((magnitudes + 0x00010001) & 0x00800080) >> 7
    finite = (magnitudes << 7) | ((word & 0x00800080) << 8)
    # 0x4180 changes 0x3f80 (the magnitude bits for FP8 code 127) to
    # 0x7e00 without touching the sign. The halfword products cannot carry.
    return finite ^ (nan * 0x4180)


@triton.jit
def _decode_words(words, ROWS: tl.constexpr, BLOCK_K: tl.constexpr):
    even = _decode_pair(words)
    odd = _decode_pair(words >> 8)
    a = even.to(tl.uint16).to(tl.float16, bitcast=True)
    b = odd.to(tl.uint16).to(tl.float16, bitcast=True)
    c = (even >> 16).to(tl.uint16).to(tl.float16, bitcast=True)
    d = (odd >> 16).to(tl.uint16).to(tl.float16, bitcast=True)
    return tl.reshape(tl.join(tl.join(a, c), tl.join(b, d)), (ROWS, BLOCK_K))


@triton.jit
def _packed_ranks(raw):
    # Match ((byte - 1) & 127) in each byte, so both signed zeros rank last.
    return ((raw | 0x80808080) - 0x01010101) & 0x7F7F7F7F


@triton.jit
def _packed_min(a, b):
    # The extra high bit prevents borrows across adjacent 7-bit ranks.
    top = ((a | 0x80808080) - b) & 0x80808080
    mask = (top - (top >> 7)) | top
    return (a & ~mask) | (b & mask)


@triton.jit
def _reduce_packed_min(words):
    minimum = tl.minimum(words & 127, (words >> 8) & 127)
    minimum = tl.minimum(minimum, (words >> 16) & 127)
    minimum = tl.minimum(minimum, words >> 24)
    return tl.min(minimum, axis=1).to(tl.int32)


@triton.jit
def _scaled_mm(
    a,
    b,
    scale_a,
    scale_b,
    out,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    M: tl.constexpr = 128
    N: tl.constexpr = 4096
    K: tl.constexpr = 4096
    pid = tl.program_id(0)
    rows = (pid % (M // BLOCK_M)) * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = (pid // (M // BLOCK_M)) * BLOCK_N + tl.arange(0, BLOCK_N)
    inner = tl.arange(0, BLOCK_K // 4)
    pa = a.to(tl.pointer_type(tl.uint32)) + rows[:, None] * (K // 4) + inner[None, :]
    pb = b.to(tl.pointer_type(tl.uint32)) + cols[:, None] * (K // 4) + inner[None, :]
    ranks = tl.full((BLOCK_N, BLOCK_K // 4), 0x7F7F7F7F, tl.uint32)
    acc = tl.full((BLOCK_M, BLOCK_N), 0.0, tl.float32)
    for _ in range(K // BLOCK_K):
        x = tl.load(pa)
        y = tl.load(pb)
        rhs = _decode_words(y, BLOCK_N, BLOCK_K)
        ranks = _packed_min(ranks, _packed_ranks(y))
        lhs = _decode_words(x, BLOCK_M, BLOCK_K)
        acc = tl.dot(lhs, tl.trans(rhs), acc, out_dtype=tl.float32)
        pa += BLOCK_K // 4
        pb += BLOCK_K // 4

    # Restore the E4M3FN product quantum before rounding the BF16 output.
    col_min = _reduce_packed_min(ranks)
    exponent = tl.maximum((col_min + 1) >> 3, 1) - 19
    inverse = ((127 - exponent) << 23).to(tl.float32, bitcast=True)
    quantum = ((127 + exponent) << 23).to(tl.float32, bitcast=True)
    acc = libdevice.rint((acc * 65536.0) * inverse[None, :]) * quantum[None, :]
    value = _epilogue(acc, scale_a, scale_b, scale_a, cols, N, K, 0, False, False)
    ptr = out + rows[:, None].to(tl.int64) * N + cols[None, :].to(tl.int64)
    tl.store(ptr, value)


@triton.jit
def _scaled_mm_corrected(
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
):
    pid = tl.program_id(0)
    row_tiles = tl.cdiv(m, BLOCK_M)
    rows = (pid % row_tiles) * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = (pid // row_tiles) * BLOCK_N + tl.arange(0, BLOCK_N)
    inner = tl.arange(0, BLOCK_K).to(tl.int64)
    pa = a + rows[:, None].to(tl.int64) * am + inner[None, :] * ak
    pb = b + cols[:, None].to(tl.int64) * bn + inner[None, :] * bk
    acc = tl.full((BLOCK_M, BLOCK_N), 0.0, tl.float32)
    rhs_min = tl.full((BLOCK_N, BLOCK_K), 127, tl.uint8)
    for it in range(tl.cdiv(k, BLOCK_K)):
        if m % BLOCK_M == 0 and n % BLOCK_N == 0 and k % BLOCK_K == 0:
            x = tl.load(pa)
            y = tl.load(pb)
        else:
            active = inner[None, :] < k - it * BLOCK_K
            x = tl.load(pa, (rows[:, None] < m) & active, other=0)
            y = tl.load(pb, (cols[:, None] < n) & active, other=0)
        # Subtracting one maps both signed zeros to the sentinel 127.
        magnitude = (y - 1).to(tl.uint8) & 127
        rhs_min = tl.minimum(rhs_min, magnitude)
        lhs = _decode_e4m3fn(x, True)
        rhs = tl.trans(_decode_e4m3fn(y, True))
        acc = tl.dot(lhs, rhs, acc, out_dtype=tl.float32)
        pa += BLOCK_K * ak
        pb += BLOCK_K * bk
    # A nonzero E4M3FN value with exponent field E is an integer times
    # 2**(max(E, 1)-10). Every LHS value is an integer times 2**-9.
    # Snap the FP32 matrix-unit sum to its known product quantum before
    # applying the user scales so a residual cannot flip a BF16 tie.
    col_min = tl.min(rhs_min, axis=1).to(tl.int32)
    exponent = tl.maximum((col_min + 1) >> 3, 1) - 19
    inverse = ((127 - exponent) << 23).to(tl.float32, bitcast=True)
    quantum = ((127 + exponent) << 23).to(tl.float32, bitcast=True)
    acc = libdevice.rint((acc * 65536.0) * inverse[None, :]) * quantum[None, :]
    value = _epilogue(
        acc, scale_a, scale_b, bias, cols, n, k, bias_stride, HAS_BIAS, FP8_OUTPUT
    )
    ptr = out + rows[:, None].to(tl.int64) * om + cols[None, :].to(tl.int64) * on
    tl.store(ptr, value, (rows[:, None] < m) & (cols[None, :] < n))


def launch_scaled_mm(a, b, scale_a, scale_b, bias, out, *, fp8_output):
    m, k = a.shape
    n = b.shape[1]
    if m < 16:
        return launch_vector(a, b, scale_a, scale_b, bias, out, fp8_output=fp8_output)
    if (
        fp8_output
        or bias is not None
        or out.dtype != torch.bfloat16
        or a.shape != (128, 4096)
        or b.shape != (4096, 4096)
        or out.shape != (128, 4096)
        or not a.is_contiguous()
        or b.stride() != (1, 4096)
        or not out.is_contiguous()
        or a.data_ptr() % 4
        or b.data_ptr() % 4
    ):
        block_m = min(128, triton.next_power_of_2(m))
        grid = (triton.cdiv(m, block_m) * triton.cdiv(n, 64),)
        _scaled_mm_corrected[grid](
            a,
            b,
            scale_a,
            scale_b,
            scale_a if bias is None else bias,
            out,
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
            64,
            64,
            num_warps=4,
            num_stages=2,
            pipeline="cpasync",
        )
        return

    _scaled_mm[(64,)](
        a,
        b,
        scale_a,
        scale_b,
        out,
        128,
        64,
        64,
        num_warps=4,
        num_stages=2,
        pipeline="cpasync",
    )
