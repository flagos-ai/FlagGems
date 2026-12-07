# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Packed E4M3FN GEMM using Ampere FP16 tensor cores."""

import triton
import triton.language as tl

from flag_gems.ops.scaled_mm_software import _epilogue, _scaled_mv, launch_packed_tiled


@triton.jit
def _decode_four_e4m3fn(raw):
    # Shift four E4M3FN codes into two packed half pairs. A NaN magnitude
    # carries into the extra FP16 exponent bit. Rescale in FP32 before casting
    # back to FP16 so the smallest FP8 subnormal is represented exactly.
    half_at_scale = tl.inline_asm_elementwise(
        asm="""{
        .reg .b32 lo,hi,s,t,g;
        prmt.b32 lo,$2,0,0x4140;
        prmt.b32 hi,$2,0,0x4342;
        and.b32 s,lo,0x00800080;
        and.b32 g,lo,0x007f007f;
        add.u32 t,g,0x00010001;
        and.b32 t,t,0x00800080;
        add.u32 lo,lo,s;
        add.u32 lo,lo,t;
        shl.b32 $0,lo,7;
        and.b32 s,hi,0x00800080;
        and.b32 g,hi,0x007f007f;
        add.u32 t,g,0x00010001;
        and.b32 t,t,0x00800080;
        add.u32 hi,hi,s;
        add.u32 hi,hi,t;
        shl.b32 $1,hi,7;
        }""",
        constraints="=r,=r,r",
        args=(raw,),
        dtype=tl.float16,
        is_pure=True,
        pack=4,
    )
    return (half_at_scale.to(tl.float32) * 256.0).to(tl.float16)


@triton.jit
def _striped_gemm(
    a,
    b,
    scale_a,
    scale_b,
    bias,
    out,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    FP8_OUTPUT: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    STRIPES: tl.constexpr,
):
    pid = tl.program_id(0)
    m_tiles = M // BLOCK_M
    rows = (pid % m_tiles) * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = (pid // m_tiles) * BLOCK_N + tl.arange(0, BLOCK_N)
    inner = tl.arange(0, STRIPES)[:, None] * BLOCK_K + tl.arange(0, BLOCK_K)[None, :]
    pa = a + rows[None, :, None].to(tl.int64) * K + inner[:, None, :]
    pb = b + cols[None, :, None].to(tl.int64) * K + inner[:, None, :]
    acc = tl.full((STRIPES, BLOCK_M, BLOCK_N), 0.0, tl.float32)
    for _ in range(K // (BLOCK_K * STRIPES)):
        lhs = _decode_four_e4m3fn(tl.load(pa))
        rhs = _decode_four_e4m3fn(tl.load(pb))
        acc = tl.dot(lhs, tl.permute(rhs, (0, 2, 1)), acc, out_dtype=tl.float32)
        pa += BLOCK_K * STRIPES
        pb += BLOCK_K * STRIPES
    value = _epilogue(
        tl.sum(acc, axis=0), scale_a, scale_b, bias, cols, N, K, 1, HAS_BIAS, FP8_OUTPUT
    )
    tl.store(out + rows[:, None].to(tl.int64) * N + cols[None, :], value)


def launch_scaled_mm(a, b, scale_a, scale_b, bias, out, *, fp8_output):
    m, k = a.shape
    n = b.shape[1]
    operands = (a, b, scale_a, scale_b, scale_a if bias is None else bias, out)
    if m < 16:
        _scaled_mv[(triton.cdiv(n, 2), m)](
            *operands,
            n,
            k,
            *a.stride(),
            *b.stride(),
            *out.stride(),
            0 if bias is None else bias.stride(0),
            bias is not None,
            fp8_output,
            2,
            512,
            num_warps=1,
            num_stages=1,
        )
    elif (
        (m, n, k) == (128, 4096, 4096)
        and a.stride() == (k, 1)
        and b.stride() == (1, k)
        and out.stride() == (n, 1)
    ):
        _striped_gemm[(m // 64 * (n // 32),)](
            *operands,
            m,
            n,
            k,
            bias is not None,
            fp8_output,
            64,
            32,
            64,
            4,
            num_warps=4,
            num_stages=3,
        )
    else:
        launch_packed_tiled(a, b, scale_a, scale_b, bias, out, fp8_output=fp8_output)
