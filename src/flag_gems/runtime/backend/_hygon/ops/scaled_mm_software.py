# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Packed E4M3FN kernels for Hygon gfx936."""

import torch
import triton
import triton.language as tl

from flag_gems.ops.scaled_mm_software import launch_packed_tiled


@triton.jit
def _pack_e4m3fn_pair(codes):
    raw = codes.to(tl.uint32)
    lanes = (raw & 255) | ((raw & 0xFF00) << 8)
    magnitude = lanes & 0x007F007F
    # Only magnitude 127 carries into bit 7, independently in each lane.
    nan = ((magnitude + 0x00010001) & 0x00800080) >> 7
    halves = ((magnitude << 7) + nan * 0x3E80) | ((lanes & 0x00800080) << 8)
    # The shifted FP8 exponent represents each value at 2**-8 scale. Multiply
    # both halves by 256 before the dot so every nonzero finite half is normal.
    return tl.inline_asm_elementwise(
        "v_pk_mul_f16 $0, $1, $2",
        constraints="=v,v,v",
        args=(halves, tl.full((), 0x5C005C00, tl.uint32)),
        dtype=tl.uint32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def gemv_dot2(
    a, b, scale_a, scale_b, out, K: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr
):
    col = tl.program_id(0) * BN + tl.arange(0, BN)
    pairs = tl.arange(0, BK // 2)
    a16 = a.to(tl.pointer_type(tl.uint16))
    b16 = b.to(tl.pointer_type(tl.uint16))
    acc = tl.full((BN, BK // 2), 0.0, tl.float32)
    for tile in tl.range(0, K // BK, loop_unroll_factor=1):
        offsets = tile * (BK // 2) + pairs
        lhs = _pack_e4m3fn_pair(tl.load(a16 + offsets[None, :]))
        rhs = _pack_e4m3fn_pair(
            tl.load(b16 + col[:, None] * (K // 2) + offsets[None, :])
        )
        lhs, rhs = tl.broadcast(lhs, rhs)
        acc = tl.inline_asm_elementwise(
            "v_dot2_f32_f16 $0, $1, $2, $3",
            constraints="=v,v,v,v",
            args=(lhs, rhs, acc),
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )
    value = tl.sum(acc, axis=1)
    tl.store(out + col, value * (tl.load(scale_a) * tl.load(scale_b)))


@triton.jit
def _load_tile(ptr, rows, pairs, K: tl.constexpr):
    ptr16 = ptr.to(tl.pointer_type(tl.uint16))
    raw = tl.load(ptr16 + rows[:, None].to(tl.int64) * (K // 2) + pairs[None, :])
    scaled = _pack_e4m3fn_pair(raw)
    lo = scaled.to(tl.uint16).to(tl.float16, bitcast=True)
    hi = (scaled >> 16).to(tl.uint16).to(tl.float16, bitcast=True)
    return tl.interleave(lo, hi)


@triton.jit
def gemm(
    a,
    b,
    sa,
    sb,
    out,
    M: tl.constexpr,
    K: tl.constexpr,
    N: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    tile = tl.program_id(0)
    tiles_m: tl.constexpr = tl.cdiv(M, BM)
    row = (tile % tiles_m) * BM + tl.arange(0, BM)
    col = (tile // tiles_m) * (BN * 2) + tl.arange(0, BN)
    other_cols = col + BN
    pairs = tl.arange(0, BK // 2).to(tl.int64)
    acc = tl.full((BM, BN), 0.0, tl.float32)
    acc_other = tl.full((BM, BN), 0.0, tl.float32)
    for tile_k in range(tl.cdiv(K, BK)):
        offsets = pairs + tile_k * (BK // 2)
        lhs = _load_tile(a, row, offsets, K)
        rhs = tl.trans(_load_tile(b, col, offsets, K))
        acc = tl.dot(lhs, rhs, acc, out_dtype=tl.float32)
        rhs_other = tl.trans(_load_tile(b, other_cols, offsets, K))
        acc_other = tl.dot(lhs, rhs_other, acc_other, out_dtype=tl.float32)
    scale = tl.load(sa) * tl.load(sb)
    row_ptr = out + row[:, None].to(tl.int64) * N
    tl.store(row_ptr + col[None, :], acc * scale)
    tl.store(row_ptr + other_cols[None, :], acc_other * scale)


def launch_scaled_mm(a, b, scale_a, scale_b, bias, out, *, fp8_output):
    m, k = a.shape
    n = b.size(1)
    # Aligned pairs and full tiles let these kernels load and store unmasked.
    if (
        bias is not None
        or fp8_output
        or out.dtype != torch.bfloat16
        or (m, k, n) not in {(1, 4096, 4096), (128, 4096, 4096)}
        or not a.is_contiguous()
        or b.stride() != (1, k)
        or not out.is_contiguous()
        or (a.data_ptr() | b.data_ptr()) & 1
    ):
        return launch_packed_tiled(
            a, b, scale_a, scale_b, bias, out, fp8_output=fp8_output
        )
    operands = (a, b, scale_a, scale_b, out)
    if m == 1:
        return gemv_dot2[(n // 2, 1, 1)](
            *operands, *(k, 2, 512), num_warps=1, num_stages=1
        )
    return gemm[(n // 64, 1, 1)](
        *operands, *(m, k, n, 128, 32, 128), num_warps=4, num_stages=2
    )
