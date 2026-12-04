# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""FlagTree E4M3FN GEMM for Iluvatar BI-V150."""

from functools import lru_cache

import torch
import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.iluvatar import (
    IluvatarBlockedLayout,
    IluvatarDotOperandLayout,
    IluvatarMMALayout,
    IluvatarSwizzledSharedLayout,
)
from triton.experimental.gluon.iluvatar.ivcore11 import async_copy, mma

from flag_gems.ops.scaled_mm_software import launch_packed_tiled
from flag_gems.ops.scaled_mm_software_tle import _scaled_mv

_BLOCK_M = 128
_BLOCK_N = 128
_BLOCK_K = 128


@lru_cache(maxsize=1)
def _layouts():
    # The streaming memory engine transfers 64 contiguous bytes per row.
    paired = ([4, 2], [4, 16], [8, 2], [1, 0])
    accumulator = IluvatarMMALayout([1, 0], [4, 4], [16, 16, 16])
    return (
        IluvatarBlockedLayout(*paired),
        IluvatarBlockedLayout(*paired, is_sme=True, sme_warps_per_cta=[8, 2]),
        IluvatarSwizzledSharedLayout(32, 1, 1, [1, 0], use_tcu=True),
        accumulator,
        IluvatarDotOperandLayout(0, accumulator, 2),
        IluvatarDotOperandLayout(1, accumulator, 2),
        gl.BlockedLayout([1, 2], [4, 16], [4, 4], [1, 0]),
        gl.BlockedLayout(*paired),
    )


@gluon.jit
def _decode_pairs(raw, ROWS: gl.constexpr, BLOCK_K: gl.constexpr, IS_A: gl.constexpr):
    # Each word contains two E4M3FN bytes. The FP16 values retain their exact
    # significands at 2**-8 scale, including subnormals and signed zeros.
    word = raw.to(gl.uint32)
    if IS_A:
        magnitude = word & 0x7F7F
        lo = (word & 0x0101) << 7
        hi = (
            ((magnitude >> 1) & 0x3F3F)
            | (word & 0x8080)
            | (((magnitude + 0x0101) & 0x8080) >> 1)
        )
        bits = (
            (lo & 0xFF)
            | ((hi & 0xFF) << 8)
            | ((lo & 0xFF00) << 8)
            | ((hi & 0xFF00) << 16)
        )
    else:
        pair = (word & 0xFF) | ((word & 0xFF00) << 8)
        magnitude = pair & 0x007F007F
        sign = pair & 0x00800080
        nan = (magnitude + 0x00010001) & 0x00800080
        bits = (pair + sign + nan) << 7
    low = bits.to(gl.uint16).to(gl.float16, bitcast=True)
    high = (bits >> 16).to(gl.uint16).to(gl.float16, bitcast=True)
    return gl.reshape(gl.join(low, high), (ROWS, BLOCK_K))


@gluon.jit
def _encode_e4m3fn(value):
    bits = value.to(gl.uint32, bitcast=True)
    magnitude = bits & 0x7FFFFFFF
    exponent = (magnitude >> 23).to(gl.int32) - 120
    shift = gl.minimum(20 + gl.maximum(1 - exponent, 0), 31).to(gl.uint32)
    significand = (magnitude & 0x7FFFFF) | 0x800000
    unit = (shift * 0 + 1) << shift
    rounded = significand >> shift
    remainder = significand & (unit - 1)
    half = unit >> 1
    round_up = (remainder > half) | ((remainder == half) & ((rounded & 1) != 0))
    code = ((gl.maximum(exponent, 1) - 1).to(gl.uint32) << 3) + rounded + round_up
    code = gl.where(magnitude > 0x7F800000, 0x7F, gl.minimum(code, 0x7E))
    return (code | ((bits >> 24) & 0x80)).to(gl.uint8)


@gluon.jit
def _copy_b(memory, ptr, offset, k: gl.constexpr):
    async_copy.async_copy_global_to_shared(memory, ptr + offset // 2, k // 2)
    async_copy.commit_group()


@gluon.jit
def _accumulate(
    a,
    b,
    acc,
    lhs_layout: gl.constexpr,
    rhs_layout: gl.constexpr,
    b_read_layout: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
):
    # Compute B.T @ A.T to match the matrix-unit operand layouts.
    lhs = gl.convert_layout(
        _decode_pairs(b.load(b_read_layout), BLOCK_N, BLOCK_K, False), lhs_layout
    )
    rhs = gl.convert_layout(
        gl.permute(_decode_pairs(a, BLOCK_M, BLOCK_K, True), (1, 0)), rhs_layout
    )
    return mma(lhs, rhs, acc)


@gluon.jit
def _scaled_mm(
    a,
    b,
    scale_a,
    scale_b,
    bias,
    out,
    m: gl.constexpr,
    n: gl.constexpr,
    k: gl.constexpr,
    BLOCK_M: gl.constexpr,
    BLOCK_N: gl.constexpr,
    BLOCK_K: gl.constexpr,
    a_layout: gl.constexpr,
    b_copy_layout: gl.constexpr,
    shared_layout: gl.constexpr,
    accumulator_layout: gl.constexpr,
    lhs_layout: gl.constexpr,
    rhs_layout: gl.constexpr,
    output_layout: gl.constexpr,
    b_read_layout: gl.constexpr,
    HAS_BIAS: gl.constexpr,
    FP8_OUTPUT: gl.constexpr,
):
    pid = gl.program_id(0)
    m_tile = pid % (m // BLOCK_M)
    n_tile = pid // (m // BLOCK_M)
    rows = m_tile * BLOCK_M + gl.arange(0, BLOCK_M, layout=gl.SliceLayout(1, a_layout))
    cols = n_tile * BLOCK_N + gl.arange(
        0, BLOCK_N, layout=gl.SliceLayout(1, b_copy_layout)
    )
    a_inner = gl.arange(0, BLOCK_K // 2, layout=gl.SliceLayout(0, a_layout))
    b_inner = gl.arange(0, BLOCK_K // 2, layout=gl.SliceLayout(0, b_copy_layout))
    a_ptr = (
        a.to(gl.pointer_type(gl.int16)) + rows[:, None] * (k // 2) + a_inner[None, :]
    )
    b_ptr = (
        b.to(gl.pointer_type(gl.int16)) + cols[:, None] * (k // 2) + b_inner[None, :]
    )
    b_even = gl.allocate_shared_memory(gl.int16, (BLOCK_N, BLOCK_K // 2), shared_layout)
    b_odd = gl.allocate_shared_memory(gl.int16, (BLOCK_N, BLOCK_K // 2), shared_layout)
    acc = gl.full((BLOCK_N, BLOCK_M), 0.0, gl.float32, layout=accumulator_layout)

    # Load A while the asynchronous copy of packed B is in flight.
    _copy_b(b_even, b_ptr, 0, k)
    a_even = gl.load(a_ptr)
    for offset in range(0, k, 2 * BLOCK_K):
        _copy_b(b_odd, b_ptr, offset + BLOCK_K, k)
        a_odd = gl.load(a_ptr + (offset + BLOCK_K) // 2)
        async_copy.wait_group(1)
        acc = _accumulate(
            a_even,
            b_even,
            acc,
            lhs_layout,
            rhs_layout,
            b_read_layout,
            BLOCK_M,
            BLOCK_N,
            BLOCK_K,
        )
        if offset + 2 * BLOCK_K < k:
            _copy_b(b_even, b_ptr, offset + 2 * BLOCK_K, k)
            a_even = gl.load(a_ptr + (offset + 2 * BLOCK_K) // 2)
            async_copy.wait_group(1)
        else:
            async_copy.wait_group(0)
        acc = _accumulate(
            a_odd,
            b_odd,
            acc,
            lhs_layout,
            rhs_layout,
            b_read_layout,
            BLOCK_M,
            BLOCK_N,
            BLOCK_K,
        )

    # Undo both 2**-8 scales and narrow before converting the output layout.
    scale = gl.load(scale_a) * gl.load(scale_b)
    acc *= 65536.0
    acc *= scale
    if HAS_BIAS:
        bias_cols = n_tile * BLOCK_N + gl.arange(
            0, BLOCK_N, layout=gl.SliceLayout(1, accumulator_layout)
        )
        acc += gl.load(bias + bias_cols)[:, None]
    if FP8_OUTPUT:
        acc = _encode_e4m3fn(acc)
    else:
        acc = acc.to(out.dtype.element_ty)
    values = gl.convert_layout(gl.permute(acc, (1, 0)), output_layout)
    out_rows = m_tile * BLOCK_M + gl.arange(
        0, BLOCK_M, layout=gl.SliceLayout(1, output_layout)
    )
    out_cols = n_tile * BLOCK_N + gl.arange(
        0, BLOCK_N, layout=gl.SliceLayout(0, output_layout)
    )
    gl.store(out + out_rows[:, None] * n + out_cols[None, :], values)


def launch_scaled_mm(a, b, scale_a, scale_b, bias, out, *, fp8_output):
    m, k = a.shape
    n = b.size(1)
    if not m or not n:
        return
    operands = (a, b, scale_a, scale_b, scale_a if bias is None else bias, out)
    if m < 16:
        block_n, block_k = 4, 256
        constants = (
            n,
            k,
            *a.stride(),
            *b.stride(),
            *out.stride(),
            0 if bias is None else bias.stride(0),
            bias is not None,
            fp8_output,
            block_n,
            block_k,
        )
        _scaled_mv[(triton.cdiv(n, block_n), m, 1)](
            *operands, *constants, num_warps=2, num_stages=1
        )
        return

    if (
        m % _BLOCK_M
        or n % _BLOCK_N
        or not k
        or k % (2 * _BLOCK_K)
        or a.dtype != torch.uint8
        or b.dtype != torch.uint8
        or a.stride() != (k, 1)
        or b.stride() != (1, k)
        or out.stride() != (n, 1)
        or (bias is not None and bias.stride(0) != 1)
        or a.data_ptr() % 2
        or b.data_ptr() % 64
        or max(m * k, n * k, m * n) >= 2**31
    ):
        return launch_packed_tiled(
            a, b, scale_a, scale_b, bias, out, fp8_output=fp8_output
        )

    grid = (m // _BLOCK_M * (n // _BLOCK_N), 1, 1)
    constants = (
        m,
        n,
        k,
        _BLOCK_M,
        _BLOCK_N,
        _BLOCK_K,
        *_layouts(),
        bias is not None,
        fp8_output,
    )
    _scaled_mm[grid](*operands, *constants, num_warps=16, num_stages=1)
