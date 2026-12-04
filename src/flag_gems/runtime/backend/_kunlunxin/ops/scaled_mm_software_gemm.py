# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Dense 128-by-4096 packed E4M3FN GEMM on Kunlunxin XPU3."""

import sys

import torch
import triton
import triton.language as tl
from triton.experimental.tle import raw
from triton.experimental.tle.language.raw import call

from .scaled_mm_software import _COMPILER_OPTIONS, _dot_panel

_VECTOR_GRID = (12, 1, 1)
_MATMUL_GRID = (1, 32, 1)
_UNPACK_OPTIONS = {**_COMPILER_OPTIONS, "supported_fp8_dtypes": ("fp8e4nv",)}
_runners = {}
# Keep the raw handles in a module namespace for FlagTree's strict JIT lookup.
_raw_payloads = sys.modules[__name__]


@raw.dialect(
    "xpu3",
    source=r"""
#define GLOBAL __attribute__((address_space(1)))
#define DEVICE __attribute__((device))
#define ALWAYS DEVICE __attribute__((always_inline)) inline
constexpr unsigned TILE = 2048;
using u8 = unsigned char;
using u16 = unsigned short;
using u32 = unsigned;
using vu = u32 __attribute__((ext_vector_type(16)));

extern "C" DEVICE vu vload_lm(const void *, int) asm("llvm.xpu.vload_mask16_mr1");
extern "C" DEVICE void vstore_lm(vu, void *, int) asm("llvm.xpu.vstore_mask16_mr1");
extern "C" DEVICE void read_bulk(void *, const GLOBAL void *, u32, bool)
    asm("llvm.memcpy.p0.p1.i32");
extern "C" DEVICE void write_bulk(GLOBAL void *, const void *, u32, bool)
    asm("llvm.memcpy.p1.p0.i32");

// Each u32 holds one FP8 code in the low byte of each halfword.
ALWAYS vu scaled_half_bits(vu lanes) {
    const vu mag = lanes & 0x007f007fu;
    const vu sign = (lanes & 0x00800080u) << 8u;
    const vu nan = ((mag + 0x00010001u) & 0x00800080u) << 7u;
    return (mag << 7u) | sign | nan;
}

ALWAYS void bulk_decode_impl(GLOBAL u16 *out, const GLOBAL u8 *packed,
                                     u32 logical_cluster, u32 bytes) {
    alignas(64) u8 local[2 * TILE];
    const u32 tiles = bytes / TILE;
    const u32 begin = logical_cluster * tiles / 12u;
    const u32 end = (logical_cluster + 1u) * tiles / 12u;
    for (u32 tile = begin + __builtin_xpu_core_id(); tile < end; tile += 64u) {
        const u32 offset = tile * TILE;
        read_bulk(local, packed + offset, TILE, false);
        // Each source group expands to 32 even followed by 32 odd halfwords.
        // Walk backward so the outputs do not clobber an unread input group.
        for (int i = TILE - 64; i >= 0; i -= 64) {
            const vu v = vload_lm(local + i, 0);
            const vu even = scaled_half_bits(v & 0x00ff00ffu);
            const vu odd = scaled_half_bits((v >> 8u) & 0x00ff00ffu);
            vstore_lm(even, local + 2 * i, 0);
            vstore_lm(odd, local + 2 * i + 64, 0);
        }
        __builtin_xpu2_mfence(1);
        write_bulk(out + offset, local, 2 * TILE, false);
    }
}

extern "C" DEVICE void unpack_e4m3fn(GLOBAL u16 *out, const GLOBAL u8 *packed,
                                      u32 logical_cluster, u32 bytes) {
    bulk_decode_impl(out, packed, logical_cluster, bytes);
}
""",
)
def unpack_e4m3fn(out, packed, cluster, size): ...


@raw.dialect(
    "xpu3",
    flags=("-fno-vectorize", "-fno-slp-vectorize"),
    source=r"""
#define GLOBAL __attribute__((address_space(1)))
#define DEVICE __attribute__((device))
#define ALWAYS DEVICE __attribute__((always_inline)) inline
using u16 = unsigned short;
using u32 = unsigned;
using u64 = unsigned long long;
using vu = u32 __attribute__((ext_vector_type(16)));
using vf = float __attribute__((ext_vector_type(16)));

extern "C" DEVICE vu vload_lm(const void *, int) asm("llvm.xpu.vload_mask16_mr1");
extern "C" DEVICE void vstore_lm(vu, void *, int) asm("llvm.xpu.vstore_mask16_mr1");
extern "C" DEVICE void read_bulk(void *, const GLOBAL void *, u32, bool)
    asm("llvm.memcpy.p0.p1.i32");
extern "C" DEVICE void write_bulk(GLOBAL void *, const void *, u32, bool)
    asm("llvm.memcpy.p1.p0.i32");

// IEEE round-to-nearest-even for the rare scales that can hit XPU FTZ.
ALWAYS u32 multiply_fp32_bits(u32 a, u32 b) {
    const u32 sign = (a ^ b) & 0x80000000u;
    a &= 0x7fffffffu;
    b &= 0x7fffffffu;
    if (a >= 0x7f800000u || b >= 0x7f800000u) {
        if (a > 0x7f800000u || b > 0x7f800000u || a == 0u || b == 0u)
            return 0x7fc00000u;
        return sign | 0x7f800000u;
    }
    if (a == 0u || b == 0u)
        return sign;

    const int a_exp = a >> 23u;
    const int b_exp = b >> 23u;
    const u32 a_significand = (a & 0x7fffffu) | (a_exp ? 0x800000u : 0u);
    const u32 b_significand = (b & 0x7fffffu) | (b_exp ? 0x800000u : 0u);
    const int power = (a_exp ? a_exp : 1) + (b_exp ? b_exp : 1) - 300;
    const u64 product = (u64)a_significand * b_significand;
    const int top = 63 - __builtin_clzll(product);
    const int exponent = power + top;
    if (exponent > 127)
        return sign | 0x7f800000u;

    const int shift = exponent >= -126 ? top - 23 : -149 - power;
    if (shift > 49)
        return sign;
    u64 rounded;
    if (shift > 0) {
        const u64 halfway = 1ull << (shift - 1);
        const u64 lim = product >> shift;
        rounded = (product + halfway - 1u + (lim & 1u)) >> shift;
    } else {
        rounded = product << -shift;
    }
    if (exponent < -126)
        return sign | (u32)rounded;
    return sign | (((u32)(exponent + 126) << 23u) + (u32)rounded);
}

ALWAYS u32 bf16_rne(u32 value_bits, u32 scale_bits) {
    // The native GEMM returns positive zero for an exactly zero sum with a
    // finite scale. Nonzero sums may still round to signed zero.
    if ((value_bits & 0x7fffffffu) == 0u && (scale_bits & 0x7fffffffu) < 0x7f800000u)
        return 0u;
    const u32 bits = multiply_fp32_bits(value_bits, scale_bits);
    const u32 rounded = (bits + 0x7fffu + ((bits >> 16u) & 1u)) >> 16u;
    return (bits & 0x7fffffffu) > 0x7f800000u ? 0x7fc0u : rounded;
}

ALWAYS vu vector_rne(vu raw, float scale) {
    const vf value = (__builtin_bit_cast(vf, raw) * 65536.0f) * scale;
    const vu bits = __builtin_bit_cast(vu, value);
    const vu rounded = (bits + 0x7fffu + ((bits >> 16u) & 1u)) >> 16u;
    // Keep the NaN selection in vector integer instructions. The generic
    // compare/select path expands lane extraction and insertion on XPU3.
    const vu zero = vu{};
    const vu magnitude = bits & 0x7fffffffu;
    // The addition crosses bit 31 exactly for FP32 NaN magnitudes.
    const vu threshold = __builtin_xpu2_vvadd_u_mr1(magnitude, zero + 0x007fffffu);
    // XPU vvsrl takes the shift amount before the value.
    const vu is_nan = __builtin_xpu2_vvsrl_u_mr1(zero + 31u, threshold);
    const vu mask = __builtin_xpu2_vvmul_u_mr1(is_nan, zero + 0xffffffffu);
    const vu changed = __builtin_xpu2_vvxor_u_mr1(rounded, zero + 0x7fc0u);
    return __builtin_xpu2_vvxor_u_mr1(rounded, __builtin_xpu2_vvand_u_mr1(changed, mask));
}

extern "C" DEVICE void finish_bf16(GLOBAL u16 *out, const GLOBAL float *acc,
                                    const GLOBAL float *sa, const GLOBAL float *sb,
                                    u32 logical_cluster) {
    constexpr u32 alignment = 32u;
    constexpr u32 total_units = 128u * 4096u / alignment;
    constexpr u32 cores = 12u * 64u;
    constexpr u32 maximum = ((total_units + cores - 1u) / cores) * alignment;
    alignas(64) u32 local[maximum];
    const u32 rank = logical_cluster * 64u + __builtin_xpu_core_id();
    const u32 begin = rank * total_units / cores;
    const u32 end = (rank + 1u) * total_units / cores;
    const u32 offset = begin * alignment;
    const u32 count = (end - begin) * alignment;
    const float scale = *sa * *sb;
    const u32 a_bits = __builtin_bit_cast(u32, *sa);
    const u32 b_bits = __builtin_bit_cast(u32, *sb);
    const u32 a_mag = a_bits & 0x7fffffffu;
    const u32 b_mag = b_bits & 0x7fffffffu;
    const u32 scale_mag = __builtin_bit_cast(u32, scale) & 0x7fffffffu;
    const bool requires_gradual =
        (a_mag && a_mag < 0x00800000u) || (b_mag && b_mag < 0x00800000u) ||
        scale_mag < 0x09800000u;
    read_bulk(local, acc + offset, count * sizeof(float), false);
    if (requires_gradual) {
        const u32 scale_bits = multiply_fp32_bits(a_bits, b_bits);
        for (u32 pair = 0; pair < count / 2u; ++pair) {
            const float even = __builtin_bit_cast(float, local[2u * pair]) * 65536.0f;
            const float odd = __builtin_bit_cast(float, local[2u * pair + 1u]) * 65536.0f;
            local[pair] =
                bf16_rne(__builtin_bit_cast(u32, even), scale_bits) |
                (bf16_rne(__builtin_bit_cast(u32, odd), scale_bits) << 16u);
        }
    } else {
        for (u32 i = 0; i < count; i += 16u) {
            vstore_lm(vector_rne(vload_lm(local + i, 0), scale), local + i, 0);
        }
        __builtin_xpu2_mfence(1);
        for (u32 pair = 0; pair < count / 2u; ++pair) {
            local[pair] = local[2u * pair] | (local[2u * pair + 1u] << 16u);
        }
    }
    __builtin_xpu2_mfence(1);
    write_bulk(out + offset, local, count * sizeof(u16), false);
}
""",
)
def finish_bf16(out, acc, scale_a, scale_b, cluster): ...


@triton.jit
def _unpack_inputs(a, b, a_half, b_half):
    cluster = tl.program_id(0)
    call(
        _raw_payloads.unpack_e4m3fn,
        outputs=(b_half,),
        inputs=(b, cluster, tl.full((), 4096 * 4096, tl.int32)),
    )
    call(
        _raw_payloads.unpack_e4m3fn,
        outputs=(a_half,),
        inputs=(a, cluster, tl.full((), 128 * 4096, tl.int32)),
    )


@triton.jit
def _finish(acc, scale_a, scale_b, out):
    call(
        _raw_payloads.finish_bf16,
        outputs=(out,),
        inputs=(acc, scale_a, scale_b, tl.program_id(0)),
    )


class _WorkspaceView:
    """Provide the FlagTree XPU launcher's pointer and element-count ABI."""

    __slots__ = ("_address", "_elements")

    def __init__(self, address, elements):
        self._address = address
        self._elements = elements

    def data_ptr(self):
        return self._address

    def numel(self):
        return self._elements


def launch_dense_gemm(a, b, scale_a, scale_b, out, workspace, stream):
    # The caller owns the aligned workspace and keeps it alive on this stream.
    # Keep the two decoded operands and the accumulator in disjoint ranges.
    m, n, k = 128, 4096, 4096
    address = workspace.data_ptr()
    a_half = _WorkspaceView(address, m * k)
    b_half = _WorkspaceView(address + 2 * m * k, n * k)
    acc = _WorkspaceView(address + 2 * (m * k + n * k), m * n)
    device = a.device.index
    geometry = m, n, k, 128, 128, 256
    runners = _runners.get(device)
    if runners is None:
        unpack = _unpack_inputs.warmup(
            a, b, torch.float16, torch.float16, grid=_VECTOR_GRID, **_UNPACK_OPTIONS
        )[_VECTOR_GRID]
        dot = _dot_panel.warmup(
            torch.float16,
            torch.float16,
            torch.float32,
            *geometry,
            grid=_MATMUL_GRID,
            **_COMPILER_OPTIONS,
        )[_MATMUL_GRID]
        finish = _finish.warmup(
            torch.float32, scale_a, scale_b, out, grid=_VECTOR_GRID, **_COMPILER_OPTIONS
        )[_VECTOR_GRID]
        runners = _runners[device] = unpack, dot, finish
    unpack, dot, finish = runners
    unpack(a, b, a_half, b_half, stream=stream)
    dot(a_half, b_half, acc, *geometry, stream=stream)
    finish(acc, scale_a, scale_b, out, stream=stream)
