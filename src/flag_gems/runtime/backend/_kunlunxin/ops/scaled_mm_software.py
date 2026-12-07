# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Packed E4M3FN scaled GEMM for the Kunlunxin XPU3 P800."""

import sys

import torch
import triton
import triton.language as tl
from triton.experimental.tle import raw as tle_raw
from triton.experimental.tle.language import gpu as tle_gpu
from triton.experimental.tle.language.raw import call as raw_call

from flag_gems.ops.scaled_mm_software import _epilogue
from flag_gems.runtime import torch_device_fn

_COMPILER_OPTIONS = {"num_warps": 1, "num_stages": 1, "groups_per_cluster": 1}
# E4M3FN operands are opaque byte buffers in the raw implementation.
_GEMV_OPTIONS = {**_COMPILER_OPTIONS, "supported_fp8_dtypes": ("fp8e4nv",)}
_PANEL_N = 128
_VECTOR_WIDTH = 1024
_GEMV_GRID = (12, 1, 1)
_gemv_runners = {}
# FlagTree resolves raw handles through module attributes in strict JIT mode.
_raw_payloads = sys.modules[__name__]


@tle_raw.dialect(
    "xpu3",
    source=r"""
#define GLOBAL __attribute__((address_space(1)))
#define DEVICE __attribute__((device))
#define ALWAYS DEVICE __attribute__((always_inline)) inline
using u8 = unsigned char;
using u16 = unsigned short;
using u32 = unsigned;
using vu = u32 __attribute__((ext_vector_type(16)));
using vf = float __attribute__((ext_vector_type(16)));
using vh = _Float16 __attribute__((ext_vector_type(32)));

extern "C" DEVICE vu vload_lm(const void *, int) asm("llvm.xpu.vload_mask16_mr1");

extern "C" DEVICE void copy_global(void *, const GLOBAL void *, u32, bool)
    asm("llvm.memcpy.p0.p1.i32");

ALWAYS void copy_gm_to_lm(void *local, const GLOBAL void *global, u32 bytes) {
    copy_global(local, global, bytes, false);
}

ALWAYS vh decode_pairs(vu lanes) {
    // Reinterpret both FP8 magnitudes as binary16 scaled by 2^-8.
    // Preserve the signs and turn each magnitude code 127 into a half NaN.
    const vu mag = lanes & 0x007f007fu;
    const vu sign = (lanes & 0x00800080u) << 8u;
    const vu nan = ((mag + 0x00010001u) & 0x00800080u) << 7u;
    return __builtin_bit_cast(vh, (mag << 7u) | sign | nan);
}

extern "C" DEVICE void vstore_lm(vu, void *, int) asm("llvm.xpu.vstore_mask16_mr1");

ALWAYS void accumulate(vh lhs, vu b, vf &low, vf &high) {
    const vh rhs = decode_pairs(b & 0x00ff00ffu);
    low = __builtin_xpu2_vvmac_f_mr1_rn(
        __builtin_xpu3_vhalf2float_l_rn(lhs), __builtin_xpu3_vhalf2float_l_rn(rhs), low);
    high = __builtin_xpu2_vvmac_f_mr1_rn(
        __builtin_xpu3_vhalf2float_h_rn(lhs), __builtin_xpu3_vhalf2float_h_rn(rhs), high);
}

extern "C" DEVICE void _raw_gemv(GLOBAL u16 *result, const GLOBAL u8 *left,
                                    const GLOBAL u8 *right,
                                    const GLOBAL float *scale_a,
                                    const GLOBAL float *scale_b,
                                    u32 logical_cluster) {
    alignas(64) u8 local_a[4096];
    alignas(64) u8 local_b[2048];
    // All 64 cores execute each raw program. Give each core disjoint output
    // columns and spread the tail across all 12 clusters.
    const u32 first = logical_cluster * 4096u / 12u + __builtin_xpu_core_id();
    const u32 end = (logical_cluster + 1) * 4096u / 12u;
    float partial[6] = {};
    for (u32 tile = 0; tile < 4096; tile += 2048) {
        copy_gm_to_lm(local_a, left + tile, 2048);
        // Expand backward so the expanded half vectors cannot overwrite unread packed bytes.
        for (int i = 2048 - 64; i >= 0; i -= 64) {
            const vu packed = vload_lm(local_a + i, 0);
            const vu even = __builtin_bit_cast(vu, decode_pairs(packed & 0x00ff00ffu));
            const vu odd = __builtin_bit_cast(vu, decode_pairs((packed >> 8u) & 0x00ff00ffu));
            vstore_lm(even, local_a + 2 * i, 0);
            vstore_lm(odd, local_a + 2 * i + 64, 0);
        }
        __builtin_xpu2_mfence(1);
        for (u32 row = first, p = 0; row < end; row += 64, ++p) {
            copy_gm_to_lm(local_b, right + row * 4096 + tile, 2048);
            vf low_even{}, high_even{}, low_odd{}, high_odd{};
            for (u32 i = 0; i < 2048; i += 64) {
                const vh even = __builtin_bit_cast(vh, vload_lm(local_a + 2 * i, 0));
                const vh odd = __builtin_bit_cast(vh, vload_lm(local_a + 2 * i + 64, 0));
                const vu b = vload_lm(local_b + i, 0);
                accumulate(even, b, low_even, high_even);
                accumulate(odd, b >> 8u, low_odd, high_odd);
            }
            const vf value = (low_even + high_even) + (low_odd + high_odd);
            // XPU3 LLVM cannot select a vector extraction with a runtime lane.
            // Use constant lanes and preserve the original FP32 addition order.
            float subtotal = 0.0f;
            subtotal += value[0];
            subtotal += value[1];
            subtotal += value[2];
            subtotal += value[3];
            subtotal += value[4];
            subtotal += value[5];
            subtotal += value[6];
            subtotal += value[7];
            subtotal += value[8];
            subtotal += value[9];
            subtotal += value[10];
            subtotal += value[11];
            subtotal += value[12];
            subtotal += value[13];
            subtotal += value[14];
            subtotal += value[15];
            partial[p] += subtotal;
        }
    }
    const float scale = *scale_a * *scale_b;
    for (u32 row = first, p = 0; row < end; row += 64, ++p) {
        // Restore the product scale before rounding to BF16.
        const u32 bits = __builtin_bit_cast(u32, (partial[p] * 65536.0f) * scale);
        const u32 rounded = (bits + 32767u + ((bits >> 16u) & 1u)) >> 16u;
        result[row] = ((bits & 0x7fffffffu) > 0x7f800000u) ? 0x7fc0u : rounded;
    }
}
""",
)
def _raw_gemv(out, a, b, scale_a, scale_b, pid): ...


@triton.jit
def _packed_gemv(a, b, scale_a, scale_b, out):
    raw_call(
        _raw_payloads._raw_gemv,
        outputs=(out,),
        inputs=(a, b, scale_a, scale_b, tl.program_id(0)),
    )


def _launch_packed_gemv(a, b, scale_a, scale_b, out, stream):
    # The caller fixes the shape, dtypes and address alignment. Keep only the
    # runner per device and pick up its current stream on every invocation.
    operands = a, b, scale_a, scale_b, out
    key = a.device.index, a.dtype
    runner = _gemv_runners.get(key)
    if runner is None:
        kernel = _packed_gemv.warmup(*operands, grid=_GEMV_GRID, **_GEMV_OPTIONS)
        runner = kernel[_GEMV_GRID]
        _gemv_runners[key] = runner
    runner(*operands, stream=stream)


@triton.jit
def _to_bf16_bits(value):
    # SDNN's BF16 store can truncate FP32 ties. Round once on the vector unit.
    bits = value.to(tl.uint32, bitcast=True)
    rounded = (bits + 32767 + ((bits >> 16) & 1)) >> 16
    nan = (bits & 0x7FFFFFFF) > 0x7F800000
    return tl.where(nan, 0x7FC0, rounded).to(tl.uint16)


@triton.jit
def _decode_e4m3fn(raw):
    raw = raw.to(tl.int32)
    mag = raw & 127
    normal = (mag + 120 * 8) << 20
    subnormal = ((mag & 7).to(tl.float32) * (1 / 512.0)).to(tl.int32, bitcast=True)
    mask = 0 - (mag >= 8).to(tl.int32)
    nan = (0 - (mag == 127).to(tl.int32)) & 0x7FC00000
    bits = (normal & mask) | (subnormal & ~mask) | ((raw >> 7) << 31) | nan
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def _scaled_vector(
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
    SB: tl.constexpr,
    BIAS: tl.constexpr,
    FP8: tl.constexpr,
    BF16: tl.constexpr,
    WIDTH: tl.constexpr,
):
    pos = tl.program_id(0).to(tl.int64) * WIDTH + tl.arange(0, WIDTH)
    row = tl.minimum(pos // N, M - 1).to(tl.int64)
    col = (pos % N).to(tl.int64)
    acc = tl.full((WIDTH,), 0.0, tl.float32)
    for inner in range(K):
        x = tl.load(a + row * AM + inner * AK)
        y = tl.load(b + col * BN + inner * BK)
        acc = tl.fma(_decode_e4m3fn(x), _decode_e4m3fn(y), acc)
    value = _epilogue(acc, scale_a, scale_b, bias, col, N, K, SB, BIAS, FP8)
    if BF16:
        value = _to_bf16_bits(value)
    tl.store(out + row * OM + col * ON, value, pos < M * N)


@triton.jit
def _unpack_panel(source, dest, offset, SIZE: tl.constexpr, WIDTH: tl.constexpr):
    indices = tl.program_id(0) * WIDTH + tl.arange(0, WIDTH)
    raw = tl.load(source + offset + indices, indices < SIZE, other=0)
    tl.store(dest + indices, _decode_e4m3fn(raw).to(tl.float16), indices < SIZE)


@triton.jit
def _dot_panel(
    a,
    b,
    out,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    kk = tl.arange(0, BK)
    accum = tl.full((BM, BN), 0, tl.float32)
    for i in tle_gpu.pipeline(0, K // BK, num_stages=1):
        z = i * BK + kk
        aa = tl.load(a + rows[:, None] * K + z[None, :])
        bb = tl.load(b + cols[:, None] * K + z[None, :])
        accum += tl.dot(aa, tl.trans(bb), out_dtype=tl.float32)
    tl.store(out + rows[:, None] * N + cols[None, :], accum)


@triton.jit
def _write_panel(
    panel,
    scale_a,
    scale_b,
    bias,
    out,
    n_start,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    PANEL: tl.constexpr,
    OM: tl.constexpr,
    ON: tl.constexpr,
    SB: tl.constexpr,
    BIAS: tl.constexpr,
    FP8: tl.constexpr,
    BF16: tl.constexpr,
    WIDTH: tl.constexpr,
):
    pos = tl.program_id(0) * WIDTH + tl.arange(0, WIDTH)
    row = tl.minimum(pos // PANEL, M - 1).to(tl.int64)
    col = (pos % PANEL + n_start).to(tl.int64)
    acc = tl.load(panel + pos, pos < M * PANEL, other=0)
    value = _epilogue(acc, scale_a, scale_b, bias, col, N, K, SB, BIAS, FP8)
    if BF16:
        value = _to_bf16_bits(value)
    tl.store(out + row * OM + col * ON, value, pos < M * PANEL)


def _compile_runner(kernel, grid, *args):
    # XPU FlagTree reports the null stream. Warm up without a launch, then bind
    # the compiled runner to PyTorch's real current stream even on the first call.
    return kernel.warmup(*args, grid=grid, **_COMPILER_OPTIONS)[grid]


def _panel_scaled_mm(a, b, scale_a, scale_b, bias, out, epi, current_stream):
    m, k = a.shape
    n = b.size(1)
    stream = current_stream.cuda_stream
    panel_n = _PANEL_N
    width = _VECTOR_WIDTH
    bm = 1 if m == 1 else 32
    a_half = torch.empty((m, k), dtype=torch.float16, device=a.device)
    b_half = torch.empty((panel_n, k), dtype=torch.float16, device=b.device)
    panel = torch.empty((m, panel_n), dtype=torch.float32, device=out.device)
    a_layout = m * k, width
    b_layout = panel_n * k, width
    epi_layout = m, n, k, panel_n, *out.stride(), *epi, width
    dot_args = a_half, b_half, panel, m, panel_n, k, bm, 128, 64

    unpack_a = _compile_runner(
        _unpack_panel, (triton.cdiv(m * k, width), 1, 1), a, a_half, 0, *a_layout
    )
    unpack_b = _compile_runner(
        _unpack_panel,
        (triton.cdiv(panel_n * k, width), 1, 1),
        b,
        b_half,
        0,
        *b_layout,
    )
    mul = _compile_runner(_dot_panel, (m // bm, panel_n // 128, 1), *dot_args)
    write = _compile_runner(
        _write_panel,
        (triton.cdiv(m * panel_n, width), 1, 1),
        panel,
        scale_a,
        scale_b,
        bias,
        out,
        0,
        *epi_layout,
    )
    try:
        unpack_a(a, a_half, 0, *a_layout, stream=stream)
        for start in range(0, n, panel_n):
            unpack_b(b, b_half, start * k, *b_layout, stream=stream)
            mul(*dot_args, stream=stream)
            write(panel, scale_a, scale_b, bias, out, start, *epi_layout, stream=stream)
    finally:
        # The ordinary Kunlunxin allocator can reuse free blocks across streams.
        # Retain all three scratch buffers until their current-stream work ends.
        current_stream.synchronize()


def launch_scaled_mm(a, b, scale_a, scale_b, bias, out, *, fp8_output):
    m, k = a.shape
    n = b.size(1)
    if not m or not n:
        return
    current_stream = torch_device_fn.current_stream(a.device.index)
    stream = current_stream.cuda_stream
    # A zero handle selects the XPU default stream.
    if stream is None:
        raise RuntimeError("FP8 scaled GEMM requires a current XPU stream")
    bf16 = out.dtype == torch.bfloat16
    # The raw kernel uses aligned loads and writes contiguous BF16 storage.
    if (
        bf16
        and bias is None
        and m in (1, 128)
        and n == k == 4096
        and a.is_contiguous()
        and b.stride() == (1, k)
        and out.is_contiguous()
        and not (
            a.data_ptr()
            | b.data_ptr()
            | out.data_ptr()
            | scale_a.data_ptr()
            | scale_b.data_ptr()
        )
        & 15
    ):
        if m == 1:
            _launch_packed_gemv(a, b, scale_a, scale_b, out, stream)
        else:
            from .scaled_mm_software_gemm import launch_dense_gemm

            workspace = torch.empty(35 * 1024**2, dtype=torch.uint8, device=a.device)
            try:
                launch_dense_gemm(a, b, scale_a, scale_b, out, workspace, stream)
            finally:
                current_stream.synchronize()
        return
    bias_tensor = scale_a if bias is None else bias
    epi = 0 if bias is None else bias.stride(0), bias is not None, fp8_output, bf16
    target = out.view(torch.uint16) if bf16 else out
    # The panel runners carry flat byte offsets as signed 32-bit arguments.
    if (
        m in (1, 128)
        and k == 4096
        and n % _PANEL_N == 0
        and n * k < 2**31
        and a.stride() == (k, 1)
        and b.stride() == (1, k)
    ):
        _panel_scaled_mm(
            a, b, scale_a, scale_b, bias_tensor, target, epi, current_stream
        )
        return

    width = 64
    args = (
        a,
        b,
        scale_a,
        scale_b,
        bias_tensor,
        target,
        m,
        n,
        k,
        *a.stride(),
        *b.stride(),
        *target.stride(),
        *epi,
        width,
    )
    runner = _compile_runner(_scaled_vector, (triton.cdiv(m * n, width), 1, 1), *args)
    runner(*args, stream=stream)
