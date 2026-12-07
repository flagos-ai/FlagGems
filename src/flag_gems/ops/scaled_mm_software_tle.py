# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""TLE vector reduction over packed E4M3FN inputs."""

import triton
import triton.experimental.tle.language as tle
import triton.language as tl

from flag_gems.ops.scaled_mm_software import _decode_e4m3fn, _epilogue


@triton.jit
def _scaled_mv(
    a,
    b,
    scale_a,
    scale_b,
    bias,
    out,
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
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(1).to(tl.int64)
    cols = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    inner = tl.arange(0, BLOCK_K).to(tl.int64)
    pa = a + row * am + inner[None, :] * ak
    pb = b + cols[:, None].to(tl.int64) * bn + inner[None, :] * bk
    acc = tl.full((BLOCK_N, BLOCK_K), 0.0, tl.float32)
    for it in range(tl.cdiv(k, BLOCK_K)):
        if k % BLOCK_K == 0 and n % BLOCK_N == 0:
            x = tl.load(pa)
            y = tl.load(pb)
        else:
            active = inner[None, :] < k - it * BLOCK_K
            x = tl.load(pa, active, other=0)
            y = tl.load(pb, (cols[:, None] < n) & active, other=0)
        acc += _decode_e4m3fn(x).to(tl.float32) * _decode_e4m3fn(y).to(tl.float32)
        pa += BLOCK_K * ak
        pb += BLOCK_K * bk
    # A single wave owns both TLE tiles on each supported backend.
    lo = tle.extract_tile(acc, index=[0, 0], tile_shape=[BLOCK_N, BLOCK_K // 2])
    hi = tle.extract_tile(acc, index=[0, 1], tile_shape=[BLOCK_N, BLOCK_K // 2])
    value = _epilogue(
        tl.sum(lo + hi, axis=1),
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
    tl.store(out + row * om + cols.to(tl.int64) * on, value, cols < n)


def launch_vector(a, b, scale_a, scale_b, bias, out, *, fp8_output):
    m, k = a.shape
    n = b.shape[1]
    _scaled_mv[(triton.cdiv(n, 2), m)](
        a,
        b,
        scale_a,
        scale_b,
        scale_a if bias is None else bias,
        out,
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
