# Copyright (c) 2026 BAAI. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exact E4M3FN conversion for SDKs whose FP8 cast supports ties-away only."""

import triton
import triton.language as tl


@triton.jit
def float32_to_fp8e4m3_rne(value):
    """Encode IEEE FP32 as E4M3FN with nearest-even rounding, including subnormals.

    Use integer transport into FP8 so the SDK cannot substitute ties-away
    rounding. Out-of-range values and infinities become canonical signed NaNs,
    matching torch.float8_e4m3fn; signed zero and NaNs keep their sign.
    """
    bits = value.to(tl.float32).to(tl.uint32, bitcast=True)
    sign = (bits >> 24) & 0x80
    magnitude = bits & 0x7FFFFFFF
    exponent = (magnitude >> 23) & 0xFF
    # A normal E4M3FN value retains three mantissa bits and has bias 7.
    normal = ((magnitude + 0x7FFFF + ((magnitude >> 20) & 1)) >> 20).to(tl.int32) - 960
    # E4M3FN subnormals have the fixed quantum 2^-9. Values below
    # 2^-10 round to zero; the exact half-quantum tie also rounds to zero.
    shift = tl.minimum(tl.maximum(141 - exponent.to(tl.int32), 21), 24)
    significand = (magnitude & 0x7FFFFF) | 0x800000
    subnormal = (
        significand + ((1 << (shift - 1)) - 1) + ((significand >> shift) & 1)
    ) >> shift
    subnormal = tl.where(exponent >= 117, subnormal, 0)
    encoded = tl.where(exponent >= 121, tl.minimum(normal, 0x7F), subnormal)
    return (sign | encoded.to(tl.uint32)).to(tl.uint8).to(tl.float8e4nv, bitcast=True)
