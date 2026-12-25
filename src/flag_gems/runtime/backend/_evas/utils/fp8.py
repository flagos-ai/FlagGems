# Copyright (c) 2026 BAAI. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared EVAS FP8 conversion, scale rounding, and output allocation."""

import torch
import triton
import triton.language as tl

from .double_die import is_stream_capturing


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


@triton.jit
def ceil_scale_power_of_two(value):
    # The lower bound makes finite scales positive normal FP32 values.
    # Carry a nonzero mantissa into the exponent; exact powers remain unchanged.
    value = tl.maximum(tl.abs(value), 1e-10)
    bits = value.to(tl.uint32, bitcast=True)
    rounded = (bits + 0x007FFFFF) & 0x7F800000
    return tl.where(value < float("inf"), rounded.to(tl.float32, bitcast=True), value)


def allocate_group_quant_outputs(x, groups_per_row, dtype, column_major, dual):
    rows = x.shape[0]
    scale_shape = [groups_per_row, rows] if column_major else [rows, groups_per_row]
    single_owner = rows <= 1 or (rows <= 16 and is_stream_capturing(x.device))
    if dual and not single_owner:
        q = torch.ops.lpu.empty_with_format(
            list(x.shape),
            dtype=dtype,
            device=x.device,
            split_dim=0,
        )
        backing = torch.ops.lpu.empty_with_format(
            scale_shape,
            dtype=torch.float32,
            device=x.device,
            split_dim=1 if column_major else 0,
        )
    elif dual:
        q = torch.ops.lpu.empty_with_format(
            list(x.shape),
            dtype=dtype,
            device=x.device,
            split_dim=None,
            die_affinity=0,
        )
        backing = torch.ops.lpu.empty_with_format(
            scale_shape,
            dtype=torch.float32,
            device=x.device,
            split_dim=None,
            die_affinity=0,
        )
    else:
        q = torch.empty(x.shape, dtype=dtype, device=x.device)
        backing = torch.empty(scale_shape, dtype=torch.float32, device=x.device)
    return q, backing.t() if column_major else backing, backing
