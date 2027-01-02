# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import logging
import math
import struct
from functools import partial

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.runtime.backend._ascend.utils import CORE_NUM

from .float_power_tensor_tensor import (
    _apply_mantissa_residual,
    _dispatch,
    _exp2_reduced,
    _load_exponent,
    _multiply_with_residual,
    _scalar_on_device,
    _scaled_double,
)

logger = logging.getLogger(__name__)


@triton.jit(do_not_specialize=["n", "log_hi", "log_lo"])
def _scalar_base_kernel(
    exponent,
    out,
    n,
    log_hi,
    log_lo,
    BASE_NEG: tl.constexpr,
    INPUT_NEG: tl.constexpr,
    WIDE_INDEX: tl.constexpr,
    BLOCK: tl.constexpr,
):
    count = n.to(tl.int64) if WIDE_INDEX else n
    for tile in range(tl.program_id(0), tl.cdiv(count, BLOCK), tl.num_programs(0)):
        start = (tile.to(tl.int64) if WIDE_INDEX else tile) * BLOCK
        idx = start + tl.arange(0, BLOCK)
        x, _, zero, nan, inf, _, integral, odd = _load_exponent(
            exponent, idx, idx < count, "", INPUT_NEG
        )
        product, err = _multiply_with_residual(x, log_hi)
        # Reduce only values near the representable Double exponent range.
        # An infinite product can have a NaN error term, even for finite x.
        in_range = tl.abs(product) < 1200.0
        y = tl.where(in_range, product, 0.0)
        tail = tl.where(in_range, err + x * log_lo, 0.0)
        scale = tl.floor(y + 0.5).to(tl.int32)
        r = y - scale.to(tl.float32) + tail
        magnitude, residual = _exp2_reduced(r)
        hi, lo = _scaled_double(magnitude, scale, True)
        hi, lo = _apply_mantissa_residual(hi, lo, magnitude, residual, scale)
        # A rounded FP32 mantissa can cross a Double boundary.
        below = (scale == 1024) & (r < 0) & (hi == 0x7FF00000)
        above = (scale == -1075) & (r > 0) & (lo == 0)
        hi = tl.where(below, 0x7FEFFFFF, hi)
        lo = tl.where(below, 0xFFFFFFFF, tl.where(above, 1, lo))
        hi = tl.where(in_range, hi, tl.where(product > 0, 0x7FF00000, 0))
        lo = tl.where(in_range, lo, 0)
        if BASE_NEG:
            hi |= tl.where(integral & odd & ~inf, 0x80000000, 0).to(tl.uint32)
            nan |= ~integral & ~inf
        hi = tl.where(zero, 0x3FF00000, tl.where(nan, 0x7FF80000, hi))
        lo = tl.where(zero | nan, 0, lo)
        pos = 2 * start + tl.arange(0, 2 * BLOCK)
        tl.store(
            out + pos, tl.interleave(lo.to(tl.int32), hi.to(tl.int32)), pos < 2 * count
        )


def _flat_power(scalar, exponent, *, value):
    # Compute log2 once from the full Python Double. Rounding the base first
    # loses, for example, the distinction between 1 and its next neighbour.
    log = math.log2(abs(value))
    head = struct.unpack("f", struct.pack("f", log))[0]
    # Close to a power of two, subtracting an integer from a rounded log
    # can erase the side of the overflow boundary. Scale the input exactly.
    tail = (
        math.log2(math.ldexp(abs(value), -int(head)))
        if head.is_integer()
        else log - head
    )
    out = torch.empty(exponent.shape, device=exponent.device, dtype=torch.float64)
    n = exponent.numel()
    if n:
        block = 128 if n <= CORE_NUM * 128 else 1024
        grid = min(CORE_NUM, triton.cdiv(n, block))
        with torch_device_fn.device(exponent.device):
            _scalar_base_kernel[(grid,)](
                exponent,
                out.reshape(-1).view(torch.int32),
                n,
                head,
                tail,
                value < 0,
                exponent.is_neg(),
                2 * (n + block) >= 2**31,
                block,
                enable_fp_fusion=False,
            )
    return out


def float_power_scalar_tensor(A, exponent):
    logger.debug("GEMS_ASCEND FLOAT_POWER_SCALAR_TENSOR")
    scalar = _scalar_on_device(A, exponent.device)
    forward = None
    if (
        exponent.dtype in (torch.float16, torch.float32, torch.bfloat16)
        and exponent.is_contiguous()
        and not isinstance(A, complex)
        and math.isfinite(A)
        and abs(A) not in (0, 1)
    ):
        # Keep the original scalar words for the shared autograd function.
        forward = partial(_flat_power, value=float(A))
    return _dispatch(scalar, exponent, forward)
