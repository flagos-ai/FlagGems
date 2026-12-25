# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import logging
import struct
from functools import partial

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.runtime.backend._ascend.utils import CORE_NUM

from .float_power_tensor_tensor import (
    _dispatch,
    _forward,
    _load_base,
    _power_words,
    _scalar_on_device,
)

logger = logging.getLogger(__name__)


@triton.jit(do_not_specialize=["n", "x", "xt", "flags"])
def _scalar_power_kernel(
    base,
    out,
    n,
    x,
    xt,
    flags,
    NEGATIVE: tl.constexpr,
    WIDE_INDEX: tl.constexpr,
    BLOCK: tl.constexpr,
):
    neg = (flags & 1) != 0
    integral = (flags & 2) != 0
    odd = (flags & 4) != 0
    count = n.to(tl.int64) if WIDE_INDEX else n
    for tile in range(tl.program_id(0), tl.cdiv(count, BLOCK), tl.num_programs(0)):
        start = (tile.to(tl.int64) if WIDE_INDEX else tile) * BLOCK
        idx = start + tl.arange(0, BLOCK)
        m, mt, e, negative, is_zero, inf, nan = _load_base(
            base, idx, idx < count, "", NEGATIVE
        )
        hi, lo = _power_words(m, mt, e, x, xt, True, False)
        special = is_zero | inf
        hi = tl.where(special, tl.where(inf ^ neg, 0x7FF00000, 0), hi)
        hi |= tl.where(negative & odd, 0x80000000, 0).to(tl.uint32)
        invalid = nan | (negative & ~special & ~integral)
        hi = tl.where(invalid, 0x7FF80000, hi)
        lo = tl.where(invalid | special, 0, lo)
        pos = 2 * start + tl.arange(0, 2 * BLOCK)
        tl.store(
            out + pos, tl.interleave(lo.to(tl.int32), hi.to(tl.int32)), pos < 2 * count
        )


def _bounded_power(base, scalar, *, value, out=None):
    # Pass the Double exponent as a rounded head and its residual. The
    # original scalar tensor remains available to _dispatch for backward.
    head = struct.unpack("f", struct.pack("f", value))[0]
    integral = value.is_integer()
    odd = integral and int(value) & 1
    flags = (value < 0) | (integral << 1) | (odd << 2)
    if out is None:
        out = torch.empty(base.shape, device=base.device, dtype=torch.float64)
    n = base.numel()
    if n:
        block = 128 if n <= CORE_NUM * 128 else 1024
        grid = min(CORE_NUM, triton.cdiv(n, block))
        with torch_device_fn.device(base.device):
            _scalar_power_kernel[(grid,)](
                base,
                out.reshape(-1).view(torch.int32),
                n,
                head,
                value - head,
                flags,
                base.is_neg(),
                2 * (n + block) >= 2**31,
                block,
                enable_fp_fusion=False,
            )
    return out


def float_power_tensor_scalar(A, exponent):
    logger.debug("GEMS_ASCEND FLOAT_POWER_TENSOR_SCALAR")
    scalar = _scalar_on_device(exponent, A.device)
    return _dispatch(A, scalar, _select_forward(A, exponent, scalar))


def _select_forward(A, exponent, scalar):
    forward = _forward
    if A.is_complex() or scalar.is_complex():
        # ATen's specialized powers have different non-finite and axis
        # behavior from exp(exponent * log(A)).
        mode = {
            2: "square",
            3: "cube",
            -2: "inv_square",
            -1: "inverse",
            0.5: "root",
            -0.5: "inv_root",
        }.get(exponent)
        if mode is not None:
            from ._float_power_scalar_special import _complex_special

            forward = partial(_complex_special, mode=mode)
    elif exponent in (0.5, -0.5):
        forward = partial(_forward, root=True)
    elif (
        A.dtype in (torch.float16, torch.float32, torch.bfloat16)
        and A.is_contiguous()
        and 0 < abs(exponent) <= 4
    ):
        # Nonzero finite narrow bases lie in [2**-149, 2**128). With
        # this exponent bound their powers stay in the normal Double range.
        forward = partial(_bounded_power, value=float(exponent))
    return forward
