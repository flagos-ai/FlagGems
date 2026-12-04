# Copyright (c) 2026 BAAI. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""EVAS per-token-group FP8 quantization, adapted from the generic operator.

Each program quantizes one complete group. In dual-die mode, X and Q are
split by token rows. Row-major scales use [token, group] split0; column-major
scales use a [group, token] split1 backing tensor and return its transpose.
Each die reads and writes only its local token range, with no reduction or
scale exchange between dies. One token runs on die0; empty inputs do not launch.
"""

import logging
from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils.device_info import get_device_capability

from ..utils.double_die import is_double_die_enabled
from ..utils.fp8 import float32_to_fp8e4m3_rne

if torch_device_fn.is_available() and get_device_capability() >= (9, 0):
    SUPPORTED_FP8_DTYPE = torch.float8_e4m3fn
else:
    SUPPORTED_FP8_DTYPE = torch.float32

logger = logging.getLogger(__name__)
__all__ = ["per_token_group_quant_fp8"]


@triton.jit
def _ceil_power_of_two(value):
    # The lower bound makes finite scales positive normal FP32 values.
    # Carry a nonzero mantissa into the exponent; exact powers remain unchanged.
    value = tl.maximum(tl.abs(value), 1e-10)
    bits = value.to(tl.uint32, bitcast=True)
    rounded = (bits + 0x007FFFFF) & 0x7F800000
    return tl.where(value < float("inf"), rounded.to(tl.float32, bitcast=True), value)


@triton.jit
def _quantize_group(
    x,
    out_q,
    out_s,
    row,
    group_tile,
    group_size,
    groups_per_row,
    x_stride,
    q_stride,
    s_row_stride,
    s_group_stride,
    eps,
    fp8_min,
    fp8_max,
    SCALE_UE8M0: tl.constexpr,
    BLOCK: tl.constexpr,
    GROUPS_PER_PROG: tl.constexpr = 1,
):
    cols = tl.arange(0, BLOCK)
    col_mask = cols < group_size
    if GROUPS_PER_PROG == 1:
        group = group_tile
        values = tl.load(
            x + row * x_stride + group * group_size + cols,
            mask=col_mask,
            other=0.0,
        ).to(tl.float32)
        scale = tl.maximum(tl.max(tl.abs(values)), eps) / fp8_max
        if not SCALE_UE8M0:
            scale = tl.maximum(tl.max(tl.abs(values)), eps) * (1.0 / fp8_max)
        if SCALE_UE8M0:
            scale = _ceil_power_of_two(scale)
        normalized = tl.clamp(values / scale, fp8_min, fp8_max)
        if out_q.dtype.element_ty == tl.float8e4nv:
            quantized = float32_to_fp8e4m3_rne(normalized)
        else:
            quantized = normalized.to(out_q.dtype.element_ty)
        tl.store(
            out_q + row * q_stride + group * group_size + cols,
            quantized,
            mask=col_mask,
        )
        tl.store(out_s + row * s_row_stride + group * s_group_stride, scale)
    else:
        g_offs = group_tile * GROUPS_PER_PROG + tl.arange(0, GROUPS_PER_PROG)
        g_mask = g_offs < groups_per_row
        full_mask = g_mask[:, None] & col_mask[None, :]
        values = tl.load(
            x + row * x_stride + g_offs[:, None] * group_size + cols[None, :],
            mask=full_mask,
            other=0.0,
        ).to(tl.float32)
        amax = tl.maximum(tl.max(tl.abs(values), axis=1), eps)
        if SCALE_UE8M0:
            scale = _ceil_power_of_two(amax / fp8_max)
        else:
            scale = amax * (1.0 / fp8_max)
        normalized = tl.clamp(values / scale[:, None], fp8_min, fp8_max)
        if out_q.dtype.element_ty == tl.float8e4nv:
            quantized = float32_to_fp8e4m3_rne(normalized)
        else:
            quantized = normalized.to(out_q.dtype.element_ty)
        tl.store(
            out_q + row * q_stride + g_offs[:, None] * group_size + cols[None, :],
            quantized,
            mask=full_mask,
        )
        tl.store(
            out_s + row * s_row_stride + g_offs * s_group_stride,
            scale,
            mask=g_mask,
        )


@triton.jit
def _per_token_group_quant_fp8(
    x,
    out_q,
    out_s,
    group_size,
    groups_per_row,
    x_stride,
    q_stride,
    s_row_stride,
    s_group_stride,
    eps,
    fp8_min,
    fp8_max,
    SCALE_UE8M0: tl.constexpr,
    BLOCK: tl.constexpr,
    GROUPS_PER_PROG: tl.constexpr = 1,
):
    _quantize_group(
        x,
        out_q,
        out_s,
        tl.program_id(1),
        tl.program_id(0),
        group_size,
        groups_per_row,
        x_stride,
        q_stride,
        s_row_stride,
        s_group_stride,
        eps,
        fp8_min,
        fp8_max,
        SCALE_UE8M0,
        BLOCK,
        GROUPS_PER_PROG,
    )


def _allocate_outputs(x, groups_per_row, dtype, column_major, dual):
    rows = x.shape[0]
    scale_shape = [groups_per_row, rows] if column_major else [rows, groups_per_row]
    if dual and rows > 1:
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


def per_token_group_quant_fp8(
    x: torch.Tensor,
    group_size: int,
    eps: float = 1e-10,
    dtype: Optional[torch.dtype] = None,
    column_major_scales: bool = False,
    scale_ue8m0: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Quantize [tokens, channels], retaining complete groups per row."""
    logger.debug("GEMS EVAS PER TOKEN GROUP QUANT FP8")
    if x.ndim != 2:
        raise ValueError(
            "EVAS per-token-group quantization requires a [tokens, channels] matrix"
        )
    assert group_size > 0 and x.shape[1] % group_size == 0, (
        f"the last dimension of `x` {x.shape[1]} must be divisible "
        f"by positive `group_size` {group_size}"
    )
    assert x.stride(-1) == 1, "`x` groups must be contiguous"
    fp8_dtype = SUPPORTED_FP8_DTYPE if dtype is None else dtype
    finfo = torch.finfo(fp8_dtype)
    rows, channels = x.shape
    groups_per_row = channels // group_size
    dual = is_double_die_enabled()
    q, scales, scale_backing = _allocate_outputs(
        x,
        groups_per_row,
        fp8_dtype,
        column_major_scales,
        dual,
    )
    if x.numel() == 0:
        return q, scales

    block = triton.next_power_of_2(group_size)
    groups_per_prog = 8 if (block <= 128 and groups_per_row >= 8) else 1
    with torch_device_fn.device(x.device):
        _per_token_group_quant_fp8[
            (triton.cdiv(groups_per_row, groups_per_prog), rows)
        ](
            x,
            q,
            scale_backing,
            group_size,
            groups_per_row,
            x.stride(0),
            q.stride(0),
            scales.stride(0),
            scales.stride(1),
            eps,
            finfo.min,
            finfo.max,
            SCALE_UE8M0=scale_ue8m0,
            BLOCK=block,
            GROUPS_PER_PROG=groups_per_prog,
            num_warps=1,
            num_stages=1,
        )
    return q, scales
