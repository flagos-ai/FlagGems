"""EVAS blockwise activation quantization.

Preserve the original FP32 scale multiplication and reciprocal order before
RNE FP8 encoding. Two independent groups keep precise division vector-valued.
Quantized token rows and their scale rows retain split0 ownership; a size-one
token axis uses die0, and empty inputs do not launch."""

import logging

import torch
import triton
import triton.language as tl

from ..utils.double_die import is_double_die_enabled
from ..utils.fp8 import (
    allocate_group_quant_outputs,
    ceil_scale_power_of_two,
    float32_to_fp8e4m3_rne,
)

logger = logging.getLogger(__name__)


@triton.jit
def _act_group(
    x,
    y,
    s,
    tile_g,
    row,
    groups_per_row,
    x_stride,
    y_stride,
    s_stride,
    BLOCK: tl.constexpr,
    ROUND_SCALE: tl.constexpr,
    G_TILE: tl.constexpr = 2,
):
    groups = tile_g * G_TILE + tl.arange(0, G_TILE)
    valid = groups < groups_per_row
    cols = tl.arange(0, BLOCK)
    values = tl.load(
        x + row * x_stride + groups[:, None] * BLOCK + cols[None, :],
        mask=valid[:, None],
        other=0,
    ).to(tl.float32)
    amax = tl.maximum(tl.max(tl.abs(values), axis=1), 1e-4)
    scale = amax * (1.0 / 448.0)
    if ROUND_SCALE:
        scale = ceil_scale_power_of_two(scale)
    # Match the independent CPU oracle's reciprocal followed by multiplication.
    inverse_scale = tl.div_rn(tl.full((G_TILE,), 1.0, tl.float32), scale)
    normalized = tl.clamp(values * inverse_scale[:, None], -448.0, 448.0)
    tl.store(
        y + row * y_stride + groups[:, None] * BLOCK + cols[None, :],
        float32_to_fp8e4m3_rne(normalized),
        mask=valid[:, None],
    )
    tl.store(s + row * s_stride + groups, scale, mask=valid)


@triton.jit
def _act_single(
    x,
    y,
    s,
    groups_per_row,
    x_stride,
    y_stride,
    s_stride,
    BLOCK: tl.constexpr,
    ROUND_SCALE: tl.constexpr,
    G_TILE: tl.constexpr = 2,
):
    _act_group(
        x,
        y,
        s,
        tl.program_id(0),
        tl.program_id(1),
        groups_per_row,
        x_stride,
        y_stride,
        s_stride,
        BLOCK,
        ROUND_SCALE,
        G_TILE,
    )


def act_quant_triton(x, block_size=128, scale_fmt=None):
    logger.debug("GEMS_EVAS ACT_QUANT_TRITON")
    assert x.is_contiguous(), "Input tensor must be contiguous"
    assert (
        block_size > 0 and x.size(-1) % block_size == 0
    ), f"Last dimension size must be divisible by positive block_size ({block_size})"
    # The original API's block_size is the Triton arange width, so it must be
    # a power of two. Preserve that requirement with an explicit error.
    assert block_size & (block_size - 1) == 0, "block_size must be a power of two"
    channels = x.size(-1)
    matrix = x.reshape(-1, channels)
    rows = matrix.shape[0]
    groups_per_row = channels // block_size
    dual = is_double_die_enabled()
    quantized, scales, _ = allocate_group_quant_outputs(
        matrix, groups_per_row, torch.float8_e4m3fn, False, dual
    )
    if matrix.numel():
        g_tile = 8 if (block_size <= 128 and groups_per_row >= 8) else 2
        _act_single[(triton.cdiv(groups_per_row, g_tile), rows)](
            matrix,
            quantized,
            scales,
            groups_per_row,
            matrix.stride(0),
            quantized.stride(0),
            scales.stride(0),
            BLOCK=block_size,
            ROUND_SCALE=scale_fmt is not None,
            G_TILE=g_tile,
            num_warps=1,
            num_stages=1,
            enable_fp_fusion=False,
        )
    return quantized.reshape(x.shape), scales.reshape(*x.shape[:-1], groups_per_row)
