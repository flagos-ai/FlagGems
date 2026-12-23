# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import logging

import torch

from flag_gems.ops.bmm_w8a8 import bmm_w8a8 as generic_bmm_w8a8

from .bmm_w8a8_fp8 import bmm_w8a8_fp8

logger = logging.getLogger(__name__)


def bmm_w8a8(
    activation: torch.Tensor,
    weight: torch.Tensor,
    activation_scale: torch.Tensor,
    weight_scale: torch.Tensor,
    out_dtype: torch.dtype = torch.bfloat16,
    out: torch.Tensor | None = None,
    *,
    block_size=(128, 128, 128),
    config=None,
) -> torch.Tensor:
    """Channel-wise FP8 BMM on MThreads, with the generic INT8 path."""
    logger.debug("GEMS_MTHREADS BMM_W8A8")
    fp8 = (torch.float8_e4m3fn, torch.float8_e5m2)
    if activation.dtype not in fp8 and weight.dtype not in fp8:
        return generic_bmm_w8a8(
            activation,
            weight,
            activation_scale,
            weight_scale,
            out_dtype=out_dtype,
            out=out,
            block_size=block_size,
            config=config,
        )
    if activation.dtype not in fp8 or weight.dtype not in fp8:
        raise TypeError("Both operands must be FP8")
    if activation.ndim != 3 or weight.ndim != 3:
        raise ValueError("Expected batched 3D FP8 matrices")
    if out_dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise TypeError("Expected FP16, BF16 or FP32 output dtype")

    # The public API also accepts (B, M) and (B, N) scale views. One scale
    # per row/column spans the entire reduction dimension, including tails.
    if activation_scale.ndim == 2:
        activation_scale = activation_scale.unsqueeze(-1)
    if weight_scale.ndim == 2:
        weight_scale = weight_scale.unsqueeze(1)
    return bmm_w8a8_fp8(
        activation,
        weight,
        activation_scale,
        weight_scale,
        block_size=(1, 1, activation.shape[2]),
        out_dtype=out_dtype,
        out=out,
    )
