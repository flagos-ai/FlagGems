# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import logging

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils import triton_lang_extension as tle

logger = logging.getLogger(__name__)


@triton.jit
def _load_row_tile(input_ptr, residual_ptr, cols, mask):
    values = tl.load(input_ptr + cols, mask, other=0).to(tl.float32)
    if residual_ptr is not None:
        values += tl.load(residual_ptr + cols, mask, other=0).to(tl.float32)
    return values


@triton.jit
def _round_to_input_dtype(values, DTYPE: tl.constexpr):
    if DTYPE == tl.float32:
        return values
    return values.to(DTYPE, fp_downcast_rounding="rtne").to(tl.float32)


@triton.jit
def _weighted_norm(values, weight_ptr, cols, mask, inv_rms, ROUND: tl.constexpr):
    dtype: tl.constexpr = weight_ptr.dtype.element_ty
    weight = tl.load(weight_ptr + cols, mask, other=0).to(tl.float32)
    normalized = ROUND(values * inv_rms, dtype)
    return ROUND(normalized * weight, dtype)


@triton.jit
def _quantize_int8(values, multiplier):
    bounded = tl.minimum(tl.maximum(values * multiplier, -128.0), 127.0)
    # FP32 spacing at 1.5 * 2**23 is one, so the addition rounds ties to even.
    return ((bounded + 12582912.0) - 12582912.0).to(tl.int8)


@triton.jit
def _store_quantized(out_ptr, values, cols, mask, scale, QMAX: tl.constexpr):
    if out_ptr.dtype.element_ty == tl.int8:
        quantized = _quantize_int8(values, scale)
    else:
        quantized = tl.minimum(tl.maximum(tl.div_rn(values, scale), -QMAX), QMAX)
    tl.store(out_ptr + cols, quantized.to(out_ptr.dtype.element_ty), mask)


@libentry()
@triton.jit(do_not_specialize=["epsilon"])
def _rms_norm_dynamic_per_token_quant_kernel(
    input_ptr,
    weight_ptr,
    out_ptr,
    scales_ptr,
    scale_ub_ptr,
    residual_ptr,
    epsilon,
    row_stride,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
    QMAX: tl.constexpr,
    MIN_SCALE: tl.constexpr,
    ROUND: tl.constexpr,
):
    row = tle.program_id(0)
    input_ptr += row * row_stride
    out_ptr += row * WIDTH
    if residual_ptr is not None:
        residual_ptr += row * WIDTH
    lanes = tl.arange(0, BLOCK)

    if WIDTH <= BLOCK:
        mask = lanes < WIDTH
        values = _load_row_tile(input_ptr, residual_ptr, lanes, mask)
        sum_squares = tl.sum(values * values, axis=0)
    else:
        squares = tl.full((BLOCK,), 0.0, tl.float32)
        for start in range(0, WIDTH, BLOCK):
            cols = start + lanes
            tile = _load_row_tile(input_ptr, residual_ptr, cols, cols < WIDTH)
            squares += tile * tile
        sum_squares = tl.sum(squares, axis=0)
    inv_rms = tl.rsqrt(sum_squares * (1.0 / WIDTH) + epsilon)

    if WIDTH <= BLOCK:
        weighted = _weighted_norm(values, weight_ptr, lanes, mask, inv_rms, ROUND)
        absmax = tl.max(tl.abs(weighted), axis=0)
    else:
        # Keep the working set bounded for wide rows.
        peaks = tl.full((BLOCK,), 0.0, tl.float32)
        for start in range(0, WIDTH, BLOCK):
            cols = start + lanes
            mask = cols < WIDTH
            tile = _load_row_tile(input_ptr, residual_ptr, cols, mask)
            weighted = _weighted_norm(tile, weight_ptr, cols, mask, inv_rms, ROUND)
            peaks = tl.maximum(peaks, tl.abs(weighted))
        absmax = tl.max(peaks, axis=0)
    if scale_ub_ptr is not None:
        absmax = tl.minimum(absmax, tl.load(scale_ub_ptr))
    scale = tl.maximum(tl.div_rn(absmax, QMAX), MIN_SCALE)
    tl.store(scales_ptr + row, scale)
    quant_scale = (
        tl.div_rn(1.0, scale) if out_ptr.dtype.element_ty == tl.int8 else scale
    )

    if WIDTH <= BLOCK:
        if residual_ptr is not None:
            tl.store(
                residual_ptr + lanes, ROUND(values, input_ptr.dtype.element_ty), mask
            )
        _store_quantized(out_ptr, weighted, lanes, mask, quant_scale, QMAX)
    else:
        for start in range(0, WIDTH, BLOCK):
            cols = start + lanes
            mask = cols < WIDTH
            tile = _load_row_tile(input_ptr, residual_ptr, cols, mask)
            weighted = _weighted_norm(tile, weight_ptr, cols, mask, inv_rms, ROUND)
            if residual_ptr is not None:
                tl.store(
                    residual_ptr + cols, ROUND(tile, input_ptr.dtype.element_ty), mask
                )
            _store_quantized(out_ptr, weighted, cols, mask, quant_scale, QMAX)


def rms_norm_dynamic_per_token_quant(
    input: torch.Tensor,
    weight: torch.Tensor,
    epsilon: float,
    quant_dtype: torch.dtype,
    scale_ub: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return contiguous quantized RMSNorm values and FP32 [tokens, 1] scales.

    The last dimension is contiguous and the leading dimensions must admit
    a view as rows. An optional contiguous residual is updated in place.
    An optional FP32 scalar tensor caps the pre-quantization FP8 absmax.
    """
    logger.debug("GEMS RMS_NORM_DYNAMIC_PER_TOKEN_QUANT")
    rows, output, scales, qmax, min_scale = _prepare_rms_norm_dynamic_per_token_quant(
        input, weight, quant_dtype, scale_ub, residual
    )
    if rows.shape[0]:
        with torch_device_fn.device(input.device):
            _launch_rms_norm_dynamic_per_token_quant(
                rows,
                weight,
                output,
                scales,
                scale_ub,
                residual,
                epsilon,
                qmax,
                min_scale,
                _round_to_input_dtype,
            )
    return output, scales


def _prepare_rms_norm_dynamic_per_token_quant(
    input, weight, quant_dtype, scale_ub, residual
):
    if input.ndim == 0 or input.shape[-1] == 0 or input.stride(-1) != 1:
        raise ValueError("input must have a nonempty, contiguous last dimension")
    if input.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("input must have dtype float16, bfloat16, or float32")
    width = input.shape[-1]
    if (
        weight.shape != (width,)
        or weight.dtype != input.dtype
        or weight.device != input.device
        or not weight.is_contiguous()
    ):
        raise ValueError(
            "weight must be contiguous [H] and match input dtype and device"
        )
    if residual is not None and (
        residual.shape != input.shape
        or residual.dtype != input.dtype
        or residual.device != input.device
        or not residual.is_contiguous()
    ):
        raise ValueError(
            "residual must be contiguous and match input shape, dtype and device"
        )
    if quant_dtype == torch.int8:
        qmax, min_scale = 127.0, torch.finfo(torch.float32).eps
    elif quant_dtype in (torch.float8_e4m3fn, torch.float8_e4m3fnuz):
        qmax = 448.0 if quant_dtype == torch.float8_e4m3fn else 224.0
        min_scale = 1.0 / (qmax * 512.0)
    else:
        raise ValueError("quant_dtype must be int8 or an FP8 E4M3 dtype")
    if scale_ub is not None and (
        quant_dtype == torch.int8
        or scale_ub.numel() != 1
        or scale_ub.dtype != torch.float32
        or scale_ub.device != input.device
    ):
        raise ValueError(
            "scale_ub must be a single FP32 value on the input device for FP8"
        )

    try:
        rows = input.view(-1, width)
    except RuntimeError as exc:
        raise ValueError("input leading dimensions must admit a view as rows") from exc
    output = torch.empty(input.shape, device=input.device, dtype=quant_dtype)
    scales = torch.empty((rows.shape[0], 1), device=input.device, dtype=torch.float32)
    return rows, output, scales, qmax, min_scale


def _launch_rms_norm_dynamic_per_token_quant(
    rows,
    weight,
    output,
    scales,
    scale_ub,
    residual,
    epsilon,
    qmax,
    min_scale,
    round_to_input_dtype,
):
    tokens, width = rows.shape
    _rms_norm_dynamic_per_token_quant_kernel[(tokens,)](
        rows,
        weight,
        output,
        scales,
        scale_ub,
        residual,
        epsilon,
        rows.stride(0),
        WIDTH=width,
        BLOCK=min(2048, triton.next_power_of_2(width)),
        QMAX=qmax,
        MIN_SCALE=min_scale,
        ROUND=round_to_input_dtype,
        enable_fp_fusion=False,
    )
