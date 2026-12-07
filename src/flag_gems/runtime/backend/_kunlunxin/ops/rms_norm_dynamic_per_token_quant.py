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
from functools import cache

import torch
import triton
import triton.language as tl

from flag_gems.ops.rms_norm_dynamic_per_token_quant import (
    _launch_rms_norm_dynamic_per_token_quant,
    _prepare_rms_norm_dynamic_per_token_quant,
    _round_to_input_dtype,
    _validate_quantization_options,
    _view_input_as_rows,
)
from flag_gems.runtime import torch_device_fn

logger = logging.getLogger(__name__)

_Q_LORA_LAUNCH_OPTIONS = {
    "WIDTH": 1280,
    "enable_fp_fusion": False,
    # Preserve the BF16 round trip when lowering for P800.
    "isCloseDtypeConvert": True,
}
if triton.__version__.startswith("3.6."):
    # FlagTree 3.6 fails to lower the vectorized FP32-to-BF16 cast.
    _Q_LORA_LAUNCH_OPTIONS["isCloseVectorization"] = True


@triton.jit
def _round_to_input_dtype_xpu(values, DTYPE: tl.constexpr):
    if DTYPE == tl.bfloat16:
        # FlagTree can fold away a BF16 round trip before the FP32 reduction.
        bits = values.to(tl.uint32, bitcast=True)
        rounded = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000
        is_nan = (bits & 0x7FFFFFFF) > 0x7F800000
        return tl.where(is_nan, 0x7FC00000, rounded).to(tl.float32, bitcast=True)
    return _round_to_input_dtype(values, DTYPE)


@triton.jit
def _weighted_norm_bf16(x, inv_rms, weight):
    # Match the BF16 output of the split RMSNorm before quantization.
    return ((x * inv_rms) * weight).to(tl.bfloat16, fp_downcast_rounding="rtne")


@triton.jit
def _quant_multiplier(absmax):
    denom = tl.where(absmax > 0.0, absmax, 1.0)
    # PyTorch's scalar / tensor evaluates the reciprocal before multiplying.
    return tl.div_rn(1.0, denom) * 127.0


@triton.jit
def _quantize(values, multiplier):
    # FP32 spacing at 1.5 * 2**23 is one, so addition rounds to even.
    rounded = ((values * multiplier + 12582912.0) - 12582912.0).to(tl.int32)
    # Integer endpoints let saturation follow rounding, avoiding FP32 libcalls.
    return tl.minimum(tl.maximum(rounded, -127), 127).to(tl.int8)


@triton.jit
def _abs_bits(values):
    # Finite nonnegative FP32 values have the same order as their UINT32 bits.
    return tl.abs(values.to(tl.float32)).to(tl.uint32, bitcast=True)


@triton.jit
def _store_row_stat(ptr, absmax, RETURN_ABSMAX: tl.constexpr):
    if RETURN_ABSMAX:
        tl.store(ptr, absmax)
    else:
        tl.store(ptr, tl.div_rn(absmax, 127.0))


@triton.jit
def fused_q_lora_rmsnorm_int8(
    X,
    Weight,
    Q,
    Absmax,
    Norm,
    eps,
    stride_xm: tl.constexpr,
    stride_w: tl.constexpr,
    WIDTH: tl.constexpr,
    RETURN_NORM: tl.constexpr,
    RETURN_ABSMAX: tl.constexpr,
    row_start=None,
):
    # Only separately launched tail rows use the exact, unmasked width.
    BLOCK: tl.constexpr = (
        WIDTH if row_start is not None else triton.next_power_of_2(WIDTH)
    )
    row = tl.program_id(0)
    if row_start is not None:
        # Rebase pointers once so XPU offset analysis sees the usual row layout.
        X += row_start * stride_xm
        Q += row_start * WIDTH
        Absmax += row_start
        if RETURN_NORM:
            Norm += row_start * WIDTH
    col = tl.arange(0, BLOCK)
    mask = None if row_start is not None else col < WIDTH
    other = None if row_start is not None else 0
    x = tl.load(X + row * stride_xm + col, mask, other=other).to(tl.float32)
    inv_rms = tl.rsqrt(tl.sum(x * x, axis=0) * (1.0 / WIDTH) + eps)
    weight = tl.load(Weight + col * stride_w, mask, other=other).to(tl.float32)

    norm = _weighted_norm_bf16(x, inv_rms, weight)
    values = norm.to(tl.float32)
    absmax = tl.max(_abs_bits(values), axis=0).to(tl.float32, bitcast=True)
    offset = row * WIDTH + col
    tl.store(Q + offset, _quantize(values, _quant_multiplier(absmax)), mask)
    _store_row_stat(Absmax + row, absmax, RETURN_ABSMAX)
    if RETURN_NORM:
        tl.store(Norm + offset, norm, mask)


@triton.jit
def _load_chunk(x_ptr):
    return tl.load(x_ptr, offset_state_policy="continuous").to(tl.float32)


@triton.jit
def _norm_chunk(x, weight_ptr, inv_rms):
    weight = tl.load(weight_ptr).to(tl.float32)
    return _weighted_norm_bf16(x, inv_rms, weight)


@triton.jit
def _store_quantized_chunk(
    Q, Norm, offset, norm, multiplier, RETURN_NORM: tl.constexpr
):
    q = _quantize(norm.to(tl.float32), multiplier)
    tl.store(Q + offset, q, offset_state_policy="continuous")
    if RETURN_NORM:
        tl.store(Norm + offset, norm, offset_state_policy="continuous")


@triton.jit
def grouped_q_lora_rmsnorm_int8(
    X,
    Weight,
    Q,
    Absmax,
    Norm,
    eps,
    stride_xm: tl.constexpr,
    stride_w: tl.constexpr,
    WIDTH: tl.constexpr,
    RETURN_NORM: tl.constexpr,
    RETURN_ABSMAX: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
):
    BLOCK_COLS: tl.constexpr = 256
    tl.static_assert(WIDTH == 5 * BLOCK_COLS)
    row = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    col = tl.arange(0, BLOCK_COLS)
    x_ptr = X + row[:, None] * stride_xm + col[None, :]
    w_ptr = Weight + col[None, :] * stride_w
    offset = row[:, None] * WIDTH + col[None, :]

    # Keep all five column blocks unmasked for the XPU contiguous DMA path.
    x0 = _load_chunk(x_ptr)
    x1 = _load_chunk(x_ptr + BLOCK_COLS)
    x2 = _load_chunk(x_ptr + 2 * BLOCK_COLS)
    x3 = _load_chunk(x_ptr + 3 * BLOCK_COLS)
    x4 = _load_chunk(x_ptr + 4 * BLOCK_COLS)
    squares = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3 + x4 * x4
    inv_rms = tl.rsqrt(tl.sum(squares, axis=1) * (1.0 / WIDTH) + eps)[:, None]

    weight_step = BLOCK_COLS * stride_w
    norm0 = _norm_chunk(x0, w_ptr, inv_rms)
    norm1 = _norm_chunk(x1, w_ptr + weight_step, inv_rms)
    norm2 = _norm_chunk(x2, w_ptr + 2 * weight_step, inv_rms)
    norm3 = _norm_chunk(x3, w_ptr + 3 * weight_step, inv_rms)
    norm4 = _norm_chunk(x4, w_ptr + 4 * weight_step, inv_rms)
    maximum = tl.maximum(_abs_bits(norm0), _abs_bits(norm1))
    maximum = tl.maximum(maximum, _abs_bits(norm2))
    maximum = tl.maximum(maximum, _abs_bits(norm3))
    maximum = tl.maximum(maximum, _abs_bits(norm4))
    absmax = tl.max(maximum, axis=1).to(tl.float32, bitcast=True)
    _store_row_stat(Absmax + row, absmax, RETURN_ABSMAX)
    multiplier = _quant_multiplier(absmax)[:, None]

    _store_quantized_chunk(Q, Norm, offset, norm0, multiplier, RETURN_NORM)
    _store_quantized_chunk(Q, Norm, offset + BLOCK_COLS, norm1, multiplier, RETURN_NORM)
    _store_quantized_chunk(
        Q, Norm, offset + 2 * BLOCK_COLS, norm2, multiplier, RETURN_NORM
    )
    _store_quantized_chunk(
        Q, Norm, offset + 3 * BLOCK_COLS, norm3, multiplier, RETURN_NORM
    )
    _store_quantized_chunk(
        Q, Norm, offset + 4 * BLOCK_COLS, norm4, multiplier, RETURN_NORM
    )


@cache
def _is_p800(device: torch.device) -> bool:
    with torch_device_fn.device(device):
        return triton.runtime.driver.active.get_current_target().arch == 3


def _has_grouped_layout(rows, weight):
    # The grouped DMA tile uses aligned contiguous or packed QKV rows.
    return (
        rows.stride(0) in (1280, 1792)
        and rows.data_ptr() % 64 == 0
        and weight.data_ptr() % 64 == 0
    )


def _has_compatible_weight(input, weight):
    return (
        weight.shape == (1280,)
        and weight.dtype == input.dtype
        and weight.device == input.device
        and weight.is_contiguous()
    )


def _launch_rms_norm_int8_1280(
    rows, weight, output, row_stat, norm, epsilon, *, return_absmax, grouped
):
    tokens = rows.shape[0]
    row_stride = rows.stride(0)
    return_norm = norm is not None
    # P800 favors 16-row tiles through 576 rows; 32-row tiles catch up at 608.
    # Keep the smaller tile when it avoids an additional 16 tail rows.
    block_rows = 32 if tokens >= 608 and tokens % 32 < 16 else 16
    # A full 64-row batch benefits from grouping; a second launch needs 80 rows.
    tiles = tokens // block_rows if grouped and (tokens == 64 or tokens >= 80) else 0
    if tiles:
        grouped_q_lora_rmsnorm_int8[(tiles,)](
            rows,
            weight,
            output,
            row_stat,
            norm,
            epsilon,
            row_stride,
            1,
            RETURN_NORM=return_norm,
            RETURN_ABSMAX=return_absmax,
            BLOCK_ROWS=block_rows,
            groups_per_cluster=block_rows,
            buffer_size_limit=1024,
            **_Q_LORA_LAUNCH_OPTIONS,
        )

    head_rows = tiles * block_rows
    if head_rows < tokens:
        fused_q_lora_rmsnorm_int8[(tokens - head_rows,)](
            rows,
            weight,
            output,
            row_stat,
            norm,
            epsilon,
            row_stride,
            1,
            RETURN_NORM=return_norm,
            RETURN_ABSMAX=return_absmax,
            row_start=head_rows or None,
            **_Q_LORA_LAUNCH_OPTIONS,
        )


def rms_norm_dynamic_per_token_quant(
    input: torch.Tensor,
    weight: torch.Tensor,
    epsilon: float,
    quant_dtype: torch.dtype,
    scale_ub: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
    *,
    round_before_weight: bool = False,
    min_scale: float = 0.0,
    use_scale_reciprocal: bool = False,
    int8_min: int = -127,
    return_norm: bool = False,
    return_absmax: bool = False,
) -> (
    tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]
):
    """Return quantized output and scales, or raw row peaks if requested.

    return_norm=True appends the weighted, rounded pre-quantization values
    with the input shape and dtype. return_absmax=True returns raw FP32 row
    peaks in [tokens, 1], unaffected by scale floors or clipping.

    INT8 defaults match Q-LoRA: round only after weighting, no positive scale
    floor, reciprocal(absmax) * 127, and [-127, 127] saturation. Other valid
    option combinations use the generic kernel with the requested numerics.
    FP8 keeps its existing staged rounding and dtype-specific scale floor;
    nondefault INT8 options require quant_dtype=torch.int8.
    """
    logger.debug("GEMS_KUNLUNXIN RMS_NORM_DYNAMIC_PER_TOKEN_QUANT")
    min_scale = _validate_quantization_options(
        quant_dtype,
        round_before_weight,
        min_scale,
        use_scale_reciprocal,
        int8_min,
        return_norm=return_norm,
        return_absmax=return_absmax,
    )
    if (
        quant_dtype == torch.int8
        and not round_before_weight
        and min_scale == 0.0
        and not use_scale_reciprocal
        and int8_min == -127
        and residual is None
        and scale_ub is None
        and input.ndim > 0
        and input.shape[-1] == 1280
        and input.stride(-1) == 1
        and input.dtype == torch.bfloat16
        and _has_compatible_weight(input, weight)
        and (input.numel() == 0 or _is_p800(input.device))
    ):
        rows = input if input.ndim == 2 else _view_input_as_rows(input, 1280)
        tokens = rows.shape[0]
        output = input.new_empty(input.shape, dtype=torch.int8)
        scales = input.new_empty((tokens, 1), dtype=torch.float32)
        norm = input.new_empty(input.shape) if return_norm else None
        if tokens:
            with torch_device_fn.device(input.device):
                _launch_rms_norm_int8_1280(
                    rows,
                    weight,
                    output,
                    scales,
                    norm,
                    epsilon,
                    return_absmax=return_absmax,
                    grouped=(tokens == 64 or tokens >= 80)
                    and _has_grouped_layout(rows, weight),
                )
        return (output, scales, norm) if return_norm else (output, scales)

    (
        rows,
        output,
        scales,
        qmax,
        dtype_min_scale,
    ) = _prepare_rms_norm_dynamic_per_token_quant(
        input, weight, quant_dtype, scale_ub, residual
    )
    norm = input.new_empty(input.shape) if return_norm else None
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
                min_scale if quant_dtype == torch.int8 else dtype_min_scale,
                _round_to_input_dtype_xpu,
                round_before_weight=round_before_weight,
                use_scale_reciprocal=use_scale_reciprocal,
                int8_min=int8_min,
                norm=norm,
                return_absmax=return_absmax,
            )
    return (output, scales, norm) if return_norm else (output, scales)
