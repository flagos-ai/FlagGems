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
import math

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)


@libentry()
@triton.jit
def _gated_adaptive_layer_norm(
    x,
    update,
    gate,
    shift,
    scale,
    residual,
    norm,
    tokens,
    gate_stride,
    shift_stride,
    scale_stride,
    eps,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    batch = row // tokens
    col = tl.arange(0, BLOCK)
    idx = row * D + col
    valid = col < D
    skip = tl.load(x + idx, mask=valid, other=0.0).to(tl.float32)
    delta = tl.load(update + idx, mask=valid, other=0.0).to(tl.float32)
    weight = tl.load(gate + batch * gate_stride + col, mask=valid, other=0.0).to(
        tl.float32
    )
    # Preserve the two distinct FP16 rounding points of eager inference.
    gated = (delta * weight).to(tl.float16).to(tl.float32)
    value = (skip + gated).to(tl.float16)
    tl.store(residual + idx, value, mask=valid)
    value32 = value.to(tl.float32)
    mean = tl.sum(value32, 0) / D
    centered = tl.where(valid, value32 - mean, 0.0)
    variance = tl.sum(centered * centered, 0) / D
    gain = tl.load(scale + batch * scale_stride + col, mask=valid, other=0.0).to(
        tl.float32
    )
    bias = tl.load(shift + batch * shift_stride + col, mask=valid, other=0.0).to(
        tl.float32
    )
    multiplier = (1.0 + gain).to(tl.float16).to(tl.float32)
    normalized = centered * (1.0 / tl.sqrt(variance + eps))
    tl.store(norm + idx, normalized * multiplier + bias, mask=valid)


def gated_adaptive_layer_norm(x, update, gate, shift, scale, eps=1e-6):
    """Return a gated FP16 residual and its FP32 adaptive layer normalization.

    Inputs x and update are contiguous FP16 [B,T,D]. Gate, shift and scale
    are FP16 [B,D] and may be slices of a packed modulation projection.
    The residual is x + update * gate. The second result is the non-affine
    layer normalization of the rounded residual times (1 + scale), plus
    shift. Per-batch parameters broadcast across tokens. Inference only.
    """
    logger.debug("GEMS GATED_ADAPTIVE_LAYER_NORM")
    tensors = x, update, gate, shift, scale
    shape, device = x.shape, x.device
    if not (
        len(shape) == 3
        and shape == update.shape
        and x.is_contiguous()
        and update.is_contiguous()
        and 0 < shape[-1] <= 4096
        and device.type != "cpu"
        and all(t.dtype == torch.float16 and t.device == device for t in tensors)
        and all(
            t.shape == (shape[0], shape[2]) and t.stride(-1) == 1
            for t in (gate, shift, scale)
        )
    ):
        raise ValueError("Expected FP16 [B,T,D] inputs with [B,D] modulation")
    if torch.is_grad_enabled() and any(t.requires_grad for t in tensors):
        raise RuntimeError("gated_adaptive_layer_norm supports inference only")
    if not isinstance(eps, (float, int)) or eps <= 0 or not math.isfinite(eps):
        raise ValueError("eps must be a finite positive scalar")
    if any(v.is_neg() for v in tensors):
        from flag_gems.ops.resolve_neg import resolve_neg

        x, update, gate, shift, scale = map(resolve_neg, tensors)
    b, t, d = shape
    residual = torch.empty_like(x)
    norm = torch.empty_like(x, dtype=torch.float32)
    if x.numel():
        with torch_device_fn.device(device):
            _gated_adaptive_layer_norm[(b * t,)](
                x,
                update,
                gate,
                shift,
                scale,
                residual,
                norm,
                t,
                gate.stride(0),
                shift.stride(0),
                scale.stride(0),
                float(eps),
                D=d,
                BLOCK=triton.next_power_of_2(d),
                # A fused multiply-add would bypass the FP16 rounding of update * gate.
                enable_fp_fusion=False,
            )
    return residual, norm
