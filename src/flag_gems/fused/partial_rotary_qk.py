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
def _partial_rotary_qk(
    q,
    k,
    phases,
    out_q,
    out_k,
    tokens,
    width,
    batch_stride,
    token_stride,
    phase_batch_stride,
    phase_token_stride,
    start,
    scale,
    inv_scale,
    ROTARY: tl.constexpr,
    BLOCK: tl.constexpr,
):
    tile = tl.program_id(0)
    row = tl.program_id(1).to(tl.int64)
    batch = row // tokens
    pos = row % tokens
    src = batch * batch_stride + pos * token_stride
    dst = row * width
    if tile == 0:
        d = tl.arange(0, ROTARY)
        phase = tl.load(
            phases + batch * phase_batch_stride + (pos + start) * phase_token_stride + d
        )
        cos = tl.cos(phase)
        sin = tl.sin(phase) * tl.where(d % 2 == 0, -1.0, 1.0)
        q1 = tl.load(q + src + d).to(tl.float32)
        k1 = tl.load(k + src + d).to(tl.float32)
        q2 = tl.load(q + src + (d ^ 1)).to(tl.float32)
        k2 = tl.load(k + src + (d ^ 1)).to(tl.float32)
        tl.store(out_q + dst + d, q1 * (cos * scale) + q2 * (sin * scale))
        tl.store(out_k + dst + d, k1 * (cos * inv_scale) + k2 * (sin * inv_scale))
    else:
        d_tail = ROTARY + (tile - 1) * BLOCK + tl.arange(0, BLOCK)
        valid = d_tail < width
        q_tail = tl.load(q + src + d_tail, mask=valid, other=0.0)
        k_tail = tl.load(k + src + d_tail, mask=valid, other=0.0)
        tl.store(out_q + dst + d_tail, q_tail, mask=valid)
        tl.store(out_k + dst + d_tail, k_tail, mask=valid)


def partial_rotary_qk(q, k, phases, scale=1.0):
    """Rotate paired features in Q and K, sharing the FP32 phase evaluation.

    Q and K are FP16 [B, T, D] views, possibly slices of one packed QKV
    projection. The last T rows of [1 or B, S, R] phases rotate adjacent
    feature pairs. Only the first R features are scaled, by scale for Q and
    its reciprocal for K. Returns fresh dense FP16 outputs. Forward only.
    """
    logger.debug("GEMS PARTIAL_ROTARY_QK")
    if not (
        q.ndim == phases.ndim == 3
        and q.shape == k.shape
        and q.stride() == k.stride()
        and q.stride(-1) == phases.stride(-1) == 1
        and q.dtype == k.dtype == torch.float16
        and phases.dtype == torch.float32
        and q.device == k.device == phases.device
        and q.device.type != "cpu"
        and phases.shape[0] in (1, q.shape[0])
        and phases.shape[1] >= q.shape[1]
        and phases.shape[2] in (32, 64, 128)
        and phases.shape[2] <= q.shape[2]
    ):
        raise ValueError("Expected matching FP16 Q/K views and FP32 rotary phases")
    if torch.is_grad_enabled() and any(t.requires_grad for t in (q, k, phases)):
        raise RuntimeError("partial_rotary_qk supports inference only")
    if not isinstance(scale, (int, float)) or not math.isfinite(scale) or scale <= 0:
        raise ValueError("scale must be a finite positive scalar")
    b, t, width = q.shape
    if b * t > 65535:
        raise ValueError("batch times tokens must not exceed 65535")
    if q.is_neg() or k.is_neg() or phases.is_neg():
        from flag_gems.ops.resolve_neg import resolve_neg

        q, k, phases = resolve_neg(q), resolve_neg(k), resolve_neg(phases)
        # The kernel shares Q/K strides. Resolving just one packed slice can
        # make that slice dense while the other still has the original pitch.
        if q.stride() != k.stride():
            q, k = q.contiguous(), k.contiguous()
    rotary = phases.size(2)
    out_q = torch.empty_like(q, memory_format=torch.contiguous_format)
    out_k = torch.empty_like(k, memory_format=torch.contiguous_format)
    if q.numel():
        batch_stride = 0 if phases.size(0) == 1 else phases.stride(0)
        grid = (1 + triton.cdiv(width - rotary, 256), b * t)
        with torch_device_fn.device(q.device):
            _partial_rotary_qk[grid](
                q,
                k,
                phases,
                out_q,
                out_k,
                t,
                width,
                q.stride(0),
                q.stride(1),
                batch_stride,
                phases.stride(1),
                phases.size(1) - t,
                float(scale),
                1.0 / scale,
                ROTARY=rotary,
                BLOCK=256,
            )
    return out_q, out_k
