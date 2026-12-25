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

"""Kunlunxin override for ``aten::upsample_trilinear3d_backward``.

The generic kernel scatters every output voxel into its 8 input corners with
``tl.atomic_add``.  On this XPU backend float ``tl.atomic_add`` silently drops
conflicting updates: the result is nondeterministic and its total mass does not
match the gradient sum (measured ~900 mismatched input voxels on a 17x19x23
shape and a different result on every run).

The override keeps the generic host contract and replaces the scatter with an
input-anchored gather: each lane owns one input voxel and sums the contiguous
output window whose trilinear stencil touches it (the vendor gather pattern).
Loads clamp their index and are unmasked, then the window membership is applied
with ``tl.where`` -- on this backend a masked ``tl.load(..., other=0.0)``
returns live out-of-range memory for masked lanes.
"""

import logging
import math
from typing import Optional, Sequence

import torch
import triton
import triton.language as tl

from flag_gems.ops.upsample_trilinear3d_backward import _calc_scale_and_bias
from flag_gems.ops.upsample_trilinear3d_backward import (
    upsample_trilinear3d_backward as _generic_upsample_trilinear3d_backward,
)

logger = logging.getLogger(__name__)


@triton.jit
def _backward_weight(o, i, scale, bias, in_sz):
    # Weight of output coordinate ``o`` contributing to input coordinate ``i``.
    src = o * scale + bias
    src = tl.maximum(0.0, tl.minimum(src, in_sz - 1.0))
    i0 = tl.floor(src).to(tl.int32)
    t = src - i0.to(tl.float32)
    w = tl.where(i0 == i, 1.0 - t, 0.0)
    w = w + tl.where(i0 + 1 == i, t, 0.0)
    return w


@triton.jit
def _upsample_trilinear3d_backward_gather_kernel(
    grad_out_ptr,
    grad_in_ptr,
    total_in,
    ID,
    IH,
    IW,
    OD,
    OH,
    OW,
    scale_d,
    scale_h,
    scale_w,
    bias_d,
    bias_h,
    bias_w,
    MAX_D,
    MAX_H,
    MAX_W,
    BLOCK: tl.constexpr,
):
    """Input-anchored, atomic-free trilinear backward.

    One lane per input voxel; each lane sums the output voxels whose trilinear
    stencil touches it.  Loads clamp their index and are unmasked, then the
    window membership is applied with ``tl.where``.
    """
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = offs < total_in

    iw = offs % IW
    t = offs // IW
    ih = t % IH
    t = t // IH
    id_ = t % ID
    nc = t // ID

    iwf = iw.to(tl.float32)
    ihf = ih.to(tl.float32)
    idf = id_.to(tl.float32)

    o_lo_w = tl.maximum(0, (-tl.floor(-(iwf - 1.0 - bias_w) / scale_w)).to(tl.int32))
    o_hi_w = tl.minimum(
        OW - 1, (-tl.floor(-(iwf + 1.0 - bias_w) / scale_w) - 1.0).to(tl.int32)
    )
    win_w = tl.maximum(0, o_hi_w - o_lo_w + 1)

    o_lo_h = tl.maximum(0, (-tl.floor(-(ihf - 1.0 - bias_h) / scale_h)).to(tl.int32))
    o_hi_h = tl.minimum(
        OH - 1, (-tl.floor(-(ihf + 1.0 - bias_h) / scale_h) - 1.0).to(tl.int32)
    )
    win_h = tl.maximum(0, o_hi_h - o_lo_h + 1)

    o_lo_d = tl.maximum(0, (-tl.floor(-(idf - 1.0 - bias_d) / scale_d)).to(tl.int32))
    o_hi_d = tl.minimum(
        OD - 1, (-tl.floor(-(idf + 1.0 - bias_d) / scale_d) - 1.0).to(tl.int32)
    )
    win_d = tl.maximum(0, o_hi_d - o_lo_d + 1)

    total_out = OD * OH * OW
    in_base = nc * total_out
    acc = tl.zeros([BLOCK], dtype=tl.float32)

    for kd in range(0, MAX_D):
        od = o_lo_d + kd
        m_d = (kd < win_d) & valid
        wd = _backward_weight(od.to(tl.float32), idf, scale_d, bias_d, ID)
        od_safe = tl.where(m_d, od, 0)
        for kh in range(0, MAX_H):
            oh = o_lo_h + kh
            m_h = (kh < win_h) & m_d
            wh = _backward_weight(oh.to(tl.float32), ihf, scale_h, bias_h, IH)
            oh_safe = tl.where(m_h, oh, 0)
            for kw in range(0, MAX_W):
                ow = o_lo_w + kw
                m = (kw < win_w) & m_h
                ww = _backward_weight(ow.to(tl.float32), iwf, scale_w, bias_w, IW)
                ow_safe = tl.where(m, ow, 0)
                g = tl.load(
                    grad_out_ptr
                    + in_base
                    + od_safe * (OH * OW)
                    + oh_safe * OW
                    + ow_safe
                )
                g = tl.where(m, g, 0.0).to(tl.float32)
                acc += g * (wd * (wh * ww))

    tl.store(grad_in_ptr + offs, acc.to(grad_in_ptr.dtype.element_ty), mask=valid)


def _max_window_len(in_sz, out_sz, scale):
    # Upper bound on the per-input-voxel output window; ceil(2/s)+2 covers the
    # true window including edge ceil jitter.
    if out_sz <= 0 or scale <= 0:
        return out_sz
    return min(out_sz, math.ceil(2.0 / scale) + 2)


def upsample_trilinear3d_backward(
    grad_output: torch.Tensor,
    output_size: Sequence[int],
    input_size: Sequence[int],
    align_corners: bool,
    scales_d: Optional[float] = None,
    scales_h: Optional[float] = None,
    scales_w: Optional[float] = None,
) -> torch.Tensor:
    logger.debug("GEMS_KUNLUNXIN UPSAMPLE_TRILINEAR3D_BACKWARD")

    N, C, ID, IH, IW = input_size
    OD, OH, OW = output_size
    NC = N * C
    if NC == 0 or ID == 0 or IH == 0 or IW == 0 or OD == 0 or OH == 0 or OW == 0:
        return _generic_upsample_trilinear3d_backward(
            grad_output,
            output_size,
            input_size,
            align_corners,
            scales_d,
            scales_h,
            scales_w,
        )

    scale_d, bias_d = _calc_scale_and_bias(ID, OD, align_corners, scales_d)
    scale_h, bias_h = _calc_scale_and_bias(IH, OH, align_corners, scales_h)
    scale_w, bias_w = _calc_scale_and_bias(IW, OW, align_corners, scales_w)

    win_d = _max_window_len(ID, OD, scale_d)
    win_h = _max_window_len(IH, OH, scale_h)
    win_w = _max_window_len(IW, OW, scale_w)
    if not (
        scale_d > 0 and scale_h > 0 and scale_w > 0 and max(win_d, win_h, win_w) <= 32
    ):
        return _generic_upsample_trilinear3d_backward(
            grad_output,
            output_size,
            input_size,
            align_corners,
            scales_d,
            scales_h,
            scales_w,
        )

    grad_out = grad_output.contiguous().view(NC, OD, OH, OW)
    grad_in = torch.empty(
        (NC, ID, IH, IW),
        device=grad_output.device,
        dtype=grad_output.dtype,
    )
    total_in = NC * ID * IH * IW
    BLOCK = 256
    grid = (triton.cdiv(total_in, BLOCK),)
    _upsample_trilinear3d_backward_gather_kernel[grid](
        grad_out,
        grad_in,
        total_in,
        ID,
        IH,
        IW,
        OD,
        OH,
        OW,
        scale_d,
        scale_h,
        scale_w,
        bias_d,
        bias_h,
        bias_w,
        win_d,
        win_h,
        win_w,
        BLOCK=BLOCK,
        num_warps=4,
        isCloseUnrollControl=True,
    )
    return grad_in.view(N, C, ID, IH, IW)
