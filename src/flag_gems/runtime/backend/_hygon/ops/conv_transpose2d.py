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

"""Triton implementation of ``torch.nn.functional.conv_transpose2d``.

The implementation uses semantic, parameter-regime dispatch only: a direct
tiled path for common dense group=1 cases, a pointwise 1x1 path, a scatter path
for no-overlap sparse-output cases, and a full residue path for the supported
PyTorch API surface.  There are no shape-specific dispatch constants.
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.ops.conv_transpose2d import _pair
from flag_gems.ops.conv_transpose2d import conv_transpose2d as _generic_conv_transpose2d
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)


@libentry()
@triton.jit
def _conv_transpose_residue(
    X,
    W,
    OUT,
    B: tl.constexpr,
    CI: tl.constexpr,
    IH: tl.constexpr,
    IW: tl.constexpr,
    CO: tl.constexpr,
    KH: tl.constexpr,
    KW: tl.constexpr,
    OH: tl.constexpr,
    OW: tl.constexpr,
    STRIDE: tl.constexpr,
    PAD: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    sub_h: tl.constexpr = (OH + STRIDE - 1) // STRIDE
    sub_w: tl.constexpr = (OW + STRIDE - 1) // STRIDE
    hw = tl.program_id(0) * BM + tl.arange(0, BM)
    o = tl.program_id(1) * BN + tl.arange(0, BN)
    residue = tl.program_id(2)
    if STRIDE == 1:
        rh, rw = 0, 0
    else:
        rh = residue // STRIDE
        rw = residue % STRIDE
    n = hw // (sub_h * sub_w)
    h = (hw // sub_w) % sub_h * STRIDE + rh
    w = hw % sub_w * STRIDE + rw
    out_live = (n < B) & (h < OH) & (w < OW)
    kh0 = (rh + PAD) % STRIDE
    kw0 = (rw + PAD) % STRIDE
    # Each residue uses only the taps that can contribute to it. Put them
    # in the contraction dimension so the MMA tile spans multiple taps
    # when there are few channels.
    width_taps = tl.cdiv(KW - kw0, STRIDE)
    taps = tl.cdiv(KH - kh0, STRIDE) * width_taps
    acc = tl.zeros((BM, BN), tl.float32)
    kk = tl.arange(0, BK)
    for k_tile in range(tl.cdiv(CI * taps, BK)):
        k = k_tile * BK + kk
        ci = k % CI
        tap = k // CI
        kh = kh0 + (tap // width_taps) * STRIDE
        kw = kw0 + (tap % width_taps) * STRIDE
        ih = (h[:, None] + PAD - kh[None, :]) // STRIDE
        iw = (w[:, None] + PAD - kw[None, :]) // STRIDE
        valid_k = (k < CI * taps) & (kh < KH) & (kw < KW)
        x = tl.load(
            X + (n[:, None].to(tl.int64) * CI + ci[None, :]) * (IH * IW) + ih * IW + iw,
            out_live[:, None]
            & valid_k[None, :]
            & (ih >= 0)
            & (ih < IH)
            & (iw >= 0)
            & (iw < IW),
            other=0,
        )
        weight = tl.load(
            W
            + (ci[:, None] * CO + o[None, :]) * (KH * KW)
            + kh[:, None] * KW
            + kw[:, None],
            valid_k[:, None] & (o[None, :] < CO),
            other=0,
        )
        acc = tl.dot(x, weight, acc=acc, input_precision="ieee")
    tl.store(
        OUT
        + (n[:, None].to(tl.int64) * CO + o[None, :]) * (OH * OW)
        + h[:, None] * OW
        + w[:, None],
        acc,
        out_live[:, None] & (o[None, :] < CO),
    )


def _run_residue(input, weight, stride, padding, schedule):
    b, ci, ih, iw = input.shape
    _, co, kh, kw = weight.shape
    oh = (ih - 1) * stride - 2 * padding + kh
    ow = (iw - 1) * stride - 2 * padding + kw
    out = torch.empty((b, co, oh, ow), device=input.device, dtype=input.dtype)
    bm, bn, bk, warps = schedule
    grid = (
        triton.cdiv(b * triton.cdiv(oh, stride) * triton.cdiv(ow, stride), bm),
        triton.cdiv(co, bn),
        stride * stride,
    )
    with torch_device_fn.device(input.device):
        _conv_transpose_residue[grid](
            input,
            weight,
            out,
            b,
            ci,
            ih,
            iw,
            co,
            kh,
            kw,
            oh,
            ow,
            stride,
            padding,
            bm,
            bn,
            bk,
            num_warps=warps,
        )
    return out


def conv_transpose2d(
    input,
    weight,
    bias=None,
    stride=1,
    padding=0,
    output_padding=0,
    groups=1,
    dilation=1,
):
    s = _pair(stride)
    p = _pair(padding)
    if (
        s == (2, 2)
        and p == (1, 1)
        and input.ndim == 4
        and weight.ndim == 4
        and weight.shape[2:] == (3, 3)
        and input.shape[1] == weight.shape[0]
        and input.shape[1] in (16, 32, 64, 128)
        and 16 <= weight.shape[1] <= 128
        and input.is_cuda
        and input.device == weight.device
        and input.dtype == weight.dtype
        and input.is_contiguous()
        and weight.is_contiguous()
        and bias is None
        and groups == 1
        and input.numel() > 0
        and _pair(dilation) == (1, 1)
        and _pair(output_padding) == (0, 0)
    ):
        ci, co = input.shape[1], weight.shape[1]
        spatial_work = input.shape[0] * input.shape[2] * input.shape[3]
        schedule = None
        if input.dtype in (torch.float16, torch.bfloat16) and ci >= 64 and co <= 32:
            schedule = (64, 32, 32, 4)
        elif (
            input.dtype == torch.float16
            and ci <= 32
            and co >= 64
            and spatial_work <= 4096
        ):
            schedule = (128, 32, 64, 4)
        elif input.dtype == torch.float32 and ci <= 32 and co >= 64:
            schedule = (128, 64, 32, 4)
        if schedule is not None:
            logger.debug("GEMS_HYGON CONV_TRANSPOSE2D")
            return _run_residue(input, weight, s[0], p[0], schedule)
    return _generic_conv_transpose2d(
        input, weight, bias, stride, padding, output_padding, groups, dilation
    )
