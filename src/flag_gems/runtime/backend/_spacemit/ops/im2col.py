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

from flag_gems.ops.col2im import _parse_col2im_params
from flag_gems.ops.im2col import _compute_output_dims
from flag_gems.utils import libentry
from flag_gems.utils.codegen_config_utils import get_codegen_config

logger = logging.getLogger(__name__)

# SPERT b1 rejects grids with more than 512 programs in total. Use the
# backend's 1D grid cap and let each program walk multiple row segments.
_MAX_PROGRAMS = get_codegen_config().max_grid_size[0]


@libentry()
@triton.jit
def im2col_kernel(
    X,
    Col,
    C,
    H,
    W,
    KH,
    KW,
    dh,
    dw,
    ph,
    pw,
    sh,
    sw,
    OH,
    OW,
    sn,
    sc,
    sy,
    sx,
    blocks,
    tasks,
    BLOCK: tl.constexpr,
):
    for task in tl.range(tl.program_id(0), tasks, tl.num_programs(0)):
        # One contiguous segment of a row of [N, C * KH * KW, OH, OW].
        line = task // blocks
        row = line // OH
        nc = row // (KH * KW)
        y = line % OH * sh + row // KW % KH * dh - ph
        ow = task % blocks * BLOCK + tl.arange(0, BLOCK)
        x = ow * sw + row % KW * dw - pw
        base = X + (nc // C).to(tl.int64) * sn + (nc % C).to(tl.int64) * sc + y * sy
        valid = (y >= 0) & (y < H) & (x >= 0) & (x < W) & (ow < OW)
        values = tl.load(base + x * sx, mask=valid, other=0.0)
        tl.store(Col + line.to(tl.int64) * OW + ow, values, mask=ow < OW)


@libentry()
@triton.jit
def col2im_kernel(
    Col,
    X,
    C,
    H,
    W,
    KH,
    KW: tl.constexpr,
    dh,
    dw,
    ph,
    pw,
    sh,
    sw,
    OH,
    OW,
    sn,
    sk,
    sl,
    blocks,
    tasks,
    BLOCK: tl.constexpr,
):
    # Neighboring output rows reuse overlapping input windows.
    chunk = tl.cdiv(tasks, tl.num_programs(0))
    start = tl.program_id(0) * chunk
    for task in tl.range(start, tl.minimum(start + chunk, tasks)):
        # Gather all overlapping windows for each output pixel. No atomics.
        line = task // blocks
        nc = line // H
        y = line % H
        x = task % blocks * BLOCK + tl.arange(0, BLOCK)
        base = Col + (nc // C).to(tl.int64) * sn + (nc % C).to(tl.int64) * KH * KW * sk
        acc = tl.zeros((BLOCK,), tl.float32)
        # Only unroll across the width. Skip rows outside the window or stride.
        for kh in tl.range(0, KH):
            h = y + ph - kh * dh
            if (h >= 0) & (h < OH * sh) & (h % sh == 0):
                row = base + kh * KW * sk + (h // sh) * OW * sl
                for kw in tl.static_range(KW):
                    w = x + pw - kw * dw
                    valid = (w >= 0) & (w < OW * sw) & (w % sw == 0)
                    ptrs = row + kw * sk + (w // sw) * sl
                    acc += tl.load(ptrs, mask=valid, other=0.0).to(tl.float32)
        tl.store(X + line.to(tl.int64) * W + x, acc, mask=x < W)


def _window(size, kernel_size, dilation, padding, stride):
    params = _parse_col2im_params(size, kernel_size, dilation, padding, stride)
    h, w, kh, kw, *_ = params
    if min(h, w, kh, kw) <= 0:
        raise ValueError("image and kernel dimensions must be positive")
    oh, ow = _compute_output_dims(*params)
    if min(oh, ow) <= 0:
        raise ValueError("sliding window does not fit the padded image")
    return (*params, oh, ow)


def _launch(kernel, src, dst, channels, window, width):
    if dst.numel() == 0:
        return
    # A one-lane masked load reads through padding on SpacemiT.
    block = min(max(triton.next_power_of_2(width), 2), 128)
    blocks = triton.cdiv(width, block)
    tasks = dst.numel() // width * blocks
    kernel[(min(tasks, _MAX_PROGRAMS),)](
        src, dst, channels, *window, *src.stride(), blocks, tasks, block
    )


class _SlidingWindow(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input, window, fold):
        ctx.window = window
        ctx.fold = fold
        h, w, kh, kw = window[:4]
        oh, ow = window[-2:]
        unbatched = input.ndim == (2 if fold else 3)
        src = input.unsqueeze(0) if unbatched else input
        n, c = src.shape[:2]
        if fold:
            c //= kh * kw
            out = src.new_empty((n, c, h, w))
            _launch(col2im_kernel, src, out, c, window, w)
        else:
            out = src.new_empty((n, c * kh * kw, oh * ow))
            _launch(im2col_kernel, src, out, c, window, ow)
        return out.squeeze(0) if unbatched else out

    @staticmethod
    def backward(ctx, grad):
        # Fold and unfold are adjoints. Keep the reverse operation in the
        # graph for higher-order gradients without saving the input tensor.
        return _SlidingWindow.apply(grad, ctx.window, not ctx.fold), None, None


def im2col(input, kernel_size, dilation=1, padding=0, stride=1):
    logger.debug("GEMS_SPACEMIT IM2COL")
    if input.ndim not in (3, 4) or input.shape[-3] == 0:
        raise ValueError("im2col expects a 3D or 4D input with nonzero channels")
    window = _window(input.shape[-2:], kernel_size, dilation, padding, stride)
    return _SlidingWindow.apply(input, window, False)


def col2im(input, output_size, kernel_size, dilation, padding, stride):
    logger.debug("GEMS_SPACEMIT COL2IM")
    if input.ndim not in (2, 3):
        raise ValueError("col2im expects a 2D or 3D input")
    window = _window(output_size, kernel_size, dilation, padding, stride)
    kh, kw = window[2:4]
    oh, ow = window[-2:]
    ck, length = input.shape[-2:]
    if ck == 0 or ck % (kh * kw) or length != oh * ow:
        raise ValueError("columns do not match the sliding window geometry")
    return _SlidingWindow.apply(input, window, True)


def im2col_backward(
    grad_output, input_size, kernel_size, dilation=1, padding=0, stride=1
):
    logger.debug("GEMS_SPACEMIT IM2COL_BACKWARD")
    return col2im(grad_output, input_size, kernel_size, dilation, padding, stride)
