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

from flag_gems.ops.avg_pool3d import _parse_pool3d_params, pool3d_output_size
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

from ._avg_pool3d_backward_fast import launch_fast_backward, window_length

logger = logging.getLogger(__name__)


@libentry()
@triton.jit(
    do_not_specialize=[
        "elements",
        "channels",
        "ID",
        "IH",
        "IW",
        "OD",
        "OH",
        "OW",
        "IS0",
        "IS1",
        "IS2",
        "IS3",
        "IS4",
        "OS0",
        "OS1",
        "OS2",
        "OS3",
        "OS4",
    ]
)
def _avg_pool3d_backward_gather(
    grad_output,
    grad_input,
    elements,
    channels,
    ID,
    IH,
    IW,
    OD,
    OH,
    OW,
    IS0,
    IS1,
    IS2,
    IS3,
    IS4,
    OS0,
    OS1,
    OS2,
    OS3,
    OS4,
    KD: tl.constexpr,
    KH: tl.constexpr,
    KW: tl.constexpr,
    SD: tl.constexpr,
    SH: tl.constexpr,
    SW: tl.constexpr,
    PD: tl.constexpr,
    PH: tl.constexpr,
    PW: tl.constexpr,
    COUNT_PAD: tl.constexpr,
    INV_DIVISOR: tl.constexpr,
    CONTIGUOUS_OUT: tl.constexpr,
    NEG_GRAD: tl.constexpr,
    INDEX64: tl.constexpr,
    BLOCK: tl.constexpr,
):
    if INDEX64:
        ID = ID.to(tl.int64)
        IH = IH.to(tl.int64)
        IW = IW.to(tl.int64)
    tiles = tl.cdiv(elements, BLOCK)
    for tile in range(tl.program_id(0), tiles, tl.num_programs(0)):
        pid = tile
        if INDEX64:
            pid = pid.to(tl.int64)
        i = pid * BLOCK + tl.arange(0, BLOCK)
        x = (i % IW).to(tl.int32)
        y = (i // IW % IH).to(tl.int32)
        z = (i // (IW * IH) % ID).to(tl.int32)
        plane = i // (IW * IH * ID)
        c, n = plane % channels, plane // channels
        grad_out = grad_output + n * OS0 + c * OS1

        x_last = tl.minimum((x + PW) // SW, OW - 1)
        y_last = tl.minimum((y + PH) // SH, OH - 1)
        z_last = tl.minimum((z + PD) // SD, OD - 1)
        acc = tl.full((BLOCK,), 0, tl.float32)
        # Walk the inverse window from low to high to match ATen's iteration order.
        for dz in range(tl.cdiv(KD, SD)):
            oz = z_last - (tl.cdiv(KD, SD) - 1) + dz
            mz = (oz >= 0) & (z + PD - oz * SD < KD)
            if INV_DIVISOR is None:
                lz = window_length(oz, ID, KD, SD, PD, COUNT_PAD)
            for dy in range(tl.cdiv(KH, SH)):
                oy = y_last - (tl.cdiv(KH, SH) - 1) + dy
                my = (oy >= 0) & (y + PH - oy * SH < KH)
                if INV_DIVISOR is None:
                    ly = window_length(oy, IH, KH, SH, PH, COUNT_PAD)
                for dx in range(tl.cdiv(KW, SW)):
                    ox = x_last - (tl.cdiv(KW, SW) - 1) + dx
                    mx = (ox >= 0) & (x + PW - ox * SW < KW)
                    valid = (i < elements) & mz & my & mx
                    if INDEX64:
                        offset = (
                            oz.to(tl.int64) * OS2
                            + oy.to(tl.int64) * OS3
                            + ox.to(tl.int64) * OS4
                        )
                    else:
                        offset = oz * OS2 + oy * OS3 + ox * OS4
                    val = tl.load(grad_out + offset, valid, other=0).to(tl.float32)
                    if NEG_GRAD:
                        val = -val
                    if INV_DIVISOR is None:
                        lx = window_length(ox, IW, KW, SW, PW, COUNT_PAD)
                        divisor = tl.where(valid, lx * ly * lz, 1).to(tl.float32)
                        acc += val / divisor
                    else:
                        acc += val * INV_DIVISOR
        if CONTIGUOUS_OUT:
            tl.store(grad_input + i, acc, i < elements)
        else:
            if INDEX64:
                x, y, z = x.to(tl.int64), y.to(tl.int64), z.to(tl.int64)
            dst = n * IS0 + c * IS1 + z * IS2 + y * IS3 + x * IS4
            tl.store(grad_input + dst, acc, i < elements)


def _singleton(value):
    if isinstance(value, (tuple, list)) and len(value) == 1:
        return value[0]
    return value


def avg_pool3d_backward(
    grad_output: torch.Tensor,
    input: torch.Tensor,
    kernel_size,
    stride,
    padding,
    ceil_mode,
    count_include_pad,
    divisor_override,
):
    logger.debug("GEMS_ASCEND AVG_POOL3D_BACKWARD")
    if input.ndim not in (4, 5) or grad_output.ndim != input.ndim:
        raise ValueError("avg_pool3d_backward requires matching 4D or 5D tensors")
    if grad_output.device != input.device or grad_output.dtype != input.dtype:
        raise ValueError("grad_output must match the input device and dtype")
    if divisor_override == 0:
        raise ValueError("divisor_override cannot be zero")
    unbatched = input.ndim == 4
    if unbatched:
        input = input.unsqueeze(0)
        grad_output = grad_output.unsqueeze(0)
    pool = _parse_pool3d_params(
        _singleton(kernel_size), _singleton(stride), _singleton(padding)
    )
    kernel, step, pad = pool[:3], pool[3:6], pool[6:]
    spatial = input.shape[2:]
    if input.shape[1] == 0 or any(k <= 0 or i < k for i, k in zip(spatial, kernel)):
        raise ValueError("input spatial sizes must cover a nonempty pooling window")
    pooled = tuple(
        pool3d_output_size(i, k, s, p, 1, ceil_mode)
        for i, k, s, p in zip(spatial, kernel, step, pad)
    )
    if grad_output.shape != (*input.shape[:2], *pooled):
        raise ValueError("grad_output shape does not match the pooled input shape")
    grad_input = torch.empty_like(input)
    elements = grad_input.numel()
    if elements:
        inv_divisor = None
        if divisor_override is not None:
            inv_divisor = 1.0 / divisor_override
        elif (count_include_pad or not any(pad)) and all(
            (o - 1) * s + k <= i + 2 * p
            for i, o, k, s, p in zip(spatial, pooled, kernel, step, pad)
        ):
            inv_divisor = 1.0 / (kernel[0] * kernel[1] * kernel[2])
        index64 = elements >= 2**31 or any(
            sum((size - 1) * stride for size, stride in zip(t.shape, t.stride()))
            >= 2**31
            for t in (grad_output, grad_input)
        )
        with torch_device_fn.device(input.device):
            if (
                not index64
                and grad_input.is_contiguous()
                and grad_output.is_contiguous()
                and not grad_output.is_neg()
                and launch_fast_backward(
                    grad_output,
                    grad_input,
                    kernel,
                    step,
                    pad,
                    count_include_pad,
                    inv_divisor,
                )
            ):
                return grad_input.squeeze(0) if unbatched else grad_input
            block = 512
            _avg_pool3d_backward_gather[(min(65535, triton.cdiv(elements, block)),)](
                grad_output,
                grad_input,
                elements,
                input.shape[1],
                *spatial,
                *pooled,
                *grad_input.stride(),
                *grad_output.stride(),
                *pool,
                COUNT_PAD=count_include_pad,
                INV_DIVISOR=inv_divisor,
                CONTIGUOUS_OUT=grad_input.is_contiguous(),
                NEG_GRAD=grad_output.is_neg(),
                INDEX64=index64,
                BLOCK=block,
            )
    return grad_input.squeeze(0) if unbatched else grad_input
