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

from ..utils import CORE_NUM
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
        "SD",
        "SH",
        "SW",
        "PD",
        "PH",
        "PW",
        "inv_divisor",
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
    SD,
    SH,
    SW,
    PD,
    PH,
    PW,
    COUNT_PAD: tl.constexpr,
    inv_divisor,
    VARIABLE_DIVISOR: tl.constexpr,
    CONTIGUOUS_OUT: tl.constexpr,
    ROW_GROUP: tl.constexpr,
    ADJACENT: tl.constexpr,
    CACHE_PLANE: tl.constexpr,
    NEG_GRAD: tl.constexpr,
    INDEX64: tl.constexpr,
    BLOCK: tl.constexpr,
):
    if ADJACENT:
        # A linear UB tile covers complete rows. Compute the expansion map
        # once and reuse the expanded tile for every depth in the window.
        lane = tl.arange(0, BLOCK)
        rows = BLOCK // IW
        height_tiles = tl.cdiv(IH, rows)
        depths = tl.cdiv(ID, KD)
        planes = elements // IW // IH // ID * depths
        y = lane // IW
        x = lane - y * IW
        ox = x // KW
        for tile in range(tl.program_id(1), height_tiles, tl.num_programs(1)):
            y0 = tile * rows
            top = y0 // KH
            oy = (y0 + y) // KH
            limit = tl.minimum(OH, (y0 + rows - 1) // KH + 1)
            valid = (oy < OH) & (ox < OW) & (lane < rows * IW)
            selector = tl.where(valid, (oy - top) * OW + ox, 0)
            out_mask = lane < tl.minimum(rows, IH - y0) * IW
            for plane in range(tl.program_id(0), planes, tl.num_programs(0)):
                index = plane.to(tl.int64) if INDEX64 else plane
                batch = index // depths
                oz = (index - batch * depths).to(tl.int32)
                z = oz * KD
                base = ((batch * OD + oz) * OH + top) * OW
                data = tl.load(
                    grad_output + base + lane,
                    (oz < OD) & (lane < (limit - top) * OW),
                    other=0,
                ).to(tl.float32)
                value = tl.where(
                    valid, tl.gather(data, selector, axis=0) * inv_divisor, 0.0
                ).to(grad_input.dtype.element_ty)
                for dz in range(KD):
                    if z + dz < ID:
                        start = ((batch * ID + z + dz) * IH + y0) * IW
                        tl.store(grad_input + start + lane, value, out_mask)
    elif ROW_GROUP:
        # Disjoint windows share a rectangular upstream tile. Expand it in
        # UB with one local gather, keeping both GM transfers contiguous.
        width_tiles = tl.cdiv(IW, BLOCK)
        height_tiles = tl.cdiv(IH, ROW_GROUP)
        planes = elements // IW // IH
        tiles = planes * height_tiles * width_tiles
        rows = tl.arange(0, ROW_GROUP)
        cols = tl.arange(0, BLOCK)
        for tile in range(tl.program_id(0), tiles, tl.num_programs(0)):
            plane = tile // width_tiles // height_tiles
            y0 = (tile // width_tiles % height_tiles).to(tl.int32) * ROW_GROUP
            x0 = (tile % width_tiles).to(tl.int32) * BLOCK
            y, x = y0 + rows, x0 + cols
            if INDEX64:
                plane = plane.to(tl.int64)
            batch = plane // ID
            z = (plane % ID).to(tl.int32)
            oz = (z + PD) // SD
            oy, ox = (y + PH) // SH, (x + PW) // SW
            top, left = (y0 + PH) // SH, (x0 + PW) // SW
            live = (oz < OD) & (z + PD - oz * SD < KD)
            last_y = (y0 + ROW_GROUP - 1 + PH) // SH
            last_x = (x0 + BLOCK - 1 + PW) // SW
            base = (batch * OD + oz) * OH * OW
            r, c = top + rows, left + cols
            upstream = tl.load(
                grad_output + base + r[:, None] * OW + c[None, :],
                (live & (r < OH) & (r <= last_y))[:, None]
                & ((c < OW) & (c <= last_x))[None, :],
                other=0,
            ).to(tl.float32)
            selector = (oy - top)[:, None] * BLOCK + (ox - left)[None, :]
            values = tl.gather(
                tl.reshape(upstream, (ROW_GROUP * BLOCK,)),
                tl.reshape(selector, (ROW_GROUP * BLOCK,)),
                axis=0,
            )
            value = tl.reshape(values, (ROW_GROUP, BLOCK))
            valid = (live & (oy < OH))[:, None] & (ox < OW)[None, :]
            valid = (
                valid
                & (y + PH - oy * SH < KH)[:, None]
                & (x + PW - ox * SW < KW)[None, :]
            )
            if VARIABLE_DIVISOR:
                lz = window_length(oz, ID, KD, SD, PD, COUNT_PAD)
                ly = window_length(oy, IH, KH, SH, PH, COUNT_PAD)
                lx = window_length(ox, IW, KW, SW, PW, COUNT_PAD)
                divisor = tl.where(valid, (lz * ly)[:, None] * lx[None, :], 1).to(
                    tl.float32
                )
                value /= divisor
            else:
                value *= inv_divisor
            value = tl.where(valid, value, 0.0)
            tl.store(
                grad_input + plane * IH * IW + y[:, None] * IW + x[None, :],
                value,
                (y[:, None] < IH) & (x[None, :] < IW),
            )
    else:
        area = (IH.to(tl.int64) if INDEX64 else IH) * IW
        chunks = tl.cdiv(area, BLOCK)
        tiles = elements // area * chunks
        for tile in range(tl.program_id(0), tiles, tl.num_programs(0)):
            slab = tile // chunks
            if INDEX64:
                slab = slab.to(tl.int64)
            linear = (tile % chunks) * BLOCK + tl.arange(0, BLOCK)
            y = (linear // IW).to(tl.int32)
            x = (linear - y * IW).to(tl.int32)
            z = (slab % ID).to(tl.int32)
            plane = slab // ID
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
                if VARIABLE_DIVISOR:
                    lz = window_length(oz, ID, KD, SD, PD, COUNT_PAD)
                if CACHE_PLANE:
                    # Load each strided upstream value only once, then gather
                    # overlapping windows from local storage.
                    lane = tl.arange(0, BLOCK)
                    sy = lane // OW
                    sx = lane - sy * OW
                    buf = tl.load(
                        grad_out + oz * OS2 + sy * OS3 + sx * OS4,
                        mz & (sy < OH),
                        other=0,
                    ).to(tl.float32)
                for dy in range(tl.cdiv(KH, SH)):
                    oy = y_last - (tl.cdiv(KH, SH) - 1) + dy
                    my = (oy >= 0) & (y + PH - oy * SH < KH)
                    if VARIABLE_DIVISOR:
                        ly = window_length(oy, IH, KH, SH, PH, COUNT_PAD)
                    for dx in range(tl.cdiv(KW, SW)):
                        ox = x_last - (tl.cdiv(KW, SW) - 1) + dx
                        mx = (ox >= 0) & (x + PW - ox * SW < KW)
                        valid = (linear < area) & mz & my & mx
                        if CACHE_PLANE:
                            local = tl.where(valid, oy * OW + ox, 0)
                            val = tl.where(valid, tl.gather(buf, local, axis=0), 0.0)
                        else:
                            if INDEX64:
                                offset = (
                                    oz.to(tl.int64) * OS2
                                    + oy.to(tl.int64) * OS3
                                    + ox.to(tl.int64) * OS4
                                )
                            else:
                                offset = oz * OS2 + oy * OS3 + ox * OS4
                            val = tl.load(grad_out + offset, valid, other=0).to(
                                tl.float32
                            )
                        if NEG_GRAD:
                            val = -val
                        if VARIABLE_DIVISOR:
                            lx = window_length(ox, IW, KW, SW, PW, COUNT_PAD)
                            divisor = tl.where(valid, lx * ly * lz, 1).to(tl.float32)
                            acc += val / divisor
                        else:
                            acc += val * inv_divisor
            if CONTIGUOUS_OUT:
                tl.store(grad_input + slab * area + linear, acc, linear < area)
            else:
                if INDEX64:
                    x, y, z = x.to(tl.int64), y.to(tl.int64), z.to(tl.int64)
                dst = n * IS0 + c * IS1 + z * IS2 + y * IS3 + x * IS4
                tl.store(grad_input + dst, acc, linear < area)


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
    """Compute the input gradient of a 3D average pool on Ascend."""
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
            cores = CORE_NUM
            dense = (
                grad_input.is_contiguous()
                and grad_output.is_contiguous()
                and not grad_output.is_neg()
            )
            if dense and launch_fast_backward(
                grad_output,
                grad_input,
                kernel,
                step,
                pad,
                count_include_pad,
                inv_divisor,
                cores,
            ):
                return grad_input.squeeze(0) if unbatched else grad_input
            dense_disjoint = dense and all(s >= k for s, k in zip(step, kernel))
            adjacent = (
                dense_disjoint
                and kernel == step
                and not any(pad)
                and inv_divisor is not None
                and spatial[-1] <= 4096
            )
            d, h, w = spatial
            if adjacent:
                block = min(4096, max(1024, triton.next_power_of_2(h * w)))
                row_group = 0
                tiles = elements // (d * h * w) * triton.cdiv(d, kernel[0])
                # Reuse the spatial expansion map across a grid-stride
                # sequence of depth slabs, one program per vector core.
                columns = min(cores, tiles)
                grid = (
                    columns,
                    min(triton.cdiv(h, block // w), triton.cdiv(cores, columns)),
                )
            elif dense_disjoint:
                block = min(128, triton.next_power_of_2(w))
                row_group = min(32, 2048 // block)
                tiles = (
                    elements
                    // (h * w)
                    * triton.cdiv(h, row_group)
                    * triton.cdiv(w, block)
                )
            else:
                block, row_group = min(512, max(128, triton.next_power_of_2(h * w))), 0
                tiles = elements // (h * w) * triton.cdiv(h * w, block)
            if not adjacent:
                grid = (min(32 * cores, tiles),)
            _avg_pool3d_backward_gather[grid](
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
                inv_divisor=1.0 if inv_divisor is None else inv_divisor,
                VARIABLE_DIVISOR=inv_divisor is None,
                CONTIGUOUS_OUT=grad_input.is_contiguous(),
                ROW_GROUP=row_group,
                ADJACENT=adjacent,
                CACHE_PLANE=not dense_disjoint
                and not index64
                and pooled[-2] * pooled[-1] <= block,
                NEG_GRAD=grad_output.is_neg(),
                INDEX64=index64,
                BLOCK=block,
            )
    return grad_input.squeeze(0) if unbatched else grad_input
