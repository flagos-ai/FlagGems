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

from flag_gems.ops.avg_pool3d import _parse_pool3d_params, pool3d_output_size
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

from ..utils import CORE_NUM

logger = logging.getLogger(__name__)


@triton.jit
def _extent(origin, size, kernel, pad):
    return tl.minimum(origin + kernel, size + pad) - tl.maximum(origin, -pad)


@libentry()
@triton.jit(
    do_not_specialize=[
        "N",
        "D",
        "H",
        "W",
        "OD",
        "OH",
        "OW",
        "SD",
        "SH",
        "SW",
        "PD",
        "PH",
        "PW",
        "chunks",
        "step",
        "divisor",
    ]
)
def _pool_volumes(
    x,
    y,
    N,
    D,
    H,
    W,
    OD,
    OH,
    OW,
    KD: tl.constexpr,
    KH: tl.constexpr,
    KW: tl.constexpr,
    SD,
    SH,
    SW,
    PD,
    PH,
    PW,
    chunks,
    step,
    divisor,
    INCLUDE: tl.constexpr,
    VARIABLE: tl.constexpr,
    B: tl.constexpr,
    IB: tl.constexpr,
):
    # A single contiguous store spans short rows. Independent 8-column
    # half-precision rows can otherwise share a 32-byte transfer block.
    iv = D * H * W
    ov = OD * OH * OW
    t = tl.program_id(0)
    pos = t % chunks * B + tl.arange(0, B)
    # Only small volumes enter this path. At most 8x the input elements
    # can be produced with padding. Half a lane of bias keeps the three
    # reciprocal products away from integer boundaries in FP32.
    f = pos.to(tl.float32) + 0.5
    nc = (f * (1.0 / ov)).to(tl.int32)
    plane = (f * (1.0 / (OH * OW))).to(tl.int32)
    row = (f * (1.0 / OW)).to(tl.int32)
    z = (plane - nc * OD) * SD - PD
    h = (row - plane * OH) * SH - PH
    w = (pos - row * OW) * SW - PW
    if VARIABLE:
        dz = _extent(z, D, KD, PD if INCLUDE else 0)
        dh = _extent(h, H, KH, PH if INCLUDE else 0)
        dw = _extent(w, W, KW, PW if INCLUDE else 0)
        denom = tl.maximum(dz * dh * dw, 1).to(tl.float32)
    else:
        denom = divisor
    # Reserve the last element of the local buffer as zero padding.
    # Reuse the window map for all channel groups processed by this core.
    ids = ()
    # Reuse adjacent depth sums across the spatial window. A clipped
    # three-plane window contains at most one pair and one singleton.
    if KD == 3:
        first_z = tl.maximum(z, 0)
        depth = tl.minimum(z + KD, D) - first_z
    for i in tl.static_range(2 if KD == 3 else KD):
        if KD == 3:
            if i == 0:
                take = depth >= 2
                iz = first_z
            else:
                take = depth != 2
                iz = first_z + tl.where(depth == 3, 2, 0)
        else:
            take = (z + i >= 0) & (z + i < D)
            iz = z + i
        base = tl.where((nc < step) & take, (nc * D + iz) * H * W, IB - 1)
        for j in tl.static_range(KH):
            first = base + tl.where((h + j >= 0) & (h + j < H), (h + j) * W, IB - 1)
            for k in tl.static_range(KW):
                ix = first + tl.where((w + k >= 0) & (w + k < W), w + k, IB - 1)
                ids += (tl.minimum(ix, IB - 1),)
    for c in range(t // chunks * step, N, tl.num_programs(0) // chunks * step):
        loc = tl.arange(0, IB)
        count = tl.minimum(N - c, step)
        buf = tl.load(x + c * iv + loc, loc < count * iv, 0.0).to(tl.float32)
        acc = tl.full((B,), 0.0, tl.float32)
        if KD == 3:
            pair = buf + tl.load(
                x + c * iv + H * W + loc, loc < count * iv - H * W, 0.0
            ).to(tl.float32)
            for i in tl.static_range(KH * KW):
                acc += tl.gather(pair, ids[i], axis=0)
            for i in tl.static_range(KH * KW):
                acc += tl.gather(buf, ids[KH * KW + i], axis=0)
        else:
            for i in tl.static_range(KD * KH * KW):
                acc += tl.gather(buf, ids[i], axis=0)
        tl.store(y + c * ov + pos, acc / denom, pos < count * ov)


@libentry()
@triton.jit(
    do_not_specialize=[
        "rows",
        "N",
        "D",
        "H",
        "W",
        "OD",
        "OH",
        "OW",
        "KD",
        "KH",
        "KW",
        "SD",
        "SH",
        "SW",
        "PD",
        "PH",
        "PW",
        "divisor",
    ]
)
def _pool_planes(
    rows,
    x,
    y,
    N,
    D,
    H,
    W,
    OD,
    OH,
    OW,
    KD,
    KH,
    KW,
    SD,
    SH,
    SW,
    PD,
    PH,
    PW,
    divisor,
    INCLUDE: tl.constexpr,
    VARIABLE: tl.constexpr,
    B: tl.constexpr,
    IB: tl.constexpr,
    UNROLL_H: tl.constexpr,
    UNROLL_W: tl.constexpr,
):
    # Reduce depth before the spatial gather when a plane fits in UB.
    area = OH.to(tl.int64) * OW
    tiles = tl.cdiv(OH, rows) if IB else tl.cdiv(area, B)
    for task in range(
        tl.program_id(0), N.to(tl.int64) * OD * tiles, tl.num_programs(0)
    ):
        page = task // tiles
        if IB:
            # The local plane fits in 32 bits even for large batches.
            z = (page % OD).to(tl.int32) * SD - PD
            first = (task % tiles).to(tl.int32) * rows
            top = tl.maximum(first * SH - PH, 0)
            pos = tl.arange(0, B)
            live_out = pos < tl.minimum(rows, OH - first) * OW
            r = ((pos.to(tl.float32) + 0.5) * (1.0 / OW)).to(tl.int32)
        else:
            z = page % OD * SD - PD
            pos = (task % tiles) * B + tl.arange(0, B)
            r = pos // OW
            first = page * 0
            top = 0
            live_out = pos < area
        h = (r + first) * SH - PH
        w = (pos - r * OW) * SW - PW
        if VARIABLE:
            dz = _extent(z, D, KD, PD if INCLUDE else 0)
            dh = _extent(h, H, KH, PH if INCLUDE else 0)
            dw = _extent(w, W, KW, PW if INCLUDE else 0)
            denom = tl.maximum(dz * dh * dw, 1).to(tl.float32)
        else:
            denom = divisor
        base = x + page // OD * D * H * W
        acc = tl.full((B,), 0.0, tl.float32)
        if IB:
            offsets = tl.arange(0, IB)
            data = tl.full((IB,), 0.0, tl.float32)
            for i in range(tl.maximum(z, 0), tl.minimum(z + KD, D)):
                data += tl.load(
                    base + (i.to(tl.int64) * H + top) * W + offsets,
                    offsets
                    < tl.minimum((H - top).to(tl.int64) * W, IB - 1).to(tl.int32),
                    0.0,
                ).to(tl.float32)
        if UNROLL_H:
            for j in tl.static_range(UNROLL_H):
                for k in tl.static_range(UNROLL_W):
                    live = (
                        live_out
                        & (h + j >= 0)
                        & (h + j < H)
                        & (w + k >= 0)
                        & (w + k < W)
                    )
                    ix = (h + j - top) * W + w + k
                    acc += tl.gather(data, tl.where(live, ix, IB - 1), axis=0)
        else:
            for j in range(KH):
                for k in range(KW):
                    live = (
                        live_out
                        & (h + j >= 0)
                        & (h + j < H)
                        & (w + k >= 0)
                        & (w + k < W)
                    )
                    ix = (h + j - top) * W + w + k
                    if IB:
                        acc += tl.gather(
                            data, tl.where(live, ix, IB - 1).to(tl.int32), axis=0
                        )
                    else:
                        for i in range(tl.maximum(z, 0), tl.minimum(z + KD, D)):
                            acc += tl.load(base + i * H * W + ix, live, 0.0).to(
                                tl.float32
                            )
        tl.store(y + page * area + first.to(tl.int64) * OW + pos, acc / denom, live_out)


def _scalar(v):
    return v[0] if isinstance(v, (list, tuple)) and len(v) == 1 else v


def avg_pool3d(
    input,
    kernel_size,
    stride=None,
    padding=0,
    ceil_mode=False,
    count_include_pad=True,
    divisor_override=None,
):
    """Pool contiguous NCDHW volumes or unbatched CDHW input on Ascend."""
    logger.debug("GEMS_ASCEND AVG_POOL3D")
    if input.ndim not in (4, 5):
        raise ValueError("avg_pool3d expects a 4D or 5D tensor")
    if divisor_override == 0:
        raise ValueError("divisor_override cannot be zero")
    params = _parse_pool3d_params(
        _scalar(kernel_size), _scalar(stride), _scalar(padding)
    )
    kernel, step, pad = params[:3], params[3:6], params[6:]
    spatial = input.shape[-3:]
    if not input.shape[-4] or any(k <= 0 or k > i for k, i in zip(kernel, spatial)):
        raise ValueError("input spatial sizes must cover a nonempty pooling window")
    out = tuple(
        pool3d_output_size(i, k, s, p, 1, ceil_mode)
        for i, k, s, p in zip(spatial, kernel, step, pad)
    )
    y = torch.empty((*input.shape[:-3], *out), device=input.device, dtype=input.dtype)
    if not y.numel():
        return y
    full = (count_include_pad or not any(pad)) and all(
        (o - 1) * s + k <= i + 2 * p
        for i, o, k, s, p in zip(spatial, out, kernel, step, pad)
    )
    variable = divisor_override is None and not full
    divisor = float(divisor_override or math.prod(kernel))
    with torch_device_fn.device(input.device):
        _launch(input.contiguous(), y, params, divisor, count_include_pad, variable)
    return y


def _launch(x, y, params, divisor, include, variable):
    n = math.prod(x.shape[:-3])
    spatial = x.shape[-3:]
    out = y.shape[-3:]
    args = (x, y, n, *spatial, *out, *params)
    # Leave room for one zero sentinel and the unrolled int32 maps.
    block = 1024
    capacity = 8192
    volume = math.prod(spatial)
    if (
        volume < capacity
        and math.prod(params[:3]) <= 27
        and max(x.numel(), y.numel()) < 2**31
    ):
        pooled = math.prod(out)
        group = min((capacity - 1) // volume, max(1, block // pooled))
        chunks = triton.cdiv(pooled, block)
        grid = chunks * min(CORE_NUM, triton.cdiv(n, group))
        _pool_volumes[(grid,)](
            *args, chunks, group, divisor, include, variable, block, capacity
        )
    else:
        # Select complete output rows such that their input stripe, including
        # the overlapping halo, fits in the same local buffer.
        # A small plane fits in one short tile. Keep full output tiles for
        # larger planes so that reducing UB traffic does not add waves.
        if spatial[1] * spatial[2] < 2048 and out[1] * out[2] <= 512:
            block, capacity = 512, 2048
        elif params[1] * spatial[2] < 4096:
            capacity = 4096
        height = (capacity - 1) // spatial[2]
        rows = min(block // out[2], 1 + (height - params[1]) // params[4], out[1])
        ib = capacity if rows > 0 else 0
        tiles = (
            n
            * out[0]
            * (triton.cdiv(out[1], rows) if ib else triton.cdiv(out[1] * out[2], block))
        )
        # Bound the number of live gather offsets for small spatial windows.
        window = params[1:3] if ib and params[1] * params[2] <= 9 else (0, 0)
        _pool_planes[(min(tiles, 32 * CORE_NUM),)](
            rows, *args, divisor, include, variable, block, ib, *window
        )
