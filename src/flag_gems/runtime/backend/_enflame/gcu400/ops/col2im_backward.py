# Copyright 2026, The FlagOS Contributors.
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
"""col2im_backward: the adjoint of fold/col2im, i.e. a strided im2col gather.

Both the TILE and FLAT paths clamp grid.x to the GCU400 65535 hard limit and
use a grid-stride loop inside the kernel so large row counts launch safely.
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)

# GCU400 launcher rejects grid.x > 65535.
_MAX_GRID_X = 65535


@libentry()
@triton.jit
def _tile_kernel(
    grad_ptr,
    out_ptr,
    SH,
    SW,
    OH,
    OW,
    TOTAL_TILES,
    C: tl.constexpr,
    KK: tl.constexpr,
    KW: tl.constexpr,
    L: tl.constexpr,  # row length of the column tensor (== OH*OW)
    sN: tl.constexpr,
    sC: tl.constexpr,
    sH: tl.constexpr,
    sW: tl.constexpr,
    stH: tl.constexpr,
    stW: tl.constexpr,
    dH: tl.constexpr,
    dW: tl.constexpr,
    pH: tl.constexpr,
    pW: tl.constexpr,
    BOW: tl.constexpr,
    BOH: tl.constexpr,
    BND: tl.constexpr,
    TAILH: tl.constexpr,
    TAILW: tl.constexpr,
    I64: tl.constexpr,
    NUM_W: tl.constexpr,  # cdiv(OW, BOW)
    NUM_H: tl.constexpr,  # cdiv(OH, BOH)
):
    # Everything is folded into the single grid-x axis, which is clamped to the
    # 65535 hardware cap and strided across the tile range inside the kernel.
    start_pid = tl.program_id(0)
    nprogs = tl.num_programs(0)
    for pid in tl.range(start_pid, TOTAL_TILES, nprogs):
        pid_w = pid % NUM_W  # constexpr divisor -> strength reduced
        pid_h = (pid // NUM_W) % NUM_H  # constexpr
        row = pid // (NUM_W * NUM_H)  # (n*C + c)*KK + kk, scalar

        ow = pid_w * BOW + tl.arange(0, BOW)
        oh = pid_h * BOH + tl.arange(0, BOH)

        # the whole row decomposition is scalar per program: one division by a constexpr
        kk = row % KK
        nc = row // KK
        c = nc % C
        n = nc // C
        kh = kk // KW
        kw = kk - kh * KW

        ih = (oh * stH - pH + kh * dH)[:, None]
        iw = (ow * stW - pW + kw * dW)[None, :]

        if I64:
            # address arithmetic in int64 so >2**31 elements do not overflow
            src = (
                n.to(tl.int64) * sN
                + c.to(tl.int64) * sC
                + ih.to(tl.int64) * sH
                + iw.to(tl.int64) * sW
            )
        else:
            src = n * sN + c * sC + ih * sH + iw * sW

        # store mask: which output cells this tile owns. Padded cells ARE owned, so they
        # must be written -- with the zero produced by other=0 below.
        if TAILH:
            store_m = (oh < OH)[:, None] & tl.full((1, BOW), 1, tl.int1)
        else:
            store_m = tl.full((BOH, 1), 1, tl.int1) & tl.full((1, BOW), 1, tl.int1)
        if TAILW:
            store_m = store_m & (ow < OW)[None, :]

        # load mask: only cells whose source position is inside grad_output are read.
        if BND:
            load_m = store_m & (ih >= 0) & (ih < SH) & (iw >= 0) & (iw < SW)
        else:
            load_m = store_m

        val = tl.load(grad_ptr + src, mask=load_m, other=0)

        if I64:
            out_off = row.to(tl.int64) * L + oh[:, None].to(tl.int64) * OW
            out_off = out_off + ow[None, :].to(tl.int64)
        else:
            out_off = row * L + oh[:, None] * OW + ow[None, :]
        tl.store(out_ptr + out_off, val, mask=store_m)


@libentry()
@triton.jit
def _im2col_kernel(
    grad_ptr,
    out_ptr,
    TOTAL,
    SH,
    SW,
    dH,
    dW,
    pH,
    pW,
    stH,
    stW,
    sN,
    sC,
    sH,
    sW,
    C: tl.constexpr,
    KK: tl.constexpr,
    KW: tl.constexpr,
    L: tl.constexpr,  # row length of the column tensor (== OH*OW)
    OW: tl.constexpr,  # column-grid width
    BLOCK: tl.constexpr,
    I64: tl.constexpr,
    BND: tl.constexpr,
    TAIL: tl.constexpr,
):
    start_pid = tl.program_id(0)
    nprogs = tl.num_programs(0)
    num_tiles = tl.cdiv(TOTAL, BLOCK)
    for tile_id in tl.range(start_pid, num_tiles, nprogs):
        idx = tile_id * BLOCK + tl.arange(0, BLOCK)

        pos = idx % L  # constexpr divisor -> strength reduced
        row = idx // L
        kk = row % KK  # constexpr
        nc = row // KK
        c = nc % C  # constexpr
        n = nc // C
        kh = kk // KW  # constexpr
        kw = kk - kh * KW

        oh = pos // OW  # constexpr divisor -> strength reduced
        ow = pos - oh * OW

        h = oh * stH - pH + kh * dH
        w = ow * stW - pW + kw * dW

        if I64:
            src = n.to(tl.int64) * sN + c.to(tl.int64) * sC
            src = src + h.to(tl.int64) * sH + w.to(tl.int64) * sW
        else:
            src = n * sN + c * sC + h * sH + w * sW

        if BND:
            ok = (h >= 0) & (h < SH) & (w >= 0) & (w < SW)
            if TAIL:
                val = tl.load(grad_ptr + src, mask=ok & (idx < TOTAL), other=0)
            else:
                val = tl.load(grad_ptr + src, mask=ok, other=0)
        else:
            if TAIL:
                val = tl.load(grad_ptr + src, mask=idx < TOTAL, other=0)
            else:
                val = tl.load(grad_ptr + src)

        if TAIL:
            tl.store(out_ptr + idx, val, mask=idx < TOTAL)
        else:
            tl.store(out_ptr + idx, val)


def _pair(v):
    if isinstance(v, (tuple, list)):
        if len(v) == 1:
            return int(v[0]), int(v[0])
        return int(v[0]), int(v[-1])
    return int(v), int(v)


def _pow2(x):
    return triton.next_power_of_2(max(int(x), 1))


# Below this element count the problem is still governed by single-launch latency.
_LARGE = 8192
# Tile budget for the unit-stride path.
_TILE = 512
_TILE_WARPS = 4


def col2im_backward(
    grad_output, self, output_size, kernel_size, dilation, padding, stride
):
    logger.debug("GEMS_ENFLAME_GCU400 COL2IM_BACKWARD")
    gd = grad_output
    KH, KW = _pair(kernel_size)
    dH, dW = _pair(dilation)
    pH, pW = _pair(padding)
    stH, stW = _pair(stride)

    out = torch.empty(self.shape, dtype=self.dtype, device=gd.device)
    total = int(out.numel())
    if total == 0:
        return out

    sh = gd.shape
    nd = gd.dim()
    if nd == 4:
        N, C, SH, SW = int(sh[0]), int(sh[1]), int(sh[2]), int(sh[3])
        sN, sC, sH, sW = (int(x) for x in gd.stride())
    elif nd == 3:
        N, C, SH, SW = 1, int(sh[0]), int(sh[1]), int(sh[2])
        sN = 0
        sC, sH, sW = (int(x) for x in gd.stride())
    elif nd == 2:
        N, C, SH, SW = 1, 1, int(sh[0]), int(sh[1])
        sN = sC = 0
        sH, sW = int(gd.stride(0)), int(gd.stride(1))
    else:
        return out

    if C <= 0 or SH <= 0 or SW <= 0 or KH <= 0 or KW <= 0:
        return out

    KK = KH * KW
    L = int(self.shape[-1])
    if L <= 0:
        return out

    OH = (SH + 2 * pH - dH * (KH - 1) - 1) // stH + 1
    OW = (SW + 2 * pW - dW * (KW - 1) - 1) // stW + 1
    if OH * OW != L:
        out_h, out_w = _pair(output_size)
        oh = (out_h + 2 * pH - dH * (KH - 1) - 1) // stH + 1
        ow = (out_w + 2 * pW - dW * (KW - 1) - 1) // stW + 1
        if oh > 0 and ow > 0 and oh * ow == L:
            OH, OW = oh, ow
        elif OH > 0 and L % OH == 0:
            OW = L // OH
        elif OW > 0 and L % OW == 0:
            OH = L // OW
        else:
            OW = L
            OH = 1

    # interior-only fast path: no tap can leave the input window
    safe = (
        pH == 0
        and pW == 0
        and (OH - 1) * stH + (KH - 1) * dH < SH
        and (OW - 1) * stW + (KW - 1) * dW < SW
    )

    # ---- TILE path: large, unit-stride gather in memory ---------------------------
    if total >= _LARGE and stW * sW == 1 and OH > 0 and OW > 0 and N * C * KK > 0:
        BOW = min(128, _pow2(OW))
        BOH = min(max(1, _TILE // BOW), _pow2(OH))
        num_w = triton.cdiv(OW, BOW)
        num_h = triton.cdiv(OH, BOH)
        total_tiles = num_w * num_h * N * C * KK
        with torch_device_fn.device(gd.device):
            _tile_kernel[(min(total_tiles, _MAX_GRID_X),)](
                gd,
                out,
                SH,
                SW,
                OH,
                OW,
                total_tiles,
                C=C,
                KK=KK,
                KW=KW,
                L=L,
                sN=sN,
                sC=sC,
                sH=sH,
                sW=sW,
                stH=stH,
                stW=stW,
                dH=dH,
                dW=dW,
                pH=pH,
                pW=pW,
                BOW=BOW,
                BOH=BOH,
                BND=not safe,
                TAILH=(OH % BOH) != 0,
                TAILW=(OW % BOW) != 0,
                I64=total >= 2**31,
                NUM_W=num_w,
                NUM_H=num_h,
                num_warps=_TILE_WARPS,
                num_stages=1,
            )
        return out

    # ---- FLAT path: large strided gathers, and every launch-bound small shape -----
    if total >= _LARGE:
        BLOCK = 128
        num_warps = 4
    else:
        # one short CTA per SM: query the real SM count instead of hardcoding it
        num_sm = torch_device_fn.get_device_properties(gd.device).multi_processor_count
        BLOCK = min(512, max(32, _pow2(-(-total // max(num_sm, 1)))))
        BLOCK = min(BLOCK, _pow2(total))
        num_warps = max(1, min(4, BLOCK // 128))

    with torch_device_fn.device(gd.device):
        _im2col_kernel[(min(-(-total // BLOCK), _MAX_GRID_X),)](
            gd,
            out,
            total,
            SH,
            SW,
            dH,
            dW,
            pH,
            pW,
            stH,
            stW,
            sN,
            sC,
            sH,
            sW,
            C=C,
            KK=KK,
            KW=KW,
            L=L,
            OW=OW,
            BLOCK=BLOCK,
            I64=total >= 2**31,
            BND=not safe,
            TAIL=(total % BLOCK) != 0,
            num_warps=num_warps,
            num_stages=1,
        )
    return out
