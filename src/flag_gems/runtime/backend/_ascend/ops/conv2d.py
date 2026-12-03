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

import ctypes
import os
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import torch
import torch_npu
import triton
import triton.language as tl
from torch.nn.modules.utils import _pair

from flag_gems.ops.conv2d import conv2d as _generic_conv2d
from flag_gems.runtime import torch_device_fn

_BUILD_DIR = "FLAG_GEMS_ASCEND_CONV2D_BUILD_DIR"
_RAW_DIR = "FLAG_GEMS_ASCEND_CONV2D_RAW_DIR"
_AIV_LAUNCH = dict(num_warps=4, num_stages=1, multibuffer=False)

# N, Cin, H, W, Cout, KH, KW, stride, padding, groups
_WORKLOADS = (
    (32, 64, 128, 128, 32, 3, 3, 1, 1, 1),
    (104, 16, 32, 32, 32, 4, 4, 1, 0, 1),
    (64, 32, 18, 18, 32, 5, 5, 2, 1, 1),
    (64, 32, 210, 210, 64, 5, 5, 2, 1, 1),
    (16, 32, 24, 24, 24, 3, 3, 1, 1, 2),
)


@dataclass(frozen=True)
class _CubeConfig:
    input_hw: tuple
    images: int
    restore_rows: int
    prefix_store: bool


_CUBE_CONFIGS = (
    _CubeConfig((128, 128), 4, 1, False),
    _CubeConfig((35, 35), 104, 1, True),
    _CubeConfig((18, 18), 64, 4, False),
    _CubeConfig((210, 210), 8, 4, False),
    _CubeConfig((26, 26), 16, 1, True),
)


@dataclass(frozen=True)
class _Fp32Config:
    copy_tile: tuple
    block_m: int
    reuse: int
    columns_tail: int


_FP32_CONFIGS = (
    _Fp32Config((32, 64), 128, 2, 128),
    _Fp32Config((32, 64), 64, 4, 128),
    _Fp32Config((8, 8), 64, 4, 64),
    _Fp32Config((32, 64), 128, 2, 128),
    _Fp32Config((32, 32), 64, 4, 64),
)


class _Problem:
    def __init__(self, index):
        self.index = index
        (
            self.n,
            self.ci,
            self.h,
            self.w,
            self.co,
            self.kh,
            self.kw,
            self.s,
            self.p,
            self.g,
        ) = _WORKLOADS[index]
        self.cg, self.ng = self.ci // self.g, self.co // self.g
        self.ho = (self.h + 2 * self.p - self.kh) // self.s + 1
        self.wo = (self.w + 2 * self.p - self.kw) // self.s + 1
        self.x_shape = (self.n, self.ci, self.h, self.w)
        self.w_shape = (self.co, self.cg, self.kh, self.kw)
        self.y_shape = (self.n, self.co, self.ho, self.wo)


_PROBLEMS = tuple(_Problem(index) for index in range(len(_WORKLOADS)))
_CASES = {(p.x_shape, p.w_shape, (p.s, p.s), (p.p, p.p), p.g): p for p in _PROBLEMS}


@triton.jit
def store_matrix(
    Y,
    value,
    target,
    P: tl.constexpr,
    WO: tl.constexpr,
    CHANNELS: tl.constexpr,
    HEIGHT: tl.constexpr,
    COLS: tl.constexpr,
):
    c = tl.arange(0, CHANNELS)
    if (HEIGHT == 1) or (WO == COLS):
        s = tl.arange(0, HEIGHT * COLS)
        tl.store(Y + target + c[:, None] * P + s[None, :], value)
    else:
        row, col = tl.arange(0, HEIGHT), tl.arange(0, COLS)
        output = tl.reshape(value, (CHANNELS, HEIGHT, COLS))
        tl.store(
            Y
            + target
            + c[:, None, None] * P
            + row[None, :, None] * WO
            + col[None, None, :],
            output,
        )


@triton.jit
def store_prefix(
    Y,
    value,
    target,
    P: tl.constexpr,
    WO: tl.constexpr,
    CHANNELS: tl.constexpr,
    HEIGHT: tl.constexpr,
    VALID_COLS: tl.constexpr,
):
    c, col = tl.arange(0, 16), tl.arange(0, 8)
    if HEIGHT == 1:
        tl.store(
            Y + target + c[:, None] * P + col[None, :],
            value,
            (c < CHANNELS)[:, None] & (col < VALID_COLS)[None, :],
        )
    else:
        row = tl.arange(0, HEIGHT)
        output = tl.reshape(value, (16, HEIGHT, 8))
        tl.store(
            Y
            + target
            + c[:, None, None] * P
            + row[None, :, None] * WO
            + col[None, None, :],
            output,
            (c < CHANNELS)[:, None, None] & (col < VALID_COLS)[None, None, :],
        )


@triton.jit
def restore_piece(
    T,
    Y,
    source,
    target,
    P: tl.constexpr,
    WO: tl.constexpr,
    CHANNELS: tl.constexpr,
    HEIGHT: tl.constexpr,
    COLS: tl.constexpr,
    VALID_COLS: tl.constexpr,
    PREFIX_STORE: tl.constexpr,
):
    s, c = tl.arange(0, HEIGHT * COLS), tl.arange(0, 16)
    value = tl.load(T + source + s[:, None] * 16 + c[None, :])
    if PREFIX_STORE and ((CHANNELS != 16) or (VALID_COLS != COLS)):
        store_prefix(Y, tl.trans(value), target, P, WO, CHANNELS, HEIGHT, VALID_COLS)
    elif CHANNELS == 16:
        store_matrix(Y, tl.trans(value), target, P, WO, 16, HEIGHT, COLS)
    else:
        lo8, hi8 = tl.split(
            tl.permute(tl.reshape(value, (HEIGHT * COLS, 2, 8)), (0, 2, 1))
        )
        hi4, _ = tl.split(tl.permute(tl.reshape(hi8, (HEIGHT * COLS, 2, 4)), (0, 2, 1)))
        store_matrix(Y, tl.trans(lo8), target, P, WO, 8, HEIGHT, COLS)
        store_matrix(Y, tl.trans(hi4), target + 8 * P, P, WO, 4, HEIGHT, COLS)


@triton.jit
def restore_group(
    T,
    Y,
    source,
    target,
    P: tl.constexpr,
    WO: tl.constexpr,
    NP: tl.constexpr,
    CHANNELS: tl.constexpr,
    HEIGHT: tl.constexpr,
    PREFIX_STORE: tl.constexpr,
    UNROLL: tl.constexpr,
):
    for group in range((WO // 8) // UNROLL):
        for lane in tl.static_range(UNROLL):
            restore_piece(
                T,
                Y,
                source + (group * UNROLL + lane) * NP * 64,
                target + (group * UNROLL + lane) * 8,
                P,
                WO,
                CHANNELS,
                HEIGHT,
                8,
                8,
                PREFIX_STORE,
            )
    for lane in tl.static_range((WO // 8) % UNROLL):
        restore_piece(
            T,
            Y,
            source + ((WO // 8) // UNROLL * UNROLL + lane) * NP * 64,
            target + ((WO // 8) // UNROLL * UNROLL + lane) * 8,
            P,
            WO,
            CHANNELS,
            HEIGHT,
            8,
            8,
            PREFIX_STORE,
        )
    if WO % 8:
        if PREFIX_STORE:
            # A full physical YT row exists; only the valid output prefix is stored.
            restore_piece(
                T,
                Y,
                source + (WO // 8) * NP * 64,
                target + (WO // 8) * 8,
                P,
                WO,
                CHANNELS,
                HEIGHT,
                8,
                WO % 8,
                True,
            )
        else:
            for row in range(HEIGHT):
                for bit in tl.static_range(3):
                    if ((WO % 8) // (2**bit)) % 2:
                        start = (WO % 8) % (2**bit)
                        restore_piece(
                            T,
                            Y,
                            source + (WO // 8) * NP * 64 + row * 128 + start * 16,
                            target + (WO // 8) * 8 + row * WO + start,
                            P,
                            WO,
                            CHANNELS,
                            1,
                            2**bit,
                            2**bit,
                            False,
                        )


@triton.jit
def restore_dispatch(
    T,
    Y,
    source,
    target,
    nb,
    P: tl.constexpr,
    WO: tl.constexpr,
    NG: tl.constexpr,
    NP: tl.constexpr,
    HEIGHT: tl.constexpr,
    PREFIX_STORE: tl.constexpr,
    UNROLL: tl.constexpr,
):
    if NG % 16 == 0:
        restore_group(T, Y, source, target, P, WO, NP, 16, HEIGHT, PREFIX_STORE, UNROLL)
    elif NG == 12:
        restore_group(T, Y, source, target, P, WO, NP, 12, HEIGHT, PREFIX_STORE, UNROLL)
    else:
        if nb < NG // 16:
            restore_group(
                T, Y, source, target, P, WO, NP, 16, HEIGHT, PREFIX_STORE, UNROLL
            )
        else:
            restore_group(
                T, Y, source, target, P, WO, NP, 12, HEIGHT, PREFIX_STORE, UNROLL
            )


@triton.jit
def restore_schedule(
    T,
    Y,
    B: tl.constexpr,
    G: tl.constexpr,
    NG: tl.constexpr,
    NP: tl.constexpr,
    HO: tl.constexpr,
    WO: tl.constexpr,
    HT: tl.constexpr,
    WT: tl.constexpr,
    ROWS: tl.constexpr,
    ROW_BITS: tl.constexpr,
    PREFIX_STORE: tl.constexpr,
    UNROLL: tl.constexpr,
):
    for job in range(
        tl.program_id(0), B * G * (NP // 16) * tl.cdiv(HO, ROWS), tl.num_programs(0)
    ):
        hg = job % tl.cdiv(HO, ROWS)
        nb = (job // tl.cdiv(HO, ROWS)) % (NP // 16)
        bg = job // (tl.cdiv(HO, ROWS) * (NP // 16))
        oh = hg * ROWS
        source = ((bg * HT + oh // 8) * WT * (NP // 16) + nb) * 1024 + (oh % 8) * 128
        target = (bg * NG + nb * 16).to(tl.int64) * HO * WO + oh * WO
        if HO % ROWS == 0:
            restore_dispatch(
                T,
                Y,
                source,
                target,
                nb,
                HO * WO,
                WO,
                NG,
                NP,
                ROWS,
                PREFIX_STORE,
                UNROLL,
            )
        else:
            if hg < HO // ROWS:
                restore_dispatch(
                    T,
                    Y,
                    source,
                    target,
                    nb,
                    HO * WO,
                    WO,
                    NG,
                    NP,
                    ROWS,
                    PREFIX_STORE,
                    UNROLL,
                )
            else:
                for bit in tl.static_range(ROW_BITS):
                    if ((HO % ROWS) // (2**bit)) % 2:
                        start = (HO % ROWS) % (2**bit)
                        restore_dispatch(
                            T,
                            Y,
                            source + start * 128,
                            target + start * WO,
                            nb,
                            HO * WO,
                            WO,
                            NG,
                            NP,
                            2**bit,
                            PREFIX_STORE,
                            UNROLL,
                        )


@triton.jit
def copy_rect(
    X,
    XP,
    plane,
    ih,
    iw,
    target,
    HI: tl.constexpr,
    WI: tl.constexpr,
    XW: tl.constexpr,
    HEIGHT: tl.constexpr,
    WIDTH: tl.constexpr,
):
    c, r, s = tl.arange(0, 16), tl.arange(0, HEIGHT), tl.arange(0, WIDTH)
    value = tl.load(
        X
        + (plane + c[:, None, None]).to(tl.int64) * HI * WI
        + (ih + r[None, :, None]) * WI
        + iw
        + s[None, None, :]
    )
    tl.store(
        XP
        + target
        + r[:, None, None] * XW * 16
        + s[None, :, None] * 16
        + c[None, None, :],
        tl.permute(value, (1, 2, 0)),
    )


@triton.jit
def zero_rect(XP, target, XW: tl.constexpr, HEIGHT: tl.constexpr, WIDTH: tl.constexpr):
    r, s, c = tl.arange(0, HEIGHT), tl.arange(0, WIDTH), tl.arange(0, 16)
    tl.store(
        XP
        + target
        + r[:, None, None] * XW * 16
        + s[None, :, None] * 16
        + c[None, None, :],
        tl.full((HEIGHT, WIDTH, 16), 0, XP.dtype.element_ty),
    )


@triton.jit
def prepare_slab(
    X,
    W,
    XP,
    WP,
    B: tl.constexpr,
    G: tl.constexpr,
    C1: tl.constexpr,
    HI: tl.constexpr,
    WI: tl.constexpr,
    XH: tl.constexpr,
    XW: tl.constexpr,
    PH: tl.constexpr,
    PW: tl.constexpr,
    ROWS: tl.constexpr,
    ROW_BITS: tl.constexpr,
    CG: tl.constexpr,
    NG: tl.constexpr,
    NP: tl.constexpr,
    TAPS: tl.constexpr,
    TP: tl.constexpr,
    KP: tl.constexpr,
):
    for job in range(
        tl.program_id(0),
        B * G * C1 * tl.cdiv(XH, ROWS) * tl.cdiv(XW, 64),
        tl.num_programs(0),
    ):
        wb = job % tl.cdiv(XW, 64)
        hb = (job // tl.cdiv(XW, 64)) % tl.cdiv(XH, ROWS)
        plane = (job // (tl.cdiv(XW, 64) * tl.cdiv(XH, ROWS))) * 16
        target = ((plane // 16).to(tl.int64) * XH * XW + hb * ROWS * XW + wb * 64) * 16
        span_h, span_w = tl.minimum(ROWS, XH - hb * ROWS), tl.minimum(64, XW - wb * 64)
        ih, iw = hb * ROWS - PH, wb * 64 - PW
        top = tl.minimum(span_h, tl.maximum(0, -ih))
        bottom = tl.maximum(top, tl.minimum(span_h, HI - ih))
        left = tl.minimum(span_w, tl.maximum(0, -iw))
        right = tl.maximum(left, tl.minimum(span_w, WI - iw))
        for rb in tl.static_range(ROW_BITS + 1):
            for wb_bit in tl.static_range(7):
                if ((top // (2**rb)) % 2) & ((span_w // (2**wb_bit)) % 2):
                    zero_rect(
                        XP,
                        target + ((top % (2**rb)) * XW + span_w % (2**wb_bit)) * 16,
                        XW,
                        2**rb,
                        2**wb_bit,
                    )
                if (((span_h - bottom) // (2**rb)) % 2) & ((span_w // (2**wb_bit)) % 2):
                    zero_rect(
                        XP,
                        target
                        + (
                            (bottom + (span_h - bottom) % (2**rb)) * XW
                            + span_w % (2**wb_bit)
                        )
                        * 16,
                        XW,
                        2**rb,
                        2**wb_bit,
                    )
                if ((bottom - top) // (2**rb)) % 2:
                    start_h = top + (bottom - top) % (2**rb)
                    if (left // (2**wb_bit)) % 2:
                        zero_rect(
                            XP,
                            target + (start_h * XW + left % (2**wb_bit)) * 16,
                            XW,
                            2**rb,
                            2**wb_bit,
                        )
                    if ((span_w - right) // (2**wb_bit)) % 2:
                        zero_rect(
                            XP,
                            target
                            + (start_h * XW + right + (span_w - right) % (2**wb_bit))
                            * 16,
                            XW,
                            2**rb,
                            2**wb_bit,
                        )
                    if ((right - left) // (2**wb_bit)) % 2:
                        start_w = left + (right - left) % (2**wb_bit)
                        copy_rect(
                            X,
                            XP,
                            plane,
                            ih + start_h,
                            iw + start_w,
                            target + (start_h * XW + start_w) * 16,
                            HI,
                            WI,
                            XW,
                            2**rb,
                            2**wb_bit,
                        )
    co, ci, tap = tl.arange(0, 4), tl.arange(0, 16), tl.arange(0, TP)
    for job in range(tl.program_id(0), G * (NP // 4) * C1, tl.num_programs(0)):
        cb = job % C1
        block = (job // C1) % (NP // 4)
        group = job // (C1 * (NP // 4))
        co_base = block * 4
        if co_base < NG:
            source = (group * NG + co_base + co[:, None, None]) * CG * TAPS
            value = tl.load(
                W + source + (cb * 16 + ci[None, :, None]) * TAPS + tap[None, None, :],
                tap[None, None, :] < TAPS,
                other=0,
            )
        else:
            value = tl.full((4, 16, TP), 0, W.dtype.element_ty)
        target = (
            group * NP * KP + (co_base // 16) * KP * 16 + cb * TAPS * 256 + co_base % 16
        )
        tl.store(
            WP
            + target
            + tap[:, None, None] * 256
            + ci[None, :, None] * 16
            + co[None, None, :],
            tl.permute(value, (2, 1, 0)),
            tap[:, None, None] < TAPS,
        )


@triton.jit
def row_store_matrix(
    Y,
    value,
    target,
    P: tl.constexpr,
    WO: tl.constexpr,
    CHANNELS: tl.constexpr,
    HEIGHT: tl.constexpr,
    COLS: tl.constexpr,
):
    c = tl.arange(0, CHANNELS)
    if (HEIGHT == 1) or (WO == COLS):
        s = tl.arange(0, HEIGHT * COLS)
        tl.store(Y + target + c[:, None] * P + s[None, :], value)
    else:
        row, col = tl.arange(0, HEIGHT), tl.arange(0, COLS)
        output = tl.reshape(value, (CHANNELS, HEIGHT, COLS))
        tl.store(
            Y
            + target
            + c[:, None, None] * P
            + row[None, :, None] * WO
            + col[None, None, :],
            output,
        )


@triton.jit
def row_restore_piece(
    T,
    Y,
    source,
    target,
    P: tl.constexpr,
    WO: tl.constexpr,
    CHANNELS: tl.constexpr,
    HEIGHT: tl.constexpr,
    COLS: tl.constexpr,
):
    # HEIGHT>1 is only used for full 8-column rows within a single native patch.
    s, c = tl.arange(0, HEIGHT * COLS), tl.arange(0, 16)
    value = tl.load(T + source + s[:, None] * 16 + c[None, :])
    if CHANNELS == 16:
        row_store_matrix(Y, tl.trans(value), target, P, WO, 16, HEIGHT, COLS)
    else:
        lo8, hi8 = tl.split(
            tl.permute(tl.reshape(value, (HEIGHT * COLS, 2, 8)), (0, 2, 1))
        )
        hi4, _ = tl.split(tl.permute(tl.reshape(hi8, (HEIGHT * COLS, 2, 4)), (0, 2, 1)))
        row_store_matrix(Y, tl.trans(lo8), target, P, WO, 8, HEIGHT, COLS)
        row_store_matrix(Y, tl.trans(hi4), target + 8 * P, P, WO, 4, HEIGHT, COLS)


@triton.jit
def row_restore_group(
    T,
    Y,
    source,
    target,
    P: tl.constexpr,
    WO: tl.constexpr,
    NP: tl.constexpr,
    CHANNELS: tl.constexpr,
    HEIGHT: tl.constexpr,
):
    # Runtime loop keeps one full-width body instead of unrolling an entire output row.
    for wb in range(WO // 8):
        row_restore_piece(
            T, Y, source + wb * NP * 64, target + wb * 8, P, WO, CHANNELS, HEIGHT, 8
        )
    if WO % 8:
        for row in range(HEIGHT):
            for bit in tl.static_range(3):
                if ((WO % 8) // (2**bit)) % 2:
                    start = (WO % 8) % (2**bit)
                    row_restore_piece(
                        T,
                        Y,
                        source + (WO // 8) * NP * 64 + row * 128 + start * 16,
                        target + (WO // 8) * 8 + row * WO + start,
                        P,
                        WO,
                        CHANNELS,
                        1,
                        2**bit,
                    )


@triton.jit
def row_restore_dispatch(
    T,
    Y,
    source,
    target,
    nb,
    P: tl.constexpr,
    WO: tl.constexpr,
    NG: tl.constexpr,
    NP: tl.constexpr,
    HEIGHT: tl.constexpr,
):
    if NG % 16 == 0:
        row_restore_group(T, Y, source, target, P, WO, NP, 16, HEIGHT)
    elif NG == 12:
        row_restore_group(T, Y, source, target, P, WO, NP, 12, HEIGHT)
    else:
        # The supported generalized CO=28/44/... case really contains both block kinds.
        if nb < NG // 16:
            row_restore_group(T, Y, source, target, P, WO, NP, 16, HEIGHT)
        else:
            row_restore_group(T, Y, source, target, P, WO, NP, 12, HEIGHT)


@triton.jit
def restore_rows(
    T,
    Y,
    B: tl.constexpr,
    G: tl.constexpr,
    NG: tl.constexpr,
    NP: tl.constexpr,
    HO: tl.constexpr,
    WO: tl.constexpr,
    HT: tl.constexpr,
    WT: tl.constexpr,
    ROWS: tl.constexpr,
    ROW_BITS: tl.constexpr,
):
    for job in range(
        tl.program_id(0), B * G * (NP // 16) * HT * (8 // ROWS), tl.num_programs(0)
    ):
        hr = job % (8 // ROWS)
        ht = (job // (8 // ROWS)) % HT
        nb = (job // ((8 // ROWS) * HT)) % (NP // 16)
        bg = job // ((8 // ROWS) * HT * (NP // 16))
        oh = ht * 8 + hr * ROWS
        if oh < HO:
            source = ((bg * HT + ht) * WT * (NP // 16) + nb) * 1024 + hr * ROWS * 128
            target = (bg * NG + nb * 16).to(tl.int64) * HO * WO + oh * WO
            if oh + ROWS <= HO:
                row_restore_dispatch(
                    T, Y, source, target, nb, HO * WO, WO, NG, NP, ROWS
                )
            else:
                for bit in tl.static_range(ROW_BITS):
                    if ((HO % ROWS) // (2**bit)) % 2:
                        start = (HO % ROWS) % (2**bit)
                        row_restore_dispatch(
                            T,
                            Y,
                            source + start * 128,
                            target + start * WO,
                            nb,
                            HO * WO,
                            WO,
                            NG,
                            NP,
                            2**bit,
                        )


@triton.jit
def prepare_affine(X, W, XP, WP, BATCH: tl.constexpr, SPATIAL_TILE: tl.constexpr):
    full_blocks: tl.constexpr = 320 // SPATIAL_TILE
    jobs_per_c1: tl.constexpr = full_blocks + 1
    jobs_per_image: tl.constexpr = 2 * jobs_per_c1
    c0 = tl.arange(0, 16)
    for x_job in range(tl.program_id(0), BATCH * jobs_per_image, tl.num_programs(0)):
        image = x_job // jobs_per_image
        c1 = (x_job % jobs_per_image) // jobs_per_c1
        spatial_block = x_job % jobs_per_c1
        if spatial_block < full_blocks:
            spatial = spatial_block * SPATIAL_TILE + tl.arange(0, SPATIAL_TILE)
            x_values = tl.load(
                X + image * 10368 + (c1 * 16 + c0[:, None]) * 324 + spatial[None, :]
            )
            tl.store(
                XP + (image * 2 + c1) * 5184 + spatial[:, None] * 16 + c0[None, :],
                tl.trans(x_values),
            )
        else:
            spatial4 = 320 + tl.arange(0, 4)
            values4 = tl.load(
                X + image * 10368 + (c1 * 16 + c0[:, None]) * 324 + spatial4[None, :]
            )
            tl.store(
                XP + (image * 2 + c1) * 5184 + spatial4[:, None] * 16 + c0[None, :],
                tl.trans(values4),
            )

    co_lane = tl.arange(0, 4)
    ci_lane = tl.arange(0, 16)
    tap = tl.arange(0, 32)
    for w_job in range(tl.program_id(0), 16, tl.num_programs(0)):
        co_base = (w_job // 2) * 4
        weight_c1 = w_job % 2
        values = tl.load(
            W
            + (co_base + co_lane[:, None, None]) * 800
            + (weight_c1 * 16 + ci_lane[None, :, None]) * 25
            + tap[None, None, :],
            mask=tap[None, None, :] < 25,
            other=0,
        )
        wp_base = (w_job // 8) * 12800 + weight_c1 * 6400 + ((w_job // 2) % 4) * 4
        target = (
            wp_base
            + tap[:, None, None] * 256
            + ci_lane[None, :, None] * 16
            + co_lane[None, None, :]
        )
        tl.store(
            WP + target, tl.permute(values, (2, 1, 0)), mask=tap[:, None, None] < 25
        )


@triton.jit
def pack_feature(X, XP, plane, start, SPATIAL: tl.constexpr, WIDTH: tl.constexpr):
    ci, pixel = tl.arange(0, 16), start + tl.arange(0, WIDTH)
    src = (plane * 16 + ci[:, None]).to(tl.int64) * SPATIAL + pixel[None, :]
    value = tl.load(X + src)
    dst = (plane.to(tl.int64) * SPATIAL + pixel[:, None]) * 16 + ci[None, :]
    tl.store(XP + dst, tl.trans(value))


@triton.jit
def prepare_flat(
    X,
    W,
    XP,
    WP,
    B: tl.constexpr,
    G: tl.constexpr,
    C1: tl.constexpr,
    SPATIAL: tl.constexpr,
    WIDTH: tl.constexpr,
    NG: tl.constexpr,
    TAPS: tl.constexpr,
    TP: tl.constexpr,
    KP: tl.constexpr,
):
    full: tl.constexpr = SPATIAL // WIDTH
    blocks: tl.constexpr = tl.cdiv(SPATIAL, WIDTH)
    for job in range(tl.program_id(0), B * G * C1 * blocks, tl.num_programs(0)):
        plane, spatial_block = job // blocks, job % blocks
        if SPATIAL % WIDTH == 0:
            pack_feature(X, XP, plane, spatial_block * WIDTH, SPATIAL, WIDTH)
        else:
            if spatial_block < full:
                pack_feature(X, XP, plane, spatial_block * WIDTH, SPATIAL, WIDTH)
            elif SPATIAL % WIDTH == 68:
                pack_feature(X, XP, plane, full * WIDTH, SPATIAL, 64)
                pack_feature(X, XP, plane, full * WIDTH + 64, SPATIAL, 4)
            else:
                pack_feature(X, XP, plane, full * WIDTH, SPATIAL, SPATIAL % WIDTH)

    # Same WP order and 4-output-channel stores as prepare_interior.
    co, ci, tap = tl.arange(0, 4), tl.arange(0, 16), tl.arange(0, TP)
    for job in range(tl.program_id(0), G * (NG // 4) * C1, tl.num_programs(0)):
        cb = job % C1
        block = (job // C1) % (NG // 4)
        group = job // (C1 * (NG // 4))
        co_base = block * 4
        src = (group * NG + co_base + co[:, None, None]) * (C1 * 16) * TAPS
        value = tl.load(
            W + src + (cb * 16 + ci[None, :, None]) * TAPS + tap[None, None, :],
            tap[None, None, :] < TAPS,
            other=0,
        )
        target = (
            group * NG * KP + (co_base // 16) * KP * 16 + cb * TAPS * 256 + co_base % 16
        )
        tl.store(
            WP
            + target
            + tap[:, None, None] * 256
            + ci[None, :, None] * 16
            + co[None, None, :],
            tl.permute(value, (2, 1, 0)),
            tap[:, None, None] < TAPS,
        )


@triton.jit
def pack_steady_feature(X, XP, plane, start, SPATIAL: tl.constexpr, SIZE: tl.constexpr):
    ci, pixel = tl.arange(0, 16), start + tl.arange(0, SIZE)
    value = tl.load(
        X + (plane * 16 + ci[:, None]).to(tl.int64) * SPATIAL + pixel[None, :]
    )
    tl.store(
        XP + (plane.to(tl.int64) * SPATIAL + pixel[:, None]) * 16 + ci[None, :],
        tl.trans(value),
    )


@triton.jit
def pack_x_chunk(
    X,
    XP,
    B: tl.constexpr,
    G: tl.constexpr,
    C1: tl.constexpr,
    SPATIAL: tl.constexpr,
    WIDTH: tl.constexpr,
):
    full: tl.constexpr = SPATIAL // WIDTH
    blocks: tl.constexpr = tl.cdiv(SPATIAL, WIDTH)
    for job in range(tl.program_id(0), B * G * C1 * blocks, tl.num_programs(0)):
        plane, block = job // blocks, job % blocks
        if SPATIAL % WIDTH == 0:
            pack_steady_feature(X, XP, plane, block * WIDTH, SPATIAL, WIDTH)
        else:
            if block < full:
                pack_steady_feature(X, XP, plane, block * WIDTH, SPATIAL, WIDTH)
            else:
                # Canonical core4 tail is 68 = 64 + 4; both stores are in bounds.
                pack_steady_feature(X, XP, plane, full * WIDTH, SPATIAL, 64)
                pack_steady_feature(X, XP, plane, full * WIDTH + 64, SPATIAL, 4)


@triton.jit
def restore_grouped_slab(
    T,
    Y,
    source,
    target,
    P: tl.constexpr,
    WO: tl.constexpr,
    NP: tl.constexpr,
    ROWS: tl.constexpr,
    FIRST_X: tl.constexpr,
    COLS: tl.constexpr,
):
    c = tl.arange(0, 16)
    row = tl.arange(0, ROWS)
    patch = FIRST_X // 8 + tl.arange(0, COLS // 8)
    lane = tl.arange(0, 8)
    values = tl.load(
        T
        + source
        + patch[:, None, None, None] * NP * 64
        + row[None, :, None, None] * 128
        + lane[None, None, :, None] * 16
        + c[None, None, None, :]
    )
    output = tl.reshape(tl.permute(values, (3, 1, 0, 2)), (16, ROWS, COLS))
    tl.store(
        Y
        + target
        + c[:, None, None] * P
        + row[None, :, None] * WO
        + FIRST_X
        + tl.arange(0, COLS)[None, None, :],
        output,
    )


@triton.jit
def restore_schedule_wide(
    T,
    Y,
    B: tl.constexpr,
    G: tl.constexpr,
    NG: tl.constexpr,
    NP: tl.constexpr,
    HO: tl.constexpr,
    WO: tl.constexpr,
    HT: tl.constexpr,
    WT: tl.constexpr,
    ROWS: tl.constexpr,
    WIDTH: tl.constexpr,
):
    tl.static_assert(ROWS == 4 and HO % ROWS == 0 and WO == 104)
    tl.static_assert(WIDTH == 32 or WIDTH == 64)
    HG: tl.constexpr = HO // ROWS
    NB: tl.constexpr = NP // 16
    P: tl.constexpr = HO * WO
    for job in range(tl.program_id(0), B * G * NB * HG, tl.num_programs(0)):
        oh = (job % HG) * ROWS
        nb = (job // HG) % NB
        bg = job // (HG * NB)
        source = ((bg * HT + oh // 8) * WT * NB + nb) * 1024 + (oh % 8) * 128
        target = (bg * NG + nb * 16).to(tl.int64) * P + oh * WO
        for tile in tl.static_range(WO // WIDTH):
            restore_grouped_slab(
                T, Y, source, target, P, WO, NP, ROWS, tile * WIDTH, WIDTH
            )
        if WO % WIDTH == 40:
            restore_grouped_slab(T, Y, source, target, P, WO, NP, ROWS, WO - 40, 32)
        restore_grouped_slab(T, Y, source, target, P, WO, NP, ROWS, WO - 8, 8)


@triton.jit
def restore_core1_rows(
    T,
    Y,
    B: tl.constexpr,
    G: tl.constexpr,
    NG: tl.constexpr,
    NP: tl.constexpr,
    HO: tl.constexpr,
    WO: tl.constexpr,
    HT: tl.constexpr,
    WT: tl.constexpr,
    ROWS: tl.constexpr,
    WIDTH: tl.constexpr,
):
    groups_h: tl.constexpr = HO // ROWS
    patches: tl.constexpr = WIDTH // 8
    c = tl.arange(0, 16)
    w8 = tl.arange(0, 8)
    wx = tl.arange(0, WIDTH)
    patch = tl.arange(0, patches)
    for job in range(
        tl.program_id(0), B * G * (NP // 16) * groups_h, tl.num_programs(0)
    ):
        oh = (job % groups_h) * ROWS
        nb = (job // groups_h) % (NP // 16)
        bg = job // (groups_h * (NP // 16))
        source = ((bg * HT + oh // 8) * WT * (NP // 16) + nb) * 1024 + (oh % 8) * 128
        target = tl.cast(bg * NG + nb * 16, tl.int64) * HO * WO + oh * WO
        # Each row stays in its own rank-three read and two-dimensional store.
        for row in tl.static_range(ROWS):
            for block in tl.static_range(WO // WIDTH):
                value = tl.load(
                    T
                    + source
                    + row * 128
                    + (block * patches + patch[:, None, None]) * NP * 64
                    + w8[None, :, None] * 16
                    + c[None, None, :]
                )
                output = tl.reshape(tl.permute(value, (2, 0, 1)), (16, WIDTH))
                tl.store(
                    Y
                    + target
                    + row * WO
                    + c[:, None] * (HO * WO)
                    + block * WIDTH
                    + wx[None, :],
                    output,
                )


@triton.jit
def spatial_im2col(
    X,
    A,
    B: tl.constexpr,
    CI: tl.constexpr,
    XH: tl.constexpr,
    XW: tl.constexpr,
    HO: tl.constexpr,
    WO: tl.constexpr,
    CG: tl.constexpr,
    G: tl.constexpr,
    KH: tl.constexpr,
    KW: tl.constexpr,
    K: tl.constexpr,
    KP: tl.constexpr,
    SH: tl.constexpr,
    SW: tl.constexpr,
    DH: tl.constexpr,
    DW: tl.constexpr,
    ALIGNED: tl.constexpr = False,
    BH: tl.constexpr = 16,
    BW: tl.constexpr = 16,
):
    HB: tl.constexpr = tl.cdiv(HO, BH)
    WB: tl.constexpr = tl.cdiv(WO, BW)
    P: tl.constexpr = HO * WO
    TASKS: tl.constexpr = G * KP * HB * WB
    for task in range(tl.program_id(0), B * TASKS, tl.num_programs(0)):
        batch = task // TASKS
        gk = (task % TASKS) // (HB * WB)
        g, k = gk // KP, gk % KP
        ph, pw = (task // WB) % HB, task % WB
        rh = ph * BH + tl.arange(0, BH)
        rw = pw * BW + tl.arange(0, BW)
        values = tl.full((BH, BW), 0, X.dtype.element_ty)
        # Uniform branch: padded K never forms an invalid channel pointer.
        if k < K:
            ci, kh, kw = k // (KH * KW), (k // KW) % KH, k % KW
            base = (batch.to(tl.int64) * CI + g.to(tl.int64) * CG + ci) * XH * XW
            ih, iw = rh * SH + kh * DH, rw * SW + kw * DW
            # All addresses, including DMA widening and output tile tails,
            # lie inside physically padded X. No gather or input load mask.
            values = tl.load(X + base + ih[:, None] * XW + iw[None, :])
        dst = (batch.to(tl.int64) * G * KP + gk) * P
        # Preserve the exact compact im2col layout inspected by pytest.
        if ALIGNED:
            tl.store(A + dst + rh[:, None] * WO + rw[None, :], values)
        else:
            tl.store(
                A + dst + rh[:, None] * WO + rw[None, :],
                values,
                (rh < HO)[:, None] & (rw < WO)[None, :],
            )


@triton.jit
def copy_piece(
    X,
    Y,
    plane,
    first_row,
    HI: tl.constexpr,
    WI: tl.constexpr,
    XH: tl.constexpr,
    XW: tl.constexpr,
    PH: tl.constexpr,
    PW: tl.constexpr,
    ROWS: tl.constexpr,
    start_column,
    WIDTH: tl.constexpr,
):
    rows = first_row + tl.arange(0, ROWS)
    columns = start_column + tl.arange(0, WIDTH)
    source = plane.to(tl.int64) * HI * WI + rows[:, None] * WI + columns[None, :]
    target = (
        plane.to(tl.int64) * XH * XW + (rows[:, None] + PH) * XW + PW + columns[None, :]
    )
    values = tl.load(X + source)
    tl.store(Y + target, values)


@triton.jit
def copy_rows(
    X,
    Y,
    plane,
    first_row,
    HI: tl.constexpr,
    WI: tl.constexpr,
    XH: tl.constexpr,
    XW: tl.constexpr,
    PH: tl.constexpr,
    PW: tl.constexpr,
    ROWS: tl.constexpr,
    WIDTH: tl.constexpr,
    WIDTH_BITS: tl.constexpr,
    LEFT_BITS: tl.constexpr,
    RIGHT_BITS: tl.constexpr,
):
    for column_block in range(WI // WIDTH):
        copy_piece(
            X,
            Y,
            plane,
            first_row,
            HI,
            WI,
            XH,
            XW,
            PH,
            PW,
            ROWS,
            column_block * WIDTH,
            WIDTH,
        )
    for bit in tl.static_range(0, WIDTH_BITS):
        if ((WI % WIDTH) // (2**bit)) % 2:
            copy_piece(
                X,
                Y,
                plane,
                first_row,
                HI,
                WI,
                XH,
                XW,
                PH,
                PW,
                ROWS,
                WI - (WI % (2**bit)) - 2**bit,
                2**bit,
            )
    rows = first_row + tl.arange(0, ROWS)
    target = plane.to(tl.int64) * XH * XW + (rows[:, None] + PH) * XW
    for bit in tl.static_range(0, LEFT_BITS):
        if (PW // (2**bit)) % 2:
            left_columns = PW % (2**bit) + tl.arange(0, 2**bit)
            tl.store(
                Y + target + left_columns[None, :],
                tl.full((ROWS, 2**bit), 0, Y.dtype.element_ty),
            )
    for bit in tl.static_range(0, RIGHT_BITS):
        if ((XW - PW - WI) // (2**bit)) % 2:
            right_columns = PW + WI + (XW - PW - WI) % (2**bit) + tl.arange(0, 2**bit)
            tl.store(
                Y + target + right_columns[None, :],
                tl.full((ROWS, 2**bit), 0, Y.dtype.element_ty),
            )


@triton.jit
def bulk_pad_input(
    X,
    Y,
    PLANES: tl.constexpr,
    HI: tl.constexpr,
    WI: tl.constexpr,
    XH: tl.constexpr,
    XW: tl.constexpr,
    PH: tl.constexpr,
    PW: tl.constexpr,
    ROWS: tl.constexpr,
    WIDTH: tl.constexpr,
    ROW_BITS: tl.constexpr,
    WIDTH_BITS: tl.constexpr,
    LEFT_BITS: tl.constexpr,
    RIGHT_BITS: tl.constexpr,
    ZERO: tl.constexpr,
):
    for plane in range(tl.program_id(0), PLANES, tl.num_programs(0)):
        target = plane.to(tl.int64) * XH * XW
        for zero_block in range(tl.cdiv(PH * XW, ZERO)):
            top = zero_block * ZERO + tl.arange(0, ZERO)
            tl.store(
                Y + target + top, tl.full((ZERO,), 0, Y.dtype.element_ty), top < PH * XW
            )
        for zero_block in range(tl.cdiv((XH - PH - HI) * XW, ZERO)):
            bottom = zero_block * ZERO + tl.arange(0, ZERO)
            tl.store(
                Y + target + (PH + HI) * XW + bottom,
                tl.full((ZERO,), 0, Y.dtype.element_ty),
                bottom < (XH - PH - HI) * XW,
            )
        for row_block in range(HI // ROWS):
            copy_rows(
                X,
                Y,
                plane,
                row_block * ROWS,
                HI,
                WI,
                XH,
                XW,
                PH,
                PW,
                ROWS,
                WIDTH,
                WIDTH_BITS,
                LEFT_BITS,
                RIGHT_BITS,
            )
        for bit in tl.static_range(0, ROW_BITS):
            if ((HI % ROWS) // (2**bit)) % 2:
                copy_rows(
                    X,
                    Y,
                    plane,
                    HI - (HI % (2**bit)) - 2**bit,
                    HI,
                    WI,
                    XH,
                    XW,
                    PH,
                    PW,
                    2**bit,
                    WIDTH,
                    WIDTH_BITS,
                    LEFT_BITS,
                    RIGHT_BITS,
                )


@triton.jit
def fp32_tiled_reuse(
    A,
    W,
    Y,
    B: tl.constexpr,
    G: tl.constexpr,
    NG: tl.constexpr,
    NP: tl.constexpr,
    KP: tl.constexpr,
    P: tl.constexpr,
    BM: tl.constexpr,
    R: tl.constexpr,
    BK: tl.constexpr,
    UNROLL: tl.constexpr,
):
    MT: tl.constexpr = tl.cdiv(P, BM)
    CT: tl.constexpr = tl.cdiv(NG, R)
    kk, rr = tl.arange(0, BK), tl.arange(0, R)
    for job in range(tl.program_id(0), B * G * CT * MT, tl.num_programs(0)):
        bg = job // (CT * MT)
        group = bg % G
        co = ((job // MT) % CT) * R + rr
        spatial = (job % MT) * BM + tl.arange(0, BM)
        partial = tl.zeros((R, BK, BM), tl.float32)
        for block in tl.range(0, KP // BK, num_stages=1, loop_unroll_factor=UNROLL):
            k = block * BK + kk
            a = tl.load(
                A + (bg.to(tl.int64) * KP + k[:, None]) * P + spatial[None, :],
                (spatial < P)[None, :],
                other=0,
            )
            w = tl.load(
                W + (group * NP + co[:, None]) * KP + k[None, :],
                (co < NG)[:, None],
                other=0,
            )
            partial = tl.fma(w[:, :, None], a[None, :, :], partial)
        value = tl.sum(partial, axis=1)
        if KP % BK == 32:
            k = KP - 32 + tl.arange(0, 32)
            a = tl.load(
                A + (bg.to(tl.int64) * KP + k[:, None]) * P + spatial[None, :],
                (spatial < P)[None, :],
                other=0,
            )
            w = tl.load(
                W + (group * NP + co[:, None]) * KP + k[None, :],
                (co < NG)[:, None],
                other=0,
            )
            tail = tl.fma(
                w[:, :, None], a[None, :, :], tl.zeros((R, 32, BM), tl.float32)
            )
            value += tl.sum(tail, axis=1)
        tl.store(
            Y + (bg.to(tl.int64) * NG + co[:, None]) * P + spatial[None, :],
            value,
            (co < NG)[:, None] & (spatial < P)[None, :],
        )


@triton.jit
def fp32_reuse(
    A,
    W,
    Y,
    B: tl.constexpr,
    G: tl.constexpr,
    NG: tl.constexpr,
    NP: tl.constexpr,
    KP: tl.constexpr,
    P: tl.constexpr,
    BM: tl.constexpr,
    R: tl.constexpr,
):
    MT: tl.constexpr = tl.cdiv(P, BM)
    CT: tl.constexpr = tl.cdiv(NG, R)
    kk = tl.arange(0, 32)
    rr = tl.arange(0, R)
    for job in range(tl.program_id(0), B * G * CT * MT, tl.num_programs(0)):
        bg = job // (CT * MT)
        group = bg % G
        co = ((job // MT) % CT) * R + rr
        spatial = (job % MT) * BM + tl.arange(0, BM)
        partial = tl.zeros((R, 32, BM), tl.float32)
        for block in range(KP // 32):
            k = block * 32 + kk
            a = tl.load(
                A + (bg.to(tl.int64) * KP + k[:, None]) * P + spatial[None, :],
                (spatial < P)[None, :],
                other=0,
            )
            w = tl.load(
                W + (group * NP + co[:, None]) * KP + k[None, :],
                (co < NG)[:, None],
                other=0,
            )
            partial = tl.fma(w[:, :, None], a[None, :, :], partial)
        value = tl.sum(partial, axis=1)
        tl.store(
            Y + (bg.to(tl.int64) * NG + co[:, None]) * P + spatial[None, :],
            value,
            (co < NG)[:, None] & (spatial < P)[None, :],
        )


@triton.jit
def pack_weight_piece(
    W,
    WP,
    group,
    first_co,
    NG: tl.constexpr,
    K: tl.constexpr,
    NP: tl.constexpr,
    KP: tl.constexpr,
    start_k,
    WIDTH: tl.constexpr,
):
    co = first_co + tl.arange(0, 4)
    kk = start_k + tl.arange(0, WIDTH)
    values = tl.load(W + (group.to(tl.int64) * NG + co[:, None]) * K + kk[None, :])
    tl.store(WP + (group.to(tl.int64) * NP + co[:, None]) * KP + kk[None, :], values)


@triton.jit
def bulk_pack_weight(
    W,
    WP,
    GROUPS: tl.constexpr,
    NG: tl.constexpr,
    K: tl.constexpr,
    NP: tl.constexpr,
    KP: tl.constexpr,
    K_TAIL_BITS: tl.constexpr,
    ZERO_K_BITS: tl.constexpr,
):
    for job in range(tl.program_id(0), GROUPS * (NP // 4), tl.num_programs(0)):
        group = job // (NP // 4)
        first_co = (job % (NP // 4)) * 4
        co = first_co + tl.arange(0, 4)
        target = (group.to(tl.int64) * NP + co[:, None]) * KP
        if first_co < NG:
            for k_block in range(K // 32):
                pack_weight_piece(
                    W, WP, group, first_co, NG, K, NP, KP, k_block * 32, 32
                )
            for bit in tl.static_range(0, K_TAIL_BITS):
                if ((K % 32) // (2**bit)) % 2:
                    pack_weight_piece(
                        W,
                        WP,
                        group,
                        first_co,
                        NG,
                        K,
                        NP,
                        KP,
                        K - (K % (2**bit)) - 2**bit,
                        2**bit,
                    )
        else:
            for k_block in range(K // 32):
                kk = k_block * 32 + tl.arange(0, 32)
                tl.store(
                    WP + target + kk[None, :], tl.full((4, 32), 0, WP.dtype.element_ty)
                )
            for bit in tl.static_range(0, K_TAIL_BITS):
                if ((K % 32) // (2**bit)) % 2:
                    zeros_tail = K - (K % (2**bit)) - 2**bit + tl.arange(0, 2**bit)
                    tl.store(
                        WP + target + zeros_tail[None, :],
                        tl.full((4, 2**bit), 0, WP.dtype.element_ty),
                    )
        for bit in tl.static_range(0, ZERO_K_BITS):
            if ((KP - K) // (2**bit)) % 2:
                zeros_k = K + (KP - K) % (2**bit) + tl.arange(0, 2**bit)
                tl.store(
                    WP + target + zeros_k[None, :],
                    tl.full((4, 2**bit), 0, WP.dtype.element_ty),
                )


class _CubeArguments(ctypes.Structure):
    _fields_ = [
        ("xp", ctypes.c_void_p),
        ("wp", ctypes.c_void_p),
        ("yt", ctypes.c_void_p),
        ("kBegin", ctypes.c_uint32),
        ("kTiles", ctypes.c_uint32),
        ("overflow", ctypes.c_void_p),
    ]


def _reusable_symbol(source, kernel):
    # Graph capture requires caller-owned overflow storage. Check the CANN
    # generated ABI before using its allocation-free launcher.
    launch = "launch_and_profiling_" + kernel
    signature = (
        rf"uint32_t\s+{launch}\s*\(\s*uint64_t\s+func_key,\s*uint32_t\s+numBlocks,"
        r"\s*void\s*\*\s*stream,\s*void\s*\*\*\s*args,\s*uint32_t\s+size\s*\)"
    )
    members = (
        ("void*", "xp"),
        ("void*", "wp"),
        ("void*", "yt"),
        ("uint32_t", "kBegin"),
        ("uint32_t", "kTiles"),
        ("void*", "__ascendc_overflow"),
    )
    wrapper = re.search(
        rf'extern "C" uint32_t aclrtlaunch_{kernel}\b(.*)', source, re.S
    )
    if (
        wrapper is None
        or not re.search(signature, source)
        or "LaunchAscendKernel(g_kernel_handle_aic," not in source
    ):
        raise RuntimeError(f"Unsupported CANN launcher signature for {kernel}")
    body = wrapper.group(1)
    layout = re.search(r"struct\s*\{(.*?)\}\s*__ascendc_args\s*;", body, re.S)
    fields = "".join(
        f"alignas(((alignof({kind})+3)>>2)<<2){kind}{name};" for kind, name in members
    )
    binding = (
        rf"{launch}\(\s*0,\s*numBlocks,\s*stream,\s*\(void\s*\*\*\)\s*&__ascendc_args,"
        r"\s*sizeof\(__ascendc_args\)\s*\)"
    )
    offsets = [
        getattr(_CubeArguments, name).offset for name, _ in _CubeArguments._fields_
    ]
    if (
        layout is None
        or re.sub(r"\s+", "", layout.group(1)) != fields
        or not re.search(r"__ascendc_overflow_status_size\s*=\s*8\s*;", body)
        or not re.search(binding, body)
        or not all(
            f"__ascendc_args.{name} = {name};" in body for _, name in members[:-1]
        )
        or ctypes.sizeof(_CubeArguments) != 40
        or offsets != [0, 8, 16, 24, 28, 32]
    ):
        raise RuntimeError(f"Unsupported CANN argument layout for {kernel}")
    return f"_Z{len(launch)}{launch}mjPvPS_j"


@lru_cache(maxsize=10)
def _load_launcher(build_dir, case, dtype, streamed):
    target = f"flaggems_conv2d_core{case}_{dtype}"
    build = Path(build_dir).resolve() / f"core{case}_{dtype}"
    library = ctypes.CDLL(str(build / "lib" / f"lib{target}.so"))
    kernel = f"{target}_conv"
    if streamed:
        stub = (build / "auto_gen" / target / "host_stub.cpp").read_text(
            encoding="utf-8"
        )
        invoke = getattr(library, _reusable_symbol(stub, kernel))
        invoke.argtypes = [
            ctypes.c_uint64,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.POINTER(_CubeArguments),
            ctypes.c_uint32,
        ]
    else:
        invoke = getattr(library, f"aclrtlaunch_{kernel}")
        invoke.argtypes = [
            ctypes.c_uint32,
            *([ctypes.c_void_p] * 4),
            *([ctypes.c_uint32] * 2),
        ]
    invoke.restype = ctypes.c_uint32

    def launch(blocks, stream, xp, wp, yt, count, status):
        pointers = (xp.data_ptr(), wp.data_ptr(), yt.data_ptr())
        if streamed:
            args = _CubeArguments(*pointers, 0, count, status.data_ptr())
            code = invoke(0, blocks, stream, ctypes.byref(args), ctypes.sizeof(args))
        else:
            code = invoke(blocks, stream, *pointers, 0, count)
        if code:
            raise RuntimeError(f"CANN Conv2D launcher {kernel} returned {code}")

    return launch


class _CubeConv2d:
    def __init__(self, problem, input, launch, cube_cores, vector_cores):
        p = self.problem = problem
        config = self.config = _CUBE_CONFIGS[p.index]
        self.launch = launch
        self.device = input.device
        self.cube_cores = cube_cores
        self.grid = (vector_cores,)
        self.c1 = p.cg // 16
        self.taps = p.kh * p.kw
        self.kt = self.c1 * self.taps
        self.nb = triton.cdiv(p.ng, 16)
        self.ht, self.wt = triton.cdiv(p.ho, 8), triton.cdiv(p.wo, 8)
        self.chunks = p.n // config.images
        slots = 2 if self.chunks > 1 else 1
        self.xp = tuple(
            input.new_empty((config.images, p.g, self.c1, *config.input_hw, 16))
            for _ in range(slots)
        )
        self.wp = input.new_empty((p.g, self.nb, self.kt, 16, 16))
        self.yt = tuple(
            input.new_empty(
                (config.images, p.g, self.ht, self.wt, self.nb, 64, 16),
                dtype=torch.float32,
            )
            for _ in range(slots)
        )
        self.output = input.new_empty(p.y_shape)
        self.y_chunks = self.output.split(config.images)
        if self.chunks > 1:
            self.status = input.new_empty((8,), dtype=torch.uint8)
            self.vector = torch_device_fn.Stream(device=input.device)
            self.xp_ready = tuple(torch_device_fn.Event() for _ in range(self.chunks))
            self.cube_ready = tuple(torch_device_fn.Event() for _ in range(self.chunks))
            self.yt_free = tuple(torch_device_fn.Event() for _ in range(self.chunks))
        else:
            self.status = None

    def _prepare(self, chunk, input, weight):
        p, config = self.problem, self.config
        xp = self.xp[chunk % len(self.xp)]
        if p.index == 2:
            prepare_affine[self.grid](
                input,
                weight,
                xp,
                self.wp,
                BATCH=p.n,
                SPATIAL_TILE=64,
                multibuffer=False,
            )
        elif self.chunks > 1:
            source = input.narrow(0, chunk * config.images, config.images)
            settings = dict(B=config.images, G=p.g, C1=self.c1, SPATIAL=p.h * p.w)
            if chunk == 0:
                width = 256 if p.index == 3 else 64
                if p.index == 0:
                    width = 256 if input.dtype == torch.float16 else 128
                prepare_flat[self.grid](
                    source,
                    weight,
                    xp,
                    self.wp,
                    **settings,
                    WIDTH=width,
                    NG=p.ng,
                    TAPS=self.taps,
                    TP=triton.next_power_of_2(self.taps),
                    KP=self.kt * 16,
                    **_AIV_LAUNCH,
                )
            else:
                pack_x_chunk[self.grid](
                    source, xp, **settings, WIDTH=1024, **_AIV_LAUNCH
                )
        else:
            xh, xw = config.input_hw
            prepare_slab[self.grid](
                input,
                weight,
                xp,
                self.wp,
                B=p.n,
                G=p.g,
                C1=self.c1,
                HI=p.h,
                WI=p.w,
                XH=xh,
                XW=xw,
                PH=p.p,
                PW=p.p,
                ROWS=2,
                ROW_BITS=1,
                CG=p.cg,
                NG=p.ng,
                NP=self.nb * 16,
                TAPS=self.taps,
                TP=triton.next_power_of_2(self.taps),
                KP=self.kt * 16,
                **_AIV_LAUNCH,
            )

    def _compute(self, chunk, main):
        slot = chunk % len(self.xp)
        self.launch(
            self.cube_cores,
            main.npu_stream,
            self.xp[slot],
            self.wp,
            self.yt[slot],
            self.kt,
            self.status,
        )

    def _restore(self, chunk):
        p, c = self.problem, self.config
        yt = self.yt[chunk % len(self.yt)]
        settings = dict(
            B=c.images,
            G=p.g,
            NG=p.ng,
            NP=self.nb * 16,
            HO=p.ho,
            WO=p.wo,
            HT=self.ht,
            WT=self.wt,
            ROWS=c.restore_rows,
        )
        if p.index == 0:
            kernel, extra = restore_core1_rows, dict(WIDTH=64)
        elif p.index == 3:
            kernel, extra = restore_schedule_wide, dict(WIDTH=64)
        elif p.index == 2:
            kernel, extra = restore_rows, dict(ROW_BITS=2)
        else:
            kernel = restore_schedule
            extra = dict(
                ROW_BITS=c.restore_rows.bit_length() - 1,
                PREFIX_STORE=c.prefix_store,
                UNROLL=4,
            )
        kernel[self.grid](yt, self.y_chunks[chunk], **settings, **extra, **_AIV_LAUNCH)

    def __call__(self, input, weight):
        main = torch_device_fn.current_stream(self.device)
        self._prepare(0, input, weight)
        if self.chunks == 1:
            self._compute(0, main)
            self._restore(0)
            return self.output

        self.xp_ready[0].record(main)
        self.vector.wait_event(self.xp_ready[0])
        # Each XP slot is reused after its previous Cube completes. Each YT
        # slot is reused after its previous restore completes.
        try:
            for chunk in range(self.chunks):
                if chunk:
                    main.wait_event(self.xp_ready[chunk])
                if chunk >= 2:
                    main.wait_event(self.yt_free[chunk - 2])
                self._compute(chunk, main)
                self.cube_ready[chunk].record(main)
                with torch_device_fn.stream(self.vector):
                    upcoming = chunk + 1
                    if upcoming < self.chunks:
                        self._prepare(upcoming, input, weight)
                        self.xp_ready[upcoming].record(self.vector)
                    self.vector.wait_event(self.cube_ready[chunk])
                    self._restore(chunk)
                    if chunk < self.chunks - 2 or chunk == self.chunks - 1:
                        self.yt_free[chunk].record(self.vector)
        except Exception:
            main.wait_stream(self.vector)
            raise
        main.wait_event(self.yt_free[-1])
        return self.output


class _Fp32Conv2d:
    def __init__(self, problem, input, vector_cores):
        p = self.problem = problem
        c = self.config = _FP32_CONFIGS[p.index]
        bh, bw = c.copy_tile
        self.k = p.cg * p.kh * p.kw
        self.kpad = triton.cdiv(self.k, 32) * 32
        self.npad = triton.cdiv(p.ng, 32) * 32
        # Account for the widened DMA read at the spatial tile boundary.
        self.xh = max(p.h + p.p, triton.cdiv(p.ho, bh) * bh * p.s + p.kh - 1)
        width = max(p.w + p.p, triton.cdiv(p.wo, bw) * bw * p.s + p.kw - 1)
        self.xw = triton.cdiv(width, 16) * 16
        self.xpad = input.new_empty((p.n, p.ci, self.xh, self.xw))
        shape = (p.n, p.g, self.kpad, p.ho * p.wo)
        count = p.n * p.g * self.kpad * p.ho * p.wo
        self.columns = input.new_empty((count + c.columns_tail,))[:count].view(shape)
        self.wpad = None
        if p.ng != self.npad or self.k != self.kpad:
            self.wpad = input.new_empty((p.g, self.npad, self.kpad))
        self.output = input.new_empty(p.y_shape)
        self.vector_cores = vector_cores

    def __call__(self, input, weight):
        p, c = self.problem, self.config
        pad_jobs = p.n * p.ci
        bh, bw = c.copy_tile
        copy_jobs = (
            p.n * p.g * self.kpad * triton.cdiv(p.ho, bh) * triton.cdiv(p.wo, bw)
        )
        gemm_jobs = (
            p.n * p.g * triton.cdiv(p.ng, c.reuse) * triton.cdiv(p.ho * p.wo, c.block_m)
        )

        bulk_pad_input[(min(pad_jobs, self.vector_cores),)](
            input,
            self.xpad,
            PLANES=pad_jobs,
            HI=p.h,
            WI=p.w,
            XH=self.xh,
            XW=self.xw,
            PH=p.p,
            PW=p.p,
            ROWS=8,
            WIDTH=64,
            ROW_BITS=3,
            WIDTH_BITS=6,
            LEFT_BITS=p.p.bit_length(),
            RIGHT_BITS=(self.xw - p.p - p.w).bit_length(),
            ZERO=512,
            **_AIV_LAUNCH,
        )
        if self.wpad is not None:
            weight_jobs = p.g * (self.npad // 4)
            bulk_pack_weight[(min(weight_jobs, self.vector_cores),)](
                weight,
                self.wpad,
                GROUPS=p.g,
                NG=p.ng,
                K=self.k,
                NP=self.npad,
                KP=self.kpad,
                K_TAIL_BITS=5,
                ZERO_K_BITS=(self.kpad - self.k).bit_length(),
                **_AIV_LAUNCH,
            )
            weight = self.wpad
        spatial_im2col[(min(copy_jobs, self.vector_cores),)](
            self.xpad,
            self.columns,
            B=p.n,
            CI=p.ci,
            XH=self.xh,
            XW=self.xw,
            HO=p.ho,
            WO=p.wo,
            CG=p.cg,
            G=p.g,
            KH=p.kh,
            KW=p.kw,
            K=self.k,
            KP=self.kpad,
            SH=p.s,
            SW=p.s,
            DH=1,
            DW=1,
            ALIGNED=False,
            BH=bh,
            BW=bw,
            **_AIV_LAUNCH,
        )
        if p.index in (0, 1):
            kernel, extra = fp32_tiled_reuse, dict(BK=32, UNROLL=2)
        else:
            kernel, extra = fp32_reuse, {}
        kernel[(min(gemm_jobs, self.vector_cores),)](
            self.columns,
            weight,
            self.output,
            B=p.n,
            G=p.g,
            NG=p.ng,
            NP=self.npad,
            KP=self.kpad,
            P=p.ho * p.wo,
            BM=c.block_m,
            R=c.reuse,
            **extra,
            **_AIV_LAUNCH,
        )
        return self.output


@lru_cache(maxsize=1)
def _cann_supports_raw():
    try:
        from torch_npu.utils import get_cann_version

        version = get_cann_version(module="CANN")
    except (ImportError, OSError, RuntimeError, ValueError):
        return False
    match = re.match(r"(\d+)\.(\d+)\.(\d+)", str(version).strip())
    return match is not None and tuple(map(int, match.groups())) > (9, 0, 0)


def _load_cube_launcher(build_dir, case, dtype, streamed, use_raw):
    if use_raw and _cann_supports_raw():
        raw_dir = Path(os.environ.get(_RAW_DIR) or Path(build_dir) / "raw")
        if (raw_dir / f"flaggems_conv2d_core{case}_{dtype}.bc").is_file():
            try:
                from ._conv2d_raw import load_raw_launcher
            except ImportError:
                pass
            else:
                launcher = load_raw_launcher(str(raw_dir), case, dtype)
                if launcher is not None:
                    return launcher
    return _load_launcher(build_dir, case, dtype, streamed)


def _prepare_conv2d(
    input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1, *, use_raw=True
):
    build_dir = os.environ.get(_BUILD_DIR)
    if (
        not build_dir
        or bias is not None
        or isinstance(padding, str)
        or input.device.type != "npu"
        or input.device != weight.device
        or input.dtype != weight.dtype
        or input.dtype not in (torch.float16, torch.bfloat16, torch.float32)
        or not input.is_contiguous()
        or not weight.is_contiguous()
        or (torch.is_grad_enabled() and (input.requires_grad or weight.requires_grad))
        or tuple(_pair(dilation)) != (1, 1)
    ):
        return None
    key = (
        tuple(input.shape),
        tuple(weight.shape),
        tuple(_pair(stride)),
        tuple(_pair(padding)),
        groups,
    )
    problem = _CASES.get(key)
    if problem is None:
        return None

    if input.data_ptr() % 32 or weight.data_ptr() % 32:
        return None
    # Ascend base formats NCHW (0) and ND (2) use ordinary logical strides.
    if torch_npu.get_npu_format(input) not in (0, 2) or torch_npu.get_npu_format(
        weight
    ) not in (0, 2):
        return None
    with torch_device_fn.device(input.device):
        if torch_device_fn.get_device_name(input.device) != "Ascend910B4-1":
            return None
        props = triton.runtime.driver.active.utils.get_device_properties(
            input.device.index
        )
        if (props.get("num_aicore"), props.get("num_vectorcore")) != (20, 40):
            return None
        if input.dtype == torch.float32:
            return _Fp32Conv2d(problem, input, props["num_vectorcore"])
        streamed = problem.index in (0, 3)
        if streamed and (
            os.environ.get("TASK_QUEUE_ENABLE") != "0"
            or os.environ.get("ASCEND_LAUNCH_BLOCKING") == "1"
        ):
            return None
        dtype = "fp16" if input.dtype == torch.float16 else "bf16"
        launch = _load_cube_launcher(
            build_dir, problem.index + 1, dtype, streamed, use_raw
        )
        return _CubeConv2d(
            problem, input, launch, props["num_aicore"], props["num_vectorcore"]
        )


def conv2d(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
    plan = _prepare_conv2d(input, weight, bias, stride, padding, dilation, groups)
    if plan is None:
        return _generic_conv2d(input, weight, bias, stride, padding, dilation, groups)
    with torch_device_fn.device(input.device):
        return plan(input, weight)
