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
import os
import re
import sys
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from dataclasses import dataclass
from functools import lru_cache, partial
from pathlib import Path
from subprocess import CalledProcessError
from tempfile import TemporaryFile
from threading import Lock

import torch
import torch_npu
import triton
import triton.language as tl
from torch.nn.modules.utils import _pair
from triton.compiler import errors as compiler_errors

from flag_gems.ops.conv2d import conv2d as _generic_conv2d
from flag_gems.runtime import torch_device_fn

logger = logging.getLogger(__name__)

try:
    import triton.experimental.tle as tle
except ImportError:
    tle = None

_RAW_LAUNCH = dict(num_warps=4, num_stages=1, multibuffer=False, use_bytecode=False)
_COMPILER_ERRORS = (
    compiler_errors.CompilationError,
    getattr(compiler_errors, "MLIRCompilationError", compiler_errors.CompilationError),
    CalledProcessError,
)
_RAW_MODE = "FLAG_GEMS_ASCEND_CONV2D_RAW"
_RAW_PROBES = {}
_RAW_UNAVAILABLE = {}
_RAW_PROBE_LOCK = Lock()
_RAW_API_MISSING = "FlagTree does not expose tle.dsa.ascend.raw"
_RAW_TEMPLATE_MISSING = (
    "Installed bishengir-compile lacks the __builtin_gather_load template "
    "(Missing implementation function name)"
)


# ---------------------------------------------------------------------------
# Weight Packers (Pure Triton & FlagTree TLE Raw)
# ---------------------------------------------------------------------------


@triton.jit
def pack_weights_taps_co_ci(
    W,
    WP,
    G: tl.constexpr,
    NG: tl.constexpr,
    NP: tl.constexpr,
    CG: tl.constexpr,
    TAPS: tl.constexpr,
    CO_TILE: tl.constexpr,
    DENSE: tl.constexpr,
):
    tl.static_assert(NP % CO_TILE == 0 and CG * TAPS <= DENSE)
    NB: tl.constexpr = NP // CO_TILE
    d = tl.arange(0, DENSE)
    ci = tl.arange(0, CG)
    valid_d = d < (CG * TAPS)
    for job in range(tl.program_id(0), G * NB, tl.num_programs(0)):
        group = job // NB
        co = (job % NB) * CO_TILE + tl.arange(0, CO_TILE)
        source = (group.to(tl.int64) * NG + tl.minimum(co, NG - 1)) * (CG * TAPS)
        if CG * TAPS == DENSE:
            dense = tl.load(W + source[:, None] + d[None, :])
        else:
            dense = tl.load(W + source[:, None] + d[None, :], valid_d[None, :], other=0)
        for tap in range(TAPS):
            index = ci * TAPS + tap
            values = tl.gather(
                dense, tl.broadcast_to(index[None, :], (CO_TILE, CG)), axis=1
            )
            if NP > NG:
                values = tl.where((co < NG)[:, None], values, 0)
            dst = ((group.to(tl.int64) * TAPS + tap) * NP + co[:, None]) * CG + ci[
                None, :
            ]
            tl.store(WP + dst, values)


@triton.jit
def _pack_weight_slice_co_ci(
    W,
    WP,
    c,
    n,
    CG: tl.constexpr,
    CO: tl.constexpr,
    TAPS: tl.constexpr,
    FIRST: tl.constexpr,
    COUNT: tl.constexpr,
):
    tap = FIRST + tl.arange(0, COUNT)
    src = (n[:, None, None] * CG + c[None, :, None]) * TAPS + tap[None, None, :]
    value = tl.load(W + src)
    out = (tap[:, None, None] * CO + n[None, :, None]) * CG + c[None, None, :]
    tl.store(WP + out, tl.permute(value, (2, 0, 1)))


@triton.jit
def core1_pack_weights_co_ci(
    W,
    WP,
    CG: tl.constexpr,
    CO: tl.constexpr,
    TAPS: tl.constexpr,
):
    tl.static_assert(CG == 64 and CO == 32 and TAPS == 9)
    c = tl.arange(0, 64)
    for job in range(tl.program_id(0), CO // 2, tl.num_programs(0)):
        n = job * 2 + tl.arange(0, 2)
        _pack_weight_slice_co_ci(W, WP, c, n, CG, CO, TAPS, 0, 8)
        _pack_weight_slice_co_ci(W, WP, c, n, CG, CO, TAPS, 8, 1)


@triton.jit
def core3_pack_weights_co_ci(
    W,
    WP,
    CG: tl.constexpr,
    CO: tl.constexpr,
    TAPS: tl.constexpr,
    BC: tl.constexpr,
    BN: tl.constexpr,
):
    tl.static_assert(CG % BC == 0 and CO % BN == 0 and TAPS == 25)
    CB: tl.constexpr = CG // BC
    for job in range(tl.program_id(0), CB * (CO // BN), tl.num_programs(0)):
        c = (job % CB) * BC + tl.arange(0, BC)
        n = (job // CB) * BN + tl.arange(0, BN)
        _pack_weight_slice_co_ci(W, WP, c, n, CG, CO, TAPS, 0, 16)
        _pack_weight_slice_co_ci(W, WP, c, n, CG, CO, TAPS, 16, 8)
        _pack_weight_slice_co_ci(W, WP, c, n, CG, CO, TAPS, 24, 1)


@triton.jit
def core4_pack_weights_k64_64_32(
    W,
    WP64,
    WP32,
    CG: tl.constexpr,
    CO: tl.constexpr,
):
    # Zero-waste exact K=160: WP64[5, 2, 64, 64] + WP32[5, 64, 32].
    tl.static_assert(CG == 32 and CO == 64)
    TAPS: tl.constexpr = 25
    CO_TILE: tl.constexpr = 4
    DENSE: tl.constexpr = 1024
    d = tl.arange(0, DENSE)
    ci = tl.arange(0, 32)
    valid_d = d < (CG * TAPS)
    for job in range(tl.program_id(0), CO // CO_TILE, tl.num_programs(0)):
        co = job * CO_TILE + tl.arange(0, CO_TILE)
        src = co[:, None].to(tl.int64) * (CG * TAPS) + d[None, :]
        dense = tl.load(W + src, valid_d[None, :], other=0)
        for ky in tl.static_range(5):
            t0 = ci * TAPS + (ky * 5 + 0)
            t1 = ci * TAPS + (ky * 5 + 1)
            t2 = ci * TAPS + (ky * 5 + 2)
            t3 = ci * TAPS + (ky * 5 + 3)
            t4 = ci * TAPS + (ky * 5 + 4)
            v0 = tl.gather(dense, tl.broadcast_to(t0[None, :], (CO_TILE, 32)), axis=1)
            v1 = tl.gather(dense, tl.broadcast_to(t1[None, :], (CO_TILE, 32)), axis=1)
            v2 = tl.gather(dense, tl.broadcast_to(t2[None, :], (CO_TILE, 32)), axis=1)
            v3 = tl.gather(dense, tl.broadcast_to(t3[None, :], (CO_TILE, 32)), axis=1)
            v4 = tl.gather(dense, tl.broadcast_to(t4[None, :], (CO_TILE, 32)), axis=1)
            b0 = ((ky * 2 + 0) * CO + co[:, None]) * 64
            tl.store(WP64 + b0 + ci[None, :], v0)
            tl.store(WP64 + b0 + 32 + ci[None, :], v1)
            b1 = ((ky * 2 + 1) * CO + co[:, None]) * 64
            tl.store(WP64 + b1 + ci[None, :], v2)
            tl.store(WP64 + b1 + 32 + ci[None, :], v3)
            b2 = (ky * CO + co[:, None]) * 32
            tl.store(WP32 + b2 + ci[None, :], v4)


@triton.jit
def raw_pack_weights_tap_co_ci(
    W,
    WP,
    G: tl.constexpr,
    CG: tl.constexpr,
    NG: tl.constexpr,
    NP: tl.constexpr,
    TAPS: tl.constexpr,
):
    # core1 (CG=64,NP=32), core2 (CG=16,NP=32), core3 (CG=32,NP=32),
    # core5 (G=2,CG=16,NG=12,NP=16). Layout: [group, tap, co, ci].
    tl.static_assert(CG == 16 or CG == 32 or CG == 64)
    CO_STEP: tl.constexpr = 256 // CG
    tl.static_assert(NP % CO_STEP == 0)
    NB: tl.constexpr = NP // CO_STEP
    lane = tl.arange(0, 256)
    co_l = lane // CG
    ci_l = lane % CG
    for job in range(tl.program_id(0), G * TAPS * NB, tl.num_programs(0)):
        group = job // (TAPS * NB)
        tap = (job // NB) % TAPS
        co = (job % NB) * CO_STEP + co_l
        valid = co < NG
        offset = ((group * NG + co) * CG + ci_l) * TAPS + tap
        index = tl.where(valid, offset, 0)
        tile = tle.dsa.ascend.raw(
            "__builtin_gather_load",
            W,
            index,
            bound=G * NG * CG * TAPS,
            dim=0,
            src_stride=(1,),
            index_shape=(256,),
            offsets=(0,),
            out=tl.full((256,), 0, W.dtype.element_ty),
        )
        tile = tl.where(valid, tile, 0)
        tl.store(WP + job * 256 + lane, tile)


@triton.jit
def raw_pack_weights_k64_64_32(
    W,
    WP64,
    WP32,
    CG: tl.constexpr,
    CO: tl.constexpr,
):
    # core4 exact K=160: WP64[5, 2, 64, 64] + WP32[5, 64, 32] via __builtin_gather_load.
    tl.static_assert(CG == 32 and CO == 64)
    lane = tl.arange(0, 256)
    co4 = lane // 64
    k64 = lane % 64
    kx_in_s = k64 // 32
    ci_in_s = k64 % 32
    for job in range(tl.program_id(0), 5 * 2 * 16, tl.num_programs(0)):
        ky = job // 32
        s = (job // 16) % 2
        co = (job % 16) * 4 + co4
        tap = ky * 5 + s * 2 + kx_in_s
        offset = (co * CG + ci_in_s) * 25 + tap
        tile = tle.dsa.ascend.raw(
            "__builtin_gather_load",
            W,
            offset,
            bound=CO * CG * 25,
            dim=0,
            src_stride=(1,),
            index_shape=(256,),
            offsets=(0,),
            out=tl.full((256,), 0, W.dtype.element_ty),
        )
        tl.store(WP64 + job * 256 + lane, tile)
    co8 = lane // 32
    ci32 = lane % 32
    for job in range(tl.program_id(0), 5 * 8, tl.num_programs(0)):
        ky = job // 8
        co = (job % 8) * 8 + co8
        tap = ky * 5 + 4
        offset = (co * CG + ci32) * 25 + tap
        tile = tle.dsa.ascend.raw(
            "__builtin_gather_load",
            W,
            offset,
            bound=CO * CG * 25,
            dim=0,
            src_stride=(1,),
            index_shape=(256,),
            offsets=(0,),
            out=tl.full((256,), 0, W.dtype.element_ty),
        )
        tl.store(WP32 + job * 256 + lane, tile)


@dataclass(frozen=True)
class _Pack:
    kernel: object
    grid: tuple
    settings: dict

    def __call__(self, weight, packed, *, raw):
        launch = _RAW_LAUNCH if raw else {"multibuffer": False}
        targets = packed if isinstance(packed, tuple) else (packed,)
        self.kernel[self.grid](weight, *targets, **self.settings, **launch)


def _weight_packers(p, cores):
    taps = p.kh * p.kw
    common = dict(G=p.g, CG=p.cg, NG=p.ng, NP=16 if p.index == 4 else p.ng, TAPS=taps)

    def bind(kernel, tasks, settings):
        return _Pack(kernel, (min(cores, tasks),), settings)

    if p.index == 0:
        pure = bind(
            core1_pack_weights_co_ci,
            p.co // 2,
            dict(CG=p.cg, CO=p.co, TAPS=taps),
        )
    elif p.index == 2:
        pure = bind(
            core3_pack_weights_co_ci,
            (p.cg // 32) * (p.ng // 2),
            dict(CG=p.cg, CO=p.ng, TAPS=taps, BC=32, BN=2),
        )
    elif p.index == 3:
        settings = dict(CG=p.cg, CO=p.co)
        return (
            bind(core4_pack_weights_k64_64_32, p.co // 4, settings),
            bind(raw_pack_weights_k64_64_32, 5 * 2 * 16, settings),
        )
    else:
        dense = triton.next_power_of_2(p.cg * taps)
        pure = bind(
            pack_weights_taps_co_ci,
            p.g * (common["NP"] // 8),
            dict(common, CO_TILE=8, DENSE=dense),
        )

    raw_tasks = p.g * taps * (common["NP"] // (256 // p.cg))
    return pure, bind(raw_pack_weights_tap_co_ci, raw_tasks, common)


def _summarize_raw_failure(output, error):
    detail = str(error) if error else ""
    if "Missing implementation function name" in output or (
        "Missing implementation function name" in detail
    ):
        return _RAW_TEMPLATE_MISSING
    for line in (*output.splitlines(), *detail.splitlines()):
        if "error:" in line:
            return line.strip()
    return detail.strip().split("\n", 1)[0] or (
        type(error).__name__ if error else "Triton warmup returned no Raw kernel"
    )


def _raw_weight_gather_error(weight, packed, pack):
    ascend = getattr(getattr(tle, "dsa", None), "ascend", None)
    if not callable(getattr(ascend, "raw", None)):
        return _RAW_API_MISSING

    # The native compiler and its subprocess can print a full IR before
    # returning the exception. Capture both descriptors only during warmup.
    compiled, error = None, None
    with TemporaryFile(mode="w+b") as captured:
        sys.stdout.flush()
        sys.stderr.flush()
        with ExitStack() as restore:
            messages = restore.enter_context(
                os.fdopen(os.dup(captured.fileno()), "w", encoding="utf-8", buffering=1)
            )
            for fd in (1, 2):
                original = os.dup(fd)
                restore.callback(os.close, original)
                restore.callback(os.dup2, original, fd)
                os.dup2(captured.fileno(), fd)
            restore.enter_context(redirect_stdout(messages))
            restore.enter_context(redirect_stderr(messages))
            try:
                targets = packed if isinstance(packed, tuple) else (packed,)
                compiled = pack.kernel.warmup(
                    weight,
                    *targets,
                    grid=pack.grid,
                    **pack.settings,
                    **_RAW_LAUNCH,
                )
                if hasattr(compiled, "result"):
                    compiled = compiled.result()
            except (*_COMPILER_ERRORS, RuntimeError) as exc:
                error = exc
            finally:
                messages.flush()
        if error is None and compiled is not None:
            return None
        captured.seek(0)
        return _summarize_raw_failure(captured.read().decode(errors="replace"), error)


class CubeWeightPack:
    """Run the packer for the bound Cube layout, using Raw when available."""

    def __init__(self, weight, packed, problem, cores):
        self.packed = packed
        self.pure, self.raw = _weight_packers(problem, cores)
        self.mode = os.getenv(_RAW_MODE, "auto")
        if self.mode not in ("auto", "0", "1"):
            raise ValueError(f"{_RAW_MODE} must be auto, 0 or 1")
        self.use_raw = False
        if self.mode == "0":
            return
        self._raw_key = (
            problem.index,
            weight.device,
            weight.dtype,
            self.raw.grid,
        )
        # A missing template is shared by all Raw packers. Retain per-layout
        # probe results for failures limited to a specialization.
        with _RAW_PROBE_LOCK:
            error = _RAW_UNAVAILABLE.get(weight.device)
            if error is None:
                if self._raw_key not in _RAW_PROBES:
                    _RAW_PROBES[self._raw_key] = _raw_weight_gather_error(
                        weight, packed, self.raw
                    )
                error = _RAW_PROBES[self._raw_key]
                if error in (_RAW_API_MISSING, _RAW_TEMPLATE_MISSING):
                    _RAW_UNAVAILABLE[weight.device] = error
        if error is None:
            self.use_raw = True
        elif self.mode == "1":
            raise RuntimeError(f"Conv2D requires the TLE Raw gather template: {error}")

    def __call__(self, weight):
        if self.use_raw:
            try:
                self.raw(weight, self.packed, raw=True)
                return
            except _COMPILER_ERRORS as error:
                reason = _summarize_raw_failure("", error)
                with _RAW_PROBE_LOCK:
                    _RAW_PROBES[self._raw_key] = reason
                    if reason == _RAW_TEMPLATE_MISSING:
                        _RAW_UNAVAILABLE[weight.device] = reason
                if self.mode == "1":
                    raise
                self.use_raw = False
        self.pure(weight, self.packed, raw=False)


# ---------------------------------------------------------------------------
# Converged Pure-Triton Conv2D Kernels for Ascend910B4-1 (Core1-Core5)
# ---------------------------------------------------------------------------
ALGORITHMS = (
    "core1_wxt_rows4_xw130_preload",
    "core2_nchw_flat_bm256_wx_aic",
    "core3_single_trans_direct_bank_wx_aic_m64",
    "core4_pack1024_xw216_rows4_k64_64_32_batch",
    "core5_nchw_flat_bm256_xw32_mb0",
)


# --- Core1: (32, 64, 128, 128) * (32, 64, 3, 3), s=1, p=1, g=1 ---


@triton.jit
def core1_pack_row_128_flat(
    X,
    XP,
    B: tl.constexpr,
    CG: tl.constexpr,
    HI: tl.constexpr,
    WI: tl.constexpr,
    XH: tl.constexpr,
    XW: tl.constexpr,
):
    # Single-row flat loop with hoisted zero vectors for clean multibuffer pipelining
    # on compact XW=130 (zero wasted stride gap, 100% 128B-aligned rows).
    tl.static_assert(XH == HI + 2 and WI == 128 and CG == 64)
    ci = tl.arange(0, CG)
    cols = tl.arange(0, 128)
    z_halo = tl.full((CG,), 0, XP.dtype.element_ty)
    z_row = tl.full((128, CG), 0, XP.dtype.element_ty)
    for job in range(tl.program_id(0), B * XH, tl.num_programs(0)):
        image = job // XH
        y = job % XH
        iy = y - 1
        dst = (image.to(tl.int64) * XH + y) * XW
        tl.store(XP + dst * CG + ci, z_halo)
        tl.store(XP + (dst + WI + 1) * CG + ci, z_halo)
        if (iy >= 0) & (iy < HI):
            src = ((image.to(tl.int64) * CG + ci) * HI + iy) * WI
            val = tl.load(X + src[:, None] + cols[None, :])
            tl.store(XP + (dst + cols[:, None] + 1) * CG + ci[None, :], tl.trans(val))
        else:
            tl.store(XP + (dst + cols[:, None] + 1) * CG + ci[None, :], z_row)


@triton.jit
def core1_nhwc_wxt_rows4_preload_dot(
    XP,
    WP,
    Y,
    B: tl.constexpr,
    CG: tl.constexpr,
    BN: tl.constexpr,
    XH: tl.constexpr,
    XW: tl.constexpr,
    HO: tl.constexpr,
    WO: tl.constexpr,
):
    # Pure AI_CORE W@X^T rows=4 (64 KB L0C) with all 9 weights (36 KB) preloaded once
    # outside `for job` + compact XW=130 + direct NCHW Fixpipe store (0 restore).
    tl.static_assert(HO % 4 == 0 and CG == 64 and BN == 32 and WO == 128)
    R4: tl.constexpr = HO // 4
    ox = tl.arange(0, WO)
    ci = tl.arange(0, CG)
    co = tl.arange(0, BN)
    wptr = WP + co[:, None] * CG + ci[None, :]
    w00 = tl.load(wptr + 0 * BN * CG)
    w01 = tl.load(wptr + 1 * BN * CG)
    w02 = tl.load(wptr + 2 * BN * CG)
    w10 = tl.load(wptr + 3 * BN * CG)
    w11 = tl.load(wptr + 4 * BN * CG)
    w12 = tl.load(wptr + 5 * BN * CG)
    w20 = tl.load(wptr + 6 * BN * CG)
    w21 = tl.load(wptr + 7 * BN * CG)
    w22 = tl.load(wptr + 8 * BN * CG)
    for job in range(tl.program_id(0), B * R4, tl.num_programs(0)):
        image, row = job // R4, 4 * (job % R4)
        xbase = ((image.to(tl.int64) * XH + row) * XW + ox) * CG
        xptr = XP + xbase[:, None] + ci[None, :]
        a0 = tl.zeros((BN, WO), tl.float32)
        a1 = tl.zeros((BN, WO), tl.float32)
        a2 = tl.zeros((BN, WO), tl.float32)
        a3 = tl.zeros((BN, WO), tl.float32)
        # kx = 0
        t0 = tl.trans(tl.load(xptr))
        a0 = tl.dot(w00, t0, a0)
        t1 = tl.trans(tl.load(xptr + XW * CG))
        a0 = tl.dot(w10, t1, a0)
        a1 = tl.dot(w00, t1, a1)
        t2 = tl.trans(tl.load(xptr + 2 * XW * CG))
        a0 = tl.dot(w20, t2, a0)
        a1 = tl.dot(w10, t2, a1)
        a2 = tl.dot(w00, t2, a2)
        t3 = tl.trans(tl.load(xptr + 3 * XW * CG))
        a1 = tl.dot(w20, t3, a1)
        a2 = tl.dot(w10, t3, a2)
        a3 = tl.dot(w00, t3, a3)
        t4 = tl.trans(tl.load(xptr + 4 * XW * CG))
        a2 = tl.dot(w20, t4, a2)
        a3 = tl.dot(w10, t4, a3)
        t5 = tl.trans(tl.load(xptr + 5 * XW * CG))
        a3 = tl.dot(w20, t5, a3)
        # kx = 1
        t0 = tl.trans(tl.load(xptr + CG))
        a0 = tl.dot(w01, t0, a0)
        t1 = tl.trans(tl.load(xptr + (XW + 1) * CG))
        a0 = tl.dot(w11, t1, a0)
        a1 = tl.dot(w01, t1, a1)
        t2 = tl.trans(tl.load(xptr + (2 * XW + 1) * CG))
        a0 = tl.dot(w21, t2, a0)
        a1 = tl.dot(w11, t2, a1)
        a2 = tl.dot(w01, t2, a2)
        t3 = tl.trans(tl.load(xptr + (3 * XW + 1) * CG))
        a1 = tl.dot(w21, t3, a1)
        a2 = tl.dot(w11, t3, a2)
        a3 = tl.dot(w01, t3, a3)
        t4 = tl.trans(tl.load(xptr + (4 * XW + 1) * CG))
        a2 = tl.dot(w21, t4, a2)
        a3 = tl.dot(w11, t4, a3)
        t5 = tl.trans(tl.load(xptr + (5 * XW + 1) * CG))
        a3 = tl.dot(w21, t5, a3)
        # kx = 2
        t0 = tl.trans(tl.load(xptr + 2 * CG))
        a0 = tl.dot(w02, t0, a0)
        t1 = tl.trans(tl.load(xptr + (XW + 2) * CG))
        a0 = tl.dot(w12, t1, a0)
        a1 = tl.dot(w02, t1, a1)
        t2 = tl.trans(tl.load(xptr + (2 * XW + 2) * CG))
        a0 = tl.dot(w22, t2, a0)
        a1 = tl.dot(w12, t2, a1)
        a2 = tl.dot(w02, t2, a2)
        t3 = tl.trans(tl.load(xptr + (3 * XW + 2) * CG))
        a1 = tl.dot(w22, t3, a1)
        a2 = tl.dot(w12, t3, a2)
        a3 = tl.dot(w02, t3, a3)
        t4 = tl.trans(tl.load(xptr + (4 * XW + 2) * CG))
        a2 = tl.dot(w22, t4, a2)
        a3 = tl.dot(w12, t4, a3)
        t5 = tl.trans(tl.load(xptr + (5 * XW + 2) * CG))
        a3 = tl.dot(w22, t5, a3)
        dst = ((image.to(tl.int64) * BN + co[:, None]) * HO + row) * WO + ox[None, :]
        tl.store(Y + dst, a0)
        tl.store(Y + dst + WO, a1)
        tl.store(Y + dst + 2 * WO, a2)
        tl.store(Y + dst + 3 * WO, a3)


# --- Core2: (104, 16, 32, 32) * (32, 16, 4, 4), s=1, p=0, g=1 ---


@triton.jit
def core2_pad1_nchw(
    X,
    XP,
    PLANES: tl.constexpr,
    HI: tl.constexpr,
    WI: tl.constexpr,
    XH: tl.constexpr,
):
    tl.static_assert(HI == 32 and WI == 32 and XH == 33)
    r = tl.arange(0, 32)
    c = tl.arange(0, 32)
    z = tl.full((32,), 0, XP.dtype.element_ty)
    for plane in range(tl.program_id(0), PLANES, tl.num_programs(0)):
        src = plane.to(tl.int64) * 1024 + r[:, None] * 32 + c[None, :]
        dst = plane.to(tl.int64) * 1056 + r[:, None] * 32 + c[None, :]
        val = tl.load(X + src)
        tl.store(XP + dst, val)
        tl.store(XP + plane.to(tl.int64) * 1056 + 1024 + c, z)


@triton.jit
def core2_nchw_flat_bm256_dot(
    XP,
    WP,
    Y_SLOTS,
    B: tl.constexpr,
    CI: tl.constexpr,
    CO: tl.constexpr,
    XH: tl.constexpr,
    WI: tl.constexpr,
):
    tl.static_assert(CI == 16 and CO == 32 and XH == 33 and WI == 32)
    co = tl.arange(0, 32)
    ci = tl.arange(0, 16)
    p = tl.arange(0, 256)
    wbase = co[:, None] * 16 + ci[None, :]
    for job in range(tl.program_id(0), B * 4, tl.num_programs(0)):
        image = job // 4
        slot = job % 4
        row0 = tl.where(slot == 3, 21, slot * 8)
        xptr = (
            XP + ((image.to(tl.int64) * 16 + ci[:, None]) * 33 + row0) * 32 + p[None, :]
        )
        acc = tl.zeros((32, 256), tl.float32)
        for ky in tl.static_range(4):
            for kx in tl.static_range(4):
                w = tl.load(WP + (ky * 4 + kx) * 512 + wbase)
                x = tl.load(xptr + ky * 32 + kx)
                acc = tl.dot(w, x, acc)
        yb = ((image.to(tl.int64) * 32 + co[:, None]) * 4 + slot) * 256 + p[None, :]
        tl.store(Y_SLOTS + yb, acc)


@triton.jit
def core2_unpad_slots_to_29x29(
    Y_SLOTS,
    Y,
    B: tl.constexpr,
    CO: tl.constexpr,
    HO: tl.constexpr,
    WO: tl.constexpr,
):
    tl.static_assert(CO == 32 and HO == 29 and WO == 29)
    CB: tl.constexpr = CO // 8
    c8 = tl.arange(0, 8)
    r8 = tl.arange(0, 8)
    w16 = tl.arange(0, 16)
    w_tail = w16 < 13
    r_tail = r8 < 5
    for job in range(tl.program_id(0), B * CB * 4, tl.num_programs(0)):
        image = job // (CB * 4)
        ch = ((job // 4) % CB) * 8 + c8
        slot = job % 4
        sbase = ((image.to(tl.int64) * CO + ch[:, None, None]) * 4 + slot) * 256
        if slot < 3:
            row0 = slot * 8
            s_off = sbase + r8[None, :, None] * 32
            d_off = (
                (image.to(tl.int64) * CO + ch[:, None, None]) * HO
                + row0
                + r8[None, :, None]
            ) * WO
            l_full = tl.load(Y_SLOTS + s_off + w16[None, None, :])
            r_full = tl.load(
                Y_SLOTS + s_off + (16 + w16)[None, None, :],
                w_tail[None, None, :],
                other=0,
            )
            tl.store(Y + d_off + w16[None, None, :], l_full)
            tl.store(
                Y + d_off + (16 + w16)[None, None, :], r_full, w_tail[None, None, :]
            )
        else:
            s_t = sbase + (3 + r8)[None, :, None] * 32
            d_t = (
                (image.to(tl.int64) * CO + ch[:, None, None]) * HO
                + 24
                + r8[None, :, None]
            ) * WO
            l_tail = tl.load(
                Y_SLOTS + s_t + w16[None, None, :], r_tail[None, :, None], other=0
            )
            r_tail_v = tl.load(
                Y_SLOTS + s_t + (16 + w16)[None, None, :],
                r_tail[None, :, None] & w_tail[None, None, :],
                other=0,
            )
            tl.store(Y + d_t + w16[None, None, :], l_tail, r_tail[None, :, None])
            tl.store(
                Y + d_t + (16 + w16)[None, None, :],
                r_tail_v,
                r_tail[None, :, None] & w_tail[None, None, :],
            )


# --- Core3: (64, 32, 18, 18) * (32, 32, 5, 5), s=2, p=1, g=1 ---


@triton.jit
def core3_write_split_bank_row(
    X,
    BANK,
    image,
    y,
    HI: tl.constexpr,
    WI: tl.constexpr,
    RH: tl.constexpr,
    WO: tl.constexpr,
    CG: tl.constexpr,
    KW: tl.constexpr,
):
    parity = y % 2
    bank_row = y // 2
    iy = y - 1
    ci = tl.arange(0, CG)
    col = tl.arange(0, WO)
    c16 = tl.arange(0, 16)
    bank_stride: tl.constexpr = RH * WO * CG
    base_bank = (
        (image.to(tl.int64) * 2 + parity) * KW
    ) * bank_stride + bank_row * WO * CG
    if (iy >= 0) & (iy < HI):
        src = ((image.to(tl.int64) * CG + ci) * HI + iy) * WI
        left_a = tl.load(X + src[:, None] + c16[None, :])
        left_b = tl.load(X + src[:, None] + (2 + c16)[None, :])
        even_a, odd_a = tl.split(tl.reshape(left_a, (CG, WO, 2)))
        even_b, odd_b = tl.split(tl.reshape(left_b, (CG, WO, 2)))
        t_odd_a = tl.trans(odd_a)
        tl.store(BANK + base_bank + ci, tl.full((CG,), 0, BANK.dtype.element_ty))
        tl.store(
            BANK + base_bank + (col[:, None] + 1) * CG + ci[None, :],
            t_odd_a,
            (col < WO - 1)[:, None],
        )
        tl.store(
            BANK + base_bank + bank_stride + col[:, None] * CG + ci[None, :],
            tl.trans(even_a),
        )
        tl.store(
            BANK + base_bank + 2 * bank_stride + col[:, None] * CG + ci[None, :],
            t_odd_a,
        )
        tl.store(
            BANK + base_bank + 3 * bank_stride + col[:, None] * CG + ci[None, :],
            tl.trans(even_b),
        )
        tl.store(
            BANK + base_bank + 4 * bank_stride + col[:, None] * CG + ci[None, :],
            tl.trans(odd_b),
        )
    else:
        zeros = tl.full((WO, CG), 0, BANK.dtype.element_ty)
        for kx in tl.static_range(KW):
            tl.store(
                BANK + base_bank + kx * bank_stride + col[:, None] * CG + ci[None, :],
                zeros,
            )


@triton.jit
def core3_pack_split_direct_bank(
    X,
    BANK,
    B: tl.constexpr,
    HI: tl.constexpr,
    WI: tl.constexpr,
    XH: tl.constexpr,
    WO: tl.constexpr,
    CG: tl.constexpr,
    KW: tl.constexpr,
):
    tl.static_assert(
        CG == 32 and HI == 18 and WI == 18 and XH == 20 and WO == 8 and KW == 5
    )
    RH: tl.constexpr = XH // 2
    for job in range(tl.program_id(0), B * RH, tl.num_programs(0)):
        image = job // RH
        y = 2 * (job % RH)
        core3_write_split_bank_row(X, BANK, image, y, HI, WI, RH, WO, CG, KW)
        core3_write_split_bank_row(X, BANK, image, y + 1, HI, WI, RH, WO, CG, KW)


@triton.jit
def core3_parity_bank_wx_aic_dot(
    BANK,
    WP,
    Y,
    B: tl.constexpr,
    CG: tl.constexpr,
    BN: tl.constexpr,
    XH: tl.constexpr,
    HO: tl.constexpr,
    WO: tl.constexpr,
    KW: tl.constexpr,
    TAPS: tl.constexpr,
):
    # Pure AI_CORE W@X^T: folds tl.trans(x) into MTE1 hardware transpose and
    # writes contiguous 4 KB (BN=32, M=64) NCHW output via Fixpipe (0% AIV).
    M: tl.constexpr = HO * WO
    RH: tl.constexpr = XH // 2
    tl.static_assert(M == 64 and CG == 32 and BN == 32 and TAPS == 25)
    m = tl.arange(0, M)
    ci = tl.arange(0, CG)
    co = tl.arange(0, BN)
    wptr = WP + co[:, None] * CG + ci[None, :]
    for image in range(tl.program_id(0), B, tl.num_programs(0)):
        acc = tl.zeros((BN, M), tl.float32)
        for tap in tl.static_range(TAPS):
            ky = tap // KW
            kx = tap % KW
            bank = (image.to(tl.int64) * 2 + ky % 2) * KW + kx
            x = tl.load(
                BANK
                + ((bank * RH * WO + (ky // 2) * WO + m[:, None]) * CG + ci[None, :])
            )
            w = tl.load(wptr + tap * BN * CG)
            acc = tl.dot(w, tl.trans(x), acc)
        out = (image.to(tl.int64) * BN + co[:, None]) * M + m[None, :]
        tl.store(Y + out, acc)


# --- Core4: (64, 32, 210, 210) * (64, 32, 5, 5), s=2, p=1, g=1 ---


@triton.jit
def core4_pack_4rows_1024_flat(
    X,
    XP,
    B: tl.constexpr,
    CG: tl.constexpr,
    HI: tl.constexpr,
    WI: tl.constexpr,
    XH: tl.constexpr,
    XW: tl.constexpr,
):
    # 4 consecutive NCHW rows in one unmasked 32x1024 burst on L2-fit XH=211, XW=216.
    tl.static_assert(CG == 32 and HI == 210 and WI == 210 and XH == 211)
    CHUNKS: tl.constexpr = 53
    ci = tl.arange(0, 32)
    c1024 = tl.arange(0, 1024)
    c256 = tl.arange(0, 256)
    m420 = c1024 < 420
    m_r0 = c1024 < 210
    m_r1 = (c1024 >= 210) & (c1024 < 420)
    m_r2 = (c1024 >= 420) & (c1024 < 630)
    m_r3 = (c1024 >= 630) & (c1024 < 840)
    m211 = c256 < 211
    z_halo = tl.full((32,), 0, XP.dtype.element_ty)
    z256 = tl.full((256, 32), 0, XP.dtype.element_ty)
    for job in range(tl.program_id(0), B * CHUNKS, tl.num_programs(0)):
        image = job // CHUNKS
        c_idx = job % CHUNKS
        iy0 = 4 * c_idx
        img_base = image.to(tl.int64) * XH * XW
        if c_idx == 0:
            tl.store(
                XP + (img_base + c256[:, None]) * 32 + ci[None, :],
                z256,
                m211[:, None],
            )
        dst0 = img_base + (iy0 + 1) * XW
        dst1 = dst0 + XW
        src = ((image.to(tl.int64) * 32 + ci) * HI + iy0) * WI
        if c_idx < 52:
            dst2 = dst1 + XW
            dst3 = dst2 + XW
            tl.store(XP + dst0 * 32 + ci, z_halo)
            tl.store(XP + dst1 * 32 + ci, z_halo)
            tl.store(XP + dst2 * 32 + ci, z_halo)
            tl.store(XP + dst3 * 32 + ci, z_halo)
            val = tl.load(X + src[:, None] + c1024[None, :])
            vt = tl.trans(val)
            tl.store(
                XP + (dst0 + 1 + c1024[:, None]) * 32 + ci[None, :],
                vt,
                m_r0[:, None],
            )
            tl.store(
                XP + (dst1 + 1 - 210 + c1024[:, None]) * 32 + ci[None, :],
                vt,
                m_r1[:, None],
            )
            tl.store(
                XP + (dst2 + 1 - 420 + c1024[:, None]) * 32 + ci[None, :],
                vt,
                m_r2[:, None],
            )
            tl.store(
                XP + (dst3 + 1 - 630 + c1024[:, None]) * 32 + ci[None, :],
                vt,
                m_r3[:, None],
            )
        else:
            tl.store(XP + dst0 * 32 + ci, z_halo)
            tl.store(XP + dst1 * 32 + ci, z_halo)
            val = tl.load(X + src[:, None] + c1024[None, :], m420[None, :], other=0)
            vt = tl.trans(val)
            tl.store(
                XP + (dst0 + 1 + c1024[:, None]) * 32 + ci[None, :],
                vt,
                m_r0[:, None],
            )
            tl.store(
                XP + (dst1 + 1 - 210 + c1024[:, None]) * 32 + ci[None, :],
                vt,
                m_r1[:, None],
            )


@triton.jit
def core4_read_w64_s2(WP64, KY: tl.constexpr, S: tl.constexpr):
    co = tl.arange(0, 64)
    k = tl.arange(0, 64)
    return tl.load(WP64 + (((KY * 2 + S) * 64 + co[:, None]) * 64 + k[None, :]))


@triton.jit
def core4_read_w32(WP32, KY: tl.constexpr):
    co = tl.arange(0, 64)
    k = tl.arange(0, 32)
    return tl.load(WP32 + ((KY * 64 + co[:, None]) * 32 + k[None, :]))


@triton.jit
def core4_wxt_m128_rows4_k64_64_32_batch_dot(
    XP,
    WP64,
    WP32,
    Y,
    B: tl.constexpr,
    XH: tl.constexpr,
    XW: tl.constexpr,
    HO: tl.constexpr,
    WO: tl.constexpr,
):
    # Pure AI_CORE rows=4 exact zero-waste K=64+64+32 (100 KB preloaded weights)
    # + batch-6 even / batch-5 odd burst prefetch + direct NCHW Fixpipe store.
    tl.static_assert(WO == 104 and HO % 4 == 0)
    R4: tl.constexpr = HO // 4
    RS: tl.constexpr = XW * 32
    lane = tl.arange(0, 128)
    co = tl.arange(0, 64)
    k64 = tl.arange(0, 64)
    k32 = tl.arange(0, 32)
    valid_ox = (lane < WO)[None, :]
    w00 = core4_read_w64_s2(WP64, 0, 0)
    w10 = core4_read_w64_s2(WP64, 1, 0)
    w20 = core4_read_w64_s2(WP64, 2, 0)
    w30 = core4_read_w64_s2(WP64, 3, 0)
    w40 = core4_read_w64_s2(WP64, 4, 0)
    w01 = core4_read_w64_s2(WP64, 0, 1)
    w11 = core4_read_w64_s2(WP64, 1, 1)
    w21 = core4_read_w64_s2(WP64, 2, 1)
    w31 = core4_read_w64_s2(WP64, 3, 1)
    w41 = core4_read_w64_s2(WP64, 4, 1)
    w02 = core4_read_w32(WP32, 0)
    w12 = core4_read_w32(WP32, 1)
    w22 = core4_read_w32(WP32, 2)
    w32 = core4_read_w32(WP32, 3)
    w42 = core4_read_w32(WP32, 4)
    for job in range(tl.program_id(0), B * R4, tl.num_programs(0)):
        image = job // R4
        row = 4 * (job % R4)
        xbase = ((image.to(tl.int64) * XH + row * 2) * XW + lane * 2) * 32
        a0 = tl.zeros((64, 128), tl.float32)
        a1 = tl.zeros((64, 128), tl.float32)
        a2 = tl.zeros((64, 128), tl.float32)
        a3 = tl.zeros((64, 128), tl.float32)
        p0 = XP + xbase[:, None] + k64[None, :]
        p1 = p0 + 64
        p2 = XP + xbase[:, None] + 128 + k32[None, :]
        # s = 0 (K=64) even batch -> compute overlapped with odd batch
        t0 = tl.trans(tl.load(p0))
        t2 = tl.trans(tl.load(p0 + 2 * RS))
        t4 = tl.trans(tl.load(p0 + 4 * RS))
        t6 = tl.trans(tl.load(p0 + 6 * RS))
        t8 = tl.trans(tl.load(p0 + 8 * RS))
        t10 = tl.trans(tl.load(p0 + 10 * RS))
        a0 = tl.dot(w00, t0, a0)
        a0 = tl.dot(w20, t2, a0)
        a1 = tl.dot(w00, t2, a1)
        a0 = tl.dot(w40, t4, a0)
        a1 = tl.dot(w20, t4, a1)
        a2 = tl.dot(w00, t4, a2)
        t1 = tl.trans(tl.load(p0 + RS))
        t3 = tl.trans(tl.load(p0 + 3 * RS))
        t5 = tl.trans(tl.load(p0 + 5 * RS))
        t7 = tl.trans(tl.load(p0 + 7 * RS))
        t9 = tl.trans(tl.load(p0 + 9 * RS))
        a1 = tl.dot(w40, t6, a1)
        a2 = tl.dot(w20, t6, a2)
        a3 = tl.dot(w00, t6, a3)
        a2 = tl.dot(w40, t8, a2)
        a3 = tl.dot(w20, t8, a3)
        a3 = tl.dot(w40, t10, a3)
        # s = 0 odd compute overlapped with s = 1 even batch
        a0 = tl.dot(w10, t1, a0)
        a0 = tl.dot(w30, t3, a0)
        a1 = tl.dot(w10, t3, a1)
        t0 = tl.trans(tl.load(p1))
        t2 = tl.trans(tl.load(p1 + 2 * RS))
        t4 = tl.trans(tl.load(p1 + 4 * RS))
        t6 = tl.trans(tl.load(p1 + 6 * RS))
        t8 = tl.trans(tl.load(p1 + 8 * RS))
        t10 = tl.trans(tl.load(p1 + 10 * RS))
        a1 = tl.dot(w30, t5, a1)
        a2 = tl.dot(w10, t5, a2)
        a2 = tl.dot(w30, t7, a2)
        a3 = tl.dot(w10, t7, a3)
        a3 = tl.dot(w30, t9, a3)
        # s = 1 (K=64) even compute overlapped with s = 1 odd batch
        a0 = tl.dot(w01, t0, a0)
        a0 = tl.dot(w21, t2, a0)
        a1 = tl.dot(w01, t2, a1)
        a0 = tl.dot(w41, t4, a0)
        a1 = tl.dot(w21, t4, a1)
        a2 = tl.dot(w01, t4, a2)
        t1 = tl.trans(tl.load(p1 + RS))
        t3 = tl.trans(tl.load(p1 + 3 * RS))
        t5 = tl.trans(tl.load(p1 + 5 * RS))
        t7 = tl.trans(tl.load(p1 + 7 * RS))
        t9 = tl.trans(tl.load(p1 + 9 * RS))
        a1 = tl.dot(w41, t6, a1)
        a2 = tl.dot(w21, t6, a2)
        a3 = tl.dot(w01, t6, a3)
        a2 = tl.dot(w41, t8, a2)
        a3 = tl.dot(w21, t8, a3)
        a3 = tl.dot(w41, t10, a3)
        # s = 1 odd compute overlapped with s = 2 (K=32) even batch
        a0 = tl.dot(w11, t1, a0)
        a0 = tl.dot(w31, t3, a0)
        a1 = tl.dot(w11, t3, a1)
        s0 = tl.trans(tl.load(p2))
        s2 = tl.trans(tl.load(p2 + 2 * RS))
        s4 = tl.trans(tl.load(p2 + 4 * RS))
        s6 = tl.trans(tl.load(p2 + 6 * RS))
        s8 = tl.trans(tl.load(p2 + 8 * RS))
        s10 = tl.trans(tl.load(p2 + 10 * RS))
        a1 = tl.dot(w31, t5, a1)
        a2 = tl.dot(w11, t5, a2)
        a2 = tl.dot(w31, t7, a2)
        a3 = tl.dot(w11, t7, a3)
        a3 = tl.dot(w31, t9, a3)
        # s = 2 (K=32) even compute overlapped with s = 2 odd batch
        a0 = tl.dot(w02, s0, a0)
        a0 = tl.dot(w22, s2, a0)
        a1 = tl.dot(w02, s2, a1)
        a0 = tl.dot(w42, s4, a0)
        a1 = tl.dot(w22, s4, a1)
        a2 = tl.dot(w02, s4, a2)
        s1 = tl.trans(tl.load(p2 + RS))
        s3 = tl.trans(tl.load(p2 + 3 * RS))
        s5 = tl.trans(tl.load(p2 + 5 * RS))
        s7 = tl.trans(tl.load(p2 + 7 * RS))
        s9 = tl.trans(tl.load(p2 + 9 * RS))
        a1 = tl.dot(w42, s6, a1)
        a2 = tl.dot(w22, s6, a2)
        a3 = tl.dot(w02, s6, a3)
        a2 = tl.dot(w42, s8, a2)
        a3 = tl.dot(w22, s8, a3)
        a3 = tl.dot(w42, s10, a3)
        # s = 2 (K=32) odd compute
        a0 = tl.dot(w12, s1, a0)
        a0 = tl.dot(w32, s3, a0)
        a1 = tl.dot(w12, s3, a1)
        a1 = tl.dot(w32, s5, a1)
        a2 = tl.dot(w12, s5, a2)
        a2 = tl.dot(w32, s7, a2)
        a3 = tl.dot(w12, s7, a3)
        a3 = tl.dot(w32, s9, a3)
        dst = ((image.to(tl.int64) * 64 + co[:, None]) * HO + row) * WO + lane[None, :]
        tl.store(Y + dst, a0, valid_ox)
        tl.store(Y + dst + WO, a1, valid_ox)
        tl.store(Y + dst + 2 * WO, a2, valid_ox)
        tl.store(Y + dst + 3 * WO, a3, valid_ox)


# --- Core5: (16, 32, 24, 24) * (24, 16, 3, 3), s=1, p=1, g=2 ---


@triton.jit
def core5_pad_nchw_row_xw32(
    X,
    XP,
    bg,
    y,
    CG: tl.constexpr,
    HI: tl.constexpr,
    WI: tl.constexpr,
    XH: tl.constexpr,
    XW: tl.constexpr,
):
    ci = tl.arange(0, CG)
    c16 = tl.arange(0, 16)
    c8 = tl.arange(0, 8)
    c32 = tl.arange(0, 32)
    dst = ((bg.to(tl.int64) * CG + ci) * XH + y) * XW
    iy = y - 1
    if (iy >= 0) & (iy < HI):
        src = ((bg.to(tl.int64) * CG + ci) * HI + iy) * WI
        left = tl.load(X + src[:, None] + c16[None, :])
        right = tl.load(X + src[:, None] + (16 + c8)[None, :])
        tl.store(
            XP + dst[:, None] + c8[None, :],
            tl.full((CG, 8), 0, XP.dtype.element_ty),
            (c8 < 1)[None, :],
        )
        tl.store(XP + dst[:, None] + (1 + c16)[None, :], left)
        tl.store(XP + dst[:, None] + (17 + c8)[None, :], right)
        tl.store(
            XP + dst[:, None] + (25 + c8)[None, :],
            tl.full((CG, 8), 0, XP.dtype.element_ty),
            (c8 < 7)[None, :],
        )
    else:
        tl.store(
            XP + dst[:, None] + c32[None, :],
            tl.full((CG, 32), 0, XP.dtype.element_ty),
        )


@triton.jit
def core5_pad_nchw_two_rows_xw32(
    X,
    XP,
    B: tl.constexpr,
    G: tl.constexpr,
    CG: tl.constexpr,
    HI: tl.constexpr,
    WI: tl.constexpr,
    XH: tl.constexpr,
    XW: tl.constexpr,
):
    tl.static_assert(CG == 16 and HI == 24 and WI == 24 and XH == 28 and XW == 32)
    R: tl.constexpr = XH // 2
    for job in range(tl.program_id(0), B * G * R, tl.num_programs(0)):
        bg = job // R
        y = 2 * (job % R)
        core5_pad_nchw_row_xw32(X, XP, bg, y, CG, HI, WI, XH, XW)
        core5_pad_nchw_row_xw32(X, XP, bg, y + 1, CG, HI, WI, XH, XW)


@triton.jit
def core5_nchw_flat_bm256_dot(
    XP,
    WP,
    Y_PAD,
    B: tl.constexpr,
    G: tl.constexpr,
    CG: tl.constexpr,
    NP: tl.constexpr,
    XH: tl.constexpr,
    XW: tl.constexpr,
    HO: tl.constexpr,
):
    tl.static_assert(CG == 16 and NP == 16 and HO == 24 and XH == 28 and XW == 32)
    RB: tl.constexpr = HO // 8  # 3 blocks of 8 rows = 256 cols
    co = tl.arange(0, NP)
    ci = tl.arange(0, CG)
    p = tl.arange(0, 256)
    for job in range(tl.program_id(0), B * G * RB, tl.num_programs(0)):
        bg = job // RB
        group = bg % G
        row0 = 8 * (job % RB)
        wptr = WP + group.to(tl.int64) * 9 * NP * CG + co[:, None] * CG + ci[None, :]
        xptr = XP + ((bg.to(tl.int64) * CG + ci[:, None]) * XH + row0) * XW + p[None, :]
        acc = tl.zeros((NP, 256), tl.float32)
        for ky in tl.static_range(3):
            for kx in tl.static_range(3):
                w = tl.load(wptr + (ky * 3 + kx) * NP * CG)
                x = tl.load(xptr + ky * XW + kx)
                acc = tl.dot(w, x, acc)
        yb = ((bg.to(tl.int64) * NP + co[:, None]) * HO + row0) * XW + p[None, :]
        tl.store(Y_PAD + yb, acc)


@triton.jit
def core5_unpad_nchw_w32_to_w24(
    Y_PAD,
    Y,
    B: tl.constexpr,
    G: tl.constexpr,
    CO: tl.constexpr,
    NG: tl.constexpr,
    NP: tl.constexpr,
    HO: tl.constexpr,
    WO: tl.constexpr,
    XW: tl.constexpr,
):
    tl.static_assert(NG == 12 and NP == 16 and HO == 24 and WO == 24 and XW == 32)
    R4: tl.constexpr = HO // 4
    c8 = tl.arange(0, 8)
    c4 = tl.arange(0, 4)
    r4 = tl.arange(0, 4)
    w16 = tl.arange(0, 16)
    w8 = tl.arange(0, 8)
    for job in range(tl.program_id(0), B * G * R4, tl.num_programs(0)):
        bg = job // R4
        batch = bg // G
        group = bg % G
        row0 = 4 * (job % R4)
        s0 = (
            (bg.to(tl.int64) * NP + c8[:, None, None]) * HO + row0 + r4[None, :, None]
        ) * XW
        d0 = (
            (batch.to(tl.int64) * CO + group.to(tl.int64) * NG + c8[:, None, None]) * HO
            + row0
            + r4[None, :, None]
        ) * WO
        l0 = tl.load(Y_PAD + s0 + w16[None, None, :])
        r0 = tl.load(Y_PAD + s0 + (16 + w8)[None, None, :])
        tl.store(Y + d0 + w16[None, None, :], l0)
        tl.store(Y + d0 + (16 + w8)[None, None, :], r0)
        s1 = (
            (bg.to(tl.int64) * NP + (8 + c4)[:, None, None]) * HO
            + row0
            + r4[None, :, None]
        ) * XW
        d1 = (
            (
                batch.to(tl.int64) * CO
                + group.to(tl.int64) * NG
                + (8 + c4)[:, None, None]
            )
            * HO
            + row0
            + r4[None, :, None]
        ) * WO
        l1 = tl.load(Y_PAD + s1 + w16[None, None, :])
        r1 = tl.load(Y_PAD + s1 + (16 + w8)[None, None, :])
        tl.store(Y + d1 + w16[None, None, :], l1)
        tl.store(Y + d1 + (16 + w8)[None, None, :], r1)


# ---------------------------------------------------------------------------
# CANN Version Gate & Converged Plan Binders (Core1-Core5)
# ---------------------------------------------------------------------------


def _version_number(value):
    match = re.search(r"(\d+)\.(\d+)\.(\d+)", str(value))
    return tuple(map(int, match.groups())) if match else None


@lru_cache(maxsize=1)
def supports_converged_conv2d():
    """Check the CANN version used by the specialized FP16/BF16 paths."""
    try:
        from torch_npu.utils import get_cann_version

        version = _version_number(get_cann_version(module="CANN"))
    except (ImportError, AttributeError, TypeError, RuntimeError, OSError, ValueError):
        version = None
    if version is not None:
        return version > (9, 0, 0)

    for key in ("ASCEND_CANN_PACKAGE_PATH", "ASCEND_HOME_PATH"):
        directory = os.getenv(key)
        if not directory:
            continue
        root = Path(directory)
        for info in (
            root / "ascend_toolkit_install.info",
            *sorted(root.glob("*/ascend_toolkit_install.info")),
        ):
            try:
                content = info.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            field = re.search(r"(?m)^version\s*=\s*(.*)$", content)
            version = _version_number(field[1]) if field else None
            if version is not None:
                return version > (9, 0, 0)
        version = _version_number(root.resolve().name)
        if version is not None:
            return version > (9, 0, 0)
    return False


def _launch(kernel, cores, tasks, *args, **kwargs):
    return partial(kernel[(min(cores, tasks),)], *args, **kwargs)


def _prepare_stage(kernel, cores, tasks, scratch, **kwargs):
    launch = _launch(kernel, cores, tasks, **kwargs)

    def prepare(input):
        launch(input, scratch)

    return prepare


@dataclass(frozen=True)
class _Chunk:
    prepare: object
    compute: object
    restore: object = None


class _ConvergedConv2d:
    def __init__(self, problem, weight, packed, output, vector_cores, chunk):
        self.problem = problem
        self.algorithm = ALGORITHMS[problem.index]
        self.output = output
        self.pack_weights = CubeWeightPack(weight, packed, problem, vector_cores)
        self.chunk = chunk
        self.chunk_sizes = ()

    def __call__(self, input, weight):
        self.chunk.prepare(input)
        self.pack_weights(weight)
        self.chunk.compute()
        if self.chunk.restore is not None:
            self.chunk.restore()
        return self.output


def _bind_core1(p, x, w, aic, aiv):
    xh, xw = 130, 130
    packed = w.new_empty((p.g, p.kh * p.kw, p.ng, p.cg))
    xp = x.new_empty((p.n, xh, xw, p.ci))
    output = x.new_empty(p.y_shape)
    prepare = _prepare_stage(
        core1_pack_row_128_flat,
        aiv,
        p.n * xh,
        xp,
        B=p.n,
        CG=p.cg,
        HI=p.h,
        WI=p.w,
        XH=xh,
        XW=xw,
    )
    compute = _launch(
        core1_nhwc_wxt_rows4_preload_dot,
        aic,
        p.n * (p.ho // 4),
        xp,
        packed,
        output,
        B=p.n,
        CG=p.cg,
        BN=p.ng,
        XH=xh,
        XW=xw,
        HO=p.ho,
        WO=p.wo,
        multibuffer=False,
    )
    return _ConvergedConv2d(p, w, packed, output, aiv, _Chunk(prepare, compute))


def _bind_core2(p, x, w, aic, aiv):
    xh = 33
    packed = w.new_empty((p.g, p.kh * p.kw, p.ng, p.cg))
    xp = x.new_empty((p.n, p.ci, xh, p.w))
    slots = x.new_empty((p.n, p.co, 4, 8, 32))
    output = x.new_empty(p.y_shape)
    prepare = _prepare_stage(
        core2_pad1_nchw,
        aiv,
        p.n * p.ci,
        xp,
        PLANES=p.n * p.ci,
        HI=p.h,
        WI=p.w,
        XH=xh,
        multibuffer=False,
    )
    compute = _launch(
        core2_nchw_flat_bm256_dot,
        aic,
        p.n * 4,
        xp,
        packed,
        slots,
        B=p.n,
        CI=p.ci,
        CO=p.co,
        XH=xh,
        WI=p.w,
        multibuffer=False,
    )
    restore = _launch(
        core2_unpad_slots_to_29x29,
        aiv,
        p.n * (p.co // 8) * 4,
        slots,
        output,
        B=p.n,
        CO=p.co,
        HO=p.ho,
        WO=p.wo,
        multibuffer=False,
    )
    return _ConvergedConv2d(
        p, w, packed, output, aiv, _Chunk(prepare, compute, restore)
    )


def _bind_core3(p, x, w, aic, aiv):
    xh = 20
    packed = w.new_empty((p.g, p.kh * p.kw, p.ng, p.cg))
    xp = x.new_empty((p.n, 2, p.kw, xh // 2, p.wo, p.cg))
    output = x.new_empty(p.y_shape)
    prepare = _prepare_stage(
        core3_pack_split_direct_bank,
        aiv,
        p.n * (xh // 2),
        xp,
        B=p.n,
        HI=p.h,
        WI=p.w,
        XH=xh,
        WO=p.wo,
        CG=p.cg,
        KW=p.kw,
        multibuffer=False,
    )
    compute = _launch(
        core3_parity_bank_wx_aic_dot,
        aic,
        p.n,
        xp,
        packed,
        output,
        B=p.n,
        CG=p.cg,
        BN=p.ng,
        XH=xh,
        HO=p.ho,
        WO=p.wo,
        KW=p.kw,
        TAPS=p.kh * p.kw,
        multibuffer=False,
    )
    return _ConvergedConv2d(p, w, packed, output, aiv, _Chunk(prepare, compute))


def _bind_core4(p, x, w, aic, aiv):
    xh, xw = 211, 216
    wp64 = w.new_empty((p.kh, 2, p.co, 64))
    wp32 = w.new_empty((p.kh, p.co, 32))
    packed = (wp64, wp32)
    # Extra xw*cg tail guard keeps unused lanes 104..127 in-bounds without zero-fill.
    xp = x.new_empty(p.n * xh * xw * p.cg + xw * p.cg)
    output = x.new_empty(p.y_shape)
    prepare = _prepare_stage(
        core4_pack_4rows_1024_flat,
        aiv,
        p.n * 53,
        xp,
        B=p.n,
        CG=p.cg,
        HI=p.h,
        WI=p.w,
        XH=xh,
        XW=xw,
        multibuffer=False,
    )
    compute = _launch(
        core4_wxt_m128_rows4_k64_64_32_batch_dot,
        aic,
        p.n * (p.ho // 4),
        xp,
        wp64,
        wp32,
        output,
        B=p.n,
        XH=xh,
        XW=xw,
        HO=p.ho,
        WO=p.wo,
        multibuffer=False,
    )
    return _ConvergedConv2d(p, w, packed, output, aiv, _Chunk(prepare, compute))


def _bind_core5(p, x, w, aic, aiv):
    npad, xh, xw = 16, 28, 32
    packed = w.new_empty((p.g, p.kh * p.kw, npad, p.cg))
    xp = x.new_empty((p.n, p.g, p.cg, xh, xw))
    yw = x.new_empty((p.n, p.g, npad, p.ho, xw))
    output = x.new_empty(p.y_shape)
    prepare = _prepare_stage(
        core5_pad_nchw_two_rows_xw32,
        aiv,
        p.n * p.g * (xh // 2),
        xp,
        B=p.n,
        G=p.g,
        CG=p.cg,
        HI=p.h,
        WI=p.w,
        XH=xh,
        XW=xw,
        multibuffer=False,
    )
    compute = _launch(
        core5_nchw_flat_bm256_dot,
        aic,
        p.n * p.g * (p.ho // 8),
        xp,
        packed,
        yw,
        B=p.n,
        G=p.g,
        CG=p.cg,
        NP=npad,
        XH=xh,
        XW=xw,
        HO=p.ho,
        multibuffer=False,
    )
    restore = _launch(
        core5_unpad_nchw_w32_to_w24,
        aiv,
        p.n * p.g * (p.ho // 4),
        yw,
        output,
        B=p.n,
        G=p.g,
        CO=p.co,
        NG=p.ng,
        NP=npad,
        HO=p.ho,
        WO=p.wo,
        XW=xw,
        multibuffer=False,
    )
    return _ConvergedConv2d(
        p, w, packed, output, aiv, _Chunk(prepare, compute, restore)
    )


_BINDERS = (_bind_core1, _bind_core2, _bind_core3, _bind_core4, _bind_core5)


def bind_converged(problem, input, weight, cube_cores, vector_cores):
    return _BINDERS[problem.index](problem, input, weight, cube_cores, vector_cores)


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
    HB: tl.constexpr = (HO + BH - 1) // BH
    WB: tl.constexpr = (WO + BW - 1) // BW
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
        for zero_block in range((PH * XW + ZERO - 1) // ZERO):
            top = zero_block * ZERO + tl.arange(0, ZERO)
            tl.store(
                Y + target + top, tl.full((ZERO,), 0, Y.dtype.element_ty), top < PH * XW
            )
        for zero_block in range(((XH - PH - HI) * XW + ZERO - 1) // ZERO):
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
    MT: tl.constexpr = (P + BM - 1) // BM
    CT: tl.constexpr = (NG + R - 1) // R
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
    MT: tl.constexpr = (P + BM - 1) // BM
    CT: tl.constexpr = (NG + R - 1) // R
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


def _prepare_conv2d(
    input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1
):
    if (
        bias is not None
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
        if not supports_converged_conv2d():
            return None
        return bind_converged(
            problem,
            input,
            weight,
            props["num_aicore"],
            props["num_vectorcore"],
        )


def conv2d(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
    logger.debug("GEMS_ASCEND CONV2D")
    plan = _prepare_conv2d(input, weight, bias, stride, padding, dilation, groups)
    if plan is None:
        return _generic_conv2d(input, weight, bias, stride, padding, dilation, groups)
    with torch_device_fn.device(input.device):
        return plan(input, weight)
