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

import os
import re
import sys
import weakref
from collections import OrderedDict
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
from flag_gems.runtime import device, torch_device_fn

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
_WEIGHT_CACHE = OrderedDict()
_WEIGHT_CACHE_LOCK = Lock()
_WEIGHT_CACHE_MAXSIZE = 64
_RAW_API_MISSING = "FlagTree does not expose tle.dsa.ascend.raw"
_RAW_TEMPLATE_MISSING = (
    "Installed bishengir-compile lacks the __builtin_gather_load template "
    "(Missing implementation function name)"
)


# ---------------------------------------------------------------------------
# Weight Packers (Pure Triton & FlagTree TLE Raw)
# ---------------------------------------------------------------------------


@triton.jit
def core1_pack_weights_co_ci_fast(W, WP):
    # Contiguous load(2, 576) + UB gather -> WP[9, 32, 64] (~3.2 us vs 9.3 us).
    CO_TILE: tl.constexpr = 2
    d = tl.arange(0, 1024)
    ci = tl.arange(0, 64)
    valid_d = d < 576
    for job in range(tl.program_id(0), 16, tl.num_programs(0)):
        co = job * CO_TILE + tl.arange(0, CO_TILE)
        dense = tl.load(
            W + co[:, None].to(tl.int64) * 576 + d[None, :], valid_d[None, :], other=0
        )
        for tap in tl.static_range(9):
            idx = ci * 9 + tap
            v = tl.gather(dense, tl.broadcast_to(idx[None, :], (CO_TILE, 64)), axis=1)
            dst = (tap * 32 + co[:, None]) * 64 + ci[None, :]
            tl.store(WP + dst, v)


@triton.jit
def core1_pack_weights_k128_64(W, WP128, WP64):
    # Core1 FP32 Cube layout: WP128[3, 32, 128] (kx=0,1) + WP64[3, 32, 64] (kx=2).
    CO_TILE: tl.constexpr = 2
    d = tl.arange(0, 1024)
    ci = tl.arange(0, 64)
    valid_d = d < 576
    for job in range(tl.program_id(0), 32 // CO_TILE, tl.num_programs(0)):
        co = job * CO_TILE + tl.arange(0, CO_TILE)
        dense = tl.load(
            W + co[:, None].to(tl.int64) * 576 + d[None, :], valid_d[None, :], other=0
        )
        for ky in tl.static_range(3):
            t0 = ci * 9 + (ky * 3 + 0)
            t1 = ci * 9 + (ky * 3 + 1)
            t2 = ci * 9 + (ky * 3 + 2)
            v0 = tl.gather(dense, tl.broadcast_to(t0[None, :], (CO_TILE, 64)), axis=1)
            v1 = tl.gather(dense, tl.broadcast_to(t1[None, :], (CO_TILE, 64)), axis=1)
            v2 = tl.gather(dense, tl.broadcast_to(t2[None, :], (CO_TILE, 64)), axis=1)
            b128 = (ky * 32 + co[:, None]) * 128
            tl.store(WP128 + b128 + ci[None, :], v0)
            tl.store(WP128 + b128 + 64 + ci[None, :], v1)
            b64 = (ky * 32 + co[:, None]) * 64
            tl.store(WP64 + b64 + ci[None, :], v2)


@triton.jit
def core2_pack_weights_k64(W, WP):
    # Core2 K=64 layout: W(32, 16, 4, 4) -> WP[4, 32, 64] ([ky, co, (kx, ci)]).
    CO_TILE: tl.constexpr = 4
    d = tl.arange(0, 256)
    ci = tl.arange(0, 16)
    for job in range(tl.program_id(0), 32 // CO_TILE, tl.num_programs(0)):
        co = job * CO_TILE + tl.arange(0, CO_TILE)
        dense = tl.load(W + co[:, None].to(tl.int64) * 256 + d[None, :])
        for ky in tl.static_range(4):
            for kx in tl.static_range(4):
                idx = ci * 16 + (ky * 4 + kx)
                v = tl.gather(
                    dense, tl.broadcast_to(idx[None, :], (CO_TILE, 16)), axis=1
                )
                dst = (ky * 32 + co[:, None]) * 64 + kx * 16 + ci[None, :]
                tl.store(WP + dst, v)


@triton.jit
def core3_pack_weights_3bank_fast(W, WP0, WP1, WP2):
    # Core3 FP32 3-Bank K=32+64+64 weight pack: W(32, 32, 5, 5) ->
    # WP0[5, 32, 32] (kx=0), WP1[5, 32, 64] (kx=1,2), WP2[5, 32, 64] (kx=3,4).
    d = tl.arange(0, 1024)
    ci = tl.arange(0, 32)
    k64 = tl.arange(0, 64)
    valid_d = d < 800
    k_half = k64 // 32
    k_ci = k64 % 32
    for co in range(tl.program_id(0), 32, tl.num_programs(0)):
        dense = tl.load(W + co.to(tl.int64) * 800 + d, valid_d, other=0)
        for ky in tl.static_range(5):
            idx0 = ci * 25 + (ky * 5 + 0)
            idx1 = k_ci * 25 + (ky * 5 + 1) + k_half
            idx2 = k_ci * 25 + (ky * 5 + 3) + k_half
            v0 = tl.gather(dense, idx0, axis=0)
            v12 = tl.gather(dense, idx1, axis=0)
            v34 = tl.gather(dense, idx2, axis=0)
            tl.store(WP0 + (ky * 32 + co) * 32 + ci, v0)
            tl.store(WP1 + (ky * 32 + co) * 64 + k64, v12)
            tl.store(WP2 + (ky * 32 + co) * 64 + k64, v34)


@triton.jit
def core3_pack_weights_3bank_k64x3(W, WP0, WP1, WP2):
    # Core3 FP16/BF16 uniform K=64+64+64 weight pack: WP0=[W(kx=0), 0] eliminates
    # non-contiguous K32 stride-64 Cube MTE2 loads on BANK0.
    d = tl.arange(0, 1024)
    k64 = tl.arange(0, 64)
    valid_d = d < 800
    k_half = k64 // 32
    k_ci = k64 % 32
    m_lo = k64 < 32
    for co in range(tl.program_id(0), 32, tl.num_programs(0)):
        dense = tl.load(W + co.to(tl.int64) * 800 + d, valid_d, other=0)
        for ky in tl.static_range(5):
            idx0 = tl.where(m_lo, k_ci * 25 + (ky * 5 + 0), 0)
            idx1 = k_ci * 25 + (ky * 5 + 1) + k_half
            idx2 = k_ci * 25 + (ky * 5 + 3) + k_half
            v0 = tl.where(m_lo, tl.gather(dense, idx0, axis=0), 0)
            v12 = tl.gather(dense, idx1, axis=0)
            v34 = tl.gather(dense, idx2, axis=0)
            tl.store(WP0 + (ky * 32 + co) * 64 + k64, v0)
            tl.store(WP1 + (ky * 32 + co) * 64 + k64, v12)
            tl.store(WP2 + (ky * 32 + co) * 64 + k64, v34)


@triton.jit
def core4_pack_weights_k64_64_32(
    W,
    WP64,
    WP32,
    CG: tl.constexpr,
    CO: tl.constexpr,
):
    # Core4 FP16/BF16 exact K=160: WP64[5, 2, 64, 64] + WP32[5, 64, 32].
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
def core4_pack_weights_k128_32(W, WP128, WP32):
    # Core4 FP32 Cube exact K=160: WP128[5, 64, 128] + WP32[5, 64, 32].
    CO_TILE: tl.constexpr = 4
    d = tl.arange(0, 1024)
    ci = tl.arange(0, 32)
    valid_d = d < 800
    for job in range(tl.program_id(0), 64 // CO_TILE, tl.num_programs(0)):
        co = job * CO_TILE + tl.arange(0, CO_TILE)
        dense = tl.load(
            W + co[:, None].to(tl.int64) * 800 + d[None, :], valid_d[None, :], other=0
        )
        for ky in tl.static_range(5):
            t0 = ci * 25 + (ky * 5 + 0)
            t1 = ci * 25 + (ky * 5 + 1)
            t2 = ci * 25 + (ky * 5 + 2)
            t3 = ci * 25 + (ky * 5 + 3)
            t4 = ci * 25 + (ky * 5 + 4)
            v0 = tl.gather(dense, tl.broadcast_to(t0[None, :], (CO_TILE, 32)), axis=1)
            v1 = tl.gather(dense, tl.broadcast_to(t1[None, :], (CO_TILE, 32)), axis=1)
            v2 = tl.gather(dense, tl.broadcast_to(t2[None, :], (CO_TILE, 32)), axis=1)
            v3 = tl.gather(dense, tl.broadcast_to(t3[None, :], (CO_TILE, 32)), axis=1)
            v4 = tl.gather(dense, tl.broadcast_to(t4[None, :], (CO_TILE, 32)), axis=1)
            b128 = (ky * 64 + co[:, None]) * 128
            tl.store(WP128 + b128 + 0 + ci[None, :], v0)
            tl.store(WP128 + b128 + 32 + ci[None, :], v1)
            tl.store(WP128 + b128 + 64 + ci[None, :], v2)
            tl.store(WP128 + b128 + 96 + ci[None, :], v3)
            b32 = (ky * 64 + co[:, None]) * 32
            tl.store(WP32 + b32 + ci[None, :], v4)


@triton.jit
def core5_pack_weights_k64_fast(W, WP):
    # Core5 K=64 fast contiguous packer: W(2, 12, 16, 9) -> WP(2, 3, 16, 64).
    CO_TILE: tl.constexpr = 4
    d = tl.arange(0, 256)
    k64 = tl.arange(0, 64)
    valid_d = d < 144
    kx = k64 // 16
    ci = k64 % 16
    valid_k = k64 < 48
    z = tl.full((CO_TILE, 64), 0, WP.dtype.element_ty)
    for job in range(tl.program_id(0), 2 * (16 // CO_TILE), tl.num_programs(0)):
        g = job // 4
        co_start = (job % 4) * CO_TILE
        co = co_start + tl.arange(0, CO_TILE)
        if co_start < 12:
            src = (g.to(tl.int64) * 12 + co) * 144
            dense = tl.load(W + src[:, None] + d[None, :], valid_d[None, :], other=0)
            for ky in tl.static_range(3):
                idx = tl.where(valid_k, ci * 9 + ky * 3 + kx, 0)
                v = tl.where(
                    valid_k[None, :],
                    tl.gather(
                        dense, tl.broadcast_to(idx[None, :], (CO_TILE, 64)), axis=1
                    ),
                    0,
                )
                dst = ((g.to(tl.int64) * 3 + ky) * 16 + co[:, None]) * 64 + k64[None, :]
                tl.store(WP + dst, v)
        else:
            for ky in tl.static_range(3):
                dst = ((g.to(tl.int64) * 3 + ky) * 16 + co[:, None]) * 64 + k64[None, :]
                tl.store(WP + dst, z)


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
    # core1 FP16/BF16 (CG=64, NP=32) and core3 (CG=32, NP=32): [group, tap, co, ci].
    tl.static_assert(CG == 32 or CG == 64)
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
    # core4 FP16/BF16 exact K=160 via __builtin_gather_load.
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


def _weight_packers(p, dtype, cores):
    taps = p.kh * p.kw
    is_fp32 = dtype == torch.float32

    def bind(kernel, tasks, settings=None):
        return _Pack(kernel, (min(cores, tasks),), settings or {})

    if p.index == 0:
        if is_fp32:
            return bind(core1_pack_weights_k128_64, 16), None
        common = dict(G=p.g, CG=p.cg, NG=p.ng, NP=p.ng, TAPS=taps)
        pure = bind(core1_pack_weights_co_ci_fast, p.co // 2)
        raw_tasks = p.g * taps * (p.ng // (256 // p.cg))
        return pure, bind(raw_pack_weights_tap_co_ci, raw_tasks, common)

    if p.index == 1:
        return bind(core2_pack_weights_k64, 8), None

    if p.index == 2:
        if is_fp32:
            return bind(core3_pack_weights_3bank_fast, p.co), None
        return bind(core3_pack_weights_3bank_k64x3, p.co), None

    if p.index == 3:
        if is_fp32:
            return bind(core4_pack_weights_k128_32, p.co // 4), None
        settings = dict(CG=p.cg, CO=p.co)
        return (
            bind(core4_pack_weights_k64_64_32, p.co // 4, settings),
            bind(raw_pack_weights_k64_64_32, 5 * 2 * 16, settings),
        )

    return bind(core5_pack_weights_k64_fast, 8), None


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
        self.pure, self.raw = _weight_packers(problem, weight.dtype, cores)
        self.mode = os.getenv(_RAW_MODE, "auto")
        if self.mode not in ("auto", "0", "1"):
            raise ValueError(f"{_RAW_MODE} must be auto, 0 or 1")
        self.use_raw = False
        if self.mode == "0" or self.raw is None:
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
    "core1_nhwc_wxt_rows4_xw130_fastw_batch3fp32",
    "core2_k64_nchw_2slot_interleave_slots_gather1d",
    "core3_3bank_18valid_k64x3_tailn32fp32",
    "core4_nhwc_wxt_rows4_xw216_batch3_contigfp32",
    "core5_k64_xh32_bm256_fastw_unpad4ch",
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
    # Single-row flat loop with hoisted zero vectors on compact XW=130.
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
    # Pure AI_CORE W@X^T rows=4 (64 KB L0C) with all 9 weights preloaded once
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


@triton.jit
def core1_nhwc_wxt_k128_64_rows4_batch3_dot(
    XP,
    WP128,
    WP64,
    Y,
    B: tl.constexpr,
    XH: tl.constexpr,
    XW: tl.constexpr,
    HO: tl.constexpr,
    WO: tl.constexpr,
):
    # Core1 FP32 Cube K=128+64 rows=4 with 3-row pipelined overlap (-56 us vs serial).
    tl.static_assert(HO == 128 and WO == 128 and XH == 130 and XW == 130)
    R4: tl.constexpr = 32
    RS: tl.constexpr = XW * 64
    ox = tl.arange(0, 128)
    co = tl.arange(0, 32)
    k128 = tl.arange(0, 128)
    k64 = tl.arange(0, 64)
    w128_b = WP128 + co[:, None] * 128 + k128[None, :]
    w64_b = WP64 + co[:, None] * 64 + k64[None, :]
    w0_128 = tl.load(w128_b + 0 * 4096)
    w1_128 = tl.load(w128_b + 1 * 4096)
    w2_128 = tl.load(w128_b + 2 * 4096)
    w0_64 = tl.load(w64_b + 0 * 2048)
    w1_64 = tl.load(w64_b + 1 * 2048)
    w2_64 = tl.load(w64_b + 2 * 2048)
    for job in range(tl.program_id(0), B * R4, tl.num_programs(0)):
        image = job // R4
        row = 4 * (job % R4)
        xbase = ((image.to(tl.int64) * XH + row) * XW + ox) * 64
        p128 = XP + xbase[:, None] + k128[None, :]
        p64 = XP + xbase[:, None] + 128 + k64[None, :]
        a0 = tl.zeros((32, 128), tl.float32)
        a1 = tl.zeros((32, 128), tl.float32)
        a2 = tl.zeros((32, 128), tl.float32)
        a3 = tl.zeros((32, 128), tl.float32)
        # K=128 in 3-row bursts
        t0 = tl.trans(tl.load(p128))
        t1 = tl.trans(tl.load(p128 + RS))
        t2 = tl.trans(tl.load(p128 + 2 * RS))
        a0 = tl.dot(w0_128, t0, a0)
        a0 = tl.dot(w1_128, t1, a0)
        a1 = tl.dot(w0_128, t1, a1)
        a0 = tl.dot(w2_128, t2, a0)
        a1 = tl.dot(w1_128, t2, a1)
        a2 = tl.dot(w0_128, t2, a2)
        t3 = tl.trans(tl.load(p128 + 3 * RS))
        t4 = tl.trans(tl.load(p128 + 4 * RS))
        t5 = tl.trans(tl.load(p128 + 5 * RS))
        a1 = tl.dot(w2_128, t3, a1)
        a2 = tl.dot(w1_128, t3, a2)
        a3 = tl.dot(w0_128, t3, a3)
        # Overlap K=64 first 3 with K=128 tail
        s0 = tl.trans(tl.load(p64))
        s1 = tl.trans(tl.load(p64 + RS))
        s2 = tl.trans(tl.load(p64 + 2 * RS))
        a2 = tl.dot(w2_128, t4, a2)
        a3 = tl.dot(w1_128, t4, a3)
        a3 = tl.dot(w2_128, t5, a3)
        # Compute K=64 first 3 overlapped with K=64 last 3
        a0 = tl.dot(w0_64, s0, a0)
        a0 = tl.dot(w1_64, s1, a0)
        a1 = tl.dot(w0_64, s1, a1)
        s3 = tl.trans(tl.load(p64 + 3 * RS))
        s4 = tl.trans(tl.load(p64 + 4 * RS))
        s5 = tl.trans(tl.load(p64 + 5 * RS))
        a0 = tl.dot(w2_64, s2, a0)
        a1 = tl.dot(w1_64, s2, a1)
        a2 = tl.dot(w0_64, s2, a2)
        a1 = tl.dot(w2_64, s3, a1)
        a2 = tl.dot(w1_64, s3, a2)
        a3 = tl.dot(w0_64, s3, a3)
        a2 = tl.dot(w2_64, s4, a2)
        a3 = tl.dot(w1_64, s4, a3)
        a3 = tl.dot(w2_64, s5, a3)
        dst = ((image.to(tl.int64) * 32 + co[:, None]) * HO + row) * WO + ox[None, :]
        tl.store(Y + dst, a0)
        tl.store(Y + dst + WO, a1)
        tl.store(Y + dst + 2 * WO, a2)
        tl.store(Y + dst + 3 * WO, a3)


# --- Core2: (104, 16, 32, 32) * (32, 16, 4, 4), s=1, p=0, g=1 ---


@triton.jit
def core2_pack_k64_flat1024(X, XP, B: tl.constexpr):
    # Full-plane 1024-elem contiguous burst K=64 pack ([8_ci, 1024_p], 208 jobs,
    # zero inner branches): X(B, 16, 32, 32) -> XP(B, 64, 32, 32).
    # Cross-row wrap on cols 29..31 falls in padding lanes discarded by unpad.
    c8 = tl.arange(0, 8)
    p = tl.arange(0, 1024)
    m1 = (p < 1023)[None, :]
    m2 = (p < 1022)[None, :]
    m3 = (p < 1021)[None, :]
    for job in range(tl.program_id(0), B * 2, tl.num_programs(0)):
        image = job // 2
        ci = (job % 2) * 8 + c8
        src = (image.to(tl.int64) * 16 + ci[:, None]) * 1024 + p[None, :]
        dst = (image.to(tl.int64) * 64 + ci[:, None]) * 1024 + p[None, :]
        v0 = tl.load(X + src)
        v1 = tl.load(X + src + 1, m1, other=0)
        v2 = tl.load(X + src + 2, m2, other=0)
        v3 = tl.load(X + src + 3, m3, other=0)
        tl.store(XP + dst, v0)
        tl.store(XP + dst + 16 * 1024, v1)
        tl.store(XP + dst + 32 * 1024, v2)
        tl.store(XP + dst + 48 * 1024, v3)


@triton.jit
def core2_k64_bm256_2slot_interleave_slots_dot(XP, WP, Y_SLOTS, B: tl.constexpr):
    # Unified FP16/BF16/FP32: 208-job dual-accumulator interleaved 2-slot Cube dot
    # preserving 2x L1/L0A weight reuse while writing to disjoint Y_SLOTS (low Fixpipe).
    co = tl.arange(0, 32)
    k64 = tl.arange(0, 64)
    p = tl.arange(0, 256)
    wbase = co[:, None] * 64 + k64[None, :]
    w0 = tl.load(WP + 0 * 2048 + wbase)
    w1 = tl.load(WP + 1 * 2048 + wbase)
    w2 = tl.load(WP + 2 * 2048 + wbase)
    w3 = tl.load(WP + 3 * 2048 + wbase)
    for job in range(tl.program_id(0), B * 2, tl.num_programs(0)):
        image = job // 2
        half = job % 2
        img_x = image.to(tl.int64) * (64 * 1024)
        img_y = image.to(tl.int64) * (32 * 1024)
        row_a = tl.where(half == 0, 0, 16)
        row_b = tl.where(half == 0, 8, 21)
        slot_a = half * 2
        slot_b = slot_a + 1
        xbase = XP + (img_x + k64[:, None] * 1024) + p[None, :]
        xa_p = xbase + row_a * 32
        xb_p = xbase + row_b * 32
        acc_a = tl.zeros((32, 256), tl.float32)
        acc_b = tl.zeros((32, 256), tl.float32)
        xa0 = tl.load(xa_p)
        xb0 = tl.load(xb_p)
        acc_a = tl.dot(w0, xa0, acc_a)
        acc_b = tl.dot(w0, xb0, acc_b)
        xa1 = tl.load(xa_p + 32)
        xb1 = tl.load(xb_p + 32)
        acc_a = tl.dot(w1, xa1, acc_a)
        acc_b = tl.dot(w1, xb1, acc_b)
        xa2 = tl.load(xa_p + 64)
        xb2 = tl.load(xb_p + 64)
        acc_a = tl.dot(w2, xa2, acc_a)
        acc_b = tl.dot(w2, xb2, acc_b)
        xa3 = tl.load(xa_p + 96)
        xb3 = tl.load(xb_p + 96)
        acc_a = tl.dot(w3, xa3, acc_a)
        acc_b = tl.dot(w3, xb3, acc_b)
        ybase = img_y + co[:, None] * 1024 + p[None, :]
        tl.store(Y_SLOTS + ybase + slot_a * 256, acc_a)
        tl.store(Y_SLOTS + ybase + slot_b * 256, acc_b)


@triton.jit
def core2_unpad_slots_gather1d_1024(Y_SLOTS, Y, B: tl.constexpr):
    # 1D tl.gather(axis=0) compaction from Y_SLOTS(B, 32, 4, 256) -> Y(B, 32, 29, 29).
    # Rows 0..23 (j < 696): offset = j + (j // 29) * 3; rows 24..28 (j >= 696): +96.
    j = tl.arange(0, 1024)
    valid = j < 841
    idx = tl.where(valid, j + (j // 29) * 3 + tl.where(j >= 696, 96, 0), 0)
    for plane in range(tl.program_id(0), B * 32, tl.num_programs(0)):
        raw = tl.load(Y_SLOTS + plane.to(tl.int64) * 1024 + j)
        packed = tl.gather(raw, idx, axis=0)
        tl.store(Y + plane.to(tl.int64) * 841 + j, packed, valid)


# --- Core3: (64, 32, 18, 18) * (32, 32, 5, 5), s=2, p=1, g=1 ---


@triton.jit
def core3_pack_3bank_18valid_2row_stateless(X, BANK6, B: tl.constexpr):
    # 18-valid-row 2-row packer (576 jobs vs 640): single 32x32 load + single transpose
    # + 3 contiguous affine stores; zeroes only y=0 when pair==0 (skips y=19).
    BS: tl.constexpr = 2560
    ci = tl.arange(0, 32)
    c32 = tl.arange(0, 32)
    c16 = tl.arange(0, 16)
    m_in = (c32 >= 1) & (c32 < 19)
    m0 = c32 < 16
    m1 = (c32 >= 1) & (c32 < 17)
    m2 = (c32 >= 3) & (c32 < 19)
    z_b = tl.full((16, 32), 0, BANK6.dtype.element_ty)
    for job in range(tl.program_id(0), B * 9, tl.num_programs(0)):
        image = job // 9
        pair = job % 9
        iy_a = 2 * pair
        iy_b = iy_a + 1
        img_even = (image.to(tl.int64) * 2) * (6 * BS)
        if pair == 0:
            tl.store(BANK6 + img_even + c16[:, None] * 32 + ci[None, :], z_b)
            tl.store(BANK6 + img_even + 2 * BS + c16[:, None] * 32 + ci[None, :], z_b)
            tl.store(BANK6 + img_even + 4 * BS + c16[:, None] * 32 + ci[None, :], z_b)
        b_odd = (image.to(tl.int64) * 2 + 1) * (6 * BS) + pair * 512
        src_a = ((image.to(tl.int64) * 32 + ci) * 18 + iy_a) * 18
        ta = tl.trans(
            tl.load(X + src_a[:, None] - 1 + c32[None, :], m_in[None, :], other=0)
        )
        tl.store(BANK6 + b_odd + c32[:, None] * 32 + ci[None, :], ta, m0[:, None])
        tl.store(
            BANK6 + b_odd + 2 * BS + (c32[:, None] - 1) * 32 + ci[None, :],
            ta,
            m1[:, None],
        )
        tl.store(
            BANK6 + b_odd + 4 * BS + (c32[:, None] - 3) * 32 + ci[None, :],
            ta,
            m2[:, None],
        )
        b_even = img_even + (pair + 1) * 512
        src_b = ((image.to(tl.int64) * 32 + ci) * 18 + iy_b) * 18
        tb = tl.trans(
            tl.load(X + src_b[:, None] - 1 + c32[None, :], m_in[None, :], other=0)
        )
        tl.store(BANK6 + b_even + c32[:, None] * 32 + ci[None, :], tb, m0[:, None])
        tl.store(
            BANK6 + b_even + 2 * BS + (c32[:, None] - 1) * 32 + ci[None, :],
            tb,
            m1[:, None],
        )
        tl.store(
            BANK6 + b_even + 4 * BS + (c32[:, None] - 3) * 32 + ci[None, :],
            tb,
            m2[:, None],
        )


@triton.jit
def core3_3bank_k64x3_wx_aic_dot(BANK6, WP0, WP1, WP2, Y, B: tl.constexpr):
    # FP16/BF16: Pure AI_CORE uniform K=64+64+64 (zero strided K32 load on BANK0).
    BS: tl.constexpr = 2560
    m = tl.arange(0, 64)
    co = tl.arange(0, 32)
    k64 = tl.arange(0, 64)
    w0_b = WP0 + co[:, None] * 64 + k64[None, :]
    w1_b = WP1 + co[:, None] * 64 + k64[None, :]
    w2_b = WP2 + co[:, None] * 64 + k64[None, :]
    for image in range(tl.program_id(0), B, tl.num_programs(0)):
        acc = tl.zeros((32, 64), tl.float32)
        for ky in tl.static_range(5):
            b_base = (image.to(tl.int64) * 2 + (ky % 2)) * (6 * BS)
            slot = (ky // 2) * 8 + m[:, None]
            x0 = tl.load(BANK6 + b_base + slot * 64 + k64[None, :])
            acc = tl.dot(tl.load(w0_b + ky * 2048), tl.trans(x0), acc)
            x1 = tl.load(BANK6 + b_base + 2 * BS + slot * 64 + k64[None, :])
            acc = tl.dot(tl.load(w1_b + ky * 2048), tl.trans(x1), acc)
            x2 = tl.load(BANK6 + b_base + 4 * BS + slot * 64 + k64[None, :])
            acc = tl.dot(tl.load(w2_b + ky * 2048), tl.trans(x2), acc)
        out = (image.to(tl.int64) * 32 + co[:, None]) * 64 + m[None, :]
        tl.store(Y + out, acc)


@triton.jit
def core3_3bank_b0_stride64_tail_n32_dot(BANK6, WP0, WP1, WP2, Y, B: tl.constexpr):
    # FP32: Pure AI_CORE K=32+64+64 with hybrid tail wave (60xN64 + 8xN32)
    # reducing wave count on 20 AIC from 4.0 to 3.5.
    tl.static_assert(B == 64)
    BS: tl.constexpr = 2560
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    m64 = tl.arange(0, 64)
    m32_base = tl.arange(0, 32)
    co = tl.arange(0, 32)
    k32 = tl.arange(0, 32)
    k64 = tl.arange(0, 64)
    w0_b = WP0 + co[:, None] * 32 + k32[None, :]
    w1_b = WP1 + co[:, None] * 64 + k64[None, :]
    w2_b = WP2 + co[:, None] * 64 + k64[None, :]
    for image in range(pid, 60, nprog):
        acc = tl.zeros((32, 64), tl.float32)
        for ky in tl.static_range(5):
            b_base = (image.to(tl.int64) * 2 + (ky % 2)) * (6 * BS)
            slot = (ky // 2) * 8 + m64[:, None]
            x0 = tl.load(BANK6 + b_base + slot * 64 + k32[None, :])
            acc = tl.dot(tl.load(w0_b + ky * 1024), tl.trans(x0), acc)
            x1 = tl.load(BANK6 + b_base + 2 * BS + slot * 64 + k64[None, :])
            acc = tl.dot(tl.load(w1_b + ky * 2048), tl.trans(x1), acc)
            x2 = tl.load(BANK6 + b_base + 4 * BS + slot * 64 + k64[None, :])
            acc = tl.dot(tl.load(w2_b + ky * 2048), tl.trans(x2), acc)
        out = (image.to(tl.int64) * 32 + co[:, None]) * 64 + m64[None, :]
        tl.store(Y + out, acc)
    for tjob in range(pid, 8, nprog):
        t_img = 60 + (tjob // 2)
        m32 = (tjob % 2) * 32 + m32_base
        acc32 = tl.zeros((32, 32), tl.float32)
        for ky in tl.static_range(5):
            b_base = (t_img.to(tl.int64) * 2 + (ky % 2)) * (6 * BS)
            slot = (ky // 2) * 8 + m32[:, None]
            x0 = tl.load(BANK6 + b_base + slot * 64 + k32[None, :])
            acc32 = tl.dot(tl.load(w0_b + ky * 1024), tl.trans(x0), acc32)
            x1 = tl.load(BANK6 + b_base + 2 * BS + slot * 64 + k64[None, :])
            acc32 = tl.dot(tl.load(w1_b + ky * 2048), tl.trans(x1), acc32)
            x2 = tl.load(BANK6 + b_base + 4 * BS + slot * 64 + k64[None, :])
            acc32 = tl.dot(tl.load(w2_b + ky * 2048), tl.trans(x2), acc32)
        out32 = (t_img.to(tl.int64) * 32 + co[:, None]) * 64 + m32[None, :]
        tl.store(Y + out32, acc32)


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
def core4_pack_2rows_512_fp32(
    X,
    XP,
    B: tl.constexpr,
    HI: tl.constexpr,
    WI: tl.constexpr,
    XH: tl.constexpr,
    XW: tl.constexpr,
):
    # UB-safe 2-row 32x512 Core4 FP32 pack (64 KB << 192 KB UB).
    tl.static_assert(HI == 210 and WI == 210 and XH == 211)
    CHUNKS: tl.constexpr = 105
    ci = tl.arange(0, 32)
    c512 = tl.arange(0, 512)
    c256 = tl.arange(0, 256)
    m420 = c512 < 420
    m_r0 = c512 < 210
    m_r1 = (c512 >= 210) & (c512 < 420)
    m211 = c256 < 211
    z_halo = tl.full((32,), 0, XP.dtype.element_ty)
    z256 = tl.full((256, 32), 0, XP.dtype.element_ty)
    for job in range(tl.program_id(0), B * CHUNKS, tl.num_programs(0)):
        image = job // CHUNKS
        c_idx = job % CHUNKS
        iy0 = 2 * c_idx
        img_base = image.to(tl.int64) * XH * XW
        if c_idx == 0:
            tl.store(
                XP + (img_base + c256[:, None]) * 32 + ci[None, :],
                z256,
                m211[:, None],
            )
        dst0 = img_base + (iy0 + 1) * XW
        dst1 = dst0 + XW
        tl.store(XP + dst0 * 32 + ci, z_halo)
        tl.store(XP + dst1 * 32 + ci, z_halo)
        src = ((image.to(tl.int64) * 32 + ci) * HI + iy0) * WI
        val = tl.load(X + src[:, None] + c512[None, :], m420[None, :], other=0)
        vt = tl.trans(val)
        tl.store(XP + (dst0 + 1 + c512[:, None]) * 32 + ci[None, :], vt, m_r0[:, None])
        tl.store(
            XP + (dst1 + 1 - 210 + c512[:, None]) * 32 + ci[None, :],
            vt,
            m_r1[:, None],
        )


@triton.jit
def core4_read_w64_s2(WP64, KY: tl.constexpr, S: tl.constexpr):
    co = tl.arange(0, 64)
    k = tl.arange(0, 64)
    return tl.load(WP64 + (((KY * 2 + S) * 64 + co[:, None]) * 64 + k[None, :]))


@triton.jit
def core4_read_w128(WP128, KY: tl.constexpr):
    co = tl.arange(0, 64)
    k = tl.arange(0, 128)
    return tl.load(WP128 + ((KY * 64 + co[:, None]) * 128 + k[None, :]))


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
    # + batch-6 even / batch-5 odd burst prefetch + contiguous per-AIC job scheduling
    # (L2 reuse of 3 overlapping rows) + direct NCHW Fixpipe store.
    tl.static_assert(WO == 104 and HO % 4 == 0)
    R4: tl.constexpr = HO // 4
    RS: tl.constexpr = XW * 32
    TOTAL: tl.constexpr = B * R4
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    base_cnt = TOTAL // nprog
    rem = TOTAL % nprog
    j_start = pid * base_cnt + tl.minimum(pid, rem)
    j_end = j_start + base_cnt + tl.where(pid < rem, 1, 0)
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
    for job in range(j_start, j_end):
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


@triton.jit
def core4_fp32_cube_k128_32_batch3_dot(
    XP,
    WP128,
    WP32,
    Y,
    B: tl.constexpr,
    XH: tl.constexpr,
    XW: tl.constexpr,
    HO: tl.constexpr,
    WO: tl.constexpr,
):
    # L1-safe streaming Core4 FP32 Cube K=128+32 rows=4 with 3-row burst prefetch
    # and contiguous per-AIC job scheduling (L2 reuse of 3 overlapping rows).
    tl.static_assert(WO == 104 and HO % 4 == 0)
    R4: tl.constexpr = HO // 4
    RS: tl.constexpr = XW * 32
    TOTAL: tl.constexpr = B * R4
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    base_cnt = TOTAL // nprog
    rem = TOTAL % nprog
    j_start = pid * base_cnt + tl.minimum(pid, rem)
    j_end = j_start + base_cnt + tl.where(pid < rem, 1, 0)
    lane = tl.arange(0, 128)
    co = tl.arange(0, 64)
    k128 = tl.arange(0, 128)
    k32 = tl.arange(0, 32)
    valid_ox = (lane < WO)[None, :]
    for job in range(j_start, j_end):
        image = job // R4
        row = 4 * (job % R4)
        xbase = ((image.to(tl.int64) * XH + row * 2) * XW + lane * 2) * 32
        a0 = tl.zeros((64, 128), tl.float32)
        a1 = tl.zeros((64, 128), tl.float32)
        a2 = tl.zeros((64, 128), tl.float32)
        a3 = tl.zeros((64, 128), tl.float32)
        p0 = XP + xbase[:, None] + k128[None, :]
        w0 = core4_read_w128(WP128, 0)
        w2 = core4_read_w128(WP128, 2)
        w4 = core4_read_w128(WP128, 4)
        t0 = tl.trans(tl.load(p0))
        t2 = tl.trans(tl.load(p0 + 2 * RS))
        t4 = tl.trans(tl.load(p0 + 4 * RS))
        a0 = tl.dot(w0, t0, a0)
        a0 = tl.dot(w2, t2, a0)
        a1 = tl.dot(w0, t2, a1)
        a0 = tl.dot(w4, t4, a0)
        a1 = tl.dot(w2, t4, a1)
        a2 = tl.dot(w0, t4, a2)
        t6 = tl.trans(tl.load(p0 + 6 * RS))
        t8 = tl.trans(tl.load(p0 + 8 * RS))
        t10 = tl.trans(tl.load(p0 + 10 * RS))
        a1 = tl.dot(w4, t6, a1)
        a2 = tl.dot(w2, t6, a2)
        a3 = tl.dot(w0, t6, a3)
        a2 = tl.dot(w4, t8, a2)
        a3 = tl.dot(w2, t8, a3)
        a3 = tl.dot(w4, t10, a3)
        w1 = core4_read_w128(WP128, 1)
        w3 = core4_read_w128(WP128, 3)
        t1 = tl.trans(tl.load(p0 + RS))
        t3 = tl.trans(tl.load(p0 + 3 * RS))
        t5 = tl.trans(tl.load(p0 + 5 * RS))
        a0 = tl.dot(w1, t1, a0)
        a0 = tl.dot(w3, t3, a0)
        a1 = tl.dot(w1, t3, a1)
        a1 = tl.dot(w3, t5, a1)
        a2 = tl.dot(w1, t5, a2)
        t7 = tl.trans(tl.load(p0 + 7 * RS))
        t9 = tl.trans(tl.load(p0 + 9 * RS))
        a2 = tl.dot(w3, t7, a2)
        a3 = tl.dot(w1, t7, a3)
        a3 = tl.dot(w3, t9, a3)
        p2 = XP + xbase[:, None] + 128 + k32[None, :]
        w0s = core4_read_w32(WP32, 0)
        w2s = core4_read_w32(WP32, 2)
        w4s = core4_read_w32(WP32, 4)
        s0 = tl.trans(tl.load(p2))
        s2 = tl.trans(tl.load(p2 + 2 * RS))
        s4 = tl.trans(tl.load(p2 + 4 * RS))
        a0 = tl.dot(w0s, s0, a0)
        a0 = tl.dot(w2s, s2, a0)
        a1 = tl.dot(w0s, s2, a1)
        a0 = tl.dot(w4s, s4, a0)
        a1 = tl.dot(w2s, s4, a1)
        a2 = tl.dot(w0s, s4, a2)
        s6 = tl.trans(tl.load(p2 + 6 * RS))
        s8 = tl.trans(tl.load(p2 + 8 * RS))
        s10 = tl.trans(tl.load(p2 + 10 * RS))
        a1 = tl.dot(w4s, s6, a1)
        a2 = tl.dot(w2s, s6, a2)
        a3 = tl.dot(w0s, s6, a3)
        a2 = tl.dot(w4s, s8, a2)
        a3 = tl.dot(w2s, s8, a3)
        a3 = tl.dot(w4s, s10, a3)
        w1s = core4_read_w32(WP32, 1)
        w3s = core4_read_w32(WP32, 3)
        s1 = tl.trans(tl.load(p2 + RS))
        s3 = tl.trans(tl.load(p2 + 3 * RS))
        s5 = tl.trans(tl.load(p2 + 5 * RS))
        a0 = tl.dot(w1s, s1, a0)
        a0 = tl.dot(w3s, s3, a0)
        a1 = tl.dot(w1s, s3, a1)
        a1 = tl.dot(w3s, s5, a1)
        a2 = tl.dot(w1s, s5, a2)
        s7 = tl.trans(tl.load(p2 + 7 * RS))
        s9 = tl.trans(tl.load(p2 + 9 * RS))
        a2 = tl.dot(w3s, s7, a2)
        a3 = tl.dot(w1s, s7, a3)
        a3 = tl.dot(w3s, s9, a3)
        dst = ((image.to(tl.int64) * 64 + co[:, None]) * HO + row) * WO + lane[None, :]
        tl.store(Y + dst, a0, valid_ox)
        tl.store(Y + dst + WO, a1, valid_ox)
        tl.store(Y + dst + 2 * WO, a2, valid_ox)
        tl.store(Y + dst + 3 * WO, a3, valid_ox)


# --- Core5: (16, 32, 24, 24) * (24, 16, 3, 3), s=1, p=1, g=2 ---


@triton.jit
def core5_pack_k64_xh32(X, XP, B: tl.constexpr, G: tl.constexpr):
    # Power-of-2 plane stride XH=32, XW=32 K=64 pack: X(16, 2, 16, 24, 24)
    # -> XP(32, 64, 32, 32).
    ci = tl.arange(0, 16)
    r8 = tl.arange(0, 8)
    c32 = tl.arange(0, 32)
    k64 = tl.arange(0, 64)
    m24 = (c32 < 24)[None, None, :]
    m23 = (c32 < 23)[None, None, :]
    z8 = tl.full((16, 8, 32), 0, XP.dtype.element_ty)
    z64 = tl.full((64, 32), 0, XP.dtype.element_ty)
    for job in range(tl.program_id(0), B * G * 4, tl.num_programs(0)):
        bg = job // 4
        blk = job % 4
        if blk < 3:
            iy0 = blk * 8
            src = (
                (bg.to(tl.int64) * 16 + ci[:, None, None]) * 24
                + (iy0 + r8[None, :, None])
            ) * 24
            v1 = tl.load(X + src + c32[None, None, :], m24, other=0)
            v2 = tl.load(X + src + 1 + c32[None, None, :], m23, other=0)
            dst = (
                (bg.to(tl.int64) * 64 + ci[:, None, None]) * 32
                + (iy0 + 1 + r8[None, :, None])
            ) * 32
            tl.store(XP + dst + 0 * 1024 + c32[None, None, :], z8)
            tl.store(XP + dst + 0 * 1024 + 1 + c32[None, None, :], v1, m24)
            tl.store(XP + dst + 16 * 1024 + c32[None, None, :], v1)
            tl.store(XP + dst + 32 * 1024 + c32[None, None, :], v2)
            tl.store(XP + dst + 48 * 1024 + c32[None, None, :], z8)
        else:
            tl.store(
                XP
                + ((bg.to(tl.int64) * 64 + k64[:, None]) * 32 + 0) * 32
                + c32[None, :],
                z64,
            )
            tl.store(
                XP
                + ((bg.to(tl.int64) * 64 + k64[:, None]) * 32 + 25) * 32
                + c32[None, :],
                z64,
            )


@triton.jit
def core5_k64_xh32_bm256_dot(XP, WP, Y_PAD, B: tl.constexpr, M_PAD: tl.constexpr):
    # Pure AI_CORE 3-dot K=64 XH=32 BM=256 with per-group preloaded weights.
    co = tl.arange(0, M_PAD)
    k64 = tl.arange(0, 64)
    p = tl.arange(0, 256)
    wbase = co[:, None] * 64 + k64[None, :]
    for g in tl.static_range(2):
        w0 = tl.load(WP + (g * 3 + 0) * (M_PAD * 64) + wbase)
        w1 = tl.load(WP + (g * 3 + 1) * (M_PAD * 64) + wbase)
        w2 = tl.load(WP + (g * 3 + 2) * (M_PAD * 64) + wbase)
        for job in range(tl.program_id(0), B * 3, tl.num_programs(0)):
            batch = job // 3
            row0 = 8 * (job % 3)
            bg = batch * 2 + g
            xptr = (
                XP
                + ((bg.to(tl.int64) * 64 + k64[:, None]) * 32 + row0) * 32
                + p[None, :]
            )
            acc = tl.zeros((M_PAD, 256), tl.float32)
            acc = tl.dot(w0, tl.load(xptr + 0 * 32), acc)
            acc = tl.dot(w1, tl.load(xptr + 1 * 32), acc)
            acc = tl.dot(w2, tl.load(xptr + 2 * 32), acc)
            yb = ((bg.to(tl.int64) * M_PAD + co[:, None]) * 24 + row0) * 32 + p[None, :]
            tl.store(Y_PAD + yb, acc)


@triton.jit
def core5_unpad_4ch_single_mask(Y_PAD, Y, B: tl.constexpr):
    # 4-channel batched unpad: Y_PAD(32, 16, 24, 32) -> Y(16, 24, 24, 24).
    c4 = tl.arange(0, 4)
    r = tl.arange(0, 32)
    c = tl.arange(0, 32)
    mr = (r < 24)[None, :, None]
    mrc = mr & (c < 24)[None, None, :]
    for job in range(tl.program_id(0), B * 2 * 3, tl.num_programs(0)):
        bg = job // 3
        cb = job % 3
        batch = bg // 2
        group = bg % 2
        ch = cb * 4 + c4[:, None, None]
        s = (bg.to(tl.int64) * 16 + ch) * 768 + r[None, :, None] * 32 + c[None, None, :]
        d = (
            (batch.to(tl.int64) * 24 + group.to(tl.int64) * 12 + ch) * 576
            + r[None, :, None] * 24
            + c[None, None, :]
        )
        val = tl.load(Y_PAD + s, mr, other=0)
        tl.store(Y + d, val, mrc)


# ---------------------------------------------------------------------------
# CANN Version Gate & Converged Plan Binders (Core1-Core5)
# ---------------------------------------------------------------------------


def _version_number(value):
    match = re.search(r"(\d+)\.(\d+)\.(\d+)", str(value))
    return tuple(map(int, match.groups())) if match else None


@lru_cache(maxsize=1)
def supports_converged_conv2d():
    """Check the CANN version used by the specialized Cube paths."""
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


def _evict_weight_cache(key):
    with _WEIGHT_CACHE_LOCK:
        _WEIGHT_CACHE.pop(key, None)


def _get_or_pack_weights(problem, weight, alloc_packed, vector_cores):
    # Safe packed-weight cache: keyed on (layout, device, dtype, id, data_ptr)
    # and validated against BOTH live weakref identity and PyTorch `_version` so
    # in-place mutations or allocator address reuse never produce stale weights.
    key = (
        problem.index,
        weight.device,
        weight.dtype,
        id(weight),
        weight.data_ptr(),
    )
    version = weight._version
    with _WEIGHT_CACHE_LOCK:
        entry = _WEIGHT_CACHE.get(key)
        if entry is not None:
            ref, cached_ver, cached_packed = entry
            if ref() is weight and cached_ver == version:
                _WEIGHT_CACHE.move_to_end(key)
                return cached_packed
            _WEIGHT_CACHE.pop(key, None)

    packed = alloc_packed()
    packer = CubeWeightPack(weight, packed, problem, vector_cores)
    packer(weight)
    try:
        ref = weakref.ref(weight, lambda _r, k=key: _evict_weight_cache(k))
    except TypeError:
        return packed
    with _WEIGHT_CACHE_LOCK:
        _WEIGHT_CACHE[key] = (ref, version, packed)
        _WEIGHT_CACHE.move_to_end(key)
        while len(_WEIGHT_CACHE) > _WEIGHT_CACHE_MAXSIZE:
            _WEIGHT_CACHE.popitem(last=False)
    return packed


@lru_cache(maxsize=16)
def _ascend_device_cores(device_index):
    props = triton.runtime.driver.active.utils.get_device_properties(device_index)
    return props.get("num_aicore"), props.get("num_vectorcore")


class _ConvergedConv2d:
    def __init__(self, problem, output, chunk):
        self.problem = problem
        self.algorithm = ALGORITHMS[problem.index]
        self.output = output
        self.chunk = chunk
        self.chunk_sizes = ()

    def __call__(self, input, weight):
        self.chunk.prepare(input)
        self.chunk.compute()
        if self.chunk.restore is not None:
            self.chunk.restore()
        return self.output


def _bind_core1(p, x, w, aic, aiv):
    xh, xw = 130, 130
    xp = x.new_empty((p.n, xh, xw, p.ci))
    output = x.new_empty(p.y_shape)
    is_fp32 = x.dtype == torch.float32
    prepare_kw = {"multibuffer": False} if is_fp32 else {}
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
        **prepare_kw,
    )
    if is_fp32:
        wp128, wp64 = _get_or_pack_weights(
            p,
            w,
            lambda: (w.new_empty((p.kh, p.co, 128)), w.new_empty((p.kh, p.co, 64))),
            aiv,
        )
        compute = _launch(
            core1_nhwc_wxt_k128_64_rows4_batch3_dot,
            aic,
            p.n * (p.ho // 4),
            xp,
            wp128,
            wp64,
            output,
            B=p.n,
            XH=xh,
            XW=xw,
            HO=p.ho,
            WO=p.wo,
            multibuffer=False,
        )
    else:
        packed = _get_or_pack_weights(
            p,
            w,
            lambda: w.new_empty((p.g, p.kh * p.kw, p.ng, p.cg)),
            aiv,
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
    return _ConvergedConv2d(p, output, _Chunk(prepare, compute))


def _bind_core2(p, x, w, aic, aiv):
    packed = _get_or_pack_weights(p, w, lambda: w.new_empty((p.kh, p.co, 64)), aiv)
    xp = x.new_empty((p.n, 64, 32, 32))
    ybuf = x.new_empty((p.n, 32, 32, 32))
    output = x.new_empty(p.y_shape)
    prepare = _prepare_stage(
        core2_pack_k64_flat1024,
        aiv,
        p.n * 2,
        xp,
        B=p.n,
        multibuffer=False,
    )
    # Unified across FP16/BF16/FP32: 208-job interleaved 2-slot Cube -> disjoint Y_SLOTS
    # + 1D tl.gather(axis=0) compaction.
    compute = _launch(
        core2_k64_bm256_2slot_interleave_slots_dot,
        aic,
        p.n * 2,
        xp,
        packed,
        ybuf,
        B=p.n,
        multibuffer=False,
    )
    restore = _launch(
        core2_unpad_slots_gather1d_1024,
        aiv,
        p.n * 32,
        ybuf,
        output,
        B=p.n,
        multibuffer=True,
    )
    return _ConvergedConv2d(p, output, _Chunk(prepare, compute, restore))


def _bind_core3(p, x, w, aic, aiv):
    is_fp32 = x.dtype == torch.float32
    wp0_k = p.cg if is_fp32 else 2 * p.cg
    wp0, wp1, wp2 = _get_or_pack_weights(
        p,
        w,
        lambda: (
            w.new_empty((p.kh, p.ng, wp0_k)),
            w.new_empty((p.kh, p.ng, 2 * p.cg)),
            w.new_empty((p.kh, p.ng, 2 * p.cg)),
        ),
        aiv,
    )
    bank6 = x.new_empty((p.n * 2 * 6 * 80 * p.cg + 1024,))
    output = x.new_empty(p.y_shape)
    prepare = _prepare_stage(
        core3_pack_3bank_18valid_2row_stateless,
        aiv,
        p.n * 9,
        bank6,
        B=p.n,
        multibuffer=True,
    )
    dot_kernel = (
        core3_3bank_b0_stride64_tail_n32_dot
        if is_fp32
        else core3_3bank_k64x3_wx_aic_dot
    )
    dot_tasks = 60 if is_fp32 else p.n
    compute = _launch(
        dot_kernel,
        aic,
        dot_tasks,
        bank6,
        wp0,
        wp1,
        wp2,
        output,
        B=p.n,
        multibuffer=False,
    )
    return _ConvergedConv2d(p, output, _Chunk(prepare, compute))


def _bind_core4(p, x, w, aic, aiv):
    xh, xw = 211, 216
    # Extra xw*cg tail guard keeps unused lanes 104..127 in-bounds without zero-fill.
    xp = x.new_empty(p.n * xh * xw * p.cg + xw * p.cg)
    output = x.new_empty(p.y_shape)
    if x.dtype == torch.float32:
        wp128, wp32 = _get_or_pack_weights(
            p,
            w,
            lambda: (w.new_empty((p.kh, p.co, 128)), w.new_empty((p.kh, p.co, 32))),
            aiv,
        )
        prepare = _prepare_stage(
            core4_pack_2rows_512_fp32,
            aiv,
            p.n * 105,
            xp,
            B=p.n,
            HI=p.h,
            WI=p.w,
            XH=xh,
            XW=xw,
            multibuffer=False,
        )
        compute = _launch(
            core4_fp32_cube_k128_32_batch3_dot,
            aic,
            p.n * (p.ho // 4),
            xp,
            wp128,
            wp32,
            output,
            B=p.n,
            XH=xh,
            XW=xw,
            HO=p.ho,
            WO=p.wo,
            multibuffer=False,
        )
    else:
        wp64, wp32 = _get_or_pack_weights(
            p,
            w,
            lambda: (
                w.new_empty((p.kh, 2, p.co, 64)),
                w.new_empty((p.kh, p.co, 32)),
            ),
            aiv,
        )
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
    return _ConvergedConv2d(p, output, _Chunk(prepare, compute))


def _bind_core5(p, x, w, aic, aiv):
    packed = _get_or_pack_weights(p, w, lambda: w.new_empty((p.g, p.kh, 16, 64)), aiv)
    xp = x.new_empty((p.n * p.g, 64, 32, 32))
    ypad = x.new_empty((p.n * p.g, 16, p.ho, 32))
    output = x.new_empty(p.y_shape)
    prepare = _prepare_stage(
        core5_pack_k64_xh32,
        aiv,
        p.n * p.g * 4,
        xp,
        B=p.n,
        G=p.g,
        multibuffer=True,
    )
    compute = _launch(
        core5_k64_xh32_bm256_dot,
        aic,
        p.n * 3,
        xp,
        packed,
        ypad,
        B=p.n,
        M_PAD=16,
        multibuffer=False,
    )
    restore = _launch(
        core5_unpad_4ch_single_mask,
        aiv,
        p.n * p.g * 3,
        ypad,
        output,
        B=p.n,
        multibuffer=True,
    )
    return _ConvergedConv2d(p, output, _Chunk(prepare, compute, restore))


_BINDERS = (_bind_core1, _bind_core2, _bind_core3, _bind_core4, _bind_core5)


def bind_converged(problem, input, weight, cube_cores, vector_cores):
    return _BINDERS[problem.index](problem, input, weight, cube_cores, vector_cores)


# N, Cin, H, W, Cout, KH, KW, stride, padding, groups
_WORKLOADS = (
    (32, 64, 128, 128, 32, 3, 3, 1, 1, 1),
    (104, 16, 32, 32, 32, 4, 4, 1, 0, 1),
    (64, 32, 18, 18, 32, 5, 5, 2, 1, 1),
    (64, 32, 210, 210, 64, 5, 5, 2, 1, 1),
    (16, 32, 24, 24, 24, 3, 3, 1, 1, 2),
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


def _prepare_conv2d(
    input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1
):
    if (
        bias is not None
        or isinstance(padding, str)
        or getattr(device, "vendor_name", None) != "ascend"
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
        aic, aiv = _ascend_device_cores(input.device.index)
        if not aic or not aiv:
            return None
        if not supports_converged_conv2d():
            return None
        return bind_converged(problem, input, weight, aic, aiv)


def conv2d(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
    plan = _prepare_conv2d(input, weight, bias, stride, padding, dilation, groups)
    if plan is None:
        return _generic_conv2d(input, weight, bias, stride, padding, dilation, groups)
    with torch_device_fn.device(input.device):
        return plan(input, weight)
