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

import logging
import os

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn

# Reuse the Kunlunxin XPU `grid_sample` kernel:
#   * constant-folded output/input dimensions + strides (`tl.constexpr`),
#   * `NEED_MASK` so an exactly divisible grid avoids the slow masked path,
#   * clamped-address + explicit `tl.where` zeroing for `padding_mode=zeros`
#     (the XPU masked-load `other=0.0` value is ignored by the backend).
# The ATen `grid_sampler_2d` mode codes differ from the shared kernel's codes:
#   ATen:  0 = bilinear, 1 = nearest, 2 = bicubic
#   shared: 0 = nearest,  1 = bilinear, 2 = bicubic
from .grid_sample import _grid_sample_2d_kunlunxin_kernel

logger = logging.getLogger(__name__)

_ATEN_TO_KERNEL_MODE = {
    0: 1,  # bilinear
    1: 0,  # nearest
    2: 2,  # bicubic
}

_BLOCK = 512

# Channel-reuse variant (bilinear / zeros / align_corners=False only).
# Each program owns a BLOCK_S spatial tile and loops over BLOCK_C channels,
# so the grid load and coordinate/index math are computed once per spatial
# lane and reused across the channel tile. This pays off only when the
# launch still fills the device (>= 64 programs) and the spatial tile is a
# full BLOCK_S (no short masked stores); otherwise the flat kernel below is
# faster, so the host dispatcher keeps it as the default path.
_CHAN_BLOCK_S = 512
_CHAN_MIN_PROGRAMS = 64
_CHAN_BC_CANDIDATES = (4, 3, 2)

# tle.raw LM-staging payload (bilinear / zeros / align_corners=False only).
# The Triton kernel lowers the 4 data-dependent input gathers to discrete GM
# reads (~6 GB/s on this part); the payload stages one input plane + one grid
# chunk in per-core LM via block DMA and gathers the taps from LM instead.
# Only shapes whose input plane + chunk fit the 8 KB (code+data) LM budget are
# routed here; everything else keeps the kernels above/below (dispatch, not
# fallback).  Object files are precompiled from grid_sample_2d_simd.xpu
# (f16/f32) and grid_sample_2d_raw.xpu (bf16, f32 big-LM).
_RAW_CLUSTERS = 12  # clusters on this part: 12 x 64 = 768 cores
_RAW_TOTAL_CORES = 768
_RAW_MIN_TASKS = 64

_RAW_OK = False
_tle = None
# Populated by the loop below; pre-declared so static analyzers see the names.
_GS2D_RAW_F16_C64 = None
_GS2D_RAW_F16_C128 = None
_GS2D_RAW_F32_C64 = None
_GS2D_RAW_F32_C128 = None
_GS2D_RAW_BF16_C64 = None
_GS2D_RAW_BF16_C128 = None
_GS2D_RAW_F32BIG_C64 = None

try:
    import triton.experimental.tle as _tle

    _RAW_OBJ_DIR = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "payload", "obj"
    )
    for _raw_gname, _raw_obj, _raw_sym in (
        ("_GS2D_RAW_F16_C64", "gs2d_f16simd_c64.o", "gs2d_lm_f16"),
        ("_GS2D_RAW_F16_C128", "gs2d_f16simd_c128.o", "gs2d_lm_f16"),
        ("_GS2D_RAW_F32_C64", "gs2d_f32simd_c64.o", "gs2d_lm_f32"),
        ("_GS2D_RAW_F32_C128", "gs2d_f32simd_c128.o", "gs2d_lm_f32"),
        ("_GS2D_RAW_BF16_C64", "gs2d_bf16_c64_u4.o", "gs2d_lm_bf16"),
        ("_GS2D_RAW_BF16_C128", "gs2d_bf16_c128_u4.o", "gs2d_lm_bf16"),
        ("_GS2D_RAW_F32BIG_C64", "gs2d_f32big_c64_u2.o", "gs2d_lm_f32"),
    ):
        _raw_ns = {"_tle": _tle, "_OBJ": os.path.join(_RAW_OBJ_DIR, _raw_obj)}
        exec(
            "@_tle.raw.dialect('xpu3', object=_OBJ, arch=3)\n"
            f"def {_raw_sym}(inp, grid, out, N, C, IH, IW, OH, OW):\n    ...\n",
            _raw_ns,
        )
        _raw_handle = _raw_ns[_raw_sym]
        # The XPU overlay tags payload handles with the bare "runtime" module;
        # the Triton jit global gate only whitelists triton.experimental.tle*.
        _raw_handle.__module__ = "triton.experimental.tle.raw.runtime"
        globals()[_raw_gname] = _raw_handle
    _RAW_OK = True
except Exception as _raw_err:  # pragma: no cover - keep backend importable
    logger.debug("GEMS_KUNLUNXIN GRID_SAMPLER_2D tle.raw unavailable: %r", _raw_err)
    _RAW_OK = False


@triton.jit(do_not_specialize=["N", "C", "IH", "IW", "OH", "OW"])
def _gs2d_raw_f16_c64(Inp, Grid, Out, N, C, IH, IW, OH, OW):
    _tle.raw.call(_GS2D_RAW_F16_C64, (Inp, Grid, Out, N, C, IH, IW, OH, OW))


@triton.jit(do_not_specialize=["N", "C", "IH", "IW", "OH", "OW"])
def _gs2d_raw_f16_c128(Inp, Grid, Out, N, C, IH, IW, OH, OW):
    _tle.raw.call(_GS2D_RAW_F16_C128, (Inp, Grid, Out, N, C, IH, IW, OH, OW))


@triton.jit(do_not_specialize=["N", "C", "IH", "IW", "OH", "OW"])
def _gs2d_raw_f32_c64(Inp, Grid, Out, N, C, IH, IW, OH, OW):
    _tle.raw.call(_GS2D_RAW_F32_C64, (Inp, Grid, Out, N, C, IH, IW, OH, OW))


@triton.jit(do_not_specialize=["N", "C", "IH", "IW", "OH", "OW"])
def _gs2d_raw_f32_c128(Inp, Grid, Out, N, C, IH, IW, OH, OW):
    _tle.raw.call(_GS2D_RAW_F32_C128, (Inp, Grid, Out, N, C, IH, IW, OH, OW))


@triton.jit(do_not_specialize=["N", "C", "IH", "IW", "OH", "OW"])
def _gs2d_raw_bf16_c64(Inp, Grid, Out, N, C, IH, IW, OH, OW):
    _tle.raw.call(_GS2D_RAW_BF16_C64, (Inp, Grid, Out, N, C, IH, IW, OH, OW))


@triton.jit(do_not_specialize=["N", "C", "IH", "IW", "OH", "OW"])
def _gs2d_raw_bf16_c128(Inp, Grid, Out, N, C, IH, IW, OH, OW):
    _tle.raw.call(_GS2D_RAW_BF16_C128, (Inp, Grid, Out, N, C, IH, IW, OH, OW))


@triton.jit(do_not_specialize=["N", "C", "IH", "IW", "OH", "OW"])
def _gs2d_raw_f32big_c64(Inp, Grid, Out, N, C, IH, IW, OH, OW):
    _tle.raw.call(_GS2D_RAW_F32BIG_C64, (Inp, Grid, Out, N, C, IH, IW, OH, OW))


# (chunk, max input-plane bytes, kernel) per dtype, in preference-agnostic order;
# the chunk is picked by wave balance below.
_RAW_CHOICES = {
    torch.float16: (
        (64, 2048, _gs2d_raw_f16_c64),
        (128, 2048, _gs2d_raw_f16_c128),
    ),
    torch.bfloat16: (
        (64, 2048, _gs2d_raw_bf16_c64),
        (128, 2048, _gs2d_raw_bf16_c128),
    ),
    torch.float32: (
        (64, 1024, _gs2d_raw_f32_c64),
        (128, 1024, _gs2d_raw_f32_c128),
        (64, 4096, _gs2d_raw_f32big_c64),
    ),
}


def _select_raw_config(
    n, c, ih, iw, oh, ow, input, grid, interpolation_mode, padding_mode, align_corners
):
    """Return the tle.raw launch kernel for shapes the LM-staging payload covers."""
    if not _RAW_OK:
        return None
    if interpolation_mode != 0 or padding_mode != 0 or align_corners:
        return None
    dtype = input.dtype
    choices = _RAW_CHOICES.get(dtype)
    if choices is None or grid.dtype != dtype:
        return None
    if not (input.is_contiguous() and grid.is_contiguous()):
        return None
    plane_bytes = ih * iw * input.element_size()
    if plane_bytes <= 0 or plane_bytes % 64 != 0:
        return None
    s_out = oh * ow
    best = None
    for chunk, in_max, kern in choices:
        if plane_bytes > in_max or s_out % chunk != 0:
            continue
        tasks = n * c * (s_out // chunk)
        if tasks < _RAW_MIN_TASKS:
            continue
        waves = (tasks + _RAW_TOTAL_CORES - 1) // _RAW_TOTAL_CORES
        cost = waves * chunk
        key = (cost, -chunk)  # tie -> larger chunk (fewer DMA chunks)
        if best is None or key < best[0]:
            best = (key, kern)
    return best[1] if best is not None else None


@triton.jit
def _grid_sample_2d_chan_kunlunxin_kernel(
    out_ptr,
    in_ptr,
    grid_ptr,
    C: tl.constexpr,
    S_OUT: tl.constexpr,
    H_IN: tl.constexpr,
    W_IN: tl.constexpr,
    H_OUT: tl.constexpr,
    W_OUT: tl.constexpr,
    IN_SN: tl.constexpr,
    IN_SC: tl.constexpr,
    IN_SH: tl.constexpr,
    IN_SW: tl.constexpr,
    GR_SN: tl.constexpr,
    GR_SH: tl.constexpr,
    GR_SW: tl.constexpr,
    GR_SC: tl.constexpr,
    S_TILES: tl.constexpr,
    C_TILES: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid = tl.program_id(0)
    ct = pid % C_TILES
    tmp = pid // C_TILES
    st = tmp % S_TILES
    n = tmp // S_TILES

    s_off = st * BLOCK_S + tl.arange(0, BLOCK_S)
    ow = s_off % W_OUT
    oh = s_off // W_OUT
    gbase = n * GR_SN + oh * GR_SH + ow * GR_SW
    gx = tl.load(grid_ptr + gbase).to(tl.float32)
    gy = tl.load(grid_ptr + gbase + GR_SC).to(tl.float32)
    nan_x = ~(tl.abs(gx) <= 3.4e38)
    nan_y = ~(tl.abs(gy) <= 3.4e38)
    nan_grid = nan_x | nan_y
    gx = tl.where(nan_x, -1.0, gx)
    gy = tl.where(nan_y, -1.0, gy)
    sx = ((gx + 1.0) * W_IN - 1.0) * 0.5
    sy = ((gy + 1.0) * H_IN - 1.0) * 0.5
    x0 = tl.floor(sx).to(tl.int32)
    y0 = tl.floor(sy).to(tl.int32)
    x1 = x0 + 1
    y1 = y0 + 1
    wx = sx - x0.to(tl.float32)
    wy = sy - y0.to(tl.float32)
    ok = ~nan_grid
    v00 = ok & (x0 >= 0) & (x0 < W_IN) & (y0 >= 0) & (y0 < H_IN)
    v01 = ok & (x1 >= 0) & (x1 < W_IN) & (y0 >= 0) & (y0 < H_IN)
    v10 = ok & (x0 >= 0) & (x0 < W_IN) & (y1 >= 0) & (y1 < H_IN)
    v11 = ok & (x1 >= 0) & (x1 < W_IN) & (y1 >= 0) & (y1 < H_IN)
    x0s = tl.maximum(0, tl.minimum(x0, W_IN - 1))
    x1s = tl.maximum(0, tl.minimum(x1, W_IN - 1))
    y0s = tl.maximum(0, tl.minimum(y0, H_IN - 1))
    y1s = tl.maximum(0, tl.minimum(y1, H_IN - 1))
    a00 = y0s * IN_SH + x0s * IN_SW
    a01 = y0s * IN_SH + x1s * IN_SW
    a10 = y1s * IN_SH + x0s * IN_SW
    a11 = y1s * IN_SH + x1s * IN_SW
    w00 = (1.0 - wx) * (1.0 - wy)
    w01 = wx * (1.0 - wy)
    w10 = (1.0 - wx) * wy
    w11 = wx * wy
    n_base = n * IN_SN
    c0 = ct * BLOCK_C
    o_base = (n * C + c0) * S_OUT + s_off
    for k in range(BLOCK_C):
        ibase = n_base + (c0 + k) * IN_SC
        t00 = tl.load(in_ptr + ibase + a00).to(tl.float32)
        t01 = tl.load(in_ptr + ibase + a01).to(tl.float32)
        t10 = tl.load(in_ptr + ibase + a10).to(tl.float32)
        t11 = tl.load(in_ptr + ibase + a11).to(tl.float32)
        t00 = tl.where(v00, t00, 0.0)
        t01 = tl.where(v01, t01, 0.0)
        t10 = tl.where(v10, t10, 0.0)
        t11 = tl.where(v11, t11, 0.0)
        val = t00 * w00 + t01 * w01 + t10 * w10 + t11 * w11
        tl.store(out_ptr + o_base + k * S_OUT, val)


def _select_chan_config(
    n, c, oh, ow, input, grid, interpolation_mode, padding_mode, align_corners
):
    """Return (BLOCK_C, S_TILES, C_TILES, programs) for the channel-reuse kernel."""
    if interpolation_mode != 0 or padding_mode != 0 or align_corners:
        return None
    if not input.is_contiguous() or not grid.is_contiguous():
        return None
    s_out = oh * ow
    if s_out % _CHAN_BLOCK_S != 0:
        return None
    s_tiles = s_out // _CHAN_BLOCK_S
    for block_c in _CHAN_BC_CANDIDATES:
        if block_c > c or c % block_c != 0:
            continue
        c_tiles = c // block_c
        programs = n * s_tiles * c_tiles
        if programs >= _CHAN_MIN_PROGRAMS:
            return block_c, s_tiles, c_tiles, programs
    return None


@triton.jit
def _grid_sample_2d_clamped_kunlunxin_kernel(
    out_ptr,
    in_ptr,
    grid_ptr,
    total,
    C: tl.constexpr,
    H_IN: tl.constexpr,
    W_IN: tl.constexpr,
    H_OUT: tl.constexpr,
    W_OUT: tl.constexpr,
    IN_SN: tl.constexpr,
    IN_SC: tl.constexpr,
    IN_SH: tl.constexpr,
    IN_SW: tl.constexpr,
    GR_SN: tl.constexpr,
    GR_SH: tl.constexpr,
    GR_SW: tl.constexpr,
    GR_SC: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Bilinear/zeros/align_corners=False variant for totals that need a mask.

    The masked flat kernel lowers the grid/input loads to the slow
    masked-memory path even though every tap address is already clamped into
    bounds.  Clamping the flat output offset to ``total - 1`` turns all loads
    into plain loads and leaves a single masked store for the tail block.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    offs_c = tl.minimum(offs, total - 1)
    out_x = offs_c % W_OUT
    quotient = offs_c // W_OUT
    out_y = quotient % H_OUT
    quotient = quotient // H_OUT
    channel = quotient % C
    batch = quotient // C
    grid_base = batch * GR_SN + out_y * GR_SH + out_x * GR_SW
    grid_x = tl.load(grid_ptr + grid_base).to(tl.float32)
    grid_y = tl.load(grid_ptr + grid_base + GR_SC).to(tl.float32)
    nan_x = ~(tl.abs(grid_x) <= 3.4e38)
    nan_y = ~(tl.abs(grid_y) <= 3.4e38)
    nan_grid = nan_x | nan_y
    grid_x = tl.where(nan_x, -1.0, grid_x)
    grid_y = tl.where(nan_y, -1.0, grid_y)
    source_x = ((grid_x + 1.0) * W_IN - 1.0) * 0.5
    source_y = ((grid_y + 1.0) * H_IN - 1.0) * 0.5
    x0 = tl.floor(source_x).to(tl.int32)
    y0 = tl.floor(source_y).to(tl.int32)
    x1 = x0 + 1
    y1 = y0 + 1
    wx = source_x - x0.to(tl.float32)
    wy = source_y - y0.to(tl.float32)
    ok = ~nan_grid
    v00 = ok & (x0 >= 0) & (x0 < W_IN) & (y0 >= 0) & (y0 < H_IN)
    v01 = ok & (x1 >= 0) & (x1 < W_IN) & (y0 >= 0) & (y0 < H_IN)
    v10 = ok & (x0 >= 0) & (x0 < W_IN) & (y1 >= 0) & (y1 < H_IN)
    v11 = ok & (x1 >= 0) & (x1 < W_IN) & (y1 >= 0) & (y1 < H_IN)
    x0_safe = tl.maximum(0, tl.minimum(x0, W_IN - 1))
    x1_safe = tl.maximum(0, tl.minimum(x1, W_IN - 1))
    y0_safe = tl.maximum(0, tl.minimum(y0, H_IN - 1))
    y1_safe = tl.maximum(0, tl.minimum(y1, H_IN - 1))
    input_base = batch * IN_SN + channel * IN_SC
    v00_t = tl.load(in_ptr + input_base + y0_safe * IN_SH + x0_safe * IN_SW)
    v01_t = tl.load(in_ptr + input_base + y0_safe * IN_SH + x1_safe * IN_SW)
    v10_t = tl.load(in_ptr + input_base + y1_safe * IN_SH + x0_safe * IN_SW)
    v11_t = tl.load(in_ptr + input_base + y1_safe * IN_SH + x1_safe * IN_SW)
    v00_t = tl.where(v00, v00_t.to(tl.float32), 0.0)
    v01_t = tl.where(v01, v01_t.to(tl.float32), 0.0)
    v10_t = tl.where(v10, v10_t.to(tl.float32), 0.0)
    v11_t = tl.where(v11, v11_t.to(tl.float32), 0.0)
    value = (
        v00_t * (1.0 - wx) * (1.0 - wy)
        + v01_t * wx * (1.0 - wy)
        + v10_t * (1.0 - wx) * wy
        + v11_t * wx * wy
    )
    tl.store(out_ptr + offs, value, mask=offs < total)


def grid_sampler_2d(
    input: torch.Tensor,
    grid: torch.Tensor,
    interpolation_mode: int = 0,
    padding_mode: int = 0,
    align_corners: bool = False,
):
    """Performs grid sampling of the input tensor using the given grid.

    Uses bilinear, nearest, or bicubic interpolation with zeros, border, or
    reflection padding.

    Args:
        input: 4D tensor of shape (N, C, IH, IW).
        grid: 4D tensor of shape (N, OH, OW, 2) with normalized coords.
        interpolation_mode: 0=Bilinear, 1=Nearest, 2=Bicubic.
        padding_mode: 0=Zeros, 1=Border, 2=Reflection.
        align_corners: If True, corner pixels are aligned.
    """
    logger.debug("GEMS_KUNLUNXIN GRID_SAMPLER_2D")

    assert input.ndim == 4, "Input must be 4D"
    assert grid.ndim == 4, "Grid must be 4D"
    assert grid.shape[-1] == 2, "Grid must have last dimension of size 2"

    N, C, IH, IW = input.shape
    OH, OW = grid.shape[1:3]

    assert grid.shape[0] == N, "Batch size mismatch"

    output = torch.empty((N, C, OH, OW), dtype=input.dtype, device=input.device)
    total = output.numel()
    if total == 0:
        return output

    # The kernel walks every dimension with explicit strides, so input/grid do
    # not need to be materialized as contiguous copies.
    raw_kern = _select_raw_config(
        N,
        C,
        IH,
        IW,
        OH,
        OW,
        input,
        grid,
        interpolation_mode,
        padding_mode,
        align_corners,
    )
    chan_cfg = _select_chan_config(
        N,
        C,
        OH,
        OW,
        input,
        grid,
        interpolation_mode,
        padding_mode,
        align_corners,
    )
    with torch_device_fn.device(input.device):
        if raw_kern is not None:
            if input.dtype == torch.float32:
                inp_arg, grid_arg, out_arg = input, grid, output
            else:
                inp_arg = input.view(torch.int16)
                grid_arg = grid.view(torch.int16)
                out_arg = output.view(torch.int16)
            try:
                raw_kern[(_RAW_CLUSTERS,)](
                    inp_arg, grid_arg, out_arg, N, C, IH, IW, OH, OW
                )
                return output
            except Exception as exc:  # pragma: no cover - defer to Triton kernels
                logger.debug(
                    "GEMS_KUNLUNXIN GRID_SAMPLER_2D tle.raw launch deferred: %r", exc
                )
        use_clamped = (
            interpolation_mode == 0
            and padding_mode == 0
            and not align_corners
            and total % _BLOCK != 0
        )
        if chan_cfg is not None:
            block_c, s_tiles, c_tiles, programs = chan_cfg
            _grid_sample_2d_chan_kunlunxin_kernel[(programs,)](
                output,
                input,
                grid,
                C=C,
                S_OUT=OH * OW,
                H_IN=IH,
                W_IN=IW,
                H_OUT=OH,
                W_OUT=OW,
                IN_SN=input.stride(0),
                IN_SC=input.stride(1),
                IN_SH=input.stride(2),
                IN_SW=input.stride(3),
                GR_SN=grid.stride(0),
                GR_SH=grid.stride(1),
                GR_SW=grid.stride(2),
                GR_SC=grid.stride(3),
                S_TILES=s_tiles,
                C_TILES=c_tiles,
                BLOCK_S=_CHAN_BLOCK_S,
                BLOCK_C=block_c,
                num_warps=4,
                num_stages=1,
                isCloseVectorization=True,
                buffer_size_limit=2048,
                unroll_num=8,
            )
        elif use_clamped:
            _grid_sample_2d_clamped_kunlunxin_kernel[(triton.cdiv(total, _BLOCK),)](
                output,
                input,
                grid,
                total,
                C=C,
                H_IN=IH,
                W_IN=IW,
                H_OUT=OH,
                W_OUT=OW,
                IN_SN=input.stride(0),
                IN_SC=input.stride(1),
                IN_SH=input.stride(2),
                IN_SW=input.stride(3),
                GR_SN=grid.stride(0),
                GR_SH=grid.stride(1),
                GR_SW=grid.stride(2),
                GR_SC=grid.stride(3),
                BLOCK=_BLOCK,
                num_warps=4,
                num_stages=1,
                isCloseVectorization=True,
                buffer_size_limit=2048,
                unroll_num=8,
            )
        else:
            _grid_sample_2d_kunlunxin_kernel[(triton.cdiv(total, _BLOCK),)](
                output,
                input,
                grid,
                total,
                C=C,
                H_IN=IH,
                W_IN=IW,
                H_OUT=OH,
                W_OUT=OW,
                IN_STRIDE_N=input.stride(0),
                IN_STRIDE_C=input.stride(1),
                IN_STRIDE_H=input.stride(2),
                IN_STRIDE_W=input.stride(3),
                GRID_STRIDE_N=grid.stride(0),
                GRID_STRIDE_H=grid.stride(1),
                GRID_STRIDE_W=grid.stride(2),
                GRID_STRIDE_C=grid.stride(3),
                MODE=_ATEN_TO_KERNEL_MODE[interpolation_mode],
                PADDING=padding_mode,
                ALIGN_CORNERS=align_corners,
                BLOCK=_BLOCK,
                NEED_MASK=(total % _BLOCK != 0),
                num_warps=4,
                num_stages=1,
                isCloseVectorization=True,
                buffer_size_limit=2048,
                unroll_num=8,
            )

    return output
