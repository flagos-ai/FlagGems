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

"""Kunlunxin(XPU) specialization of ``aten::fft_ifftshift``.

``ifftshift`` rolls every selected dimension by ``floor(size / 2)``.  The
generic implementation re-derives a multi-dimensional linear index for every
output element in order to gather the source, which on XPU lands on the
per-element path (measured ~0.0001x against the vendor kernel).

For the common ``dim == [-1]`` case the permutation is two *row-block* moves:
``out[:, :n-h] = x[:, h:]`` and ``out[:, n-h:] = x[:, :h]`` with
``h = n // 2``.  Both are contiguous runs inside a row with an independent row
stride -- exactly the shape of the DMA engine, so one launch moves them as 2D
DMA tiles (one tile per program, so the SRAM buffer is never reused).  The
``tle_copy`` row transfer is the fallback, and the gather kernel handles every
other ``dim`` selection (accuracy path only).
"""

import logging

import torch
import triton
import triton.language as tl
from triton.runtime import driver

from flag_gems.runtime import torch_device_fn

from ..utils.tle_copy import tle_copy, tle_dma_available

try:
    import triton.experimental.tle.language as tle

    _HAS_TLE_DSA = hasattr(tle, "dsa") and hasattr(tle.dsa, "alloc")
except ImportError:
    tle = None
    _HAS_TLE_DSA = False

logger = logging.getLogger(__name__)

_MAX_DIMS = 4
_BLOCK = 4096

# A row of a last-dim shift is a contiguous run inside a row, so the move is one
# 2D DMA per tile. Both tile extents stay at least 64 wide: `tl.arange`
# silently widens a narrower extent, which would break the `sizes`-bounded
# transfer. The rest of the budget bounds the per-program SRAM tile.
_TILE_BYTES = 128 * 1024
_DMA_PLANS = {}

_MOVE_DTYPE = {1: torch.int8, 2: torch.int16, 4: torch.float32}
_MOVE_TL = {1: tl.int8, 2: tl.int16, 4: tl.float32}


@triton.jit(do_not_specialize=["src_ptr", "dst_ptr", "rows", "n", "shift", "upper"])
def _roll_last_dma_kernel(
    src_ptr,
    dst_ptr,
    rows,
    n,
    shift,
    upper,
    ROWS: tl.constexpr,
    COLS: tl.constexpr,
    DT: tl.constexpr,
):
    """One launch for a whole last-dim rotation.

    A rotation is two contiguous runs per row. Each program moves exactly one
    (row block, column block, run) tile with one 2D DMA in and one out: the
    single SRAM buffer is never reused inside a program (two dependent pairs
    through the same buffer came back wrong without an explicit pipe wait).
    """
    row0 = tl.program_id(0) * ROWS
    col0 = tl.program_id(1) * COLS
    seg = tl.program_id(2)
    r = row0 + tl.arange(0, ROWS)
    c = col0 + tl.arange(0, COLS)
    row_tail = tl.minimum(rows - row0, ROWS)
    # seg 0 moves dst[:, :upper] = src[:, shift:], seg 1 the other run.
    limit = tl.where(seg == 0, upper, shift)
    soff = tl.where(seg == 0, shift, 0)
    doff = tl.where(seg == 0, 0, upper)
    col_tail = tl.minimum(limit - col0, COLS)

    buf = tle.dsa.alloc([ROWS, COLS], DT, tle.dsa.UNI_SRAM)
    if col_tail > 0:
        src = src_ptr + r[:, None] * n + soff + c[None, :]
        tle.dsa.copy(src, buf, sizes=[row_tail, col_tail])
        dst = dst_ptr + r[:, None] * n + doff + c[None, :]
        tle.dsa.copy(buf, dst, sizes=[row_tail, col_tail])


def _npo2(v):
    v = int(v)
    if v <= 1:
        return 1
    return 1 << (v - 1).bit_length()


def _pick_tile(rows, cols, esize):
    # Both extents are >= 64 (`tl.arange` would silently widen a narrower one),
    # so cap the column extent first to keep the SRAM tile at _TILE_BYTES.
    cols_cap = max(_TILE_BYTES // (64 * esize), 64)
    cols_b = max(min(_npo2(cols), max(8192 // esize, 64)), 64)
    cols_b = min(cols_b, cols_cap)
    rows_b = max(min(_npo2(rows), _npo2(max(_TILE_BYTES // (cols_b * esize), 1))), 64)
    return rows_b, cols_b


def _roll_last_dma(x, out, n, shift):
    """out[..., i] = x[..., (i + shift) % n] on the tle DMA row path.

    Returns False when the DMA path cannot express the move, so the caller can
    fall back to the pointwise kernel.
    """
    count = x.numel() // n
    if count == 0:
        return True
    if not _HAS_TLE_DSA:
        return False
    esize = x.element_size()
    move = _MOVE_DTYPE.get(esize)
    if move is None:
        return False
    view = x if x.dtype == move else x.view(move)
    dview = out if out.dtype == move else out.view(move)
    dev = x.device.index
    upper = n - shift
    rows_b, cols_b = _pick_tile(count, max(upper, shift), esize)
    ncb = max((max(upper, shift) + cols_b - 1) // cols_b, 1)
    grid = ((count + rows_b - 1) // rows_b, ncb, 2)
    key = (dev, view.dtype, rows_b, cols_b, grid)
    launch = _DMA_PLANS.get(key)
    args = (
        view.data_ptr(),
        dview.data_ptr(),
        count,
        n,
        shift,
        upper,
    )
    if launch is None:
        with torch_device_fn.device(x.device):
            kernel = _roll_last_dma_kernel[grid](
                view,
                dview,
                count,
                n,
                shift,
                upper,
                ROWS=rows_b,
                COLS=cols_b,
                DT=_MOVE_TL[esize],
                is_sdnn=True,
                num_stages=2,
            )
        launch = driver.active.make_flat_launcher(kernel, grid)
        _DMA_PLANS[key] = launch
        return True
    launch(driver.active.get_current_stream(dev), *args)
    return True


@triton.jit
def _roll_last_kernel(
    in_ptr,
    out_ptr,
    N,
    COUNT,
    SRC_OFF,
    DST_OFF,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    chunk = tl.program_id(1)
    cols = chunk * BLOCK + tl.arange(0, BLOCK)
    mask = cols < COUNT
    base = row.to(tl.int64) * N
    v = tl.load(in_ptr + base + SRC_OFF + cols, mask=mask)
    tl.store(out_ptr + base + DST_OFF + cols, v, mask=mask)


@triton.jit
def _ifftshift_gather_kernel(
    in_ptr,
    out_ptr,
    n_elements,
    s0,
    s1,
    s2,
    s3,
    st0,
    st1,
    st2,
    st3,
    sh0,
    sh1,
    sh2,
    sh3,
    NDIMS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Dimensions are passed from the last to the first (stride-major order of a
    # row-major linear index).
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    rem = offs.to(tl.int64)
    src = tl.zeros([BLOCK], dtype=tl.int64)
    if NDIMS > 0:
        idx = rem % s0
        rem = rem // s0
        idx = idx + sh0
        idx = idx - s0 * (idx >= s0)
        src += idx * st0
    if NDIMS > 1:
        idx = rem % s1
        rem = rem // s1
        idx = idx + sh1
        idx = idx - s1 * (idx >= s1)
        src += idx * st1
    if NDIMS > 2:
        idx = rem % s2
        rem = rem // s2
        idx = idx + sh2
        idx = idx - s2 * (idx >= s2)
        src += idx * st2
    if NDIMS > 3:
        idx = rem % s3
        rem = rem // s3
        idx = idx + sh3
        idx = idx - s3 * (idx >= s3)
        src += idx * st3
    val = tl.load(in_ptr + src, mask=mask, other=0)
    tl.store(out_ptr + offs, val, mask=mask)


def _roll_last(x, out, shift):
    """out[..., i] = x[..., (i + shift) % n] as two row-block DMA moves."""
    n = x.shape[-1]
    count = x.numel() // n
    if count == 0:
        return
    upper = n - shift
    if tle_dma_available():
        if shift == 0:
            if tle_copy(x, out):
                return
        elif _roll_last_dma(x, out, n, shift):
            return
        ok = True
        if upper > 0:
            ok = tle_copy(x.narrow(-1, shift, upper), out.narrow(-1, 0, upper))
        if ok and shift > 0:
            ok = tle_copy(x.narrow(-1, 0, shift), out.narrow(-1, upper, shift))
        if ok:
            return

    if upper > 0:
        with torch_device_fn.device(x.device):
            _roll_last_kernel[(count, triton.cdiv(upper, _BLOCK))](
                x, out, n, upper, shift, 0, BLOCK=_BLOCK, num_warps=8
            )
    if shift > 0:
        with torch_device_fn.device(x.device):
            _roll_last_kernel[(count, triton.cdiv(shift, _BLOCK))](
                x, out, n, shift, 0, upper, BLOCK=_BLOCK, num_warps=8
            )


def fft_ifftshift(self, dim=None):
    logger.debug("GEMS_KUNLUNXIN FFT_IFFTSHIFT")

    x = self
    if dim is None:
        dims_list = list(range(x.ndim))
    else:
        if isinstance(dim, int):
            dims_list = [dim]
        else:
            dims_list = list(dim)
        dims_list = [(d + x.ndim) % x.ndim for d in dims_list]
        seen = set()
        tmp = []
        for d in dims_list:
            if d not in seen:
                tmp.append(d)
                seen.add(d)
        dims_list = tmp

    if x.ndim == 0 or x.numel() == 0:
        return x.clone()

    x = x.contiguous()
    out = torch.empty_like(x)

    if dims_list == [x.ndim - 1] and x.shape[-1] > 1:
        _roll_last(x, out, x.shape[-1] // 2)
        return out

    ndim = x.ndim
    if ndim > _MAX_DIMS:
        raise RuntimeError(
            f"fft_ifftshift: unsupported tensor rank {ndim} (max {_MAX_DIMS})"
        )

    n_elements = x.numel()
    shape = x.shape
    strides = x.stride()
    sizes = [1] * _MAX_DIMS
    sts = [0] * _MAX_DIMS
    adds = [0] * _MAX_DIMS
    shifted = set(dims_list)
    for d in range(ndim):
        k = ndim - 1 - d
        sizes[d] = shape[k]
        sts[d] = strides[k]
        if k in shifted:
            adds[d] = shape[k] // 2

    grid = (triton.cdiv(n_elements, _BLOCK),)
    with torch_device_fn.device(x.device):
        _ifftshift_gather_kernel[grid](
            x,
            out,
            n_elements,
            sizes[0],
            sizes[1],
            sizes[2],
            sizes[3],
            sts[0],
            sts[1],
            sts[2],
            sts[3],
            adds[0],
            adds[1],
            adds[2],
            adds[3],
            NDIMS=ndim,
            BLOCK=_BLOCK,
            num_warps=8,
        )
    return out
