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

from flag_gems.utils import libentry

from ..utils.tle_copy import tle_dma_available

try:
    # `tle.dsa` is the 2D row-DMA surface the cluster xpu3 build exposes; the
    # row copy below is the only way a roll gets contiguous GM traffic (a flat
    # Triton load of the rolled offsets lowers to a discrete gather, ~10x off).
    import triton.experimental.tle.language as tle

    _HAS_TLE_DSA = hasattr(tle, "dsa") and all(
        hasattr(tle.dsa, attr) for attr in ("UNI_SRAM", "alloc", "copy")
    )
except ImportError:  # triton without the XPU tile-language extension
    tle = None
    _HAS_TLE_DSA = False

logger = logging.getLogger(__name__)

_DSA_BUF = {
    1: tl.int8,
    2: tl.int16,
    4: tl.float32,
}
_DSA_MOVE = {
    1: torch.int8,
    2: torch.int16,
    4: torch.float32,
}


@libentry()
@triton.jit
def _fft_ifftshift_scalar_copy(X, Y):
    tl.store(Y, tl.load(X))


@libentry()
@triton.jit
def _fft_ifftshift_permute(
    X,
    Y,
    N: tl.constexpr,
    SHAPE: tl.constexpr,
    STRIDES: tl.constexpr,
    ADDS: tl.constexpr,
    BLOCK: tl.constexpr,
    WIDE_OFFSETS: tl.constexpr,
):
    pid = tl.program_id(0)
    if WIDE_OFFSETS:
        pid = pid.to(tl.int64)
    off = pid * BLOCK + tl.arange(0, BLOCK)
    if N % BLOCK:
        task = tl.minimum(off, N - 1)
    else:
        task = off
    if WIDE_OFFSETS:
        task = task.to(tl.int64)
    src = tl.full((BLOCK,), 0, tl.int64 if WIDE_OFFSETS else tl.int32)
    for d in tl.static_range(len(SHAPE) - 1, -1, -1):
        idx = task % SHAPE[d]
        task = task // SHAPE[d]
        if ADDS[d]:
            idx = idx + ADDS[d]
            idx = tl.where(idx >= SHAPE[d], idx - SHAPE[d], idx)
        src = src + idx * STRIDES[d]
    value = tl.load(X + src)
    if N % BLOCK:
        tl.store(Y + off, value, off < N)
    else:
        tl.store(Y + off, value)


@triton.jit(
    # None of these change the code, only the data it moves or the extent it
    # clamps to; specializing on them would compile one kernel per alignment
    # class of the freshly allocated output pointer.
    do_not_specialize=["X", "Y", "rows", "L", "R"]
)
def _fft_ifftshift_roll_dsa(
    X,
    Y,
    rows,
    L,
    R,
    ROWS: tl.constexpr,
    COLS: tl.constexpr,
    DTYPE: tl.constexpr,
):
    """Roll each row of length `L` left by `R`, 2D row DMA through uni_sram.

    One launch moves both halves of the rotation (`[R, L) -> [0, L-R)` and
    `[0, R) -> [L-R, L)`); each half is one 2D DMA in and one out, so the
    engine sees unit-stride rows instead of a per-element gather. `sizes`
    carries the tail extents (a masked pointer load would hide them from the
    DMA rewrite).
    """
    row0 = tl.program_id(0) * ROWS
    col0 = tl.program_id(1) * COLS
    r = row0 + tl.arange(0, ROWS)
    c = col0 + tl.arange(0, COLS)
    row_tail = tl.minimum(rows - row0, ROWS)
    la = L - R
    buf = tle.dsa.alloc([ROWS, COLS], DTYPE, tle.dsa.UNI_SRAM)
    if col0 < la:
        la_tail = tl.minimum(la - col0, COLS)
        src_a = X + r[:, None] * L + R + c[None, :]
        tle.dsa.copy(src_a, buf, sizes=[row_tail, la_tail])
        dst_a = Y + r[:, None] * L + c[None, :]
        tle.dsa.copy(buf, dst_a, sizes=[row_tail, la_tail])
    if col0 < R:
        lb_tail = tl.minimum(R - col0, COLS)
        src_b = X + r[:, None] * L + c[None, :]
        tle.dsa.copy(src_b, buf, sizes=[row_tail, lb_tail])
        dst_b = Y + r[:, None] * L + la + c[None, :]
        tle.dsa.copy(buf, dst_b, sizes=[row_tail, lb_tail])


_DSA_AVAILABLE = None


def _dsa_available():
    global _DSA_AVAILABLE
    if _DSA_AVAILABLE is None:
        _DSA_AVAILABLE = _HAS_TLE_DSA and tle_dma_available()
    return _DSA_AVAILABLE


def _fft_ifftshift_roll(self, out, d, add):
    """Run the single-shifted-dim contiguous fast path; False if not eligible."""
    if not _dsa_available() or not self.is_contiguous():
        return False
    shape = tuple(self.shape)
    inner = 1
    for size in shape[d + 1 :]:
        inner *= size
    L_elems = shape[d] * inner
    R_elems = add * inner
    n = self.numel()
    rows = n // L_elems
    es = self.element_size()
    if es <= 4:
        mv = _DSA_MOVE.get(es)
        if mv is None:
            return False
        dtype = _DSA_BUF[es]
        width = es
    else:
        # 8/16-byte elements have no DMA move width: move each as float32
        # lanes (the last extent grows by es // 4, strides follow).
        if es % 4:
            return False
        mv = torch.float32
        dtype = tl.float32
        width = 4
    L = L_elems * es // width
    R = R_elems * es // width
    if R <= 0 or R >= L or rows * L >= 2**31 - 1:
        return False
    src = self if self.dtype == mv else self.view(mv)
    dst = out if out.dtype == mv else out.view(mv)
    # One 2D DMA row is one descriptor (~90ns each), so cap the row width at
    # the engine's 4KB row budget and the tile at 32KB, and let the grid cover
    # the rest; `next_power_of_2` keeps the tile extents static.
    seg = max(L - R, R)
    cols = min(triton.next_power_of_2(seg), max(4096 // width, 1))
    rows_cap = min(64, max(32768 // (cols * width), 1))
    block_rows = min(triton.next_power_of_2(rows), rows_cap)
    grid = (
        triton.cdiv(rows, block_rows),
        triton.cdiv(seg, cols),
    )
    _fft_ifftshift_roll_dsa[grid](
        src,
        dst,
        rows,
        L,
        R,
        block_rows,
        cols,
        dtype,
        is_sdnn=True,
        num_stages=2,
    )
    return True


def fft_ifftshift(self, dim=None):
    logger.debug("GEMS_KUNLUNXIN FFT_IFFTSHIFT")
    shape = tuple(self.shape)
    ndim = len(shape)
    dims = range(ndim) if dim is None else (dim,) if isinstance(dim, int) else dim
    adds = [0] * ndim
    for d in dims:
        if d < -ndim or d >= ndim:
            raise IndexError(
                f"Dimension out of range (got {d} for tensor of rank {ndim})"
            )
        d %= ndim
        if shape[d]:
            adds[d] = (adds[d] + shape[d] // 2) % shape[d]

    out = torch.empty(shape, dtype=self.dtype, device=self.device)
    n = self.numel()
    if n == 0:
        return out
    active_d = -1
    active_add = 0
    n_active = 0
    for d, a in enumerate(adds):
        if a:
            n_active += 1
            active_d = d
            active_add = a
    if n_active == 1 and _fft_ifftshift_roll(self, out, active_d, active_add):
        return out
    strides = tuple(self.stride())
    element_size = self.element_size()
    # Move storage units unchanged, including complex and NaN payloads.
    storage_type = {1: tl.int8, 2: tl.int16, 4: tl.int32, 8: tl.int64}.get(
        element_size, tl.int64
    )
    if element_size == 16:
        shape = (*shape, 2)
        strides = (*tuple(s * 2 for s in strides), 1)
        adds.append(0)
        n *= 2
    src = triton.reinterpret(self, storage_type)
    dst = triton.reinterpret(out, storage_type)
    if n == 1:
        _fft_ifftshift_scalar_copy[(1,)](src, dst)
    else:
        # Large tiles can be mis-vectorized across short wrap intervals by
        # this backend. Bound them by the contiguous run, not by total size.
        suffix = 1
        shortest_run = n
        for size, add in zip(reversed(shape), reversed(adds)):
            if add:
                shortest_run = min(shortest_run, min(add, size - add) * suffix)
            suffix *= size
        tile_limit = 16384
        if shortest_run < 256:
            tile_limit = min(tile_limit, 1 << ((32 * shortest_run).bit_length() - 1))
        if not self.is_contiguous():
            tile_limit = min(tile_limit, 4096)
        block = min(triton.next_power_of_2(n), tile_limit)
        span = sum((size - 1) * abs(stride) for size, stride in zip(shape, strides))
        _fft_ifftshift_permute[((n + block - 1) // block,)](
            src,
            dst,
            n,
            shape,
            strides,
            tuple(adds),
            block,
            max(n, span) > 2147483647,
            num_warps=4,
        )
    return out
