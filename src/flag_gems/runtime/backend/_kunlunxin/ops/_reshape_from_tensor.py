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

"""Kunlunxin/XPU override of ``aten::_reshape_from_tensor``.

The generic implementation serves a materialising transposed rank-2 collapse
with a register-tile transpose (``tl.trans``).  That operation cannot be lowered
on TritonXPU (``ConvertTritonToTritonXPU`` aborts for any cross-lane layout
change), so the generic fallback has to read one side strided.

This override routes the common transposed layout through the same SDNN engine
the copy operator uses: ``tle.dsa`` loads the tile with a 2-D DMA, transposes
it on chip inside the uni_sram buffer (the SDNN path has its own transpose
lowering) and stores it back with a second 2-D DMA.  The source's contiguous
extent is small (the generic tile path is limited to <= 16 rows), so the tile
is non-square ``[BC, BR]``: BR covers the contiguous extent whole and BC is the
destination-contiguous block.  Everything else (views, lazy conj/neg bits,
complex, other ranks/layouts) keeps the generic implementation.
"""

import importlib
import logging

import torch
import triton
import triton.language as tl
from triton.runtime import driver

from flag_gems.runtime import torch_device_fn

from ..utils.tle_copy import tle_dma_available

# ``flag_gems.ops`` shadows the submodule with the imported op function, so
# resolve the module explicitly.
_generic = importlib.import_module("flag_gems.ops._reshape_from_tensor")

logger = logging.getLogger(__name__)

try:
    import triton.experimental.tle.language as tle

    _HAS_TLE_DSA = hasattr(tle, "dsa") and all(
        hasattr(tle.dsa, attr) for attr in ("UNI_SRAM", "alloc", "copy", "to_tensor")
    )
except ImportError:
    _HAS_TLE_DSA = False

# The DMA moves 2- and 4-byte elements as raw int16/float32 bits (see
# ``tle_copy``); 4-byte views go through float32 because the SDNN DMA rejects
# an int32 buffer, and 1-byte transposes fault the SDNN transpose kernel.
_MOVE_DTYPE = {
    2: (torch.int16, tl.int16),
    4: (torch.float32, tl.float32),
}

# Destination-contiguous tile width by copy size (measured on KL3): wide tiles
# for the large rank-2 copies, narrower ones so small copies spread over the
# cores without paying the per-tile DMA setup.
_TILE_BY_ELEMS = (
    (1 << 18, 1024),
    (1 << 15, 256),
    (0, 32),
)

_TRANS_LAUNCH_CACHE = {}

# TritonXPU has no lowering for cross-lane layout changes, so the generic
# register-tile transpose (which uses ``tl.trans``) cannot run here.  When the
# SDNN DMA path is unavailable (lazy bits, unsupported dtypes, or no TLE), a
# rank-2 destination-contiguous collapse falls back to the 2-D destination
# gather for large copies (keeps sectors whole despite the strided loads) and
# the flat gather with tuned tiles below it.  The crossover and tile sizes are
# the measured optimum on P800 (see the reshape_from_tensor benchmark).
_KLX_2D_MIN_ELEMS = 1 << 18
_KLX_2D_BLOCK_C = 1024
_KLX_FLAT_SMALL_BLOCK = 512
_KLX_FLAT_MID_BLOCK = 2048
_KLX_FLAT_SMALL_MAX = 1 << 14


@triton.jit(do_not_specialize=["src_ptr", "dst_ptr", "rows", "cols", "s_col", "t_row"])
def _rft_tle_trans_kernel(
    src_ptr,
    dst_ptr,
    rows,
    cols,
    s_col,
    t_row,
    BC: tl.constexpr,
    BR: tl.constexpr,
    DTYPE: tl.constexpr,
):
    """Non-square SDNN transpose tile.

    ``cols`` is the destination-contiguous extent (source stride ``s_col``);
    ``rows`` is the source-contiguous extent (destination row stride ``t_row``).
    The tile is loaded ``[BC, BR]`` with the source run innermost, transposed on
    chip in uni_sram and stored ``[BR, BC]`` with the destination run innermost.
    Tails ride the DMA ``sizes`` rather than masks, which the SDNN rewrite
    rejects when combined with a masked load.
    """
    pid = tl.program_id(0)
    col0 = pid * BC
    c = col0 + tl.arange(0, BC)
    r = tl.arange(0, BR)
    col_tail = tl.minimum(cols - col0, BC)
    row_tail = tl.minimum(rows, BR)
    buf = tle.dsa.alloc([BC, BR], DTYPE, tle.dsa.UNI_SRAM)
    src = src_ptr + c[:, None] * s_col + r[None, :]
    tle.dsa.copy(src, buf, sizes=[col_tail, row_tail])
    val = tl.trans(tle.dsa.to_tensor(buf))
    dst = dst_ptr + r[:, None] * t_row + c[None, :]
    tle.dsa.copy(val, dst, sizes=[row_tail, col_tail])


def _pick_tile(cols, rows):
    for min_elems, bc in _TILE_BY_ELEMS:
        if rows * cols >= min_elems:
            break
    bc = min(bc, triton.next_power_of_2(cols))
    br = triton.next_power_of_2(rows)
    return max(bc, 1), max(br, 1)


def _tle_trans_launch(src, dst, rows, cols, s_col, t_row):
    elem_bytes = src.element_size()
    move = _MOVE_DTYPE.get(elem_bytes)
    if move is None:
        return False
    move_dtype, tle_dtype = move
    try:
        src_v = src if src.dtype == move_dtype else src.view(move_dtype)
        dst_v = dst if dst.dtype == move_dtype else dst.view(move_dtype)
    except RuntimeError:
        return False

    bc, br = _pick_tile(cols, rows)
    grid = triton.cdiv(cols, bc)
    device_idx = driver.active.get_current_device()
    key = (device_idx, move_dtype, bc, br)
    kernel = _TRANS_LAUNCH_CACHE.get(key)
    if kernel is None:
        kernel = _rft_tle_trans_kernel.warmup(
            src_v,
            dst_v,
            rows,
            cols,
            s_col,
            t_row,
            grid=(grid,),
            BC=bc,
            BR=br,
            DTYPE=tle_dtype,
            is_sdnn=True,
            num_stages=2,
        )
        _TRANS_LAUNCH_CACHE[key] = kernel
    stream = driver.active.get_current_stream(device_idx)
    kernel.run(
        grid,
        1,
        1,
        stream,
        kernel.function,
        kernel.packed_metadata,
        None,
        None,
        None,
        src_v.data_ptr(),
        dst_v.data_ptr(),
        rows,
        cols,
        s_col,
        t_row,
    )
    return True


@triton.jit
def _rft_flat2_klx_kernel(
    src_ptr,
    dst_ptr,
    rows,
    cols,
    src_rstride,
    src_cstride,
    BLOCK_R: tl.constexpr,
    BLOCK_C: tl.constexpr,
    NEG: tl.constexpr,
):
    """Destination-oriented 2-D gather for a rank-2 transposed collapse.

    Same copy plan as the generic register-tile kernel, but the tile is held
    in destination order and no cross-lane move is needed.  The source load is
    strided while the store is coalesced; because the tile spans every row of
    the collapsed transpose, each touched sector is fully consumed.  Used when
    the SDNN DMA transpose cannot run, since TritonXPU aborts on any layout
    change (``tt.trans``, ``tl.gather``, ``tl.split``).
    """
    pid_c = tl.program_id(0)
    offs_r = tl.arange(0, BLOCK_R).to(tl.int64)
    offs_c = (pid_c * BLOCK_C + tl.arange(0, BLOCK_C)).to(tl.int64)
    mask = (offs_r[:, None] < rows) & (offs_c[None, :] < cols)
    acc = offs_r[:, None] * src_rstride + offs_c[None, :] * src_cstride
    tile = tl.load(src_ptr + acc, mask=mask)
    if NEG:
        tile = -tile
    tl.store(dst_ptr + offs_r[:, None] * cols + offs_c[None, :], tile, mask=mask)


def _klx_flat2_fallback(phys, out, conj, neg):
    """Serve the rank-2 transpose plan without a register transpose.

    Returns False when the layout/dtype is outside this path so the generic
    copy kernels handle it.
    """
    n = phys.numel()
    if n == 0:
        return False
    cs, ct = _generic._collapse(phys.shape, phys.stride())
    if len(cs) != 2 or ct[0] != 1:
        return False
    if cs[0] > _generic._TILED_ROWS:
        return False
    kind = _generic._kind_of(phys.dtype)
    if kind == _generic._K_COMPLEX:
        return False
    neg_f, conj_f = bool(neg), bool(conj)
    if n >= _KLX_2D_MIN_ELEMS:
        _rft_flat2_klx_kernel[(triton.cdiv(cs[1], _KLX_2D_BLOCK_C),)](
            phys,
            out,
            cs[0],
            cs[1],
            ct[0],
            ct[1],
            BLOCK_R=_generic._TILED_ROWS,
            BLOCK_C=_KLX_2D_BLOCK_C,
            NEG=neg_f,
        )
        return True
    blk = _KLX_FLAT_SMALL_BLOCK if n <= _KLX_FLAT_SMALL_MAX else _KLX_FLAT_MID_BLOCK
    _generic._rft_flat2_kernel[(triton.cdiv(n, blk),)](
        phys,
        out,
        n,
        cs[0],
        ct[0],
        cs[1],
        ct[1],
        BLOCK=blk,
        KIND=kind,
        NEG=neg_f,
        CONJ=conj_f,
    )
    return True


def _klx_tle_transpose(phys, out, conj, neg):
    """Serve a transposed rank-2 materialisation through the SDNN transpose."""
    if not _HAS_TLE_DSA or conj or neg or not tle_dma_available():
        return False
    if phys.dtype.is_complex or phys.element_size() not in _MOVE_DTYPE:
        return False
    if out.dtype != phys.dtype or out.device != phys.device:
        return False
    if phys.numel() == 0:
        return False
    cs, ct = _generic._collapse(phys.shape, phys.stride())
    if len(cs) != 2 or ct[0] != 1:
        return False
    if cs[0] < 2 or cs[0] > _generic._TILED_ROWS:
        return False
    rows, cols = cs[0], cs[1]
    if out.numel() != rows * cols:
        return False
    src2d = torch.empty(0, dtype=phys.dtype, device=phys.device).set_(
        phys.untyped_storage(),
        phys.storage_offset(),
        (rows, cols),
        (ct[0], ct[1]),
    )
    dst2d = out.view(rows, cols)
    return _tle_trans_launch(src2d, dst2d, rows, cols, ct[1], cols)


def _launch_copy(phys, out, conj, neg):
    with torch_device_fn.device(phys.device):
        if _klx_tle_transpose(phys, out, conj, neg):
            return
        if _klx_flat2_fallback(phys, out, conj, neg):
            return
        _generic._launch_copy(phys, out, conj, neg)


class _ReshapeFromTensor(torch.autograd.Function):
    @staticmethod
    def forward(ctx, src, target, conj, neg):
        out = torch.empty(list(target), dtype=src.dtype, device=src.device)
        _launch_copy(_generic._physical_view(src), out, conj, neg)
        ctx.in_shape = tuple(src.shape)
        ctx.conj = conj
        ctx.neg = neg
        return out

    @staticmethod
    def backward(ctx, grad_output):
        g = grad_output.detach()
        if g.numel() == 0:
            return (
                torch.empty(ctx.in_shape, dtype=g.dtype, device=g.device),
                None,
                None,
                None,
            )
        return g.reshape(ctx.in_shape), None, None, None


def _reshape_from_tensor(self, shape):
    logger.debug("GEMS_KUNLUNXIN _RESHAPE_FROM_TENSOR")
    dims = _generic._make_target(shape, self.numel())
    if _generic.computeStride(self.shape, self.stride(), dims) is not None:
        return self.view(dims)
    conj, neg = self.is_conj(), self.is_neg()
    if self.requires_grad:
        return _ReshapeFromTensor.apply(self, dims, conj, neg)
    out = torch.empty(dims, dtype=self.dtype, device=self.device)
    _launch_copy(_generic._physical_view(self), out, conj, neg)
    return out
