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

"""Kunlunxin override of aten::_reshape_from_tensor(Tensor self, Tensor shape).

The generic implementation dispatches rank-2 collapses whose source's
contiguous axis is the outer logical dim to ``_rft_flat2_tiled_kernel`` (a
register-tile transpose through ``tl.trans``).  On XPU3 that kernel fails to
compile in ``TritonXPULegalize`` when the 2-D broadcast mask is built
(``'arith.cmpi' op failed to verify that result type has i1 element type``),
and the plain 2-D tile kernel shares the same mask form.  NPU compile also
rejects ``tl.trans`` on the cluster pipeline.

This override keeps the generic validation/view/autograd behaviour and
replaces the materialising copy:

* rank-2 transposes whose source is the dense contiguous ``(cols, rows)``
  block (``ct[0] == 1 and ct[1] == rows``) are moved by a rectangular
  ``tle.dsa`` tile transpose: a 2-D DMA loads a ``[cols_tile, rows_tile]``
  tile into ``uni_sram``, ``tl.trans`` transposes it on chip, and a second
  2-D DMA writes it out contiguously.  This is the same on-chip transpose
  the existing ``t_copy``/``tle_copy`` utilities use, but with a rectangular
  tile shaped for the small outer extent (``rows = 16`` in the transpose
  benchmark shapes) instead of the square 256x256 tile, which wastes most of
  its ``uni_sram`` buffer and is up to 3x slower at 1M elements.
* every other layout/dtype (complex, 8-byte elements, non-dense strides,
  rank != 2 collapses) goes through the generic 1-D flat kernels, which
  compile and are numerically exact.
* lazy ``neg`` is ignored on the copy path: the XPU platform reference
  (device-to-CPU conversion and the native XPU aten op) drops the lazy
  negative bit and keeps only the lazy conjugate bit, so materialising
  ``is_neg()`` would disagree with the reference.  ``conj`` is still applied.
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.ops._reshape_from_tensor import (
    _K_COMPLEX,
    _MAX_RANK,
    _at,
    _collapse,
    _kind_of,
    _make_target,
    _physical_view,
    _rft_flat1_kernel,
    _rft_flat2_kernel,
    _rft_flat3_kernel,
    _rft_flat4_kernel,
    _rft_flatn_kernel,
    _rft_high_rank_kernel,
)
from flag_gems.runtime import torch_device_fn
from flag_gems.utils.shape_utils import computeStride

from ..utils.tle_copy import tle_dma_available

try:  # tle.dsa is the DMA engine; absent on plain triton builds
    import triton.experimental.tle.language as tle

    _HAS_DSA = hasattr(tle, "dsa") and all(
        hasattr(tle.dsa, a) for a in ("UNI_SRAM", "alloc", "copy", "to_tensor")
    )
except ImportError:  # pragma: no cover - depends on the triton build
    tle = None
    _HAS_DSA = False

logger = logging.getLogger(__name__)

_BLOCK = 1024


@triton.jit(
    do_not_specialize=["src_ptr", "dst_ptr", "rows", "cols"],
)
def _rft_rect_trans_kernel(
    src_ptr,
    dst_ptr,
    rows,
    cols,
    TILE_C: tl.constexpr,
    TILE_R: tl.constexpr,
    DTYPE: tl.constexpr,
):
    """Rectangular on-chip transpose for a dense ``(cols, rows)`` source.

    The source tensor is addressed as ``[c, r]`` at ``c * rows + r`` (its
    storage is contiguous row-major ``(cols, rows)``) and the destination is
    contiguous row-major ``(rows, cols)`` at ``r * cols + c``.  Both GM sides
    stay 2-D contiguous DMA transfers; ``tl.trans`` runs on chip.
    """
    col0 = tl.program_id(0) * TILE_C
    row0 = tl.program_id(1) * TILE_R
    c = col0 + tl.arange(0, TILE_C)
    r = row0 + tl.arange(0, TILE_R)
    col_tail = tl.minimum(cols - col0, TILE_C)
    row_tail = tl.minimum(rows - row0, TILE_R)

    buf = tle.dsa.alloc([TILE_C, TILE_R], DTYPE, tle.dsa.UNI_SRAM)
    src = src_ptr + c[:, None] * rows + r[None, :]
    tle.dsa.copy(src, buf, sizes=[col_tail, row_tail])

    val = tl.trans(tle.dsa.to_tensor(buf))
    dst = dst_ptr + r[:, None] * cols + c[None, :]
    tle.dsa.copy(val, dst, sizes=[row_tail, col_tail])


def _npo2(v):
    v = int(v)
    return 1 if v <= 1 else 1 << (v - 1).bit_length()


def _pick_rect_tile(rows, cols, n):
    """Tile for the rectangular transpose, biased for small outer extents."""
    tile_r = min(_npo2(rows), 256)
    if n <= 8192:
        want_c = 128
    elif n <= 131072:
        want_c = 256
    else:
        want_c = 512
    max_elems = 65536
    tile_c = min(_npo2(cols), want_c, max(max_elems // tile_r, 1))
    return tile_c, tile_r


def _try_rect_trans(phys, out, cs, ct, n, kind, conj):
    """Run the on-chip transpose fast path; False if not applicable."""
    if not (_HAS_DSA and tle_dma_available()):
        return False
    if conj or kind == _K_COMPLEX:
        return False
    if len(cs) != 2:
        return False
    rows, cols = cs[0], cs[1]
    if rows < 2 or cols < 2:
        return False
    if ct[0] != 1 or ct[1] != rows:
        return False
    esize = phys.element_size()
    if esize not in (2, 4):
        return False
    if phys.data_ptr() % 64 != 0 or out.data_ptr() % 64 != 0:
        return False

    if esize == 2:
        src = phys if phys.dtype == torch.int16 else phys.view(torch.int16)
        dst = out if out.dtype == torch.int16 else out.view(torch.int16)
        dt = tl.int16
    else:
        src = phys if phys.dtype == torch.float32 else phys.view(torch.float32)
        dst = out if out.dtype == torch.float32 else out.view(torch.float32)
        dt = tl.float32

    tile_c, tile_r = _pick_rect_tile(rows, cols, n)
    col_blocks = (cols + tile_c - 1) // tile_c
    row_blocks = (rows + tile_r - 1) // tile_r
    _rft_rect_trans_kernel[(col_blocks, row_blocks)](
        src,
        dst,
        rows,
        cols,
        TILE_C=tile_c,
        TILE_R=tile_r,
        DTYPE=dt,
        is_sdnn=True,
        num_stages=2,
        num_warps=4,
    )
    return True


def _launch_copy(phys, out, conj):
    """Materialise ``phys`` (logical order, lazy conj applied) into ``out``."""
    n = phys.numel()
    if n == 0:
        return
    cs, ct = _collapse(phys.shape, phys.stride())
    rank = len(cs)
    kind = _kind_of(phys.dtype)
    # XPU platform reference drops the lazy negative bit; apply only conj.
    neg_f = False
    conj_f = bool(conj)

    if phys.dtype == torch.complex64 or phys.dtype == torch.complex128:
        src, dst = torch.view_as_real(phys), torch.view_as_real(out)
    else:
        src, dst = phys, out

    grid = (triton.cdiv(n, _BLOCK),)
    with torch_device_fn.device(phys.device):
        if _try_rect_trans(phys, out, cs, ct, n, kind, conj_f):
            return

        if rank > _MAX_RANK:
            _rft_high_rank_kernel[grid](
                src,
                dst,
                n,
                tuple(cs),
                tuple(ct),
                BLOCK=_BLOCK,
                KIND=kind,
                NEG=neg_f,
                CONJ=conj_f,
            )
            return

        if rank == 1 and kind != _K_COMPLEX:
            _rft_flat1_kernel[grid](
                src,
                dst,
                n,
                cs[0],
                ct[0],
                BLOCK=_BLOCK,
                KIND=kind,
                NEG=neg_f,
                CONJ=conj_f,
            )
            return
        if rank == 2 and kind != _K_COMPLEX:
            _rft_flat2_kernel[grid](
                src,
                dst,
                n,
                cs[0],
                ct[0],
                cs[1],
                ct[1],
                BLOCK=_BLOCK,
                KIND=kind,
                NEG=neg_f,
                CONJ=conj_f,
            )
            return
        if rank == 3 and kind != _K_COMPLEX:
            _rft_flat3_kernel[grid](
                src,
                dst,
                n,
                cs[0],
                ct[0],
                cs[1],
                ct[1],
                cs[2],
                ct[2],
                BLOCK=_BLOCK,
                KIND=kind,
                NEG=neg_f,
                CONJ=conj_f,
            )
            return
        if rank == 4 and kind != _K_COMPLEX:
            _rft_flat4_kernel[grid](
                src,
                dst,
                n,
                cs[0],
                ct[0],
                cs[1],
                ct[1],
                cs[2],
                ct[2],
                cs[3],
                ct[3],
                BLOCK=_BLOCK,
                KIND=kind,
                NEG=neg_f,
                CONJ=conj_f,
            )
            return

        q = []
        tail = 1
        for d in reversed(cs):
            q.append(tail)
            tail *= d
        q.reverse()
        _rft_flatn_kernel[grid](
            src,
            dst,
            n,
            _at(q, 0, 1),
            _at(q, 1, 1),
            _at(q, 2, 1),
            _at(q, 3, 1),
            _at(q, 4, 1),
            _at(q, 5, 1),
            _at(q, 6, 1),
            _at(q, 7, 1),
            _at(cs, 0, 1),
            _at(cs, 1, 1),
            _at(cs, 2, 1),
            _at(cs, 3, 1),
            _at(cs, 4, 1),
            _at(cs, 5, 1),
            _at(cs, 6, 1),
            _at(cs, 7, 1),
            _at(ct, 0, 0),
            _at(ct, 1, 0),
            _at(ct, 2, 0),
            _at(ct, 3, 0),
            _at(ct, 4, 0),
            _at(ct, 5, 0),
            _at(ct, 6, 0),
            _at(ct, 7, 0),
            R=rank,
            BLOCK=_BLOCK,
            KIND=kind,
            NEG=neg_f,
            CONJ=conj_f,
        )


class _ReshapeFromTensor(torch.autograd.Function):
    @staticmethod
    def forward(ctx, src, target, conj):
        out = torch.empty(list(target), dtype=src.dtype, device=src.device)
        _launch_copy(_physical_view(src), out, conj)
        ctx.in_shape = tuple(src.shape)
        return out

    @staticmethod
    def backward(ctx, grad_output):
        g = grad_output.detach()
        if g.numel() == 0:
            return (
                torch.empty(ctx.in_shape, dtype=g.dtype, device=g.device),
                None,
                None,
            )
        return g.reshape(ctx.in_shape), None, None


def _reshape_from_tensor(self, shape):
    logger.debug("GEMS_KUNLUNXIN _RESHAPE_FROM_TENSOR")
    dims = _make_target(shape, self.numel())
    if computeStride(self.shape, self.stride(), dims) is not None:
        return self.view(dims)
    conj = self.is_conj()
    if self.requires_grad:
        return _ReshapeFromTensor.apply(self, dims, conj)
    out = torch.empty(dims, dtype=self.dtype, device=self.device)
    with torch_device_fn.device(self.device):
        _launch_copy(_physical_view(self), out, conj)
    return out
