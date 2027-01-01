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

"""Ascend override for aten::_cast_Long (``_cast_Long``).

The generic implementation launches one 1024-element program per tile
(65k programs for a 16M-element tensor, which is far beyond the vector-core
count and dominated by per-program launch cost: 0.01-0.12x of ATen on the
benchmark shapes).  It also addresses non-contiguous inputs through a generic
multi-dimensional index decomposition, which turns the stride-2 slice case
into scalarised gathers (0.01x).

This override adds:

* a packed linear kernel (persistent grid capped at a few waves over the
  vector cores, 4096-element tiles) for a contiguous input, and also for any
  input whose output strides equal its input strides (``empty_like`` mirrors
  the layout, so a transposed input and output are both linear in memory);
* a vectorised stride-2 inner-dim slice kernel that reads pairs of
  contiguous columns and selects the even lanes with ``tl.split``;
* the generic strided kernel for everything else.

The public contract (int64 identity alias, ``non_blocking`` validation,
output strides, complex handling) matches the generic implementation.
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.ops.cast_Long import _FP8_DTYPES
from flag_gems.ops.cast_Long import cast_Long as _generic_cast_Long

from ..utils import get_vector_core_count

logger = logging.getLogger(__name__)

_BLOCK = 4096
_MIN_BLOCK = 256


@triton.jit
def _cast_long_linear_kernel(
    x_ptr, o_ptr, numel, BLOCK: tl.constexpr, MODE: tl.constexpr, EVEN: tl.constexpr
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    lane = tl.arange(0, BLOCK)
    nblk = tl.cdiv(numel, BLOCK)
    for blk in range(pid, nblk, nprog):
        off = blk.to(tl.int64) * BLOCK + lane
        if EVEN:
            v = tl.load(x_ptr + off)
        else:
            m = off < numel
            v = tl.load(x_ptr + off, mask=m, other=0)
        if MODE == 1:
            r = v.to(tl.float32).to(tl.int64)
        else:
            r = v.to(tl.int64)
        if EVEN:
            tl.store(o_ptr + off, r)
        else:
            tl.store(o_ptr + off, r, mask=m)


@triton.jit
def _cast_long_even_slice_kernel(
    x_ptr, o_ptr, nrow, ncol, BLOCK: tl.constexpr, MODE: tl.constexpr
):
    """Stride-2 last-dim slice: read contiguous pairs, keep the even lanes."""
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    nchunk = tl.cdiv(ncol, BLOCK)
    total = nrow * nchunk
    c2 = tl.arange(0, 2 * BLOCK)
    lane = tl.arange(0, BLOCK)
    for t in range(pid, total, nprog):
        r = t // nchunk
        cb = t - r * nchunk
        col0 = cb * BLOCK
        src = x_ptr + r.to(tl.int64) * (2 * ncol) + col0 * 2 + c2
        v = tl.load(src)
        ev, _ = tl.split(tl.reshape(v, (BLOCK, 2)))
        if MODE == 1:
            out = ev.to(tl.float32).to(tl.int64)
        else:
            out = ev.to(tl.int64)
        c = col0 + lane
        tl.store(o_ptr + r.to(tl.int64) * ncol + c, out, mask=c < ncol)


def _use_linear(self, out):
    """True when every element's source offset equals its destination offset.

    That holds for a contiguous tensor, and for any dense permutation such as
    a transpose: ``empty_like`` reproduces the input strides, so reading and
    writing at the same linear offset walks both buffers identically.
    """
    if self.is_contiguous() and out.is_contiguous():
        return True
    return tuple(self.stride()) == tuple(out.stride())


def _even_slice_2d(self, out):
    """Match a 2-D ``x[:, ::2]``-style slice into a dense (nrow, ncol) output."""
    if self.dim() != 2 or not out.is_contiguous():
        return None
    nrow, ncol = self.shape
    if ncol == 0 or nrow == 0:
        return None
    s0, s1 = self.stride()
    if s1 != 2 or s0 != 2 * ncol:
        return None
    return nrow, ncol


def cast_Long(self, non_blocking=False):
    logger.debug("GEMS_ASCEND CAST_LONG")
    if not isinstance(self, torch.Tensor):
        raise TypeError(
            "_cast_Long() received an invalid combination of arguments - got %r, "
            "but expected Tensor self" % type(self).__name__
        )
    if not isinstance(non_blocking, bool):
        raise TypeError(
            "non_blocking must be a bool, got %r" % type(non_blocking).__name__
        )

    if self.dtype == torch.int64:
        return self
    if self.is_complex():
        return _generic_cast_Long(self, non_blocking)
    if self.numel() == 0:
        return torch.empty_like(self, dtype=torch.int64)

    out = torch.empty_like(self, dtype=torch.int64)
    numel = self.numel()
    if self.dtype in _FP8_DTYPES:
        mode = 1
    elif self.dtype.is_floating_point:
        mode = 0 if self.dtype == torch.float64 else 1
    else:
        mode = 0

    nvcore = get_vector_core_count(self.device, default=0) or 48
    # One program per vector core: the persistent loop handles the extra tiles
    # and avoids the per-program launch cost of a wider grid.
    grid_cap = nvcore

    if _use_linear(self, out):
        blk = _BLOCK
        nblk = triton.cdiv(numel, blk)
        grid = (min(nblk, grid_cap),)
        _cast_long_linear_kernel[grid](
            self, out, numel, BLOCK=blk, MODE=mode, EVEN=(numel % blk) == 0
        )
        return out

    even = _even_slice_2d(self, out)
    if even is not None and self.dtype not in _FP8_DTYPES:
        nrow, ncol = even
        blk = 512
        nchunk = triton.cdiv(ncol, blk)
        grid = (min(nrow * nchunk, grid_cap),)
        _cast_long_even_slice_kernel[grid](self, out, nrow, ncol, BLOCK=blk, MODE=mode)
        return out

    return _generic_cast_Long(self, non_blocking)
