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

"""Triton implementation of ``aten::col_indices_copy`` for sparse CSR/BSR tensors.

``col_indices_copy(self)`` returns a fresh copy of ``self.col_indices()``,
preserving the stored plain-index dtype, shape ``(batch_dims + (nnz,))``, and
non-aliasing with ``self``'s storage.  The ``.out`` overload writes into the
caller buffer and returns that object.

The copy is a single flat Triton kernel over the contiguous index buffer.  A
fixed small grid with a grid-stride loop keeps the program count near the GCU
SIP topology instead of spawning one CTA per tile, which otherwise dominates
the launch cost of this launch-bound metadata copy.
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn

logger = logging.getLogger(__name__)

# Fixed grid near the GCU400 SIP topology; a grid-stride loop covers the buffer.
_GRID = 24
# Block size tracks the buffer size: small buffers favour more programs, the
# mid-size band favours a wider block, and large buffers the middle width.
_SMALL_LIMIT = 131072
_MID_LIMIT = 262144
_SMALL_BLOCK = 4096
_MID_BLOCK = 16384
_LARGE_BLOCK = 8192
_NUM_WARPS = 4

_LAYOUT_NAMES = {
    torch.strided: "Strided",
    torch.sparse_coo: "Sparse",
    torch.sparse_csr: "SparseCsr",
    torch.sparse_csc: "SparseCsc",
    torch.sparse_bsr: "SparseBsr",
    torch.sparse_bsc: "SparseBsc",
}


@triton.jit
def _col_copy_full(src_ptr, dst_ptr, nblk, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    step = tl.num_programs(0)
    for b in tl.range(pid, nblk, step):
        off = b * BLOCK + tl.arange(0, BLOCK)
        tl.store(
            dst_ptr + off,
            tl.load(src_ptr + off, cache_modifier=".cg"),
            cache_modifier=".cs",
        )


@triton.jit
def _col_copy_masked(src_ptr, dst_ptr, n, nblk, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    step = tl.num_programs(0)
    for b in tl.range(pid, nblk, step):
        off = b * BLOCK + tl.arange(0, BLOCK)
        mask = off < n
        tl.store(
            dst_ptr + off,
            tl.load(src_ptr + off, mask=mask, cache_modifier=".cg"),
            mask=mask,
        )


def _copy_strided(src, dst):
    """Copy a non-contiguous source/out through the shared strided Triton kernel.

    The values-copy module owns the byte-granular stride kernels for arbitrary
    layouts; reusing them keeps every element moved by a Triton kernel.
    """
    from .values_copy import _copy_source

    _copy_source(src, dst)


def _copy(src, dst):
    n = src.numel()
    if n == 0:
        return
    if not (src.is_contiguous() and dst.is_contiguous()):
        _copy_strided(src, dst)
        return
    if n <= _SMALL_LIMIT:
        block = _SMALL_BLOCK
    elif n <= _MID_LIMIT:
        block = _MID_BLOCK
    else:
        block = _LARGE_BLOCK
    nblk = (n + block - 1) // block
    grid = (min(_GRID, nblk),)
    with torch_device_fn.device(src.device):
        if n % block == 0:
            _col_copy_full[grid](src, dst, nblk, BLOCK=block, num_warps=_NUM_WARPS)
        else:
            _col_copy_masked[grid](src, dst, n, nblk, BLOCK=block, num_warps=_NUM_WARPS)


def _col_indices_copy_impl(self, out=None):
    """Copy ``self.col_indices()`` into a fresh contiguous buffer or ``out``."""
    src = self.col_indices()

    if out is None:
        out = torch.empty_like(src)
        _copy(src, out)
        return out

    _copy(src, out)
    return out


def col_indices_copy(self: torch.Tensor, *, out: torch.Tensor = None) -> torch.Tensor:
    """``aten::col_indices_copy``: fresh copy of a sparse CSR/BSR column indices.

    Passing ``out=`` selects the ``.out`` overload: the copy is written into
    the caller buffer and that object is returned.
    """
    if not isinstance(self, torch.Tensor):
        raise TypeError(
            "col_indices_copy(): argument 'self' must be Tensor, not "
            + type(self).__name__
        )
    layout = self.layout
    if layout is not torch.sparse_csr and layout is not torch.sparse_bsr:
        if layout is torch.sparse_coo:
            raise NotImplementedError(
                "aten::col_indices_copy is not implemented for sparse COO tensors"
            )
        raise RuntimeError(
            "col_indices expected sparse row compressed tensor layout but got "
            + _LAYOUT_NAMES.get(layout, str(layout))
        )
    if out is None:
        logger.debug("GEMS_ENFLAME_GCU400 COL_INDICES_COPY")
        return _col_indices_copy_impl(self)
    logger.debug("GEMS_ENFLAME_GCU400 COL_INDICES_COPY_OUT")
    src = self.col_indices()
    if out.dtype != src.dtype:
        raise RuntimeError(
            "Expected out tensor to have dtype %s, but got %s instead"
            % (src.dtype, out.dtype)
        )
    if out.shape != src.shape:
        out.resize_(src.shape)
    return _col_indices_copy_impl(self, out=out)


def col_indices_copy_out(self: torch.Tensor, *, out: torch.Tensor) -> torch.Tensor:
    """``aten::col_indices_copy.out``: write the column indices copy into ``out``."""
    logger.debug("GEMS_ENFLAME_GCU400 COL_INDICES_COPY_OUT")
    layout = self.layout
    if layout is not torch.sparse_csr and layout is not torch.sparse_bsr:
        if layout is torch.sparse_coo:
            raise NotImplementedError(
                "aten::col_indices_copy is not implemented for sparse COO tensors"
            )
        raise RuntimeError(
            "col_indices expected sparse row compressed tensor layout but got "
            + _LAYOUT_NAMES.get(layout, str(layout))
        )
    src = self.col_indices()
    if out.dtype != src.dtype:
        raise RuntimeError(
            "Expected out tensor to have dtype %s, but got %s instead"
            % (src.dtype, out.dtype)
        )
    if out.shape != src.shape:
        out.resize_(src.shape)
    return _col_indices_copy_impl(self, out=out)
