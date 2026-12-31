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

"""Triton implementation of ``aten::_convert_indices_from_csr_to_coo``.

Given compressed row pointers ``crow`` and stored column indices ``col``
sharing the same rank and leading batch extents, the operator decodes the
COO coordinate table of the stored entries: shape ``(nd + 2, N * nnz)`` where
``nd`` is the batch rank, ``N = prod(lead)``, and ``nnz = col.shape[-1]``.
Rows ``0..nd-1`` carry the batch coordinate of leading dim ``k``, the next
row carries X and the last row carries Y, with ``(X, Y) = (row, col)`` --
or ``(col, row)`` when ``transpose=True``. The output is int64, or int32 with
``out_int32=True``, and C-contiguous.

The row of entry ``p`` inside a batch block is
``searchsorted_right(crow_block, p) - 1`` (row pointers ascending), evaluated
by an exact fixed-trip bisection, one lane per stored entry. Entries beyond
the block's last pointer clamp to the last row, matching the native decoder.
Both operands are folded to ``(n_batch, ·)`` row-major tables on the host
(``reshape``: a free view for contiguous operands, a copy only for exotic
batch layouts), so the per-block base is a single multiply in the kernel; the
two operands may still use different dtypes. The per-dim leading extents and
row-major divisors are passed as small int64 device tensors, so any batch rank
is handled by the same kernel.
"""

import functools
import logging
import warnings

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

# Index dtypes the native operator accepts; floats, bool and complex have no
# kernel and are rejected by the wrapper.
_ALLOWED_DTYPES = (torch.int8, torch.uint8, torch.int16, torch.int32, torch.int64)

# Stored entries per program.  The wide tile keeps the CTA count low on large
# tables; eight warps spread it as eight int64 lanes per thread.
_BLOCK = 2048
_NUM_WARPS = 8
# grid.x hardware limit (grid.y and grid.z are limited to 255 each); larger
# launches are rejected by the backend.
_MAX_GRID = 65535


@triton.jit
def _csr_to_coo_kernel(
    crow_ptr,
    col_ptr,
    out_ptr,
    ext_ptr,
    bdiv_ptr,
    nnz,
    n_rows,
    total,
    nd,
    steps,
    BLOCK: tl.constexpr,
    OUT_INT32: tl.constexpr,
    TRANSPOSE: tl.constexpr,
    NARROW_COL: tl.constexpr,
):
    # Two-dimensional launch: grid.x alone caps at 65535, i.e. ~134M stored
    # entries at BLOCK = 2048, which user tables can exceed.  Flattening the
    # two program ids keeps one CTA per tile for any table size.  A
    # grid-stride loop is deliberately not used here: gcu-compiler
    # miscompiles a runtime-trip loop carrying several int64 accumulators
    # (the batch-base sums and the bisection bounds below) when it is nested
    # inside another runtime-trip loop -- from the second outer iteration on
    # the decoded rows are wrong.  Two-dimensional grids remove the nesting.
    tile_id = (tl.program_id(0) + tl.program_id(1) * tl.num_programs(0)).to(tl.int64)
    e = tile_id * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    m = e < total

    b = e // nnz
    p = e % nnz

    # Both operands are flattened on the host into (n_batch, ·) row-major 2D tables, so for batch block
    # b, the row-pointer base is b * (n_rows + 1) and the column-index base is b * nnz. Compute the bases with a single
    # multiplication
    # instead of accumulating int64 dimension by dimension in the runtime loop: measurements show gcu-compiler, when nd
    # >= 2
    # and indices are int64, miscompiles such loops with multiple int64 accumulators (the batch-coordinate row is
    # correct,
    # while the x/y rows are shifted as a whole); a single multiplication completely avoids that code-generation path.
    cb = b * (n_rows + 1)
    vb = b * nnz

    # The output plane for each batch dimension. ``bdiv[k]`` is prod(lead[k+1:]), so the row-major coordinate of
    # dimension k
    # is (b // bdiv[k]) % lead[k].
    total64 = tl.full((), total, tl.int64)
    for k in range(nd):
        coord = (b // tl.load(bdiv_ptr + k)) % tl.load(ext_ptr + k)
        tl.store(
            out_ptr + k * total64 + e,
            coord.to(out_ptr.dtype.element_ty),
            mask=m,
        )

    # Exact residual bisection: row = searchsorted_right(crow_block, p) - 1.
    # The last row pointer is the block's sentinel, so the bracket is
    # [0, R).
    lo = tl.zeros((BLOCK,), dtype=tl.int32)
    hi = tl.zeros((BLOCK,), dtype=tl.int32) + n_rows
    for _ in range(steps):
        mid = (lo + hi) >> 1
        valid = m & (mid < n_rows)
        mv = tl.load(crow_ptr + cb + mid.to(tl.int64), mask=valid, other=0)
        c = valid & (mv.to(tl.int32) <= p)
        lo = tl.where(c, mid + 1, lo)
        hi = tl.where(c, hi, mid)

    row = (lo - 1).to(tl.int64)
    colv = tl.load(col_ptr + vb + p, mask=m, other=0)
    # Widen narrow integer indices in two steps (narrow -> int32 -> int64): a single-step narrow -> int64 vectorized
    # conversion references the `tops_cvt_v2_si64_to_v8_si64` helper that gcu400 cannot link,
    # while the two-step path uses the int32 helper and generates code correctly.
    if NARROW_COL:
        colv = colv.to(tl.int32)
    colv = colv.to(tl.int64)

    if TRANSPOSE:
        x = colv
        y = row
    else:
        x = row
        y = colv
    if OUT_INT32:
        x = x.to(tl.int32)
        y = y.to(tl.int32)
    nd64 = tl.full((), nd, tl.int64)
    tl.store(out_ptr + nd64 * total64 + e, x.to(out_ptr.dtype.element_ty), mask=m)
    tl.store(
        out_ptr + (nd64 + 1) * total64 + e,
        y.to(out_ptr.dtype.element_ty),
        mask=m,
    )


@functools.lru_cache(maxsize=128)
def _metadata_arrays(nd, extents, device):
    """Build the small int64 metadata tensors once per leading-extent tuple.

    Allocating device tensors per call dominates the launch cost of this
    memory-light operator, so the arrays are shared across calls with the same
    geometry; the values depend only on the leading extents and the device.
    """
    extents = list(extents)
    # bdiv[k] = prod(extents[k + 1:]) -- 1 for the innermost dim.
    divisors = [1] * nd
    for k in range(nd - 2, -1, -1):
        divisors[k] = divisors[k + 1] * extents[k + 1]

    def to_dev(values):
        return torch.tensor(values, dtype=torch.int64, device=device)

    return to_dev(extents), to_dev(divisors)


def _batch_metadata(crow, nd):
    """Per-dim leading extents and row-major batch divisors."""
    device = crow.device
    extents = tuple(int(crow.shape[k]) for k in range(nd))
    return _metadata_arrays(nd, extents, device)


def _launch(crow, col, out_int32, transpose, out):
    # 8/16-bit indices are no longer promoted wholesale to int32 on the host: that would add a device-side
    # conversion kernel to every call (more expensive than the computation itself on small tables); instead, widen in
    # two steps inside the kernel (see NARROW_COL).
    _narrow_index_dtypes = (torch.int8, torch.uint8, torch.int16)
    narrow_col = col.dtype in _narrow_index_dtypes
    nd = crow.dim() - 1
    crow_shape = crow.shape
    for k in range(nd):
        if crow_shape[k] != col.shape[k]:
            raise RuntimeError(
                "The size of tensor a (%d) must match the size of tensor b (%d) "
                "at non-singleton dimension %d" % (crow_shape[k], col.shape[k], k)
            )
    r = int(crow_shape[-1]) - 1
    nnz = int(col.shape[-1])
    n_batch = 1
    for d in crow_shape[:nd]:
        n_batch *= int(d)
    total = n_batch * nnz

    out_dtype = torch.int32 if out_int32 else torch.int64
    if out is None:
        out = torch.empty((nd + 2, total), dtype=out_dtype, device=crow.device)
    else:
        if out.dtype != out_dtype:
            raise RuntimeError(
                f"Expected out tensor to have dtype {out_dtype}, but got {out.dtype}"
            )
        if tuple(out.shape) != (nd + 2, total):
            out.resize_((nd + 2, total))

    if total == 0:
        return out

    # Flatten the batch dimensions: on contiguous operands this is a zero-copy view; for non-standard batch layouts
    # (such as transposed views)
    # reshape automatically copies to row-major, so the block base degrades to b * row width.
    crow2d = crow.reshape(n_batch, r + 1)
    col2d = col.reshape(n_batch, nnz)
    ext, divisors = _batch_metadata(crow, nd)
    # Cap each grid dimension at the hardware limit (grid.x 65535, grid.y 255)
    # and let grid.y carry the overflow so one CTA still owns exactly one
    # tile.  65535 * 255 tiles cover ~3.4e10 entries, far beyond any
    # allocatable output table.
    num_tiles = triton.cdiv(total, _BLOCK)
    grid_x = min(num_tiles, _MAX_GRID)
    grid_y = triton.cdiv(num_tiles, grid_x)
    grid = (grid_x, grid_y)
    _csr_to_coo_kernel[grid](
        crow2d,
        col2d,
        out,
        ext,
        divisors,
        nnz,
        r,
        total,
        nd,
        max(r.bit_length(), 1),
        BLOCK=_BLOCK,
        OUT_INT32=bool(out_int32),
        TRANSPOSE=bool(transpose),
        NARROW_COL=narrow_col,
        num_warps=_NUM_WARPS,
    )
    return out


def convert_indices_from_csr_to_coo(
    crow_indices, col_indices, *, out_int32=False, transpose=False, out=None
):
    """Decode COO coordinates from CSR row pointers and column indices.

    ``aten::convert_indices_from_csr_to_coo(Tensor crow_indices,
    Tensor col_indices, *, bool out_int32=False, bool transpose=False)
    -> Tensor``. The result has shape ``(nd + 2, N * nnz)`` and is int64
    unless ``out_int32=True``.
    """
    logger.debug("GEMS_ENFLAME_GCU400 CONVERT_INDICES_FROM_CSR_TO_COO")
    if not isinstance(out_int32, bool):
        raise TypeError(f"out_int32 must be a bool, got {type(out_int32).__name__}")
    if not isinstance(transpose, bool):
        raise TypeError(f"transpose must be a bool, got {type(transpose).__name__}")
    crow = crow_indices
    col = col_indices
    for name, t in (("crow_indices", crow), ("col_indices", col)):
        if not isinstance(t, torch.Tensor):
            raise TypeError(
                f"_convert_indices_from_csr_to_coo: {name} must be a Tensor, "
                f"got {type(t).__name__}"
            )
        if t.dtype not in _ALLOWED_DTYPES:
            raise NotImplementedError(
                '"convert_indices_from_csr_to_coo_cuda" not implemented for '
                f"'{str(t.dtype).replace('torch.', '')}'"
            )
    if crow.dim() == 0 or col.dim() == 0:
        raise IndexError("Dimension specified as -1 but tensor has no dimensions")
    if crow.dim() != col.dim():
        raise RuntimeError(
            "crow_indices and col_indices are supposed to have the same "
            "dimensionality, but got %d and %d dimensional tensors, "
            "respectively." % (crow.dim(), col.dim())
        )
    return _launch(crow, col, out_int32, transpose, out)


def convert_indices_from_csr_to_coo_out(
    crow_indices, col_indices, *, out_int32=False, transpose=False, out
):
    """``aten::_convert_indices_from_csr_to_coo.out``: write into ``out``."""
    logger.debug("GEMS_ENFLAME_GCU400 CONVERT_INDICES_FROM_CSR_TO_COO_OUT")
    if not isinstance(out, torch.Tensor):
        raise TypeError(
            "_convert_indices_from_csr_to_coo.out: out must be a Tensor, got "
            f"{type(out).__name__}"
        )
    return convert_indices_from_csr_to_coo(
        crow_indices,
        col_indices,
        out_int32=out_int32,
        transpose=transpose,
        out=out,
    )


def _convert_indices_from_csr_to_coo(
    crow_indices, col_indices, *, out_int32=False, transpose=False, out=None
):
    warnings.warn(
        "_convert_indices_from_csr_to_coo is deprecated "
        "and will be removed in a future release; "
        "use convert_indices_from_csr_to_coo instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return convert_indices_from_csr_to_coo(
        crow_indices, col_indices, out_int32=out_int32, transpose=transpose, out=out
    )


def _convert_indices_from_csr_to_coo_out(
    crow_indices, col_indices, *, out_int32=False, transpose=False, out
):
    warnings.warn(
        "_convert_indices_from_csr_to_coo_out is deprecated "
        "and will be removed in a future release; "
        "use convert_indices_from_csr_to_coo_out instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return convert_indices_from_csr_to_coo_out(
        crow_indices, col_indices, out_int32=out_int32, transpose=transpose, out=out
    )
