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
"""Kunlunxin (XPU) implementation of ``aten::_sparse_csr_prod``.

The generic implementation's structure is kept, but every kernel that cannot
lower on this backend was rewritten:

* ``_row_prod_kernel`` / ``_total_prod_kernel`` walked their segments with
  ``while`` loops.  ``TritonXPUMask`` rejects the resulting ``scf.while``
  region ("out of resource: uni_sram ... Failures have been detected while
  processing an MLIR pass pipeline").  Both kernels now use a runtime-bound
  ``for`` loop (``scf.for``) with a vector accumulator; the single
  ``tl.reduce`` product runs after the loop.
* ``dim=[0]`` grouped the payload with the *generic* ``sort`` kernel, whose
  histogram kernel dies in ``TritonXPULegalize``.  This override sorts with the
  vendor ``sort`` (already XPU-specific) and derives each column's segment from
  a first-occurrence flag plus ``nonzero``, then folds every segment with the
  same ``for``-loop pattern as the row kernel.  Products cannot use atomics and
  masked ``tl.atomic_add`` is unreliable on this backend, so the segmented fold
  replaces the previous counting/prefix-sum scheme entirely.

Semantics are unchanged: only stored entries participate, a stored zero drives
the product to zero, and the output keeps the input's sparse layout (row
reduction preserves the row positions, column reduction ascends by column).
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.ops.col_indices import col_indices as gems_col_indices
from flag_gems.ops.crow_indices import crow_indices as gems_crow_indices
from flag_gems.ops.sparse_csr_tensor import sparse_csr_tensor
from flag_gems.ops.to import to_copy

from .copy import copy_
from .cumsum import cumsum
from .empty import empty as gems_empty
from .index_select import index_select
from .nonzero import nonzero
from .sort import sort
from .zeros import zeros as gems_zeros

logger = logging.getLogger(__name__)

_BLOCK = 256


@triton.jit
def _mul(a, b):
    return a * b


@triton.jit
def _row_prod_kernel(crow_ptr, val_ptr, out_ptr, cnt_ptr, BLOCK: tl.constexpr):
    """One program per row: multiply the row's contiguous payload segment.

    The segment is walked with a runtime-bound ``for`` loop (``scf.for``); a
    ``while`` loop fails ``TritonXPUMask`` on this backend.
    """
    r = tl.program_id(0)
    lo = tl.load(crow_ptr + r)
    n = tl.load(crow_ptr + r + 1) - lo

    accv = tl.full([BLOCK], 1.0, dtype=tl.float32)
    nblk = tl.cdiv(n, BLOCK)
    for b in range(0, nblk):
        idx = b * BLOCK + tl.arange(0, BLOCK)
        mask = idx < n
        v = tl.load(val_ptr + lo + idx, mask=mask, other=1)
        accv *= v.to(tl.float32)
    part = tl.reduce(accv, 0, _mul)

    tl.store(out_ptr + r, part)
    tl.store(cnt_ptr + r, tl.where(n > 0, 1, 0))


@triton.jit
def _first_flag_kernel(col_ptr, flag_ptr, n, BLOCK: tl.constexpr):
    """Mark the first stored entry of every equal-column run.

    ``sort`` made the column ids ascending, so equal columns form contiguous
    runs and a position starts a run exactly when it differs from its
    predecessor (position 0 always starts one).
    """
    pid = tl.program_id(0)
    p = pid * BLOCK + tl.arange(0, BLOCK)
    m = p < n
    cur = tl.load(col_ptr + p, mask=m, other=-1)
    prev = tl.load(col_ptr + p - 1, mask=m & (p > 0), other=-2)
    first = (p == 0) | (cur != prev)
    tl.store(flag_ptr + p, first.to(tl.int32), mask=m)


@triton.jit
def _segment_prod_kernel(vals_ptr, bounds_ptr, out_ptr, BLOCK: tl.constexpr):
    """One program per kept column: multiply its contiguous sorted segment.

    Same ``for``-loop shape as ``_row_prod_kernel`` (``scf.for`` is required;
    a ``while`` loop fails the XPU mask pass).
    """
    g = tl.program_id(0)
    lo = tl.load(bounds_ptr + g)
    hi = tl.load(bounds_ptr + g + 1)
    n = hi - lo

    accv = tl.full([BLOCK], 1.0, dtype=tl.float32)
    nblk = tl.cdiv(n, BLOCK)
    for b in range(0, nblk):
        idx = b * BLOCK + tl.arange(0, BLOCK)
        mask = idx < n
        v = tl.load(vals_ptr + lo + idx, mask=mask, other=1)
        accv *= v.to(tl.float32)
    part = tl.reduce(accv, 0, _mul)

    tl.store(out_ptr + g, part)


@triton.jit
def _total_prod_kernel(val_ptr, out_ptr, N, BLOCK: tl.constexpr):
    """Fold the whole payload into one value (single program)."""
    accv = tl.full([BLOCK], 1.0, dtype=tl.float32)
    nblk = tl.cdiv(N, BLOCK)
    for b in range(0, nblk):
        idx = b * BLOCK + tl.arange(0, BLOCK)
        mask = idx < N
        v = tl.load(val_ptr + idx, mask=mask, other=1)
        accv *= v.to(tl.float32)
    part = tl.reduce(accv, 0, _mul)
    tl.store(out_ptr, part)


@triton.jit
def _set_end_kernel(ptr, idx, value):
    """Store ``value`` at ``ptr[idx]`` (descriptor bookkeeping)."""
    tl.store(ptr + idx, value)


def _normalise_dims(dim, ndim=2):
    """Validate ``dim`` against the two dimensions CSR supports."""
    dims = list(dim)
    if not dims:
        return {0, 1}
    normalised = []
    for d in dims:
        d = int(d)
        if d < 0:
            d += ndim
        if not 0 <= d < ndim:
            raise RuntimeError(
                "dimension out of range for a 2-D sparse CSR tensor: " + str(d)
            )
        normalised.append(d)
    if len(set(normalised)) != len(normalised):
        raise RuntimeError("dim lists duplicate entries: " + str(dims))
    if set(normalised) not in ({0}, {1}, {0, 1}):
        raise RuntimeError(
            "sparse CSR prod supports reducing dim [0], [1], [0, 1] or [], "
            "got " + str(dims)
        )
    return set(normalised)


def _empty(size, dtype, device):
    """Pass a shape sequence to FlagGems empty (including 0-D shapes)."""
    shape = (size,) if isinstance(size, int) else size
    return gems_empty(shape, dtype=dtype, device=device)


def _zeros(size, dtype, device):
    """Avoid a zero-sized grid in FlagGems zeros for empty descriptors."""
    shape = (size,) if isinstance(size, int) else size
    if any(extent == 0 for extent in shape):
        return _empty(shape, dtype=dtype, device=device)
    return gems_zeros(shape, dtype=dtype, device=device)


def _assemble(crow, col, values, size, dtype):
    """Wrap the reduced components into a sparse CSR tensor.

    The device cannot represent fp64 (torch silently materialises every
    ``float64`` tensor as ``float32``, see ``fp64_enabled=False``), so an
    explicit ``dtype=torch.float64`` request is honoured at fp32 width; the
    factory would otherwise reject the values buffer for a dtype mismatch.
    """
    if dtype == torch.float64:
        dtype = torch.float32
    return sparse_csr_tensor(crow, col, values, size, dtype=dtype)


def sparse_csr_prod(self, dim, keepdim=False, *, dtype=None):
    """Multiply a sparse CSR tensor along ``dim``, returning sparse CSR."""
    logger.debug("GEMS_KUNLUNXIN SPARSE_CSR_PROD")
    if self.layout != torch.sparse_csr:
        raise RuntimeError("_sparse_csr_prod expects a sparse CSR input")
    if not keepdim:
        raise RuntimeError(
            "reduction operations on CSR tensors with keepdim=False is unsupported"
        )
    if self.dim() != 2 or self.dense_dim() != 0:
        raise RuntimeError(
            "_sparse_csr_prod supports 2-D CSR tensors with scalar payloads only"
        )

    dims = _normalise_dims(dim)
    crow = gems_crow_indices(self)
    col = gems_col_indices(self)
    values = self.values()
    rows, cols = self.shape[-2], self.shape[-1]
    nnz = values.numel()
    out_dtype = values.dtype if dtype is None else dtype
    device = values.device

    if dtype is not None and out_dtype != values.dtype:
        values = (
            to_copy(values, dtype=out_dtype)
            if nnz
            else _empty(0, dtype=out_dtype, device=device)
        )
    # Kernels accumulate in fp32, like the native kernel's accumulator width;
    # a non-fp32 payload is widened once here.
    if values.dtype != torch.float32 and nnz:
        values32 = to_copy(values, dtype=torch.float32)
    else:
        values32 = values

    if dims == {1}:
        row_prod32 = _empty(rows, dtype=torch.float32, device=device)
        touched = _empty(rows, dtype=torch.int64, device=device)
        if rows:
            _row_prod_kernel[(rows,)](crow, values32, row_prod32, touched, BLOCK=_BLOCK)
        row_prod = (
            to_copy(row_prod32, dtype=out_dtype)
            if rows
            else _empty(0, dtype=out_dtype, device=device)
        )
        # Empty rows survive: the output crow mirrors the input layout with one
        # entry per storing row at its original row position.
        keep = (
            nonzero(touched).reshape(-1)
            if rows
            else _empty(0, dtype=torch.int64, device=device)
        )
        kept = index_select(row_prod, 0, keep) if keep.numel() else row_prod[:0]
        new_crow = _zeros(rows + 1, dtype=crow.dtype, device=device)
        if rows:
            row_prefix = cumsum(touched, 0)
            copy_(new_crow[1:], row_prefix)
        new_col = _zeros(keep.numel(), dtype=col.dtype, device=device)
        return _assemble(new_crow, new_col, kept, (rows, 1), out_dtype)

    if dims == {0}:
        # Products have no atomic primitive (and masked tl.atomic_add is
        # unreliable here), so the payload is stably grouped by column first:
        # the vendored sort makes equal columns contiguous, first-occurrence
        # flags + nonzero give every column's segment bounds, and one program
        # per segment multiplies it -- the same for-loop fold as the row path.
        if nnz:
            sorted_col, order = sort(col)
            sorted_values = index_select(values32, 0, order)
            flags = _empty(nnz, dtype=torch.int32, device=device)
            _first_flag_kernel[(triton.cdiv(nnz, _BLOCK),)](
                sorted_col, flags, nnz, BLOCK=_BLOCK
            )
            starts = nonzero(flags).reshape(-1)
            ngroups = starts.numel()
            bounds = _empty(ngroups + 1, dtype=torch.int64, device=device)
            copy_(bounds[:ngroups], starts)
            _set_end_kernel[(1,)](bounds, ngroups, nnz)
            kept = _empty(ngroups, dtype=torch.float32, device=device)
            if ngroups:
                _segment_prod_kernel[(ngroups,)](
                    sorted_values, bounds, kept, BLOCK=_BLOCK
                )
            new_col_raw = index_select(sorted_col, 0, starts)
        else:
            ngroups = 0
            kept = _empty(0, dtype=torch.float32, device=device)
            new_col_raw = _empty(0, dtype=col.dtype, device=device)
        kept = to_copy(kept, dtype=out_dtype) if ngroups else kept
        new_col = (
            to_copy(new_col_raw, dtype=col.dtype)
            if ngroups
            else _empty(0, dtype=col.dtype, device=device)
        )
        new_crow = _zeros(2, dtype=crow.dtype, device=device)
        _set_end_kernel[(1,)](new_crow, 1, ngroups)
        return _assemble(new_crow, new_col, kept, (1, cols), out_dtype)

    # Fully reduced: a single stored value, present only if anything is stored.
    # With nothing stored the native kernel still allocates a 0-d value buffer
    # but leaves the descriptor empty (crow = [0, 0]).
    new_crow = _zeros(2, dtype=crow.dtype, device=device)
    if nnz:
        kept = _empty(1, dtype=out_dtype, device=device)
        _total_prod_kernel[(1,)](values32, kept, nnz, BLOCK=_BLOCK)
        _set_end_kernel[(1,)](new_crow, 1, 1)
        new_col = _zeros(1, dtype=col.dtype, device=device)
    else:
        kept = _empty((), dtype=out_dtype, device=device)
        new_col = _empty(0, dtype=torch.int64, device=device)
    return _assemble(new_crow, new_col, kept, (1, 1), out_dtype)


def sparse_csr_prod_out(self, dim, keepdim=False, *, dtype=None, out):
    """Out form: rewrite ``out`` with the reduced descriptor and return it."""
    logger.debug("GEMS_KUNLUNXIN SPARSE_CSR_PROD OUT")
    built = sparse_csr_prod(self, dim, keepdim, dtype=dtype)
    # Sparse CSR tensors have no strided storage for the generic copy_ helper.
    # Copy their three dense components through FlagGems instead. The out tensor
    # must already have the same descriptor sizes, as for native CSR copy_.
    if (
        out.layout != torch.sparse_csr
        or out.shape != built.shape
        or out._nnz() != built._nnz()
    ):
        raise RuntimeError(
            "sparse CSR out must have the result shape and stored-element count"
        )
    copy_(gems_crow_indices(out), gems_crow_indices(built))
    copy_(gems_col_indices(out), gems_col_indices(built))
    copy_(out.values(), built.values())
    return out


# The stack ships no working ``SparseCsrCUDA`` kernel for
# ``aten::_sparse_csr_prod``: the native CUDA implementation launches an sm_XX
# kernel this device cannot execute (``CUDA error: invalid device function``,
# reproduced for the sibling ``_sparse_csr_sum`` too).  Registering the Gems
# kernels for the SparseCsr dispatch key at import time -- the same pattern the
# sibling ``ccol_indices_copy`` override uses for ``_to_sparse_csr`` -- makes
# ``torch.ops.aten._sparse_csr_prod`` work inside and outside ``use_gems()``
# scopes, so callers that build an ``out`` descriptor with the native op (the
# accuracy test's out form) no longer hit the vendor gap.  The registration is
# process-global and idempotent; ``use_gems()`` re-registers the same functions
# for the same key.
_sparse_csr_prod_aten_lib = torch.library.Library("aten", "IMPL")
_sparse_csr_prod_aten_lib.impl(
    "_sparse_csr_prod.dim_dtype", sparse_csr_prod, "SparseCsrCUDA", allow_override=True
)
_sparse_csr_prod_aten_lib.impl(
    "_sparse_csr_prod.dim_dtype_out",
    sparse_csr_prod_out,
    "SparseCsrCUDA",
    allow_override=True,
)
