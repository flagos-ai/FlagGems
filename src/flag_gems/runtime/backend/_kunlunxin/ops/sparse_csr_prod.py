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

The generic implementation cannot compile on this backend:

* Its row / column / total product kernels carry a 1-D masked accumulator
  inside a ``while`` loop and reduce with ``tl.reduce(..., 0, _mul)`` over
  256 lanes.  On the XPU Triton backend that combination fails lowering
  (``TritonXPUMask`` / ``TritonXPULegalize`` ``OutOfResources: uni_sram``).
  The kernels here keep a 32-lane vector accumulator over a dynamic ``for``
  loop, clamp every load address instead of masking addresses, and reduce
  once after the loop (the shape that compiles and runs on this backend).
* Its ``dim=[0]`` path calls the generic ``sort`` (histogram radix sort),
  which also dies in ``TritonXPULegalize``.  This override uses the vendored
  XPU ``sort`` on compact ``int32`` column keys (the CSR column extent is a
  positive int32), rebuilds the group boundaries with an atomic-free
  first-occurrence flag plus the vendored ``nonzero``, and folds one program
  per kept column.
* Its ``dim=[1]`` path relied on the generic ``cumsum`` / ``nonzero`` /
  ``index_select``; the override uses the vendored equivalents and folds the
  kept rows through a trash-slot scatter so no masked discrete store is
  emitted.
* ``aten::_sparse_csr_prod.*`` has no working ``SparseCsrCUDA`` kernel on
  this stack (``cudaErrorInvalidDeviceFunction`` for every direct call, which
  the accuracy test's ``out`` descriptor construction and the benchmark's
  baseline both hit).  The three overloads are registered for the
  ``SparseCsrCUDA`` dispatch key at import time, mirroring the sibling
  ``sparse_softmax`` / ``ccol_indices_copy`` overrides.

Semantics match the generic operator: stored entries only, explicit stored
zeros drive the product to zero, reductions run in fp32 and round once to
the output dtype, and the output CSR structure follows the input layout.
"""

import logging

import torch
import triton
import triton.language as tl

from .cumsum import cumsum
from .index_select import index_select
from .nonzero import nonzero
from .sort import sort

logger = logging.getLogger(__name__)

_BLOCK = 32
_SCAN_BLOCK = 256


@triton.jit
def _mul(a, b):
    return a * b


@triton.jit
def _row_prod_kernel(crow_ptr, val_ptr, out_ptr, cnt_ptr, BLOCK: tl.constexpr):
    """One program per row: fold the row's contiguous CSR payload segment."""
    r = tl.program_id(0)
    lo = tl.load(crow_ptr + r).to(tl.int32)
    hi = tl.load(crow_ptr + r + 1).to(tl.int32)
    n = hi - lo
    acc = tl.full((BLOCK,), 1.0, tl.float32)
    loh = lo.to(tl.int64)
    for off in range(0, n, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        m = idx < n
        clamped = tl.where(m, idx, 0)
        v = tl.load(val_ptr + loh + clamped).to(tl.float32)
        acc = acc * tl.where(m, v, 1.0)
    res = tl.reduce(acc, 0, _mul)
    tl.store(out_ptr + r, res.to(out_ptr.dtype.element_ty))
    tl.store(cnt_ptr + r, tl.where(n > 0, 1, 0).to(tl.int32))


@triton.jit
def _segment_prod_kernel(
    bounds_ptr,
    col_ptr,
    val_ptr,
    out_val_ptr,
    out_col_ptr,
    BLOCK: tl.constexpr,
):
    """One program per kept column: fold its contiguous sorted segment."""
    i = tl.program_id(0)
    lo = tl.load(bounds_ptr + i).to(tl.int32)
    hi = tl.load(bounds_ptr + i + 1).to(tl.int32)
    n = hi - lo
    acc = tl.full((BLOCK,), 1.0, tl.float32)
    loh = lo.to(tl.int64)
    for off in range(0, n, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        m = idx < n
        clamped = tl.where(m, idx, 0)
        v = tl.load(val_ptr + loh + clamped).to(tl.float32)
        acc = acc * tl.where(m, v, 1.0)
    res = tl.reduce(acc, 0, _mul)
    tl.store(out_val_ptr + i, res.to(out_val_ptr.dtype.element_ty))
    tl.store(
        out_col_ptr + i,
        tl.load(col_ptr + loh).to(out_col_ptr.dtype.element_ty),
    )


@triton.jit
def _total_prod_kernel(val_ptr, out_ptr, N, BLOCK: tl.constexpr):
    """Fold the whole payload into one value (single program)."""
    acc = tl.full((BLOCK,), 1.0, tl.float32)
    for off in range(0, N, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        m = idx < N
        clamped = tl.where(m, idx, 0)
        v = tl.load(val_ptr + clamped).to(tl.float32)
        acc = acc * tl.where(m, v, 1.0)
    res = tl.reduce(acc, 0, _mul)
    tl.store(out_ptr, res.to(out_ptr.dtype.element_ty))


@triton.jit
def _to_i32_kernel(src_ptr, dst_ptr, N, BLOCK: tl.constexpr):
    """Cast the column-index buffer to int32 keys for the vendored sort."""
    pid = tl.program_id(0)
    idx = pid * BLOCK + tl.arange(0, BLOCK)
    m = idx < N
    safe = tl.minimum(idx, N - 1).to(tl.int64)
    v = tl.load(src_ptr + safe)
    tl.store(dst_ptr + idx.to(tl.int64), v.to(tl.int32), mask=m)


@triton.jit
def _cast_kernel(src_ptr, dst_ptr, N, BLOCK: tl.constexpr):
    """Cast the payload to the requested output dtype (native order)."""
    pid = tl.program_id(0)
    idx = pid * BLOCK + tl.arange(0, BLOCK)
    m = idx < N
    safe = tl.minimum(idx, N - 1).to(tl.int64)
    v = tl.load(src_ptr + safe)
    tl.store(
        dst_ptr + idx.to(tl.int64),
        v.to(dst_ptr.dtype.element_ty),
        mask=m,
    )


@triton.jit
def _seg_start_kernel(sorted_col_ptr, flag_ptr, nnz, BLOCK: tl.constexpr):
    """Flag the first entry of each column run in the sorted payload."""
    pid = tl.program_id(0)
    idx = pid * BLOCK + tl.arange(0, BLOCK)
    m = idx < nnz
    clamped = tl.where(m, idx, 0)
    c = tl.load(sorted_col_ptr + clamped)
    prev_idx = tl.where(idx > 0, idx - 1, 0)
    prev = tl.load(sorted_col_ptr + tl.where(m, prev_idx, 0))
    flag = tl.where(idx == 0, 1, (c != prev).to(tl.int32))
    flag = tl.where(m, flag, 0)
    tl.store(flag_ptr + idx, flag)


@triton.jit
def _set_pair_kernel(ptr, v0, v1):
    """Write a two-element crow pointer pair ``[v0, v1]``."""
    tl.store(ptr, v0)
    tl.store(ptr + 1, v1)


@triton.jit
def _set_scalar_kernel(ptr, idx, v):
    tl.store(ptr + idx, v)


@triton.jit
def _crow_from_prefix_kernel(prefix_ptr, crow_ptr, rows, BLOCK: tl.constexpr):
    """Build ``new_crow = [0] + prefix`` without a host round trip."""
    pid = tl.program_id(0)
    if pid == 0:
        tl.store(crow_ptr, 0)
    idx = pid * BLOCK + tl.arange(0, BLOCK)
    m = idx < rows
    safe = tl.minimum(idx, rows - 1)
    val = tl.load(prefix_ptr + safe.to(tl.int64))
    tl.store(
        crow_ptr + 1 + idx.to(tl.int64),
        val.to(crow_ptr.dtype.element_ty),
        mask=m,
    )


@triton.jit
def _compact_rows_kernel(
    prefix_ptr,
    prod_ptr,
    touched_ptr,
    kept_ptr,
    rows,
    trash,
    BLOCK: tl.constexpr,
):
    """Scatter each touched row's product into its compacted slot.

    Inactive lanes and empty rows are steered to the extra ``trash`` slot so
    the store itself stays unmasked (masked discrete stores are unreliable on
    this backend).
    """
    pid = tl.program_id(0)
    r = pid * BLOCK + tl.arange(0, BLOCK)
    m = r < rows
    safe = tl.where(m, r, 0).to(tl.int64)
    t = tl.load(touched_ptr + safe).to(tl.int32)
    pre = tl.load(prefix_ptr + safe).to(tl.int32)
    v = tl.load(prod_ptr + safe)
    dest = tl.where(m & (t > 0), pre - 1, trash).to(tl.int64)
    tl.store(kept_ptr + dest, v.to(kept_ptr.dtype.element_ty))


@triton.jit
def _fill_zero_kernel(ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    idx = pid * BLOCK + tl.arange(0, BLOCK)
    m = idx < N
    zero = tl.full((BLOCK,), 0, tl.int32).to(ptr.dtype.element_ty)
    tl.store(ptr + idx.to(tl.int64), zero, mask=m)


@triton.jit
def _copy1d_kernel(src_ptr, dst_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    idx = pid * BLOCK + tl.arange(0, BLOCK)
    m = idx < N
    safe = tl.minimum(idx, N - 1).to(tl.int64)
    v = tl.load(src_ptr + safe)
    tl.store(
        dst_ptr + idx.to(tl.int64),
        v.to(dst_ptr.dtype.element_ty),
        mask=m,
    )


def _empty(size, dtype, device):
    shape = (size,) if isinstance(size, int) else size
    return torch.empty(shape, dtype=dtype, device=device)


def _make_csr(crow, col, values, size):
    return torch.sparse_csr_tensor(
        crow, col, values, size, dtype=values.dtype, device=values.device
    )


def _copy_flat(dst, src):
    n = dst.numel()
    if n == 0:
        return
    d = dst.reshape(-1)
    s = src.reshape(-1)
    grid = (triton.cdiv(n, _SCAN_BLOCK),)
    _copy1d_kernel[grid](s, d, n, BLOCK=_SCAN_BLOCK)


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
    crow = self.crow_indices()
    col = self.col_indices()
    values = self.values()
    rows, cols = self.shape[-2], self.shape[-1]
    nnz = values.numel()
    out_dtype = values.dtype if dtype is None else dtype
    device = values.device

    if dtype is not None and out_dtype != values.dtype:
        cast_values = _empty(nnz, out_dtype, device)
        out_dtype = cast_values.dtype
        if nnz:
            grid = (triton.cdiv(nnz, _SCAN_BLOCK),)
            _cast_kernel[grid](values, cast_values, nnz, BLOCK=_SCAN_BLOCK)
        values = cast_values

    if dims == {1}:
        row_prod = _empty(rows, out_dtype, device)
        touched = _empty(rows, torch.int32, device)
        if rows:
            _row_prod_kernel[(rows,)](crow, values, row_prod, touched, BLOCK=_BLOCK)
            prefix = cumsum(touched, 0)
            nnz_out = int(prefix[rows - 1].item())
        else:
            prefix = _empty(0, torch.int32, device)
            nnz_out = 0
        new_crow = _empty(rows + 1, crow.dtype, device)
        if rows:
            grid = (triton.cdiv(rows, _SCAN_BLOCK),)
            _crow_from_prefix_kernel[grid](prefix, new_crow, rows, BLOCK=_SCAN_BLOCK)
        else:
            _set_scalar_kernel[(1,)](new_crow, 0, 0)
        if nnz_out:
            kept = _empty(nnz_out + 1, out_dtype, device)
            grid = (triton.cdiv(rows, _SCAN_BLOCK),)
            _compact_rows_kernel[grid](
                prefix, row_prod, touched, kept, rows, nnz_out, BLOCK=_SCAN_BLOCK
            )
            values_out = kept[:nnz_out]
            new_col = _empty(nnz_out, col.dtype, device)
            grid = (triton.cdiv(nnz_out, _SCAN_BLOCK),)
            _fill_zero_kernel[grid](new_col, nnz_out, BLOCK=_SCAN_BLOCK)
        else:
            values_out = _empty(0, out_dtype, device)
            new_col = _empty(0, col.dtype, device)
        return _make_csr(new_crow, new_col, values_out, (rows, 1))

    if dims == {0}:
        if nnz == 0:
            new_crow = _empty(2, crow.dtype, device)
            _set_pair_kernel[(1,)](new_crow, 0, 0)
            return _make_csr(
                new_crow,
                _empty(0, col.dtype, device),
                _empty(0, out_dtype, device),
                (1, cols),
            )
        # The column extent fits the int32 key domain on every realistic CSR
        # input; halving the radix width cuts the vendored sort roughly in half.
        if cols < 2**31:
            if col.dtype == torch.int32:
                keys = col
            else:
                keys = _empty(nnz, torch.int32, device)
                grid = (triton.cdiv(nnz, _SCAN_BLOCK),)
                _to_i32_kernel[grid](col, keys, nnz, BLOCK=_SCAN_BLOCK)
        else:
            keys = col
        sorted_col, order = sort(keys)
        sorted_values = index_select(values, 0, order)
        pad_n = triton.cdiv(nnz, _SCAN_BLOCK) * _SCAN_BLOCK
        flags = _empty(pad_n, torch.int32, device)
        grid = (triton.cdiv(pad_n, _SCAN_BLOCK),)
        _seg_start_kernel[grid](sorted_col, flags, nnz, BLOCK=_SCAN_BLOCK)
        starts = nonzero(flags).reshape(-1)
        nseg = starts.numel()
        bounds = _empty(nseg + 1, torch.int64, device)
        if nseg:
            g2 = (triton.cdiv(nseg, _SCAN_BLOCK),)
            _copy1d_kernel[g2](starts, bounds, nseg, BLOCK=_SCAN_BLOCK)
            _set_scalar_kernel[(1,)](bounds, nseg, nnz)
        out_val = _empty(nseg, out_dtype, device)
        out_col = _empty(nseg, col.dtype, device)
        _segment_prod_kernel[(nseg,)](
            bounds,
            sorted_col,
            sorted_values,
            out_val,
            out_col,
            BLOCK=_BLOCK,
        )
        new_crow = _empty(2, crow.dtype, device)
        _set_pair_kernel[(1,)](new_crow, 0, nseg)
        return _make_csr(new_crow, out_col, out_val, (1, cols))

    # Fully reduced: a single stored value, present only when anything is stored.
    new_crow = _empty(2, crow.dtype, device)
    if nnz:
        kept = _empty(1, out_dtype, device)
        _total_prod_kernel[(1,)](values, kept, nnz, BLOCK=_BLOCK)
        new_col = _empty(1, col.dtype, device)
        _set_pair_kernel[(1,)](new_crow, 0, 1)
        _set_scalar_kernel[(1,)](new_col, 0, 0)
        return _make_csr(new_crow, new_col, kept, (1, 1))
    _set_pair_kernel[(1,)](new_crow, 0, 0)
    return _make_csr(
        new_crow,
        _empty(0, col.dtype, device),
        _empty((), out_dtype, device),
        (1, 1),
    )


def sparse_csr_prod_out(self, dim, keepdim=False, *, dtype=None, out):
    """Out form: rewrite ``out`` with the reduced descriptor and return it."""
    logger.debug("GEMS SPARSE_CSR_PROD OUT")
    built = sparse_csr_prod(self, dim, keepdim, dtype=dtype)
    if (
        out.layout != torch.sparse_csr
        or out.shape != built.shape
        or out._nnz() != built._nnz()
    ):
        raise RuntimeError(
            "sparse CSR out must have the result shape and stored-element count"
        )
    _copy_flat(out.crow_indices(), built.crow_indices())
    _copy_flat(out.col_indices(), built.col_indices())
    _copy_flat(out.values(), built.values())
    return out


# ``aten::_sparse_csr_prod.*`` carries no working SparseCsrCUDA kernel on this
# stack (direct calls raise cudaErrorInvalidDeviceFunction).  Register the
# three overloads for the sparse dispatch key at import time so the ATen
# overloads -- and the accuracy test's ``out`` descriptor construction -- run
# the Gems implementation; same process-global pattern as the sibling
# ``sparse_softmax`` override.  ``use_gems()`` re-registers the same functions.
_sparse_csr_prod_aten_lib = torch.library.Library("aten", "IMPL")
_sparse_csr_prod_aten_lib.impl(
    "_sparse_csr_prod", sparse_csr_prod, "SparseCsrCUDA", allow_override=True
)
_sparse_csr_prod_aten_lib.impl(
    "_sparse_csr_prod.dim_dtype",
    sparse_csr_prod,
    "SparseCsrCUDA",
    allow_override=True,
)
_sparse_csr_prod_aten_lib.impl(
    "_sparse_csr_prod.dim_dtype_out",
    sparse_csr_prod_out,
    "SparseCsrCUDA",
    allow_override=True,
)
