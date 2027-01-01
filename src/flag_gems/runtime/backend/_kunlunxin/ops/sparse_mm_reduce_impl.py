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
"""``aten::_sparse_mm.reduce``: SpMM plus a per-row reduction.

CSR, COO, and CSC inputs are normalised to a CSR view on device; BSR/BSC are
rejected. For ``reduce == "sum"`` with a finite dense operand, entries are
scattered into a zeroed ``(M, K)`` image and multiplied via the in-tree matmul,
recomputing any non-canonical rows (duplicate or unsorted columns) entry by
entry in fp32. Non-finite operands and other reductions run the entry-wise
reduction kernel.
"""

import logging
import warnings

import torch
import triton
import triton.language as tl

from flag_gems.ops.sparse_mm_reduce_impl import _sparse_mm_reduce_impl_kernel
from flag_gems.runtime import torch_device_fn

from ..utils.sparse_index import (
    coalesce_triplets,
    csc_entry_columns,
    csr_to_dense_and_status,
    flag_noncanonical_rows,
    gather,
    row_pointers_from_sorted,
)
from .mm import mm as _gems_mm
from .sort import sort as _sort

logger = logging.getLogger(__name__)


_SPARSE_MM_REDUCE_IMPL_DTYPES = {
    torch.float16,
    torch.bfloat16,
    torch.float32,
}

_REDUCE_CODES = {
    "sum": 0,
    "mean": 1,
    "amax": 2,
    "amin": 3,
    "max": 2,
    "min": 3,
}

_BLOCK_N = 64


@triton.jit(do_not_specialize=["N"])
def _repair_rows_kernel(
    crow_ptr,
    col_ptr,
    val_ptr,
    flags_ptr,
    other_ptr,
    out_ptr,
    N,
    stride_other_k,
    stride_other_n,
    stride_out_m,
    stride_out_n,
    BLOCK_N: tl.constexpr,
):
    """Recompute flagged non-canonical rows entry by entry in fp32."""
    r = tl.program_id(0)
    if tl.load(flags_ptr + r) != 0:
        jt = tl.program_id(1)
        start = tl.load(crow_ptr + r).to(tl.int64)
        end = tl.load(crow_ptr + r + 1).to(tl.int64)
        j = jt * BLOCK_N + tl.arange(0, BLOCK_N)
        jmask = j < N
        col_off = (tl.minimum(j, N - 1) * stride_other_n).to(tl.int64)
        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for e in range(start, end):
            c = tl.load(col_ptr + e).to(tl.int64)
            v = tl.load(val_ptr + e).to(tl.float32)
            b = tl.load(other_ptr + c * stride_other_k + col_off).to(tl.float32)
            acc += b * v
        cos = (
            r.to(tl.int64) * stride_out_m
            + (tl.minimum(j, N - 1) * stride_out_n).to(tl.int64)
        ).to(tl.int64)
        tl.store(out_ptr + cos, acc.to(out_ptr.dtype.element_ty), mask=jmask)


def _csr_view(sparse):
    """``(crow, col, values)`` of any supported sparse layout."""
    layout = sparse.layout
    if layout == torch.sparse_csr:
        return sparse.crow_indices(), sparse.col_indices(), sparse.values()

    M = sparse.shape[0]

    if layout == torch.sparse_coo:
        # ``indices()``/``values()`` reject an uncoalesced tensor, so the raw
        # entry arrays are read and merged by the device kernels instead.
        coalesced = sparse.is_coalesced()
        indices = sparse.indices() if coalesced else sparse._indices()
        values = sparse.values() if coalesced else sparse._values()
        rows, cols = indices[0], indices[1]
        if not coalesced:
            rows, cols, values = coalesce_triplets(rows, cols, values, sparse.shape[1])
        crow = row_pointers_from_sorted(rows.to(torch.int32), M)
        return crow, cols, values

    if layout == torch.sparse_csc:
        ccol = sparse.ccol_indices().to(torch.int32)
        # ``_nnz()`` returns the stored-entry count without materialising the
        # index arrays; the public accessors are not needed for this count.
        nnz = sparse._nnz()
        cols = csc_entry_columns(ccol, nnz)
        rows = sparse.row_indices()
        values = sparse.values()
        if nnz:
            sorted_rows, perm = _sort(rows.to(torch.int32))
            perm = perm.to(torch.int32)
            cols = gather(cols, perm)
            values = gather(values, perm)
        else:
            sorted_rows = rows.to(torch.int32)
        crow = row_pointers_from_sorted(sorted_rows, M)
        return crow, cols, values

    if layout in (torch.sparse_bsr, torch.sparse_bsc):
        raise NotImplementedError(
            "_sparse_mm_reduce_impl: BSR/BSC layouts are not supported on this "
            "backend; convert to CSR first"
        )

    raise RuntimeError(
        f"_sparse_mm_reduce_impl: Expected self to have a sparse layout, but "
        f"got {sparse.layout}"
    )


def sparse_mm_reduce_impl(self, other, reduce="sum"):
    logger.debug("GEMS_KUNLUNXIN SPARSE_MM_REDUCE_IMPL")

    if self.layout == torch.strided:
        raise NotImplementedError(
            f"Could not run '_sparse_mm_reduce_impl' with arguments from the "
            f"'{self.layout}' backend. This could be because the operator "
            f"doesn't exist for this backend, or was omitted during the "
            f"selective/custom build process"
        )
    if other.layout != torch.strided:
        raise RuntimeError(
            f"_sparse_mm_reduce_impl: Expected other to have strided layout, "
            f"but got {other.layout}"
        )
    if self.dim() != 2:
        raise RuntimeError(
            f"sparse_mm_reduce: expected self to be a 2-D tensor, got "
            f"{self.dim()}-D tensor."
        )
    if self.dense_dim() != 0:
        raise RuntimeError("sparse_mm_reduce: expected non-hybrid self tensor.")
    if other.dim() != 2 or other.shape[0] != self.shape[1]:
        raise RuntimeError(
            f"Expected a tensor of dimension 2 and tensor.size[0] == "
            f"{self.shape[1]} but got: dimension {other.dim()} and "
            f"tensor.size[0] = {other.shape[0]}"
        )

    if reduce not in _REDUCE_CODES:
        raise RuntimeError(
            f"reduce argument must be either sum, prod, mean, amax or amin, "
            f"got {reduce}"
        )

    if self.dtype not in _SPARSE_MM_REDUCE_IMPL_DTYPES:
        raise RuntimeError(f'"spmm_reduce_kernel" not implemented for {self.dtype!r}')
    if self.dtype != other.dtype:
        raise RuntimeError(
            f"Expected tensor for argument #1 'other' to have scalar type "
            f"{self.dtype} but got {other.dtype}"
        )

    M = self.shape[0]
    N = other.shape[1]

    arg_out = torch.empty((0,), dtype=torch.int64, device=other.device)
    if M == 0 or N == 0:
        return (
            torch.empty((M, N), dtype=other.dtype, device=other.device),
            arg_out,
        )

    crow, col, val = _csr_view(self)
    K = self.shape[1]
    if K == 0 or int(val.numel()) == 0:
        return (
            torch.zeros((M, N), dtype=other.dtype, device=other.device),
            arg_out,
        )

    if reduce == "sum":
        dense, status = csr_to_dense_and_status(crow, col, val, other, M, K)
        out = _gems_mm(dense, other)
        nonfinite, noncanonical = (int(v) for v in status.tolist())
        if nonfinite == 0:
            if noncanonical != 0:
                flags = flag_noncanonical_rows(crow, col, M)
                with torch_device_fn.device(other.device):
                    _repair_rows_kernel[(M, triton.cdiv(N, _BLOCK_N))](
                        crow,
                        col,
                        val,
                        flags,
                        other,
                        out,
                        N,
                        other.stride(0),
                        other.stride(1),
                        out.stride(0),
                        out.stride(1),
                        BLOCK_N=_BLOCK_N,
                        num_warps=4,
                    )
            return out, arg_out

    out = torch.empty((M, N), dtype=other.dtype, device=other.device)
    block_n = min(triton.next_power_of_2(N), _BLOCK_N)
    grid = (M, triton.cdiv(N, block_n))
    with torch_device_fn.device(other.device):
        _sparse_mm_reduce_impl_kernel[grid](
            crow,
            col,
            val,
            other,
            out,
            M,
            N,
            other.stride(0),
            other.stride(1),
            out.stride(0),
            out.stride(1),
            IS_FP64=other.dtype == torch.float64,
            REDUCE=_REDUCE_CODES[reduce],
            BLOCK_N=block_n,
            num_warps=4,
        )
    return out, arg_out


def _sparse_mm_reduce_impl(self, other, reduce="sum"):
    warnings.warn(
        "_sparse_mm_reduce_impl is deprecated "
        "and will be removed in a future release; "
        "use sparse_mm_reduce_impl instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return sparse_mm_reduce_impl(self, other, reduce)
