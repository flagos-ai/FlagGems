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
"""``_sparse_addmm`` / ``_sparse_addmm.out`` on Kunlunxin.

The operator computes ``beta * self + alpha * (mat1 @ mat2)`` where ``mat1``
is a sparse 2-D tensor (CSR / CSC / COO) and ``self`` / ``mat2`` are dense.
Two device paths share the same validation and epilogue:

* **dense path**: the stored entries are scattered into an ``M x K`` buffer by
  a device kernel and multiplied with a ``tl.dot`` GEMM whose epilogue applies
  ``alpha`` / ``beta``.  This is the path used for the benchmark and test
  shapes (CSR/CSC/COO), with every layout reduced to row/col/value arrays on
  device (no host-side torch compute).
* **row path**: one program per (row, column tile) walks the row segment and
  accumulates ``val[e] * mat2[col[e], :]``.  Used when the dense image would
  be too large to materialise and for float64.  The column tile is capped at
  64 lanes: on this backend a 128-lane row tile fails the unroll-control pass
  and the fp16 payload only lowers at <= 64 lanes.
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils import triton_lang_extension as ext

from ..utils.sparse_index import (
    coalesce_triplets,
    csc_entry_columns,
    row_pointers_from_sorted,
)

logger = logging.getLogger(__name__)

_SUPPORTED_DTYPES = {
    torch.float16,
    torch.bfloat16,
    torch.float32,
    torch.float64,
}
# Densest buffer the dense path may allocate, in elements (~64 MiB of fp32).
_DENSE_LIMIT = 1 << 24
# Column tile of the row fallback.  A 128-wide tile does not lower here and
# the fp16 payload only compiles at <= 64 lanes.
_ROW_BLOCK_N = 64
# Lanes per scatter program.
_SCATTER_BLOCK = 128


@triton.jit(do_not_specialize=["K"])
def _scatter_csr_kernel(
    crow_ptr,
    col_ptr,
    val_ptr,
    dense_ptr,
    K,
    BLOCK: tl.constexpr,
):
    """Scatter one CSR row's stored entries into the dense ``M x K`` buffer."""
    r = tl.program_id(0)
    row64 = r.to(tl.int64)
    start = tl.load(crow_ptr + row64).to(tl.int64)
    end = tl.load(crow_ptr + row64 + 1).to(tl.int64)
    base = row64 * K.to(tl.int64)
    offs = tl.arange(0, BLOCK)
    n_chunks = tl.cdiv(end - start, BLOCK)
    for i in range(0, n_chunks):
        e = start + i * BLOCK + offs
        m = e < end
        c = tl.load(col_ptr + e, mask=m, other=0).to(tl.int64)
        v = tl.load(val_ptr + e, mask=m, other=0)
        tl.store(dense_ptr + base + c, v, mask=m)


@triton.jit(do_not_specialize=["K", "n"])
def _scatter_entries_kernel(
    rows_ptr,
    cols_ptr,
    vals_ptr,
    dense_ptr,
    K,
    n,
    BLOCK: tl.constexpr,
):
    """Scatter COO/CSC ``(row, col, val)`` triplets into a dense buffer."""
    pid = tl.program_id(0)
    i = pid * BLOCK + tl.arange(0, BLOCK)
    m = i < n
    r = tl.load(rows_ptr + i, mask=m, other=0).to(tl.int64)
    c = tl.load(cols_ptr + i, mask=m, other=0).to(tl.int64)
    v = tl.load(vals_ptr + i, mask=m, other=0)
    tl.store(dense_ptr + r * K.to(tl.int64) + c, v, mask=m)


@libentry()
@triton.jit(
    do_not_specialize=[
        "M",
        "N",
        "K",
        "sbk",
        "sbn",
        "sbm",
        "sbn2",
        "som",
        "son",
        "alpha",
        "beta",
    ]
)
def _sparse_addmm_gemm_kernel(
    A,
    B,
    bias_ptr,
    out_ptr,
    M,
    N,
    K,
    sbk,
    sbn,
    sbm,
    sbn2,
    som,
    son,
    alpha,
    beta,
    BIAS_MODE: tl.constexpr,
    TILE_M: tl.constexpr,
    TILE_N: tl.constexpr,
    TILE_K: tl.constexpr,
):
    """``out = alpha * (A @ B) + beta * bias`` over dense ``A`` / strided ``B``.

    ``BIAS_MODE`` selects how the broadcast bias is read: 0 none, 1 row
    broadcast (``stride_m == 0``), 2 column/scalar broadcast
    (``stride_n == 0``), 3 full 2-D.  The broadcast modes read a 1-D vector and
    let the tile broadcast it: a 2-D strided load whose inner stride is the
    runtime value 0 is mis-lowered on this backend.
    """
    pid_m = ext.program_id(0)
    pid_n = ext.program_id(1)
    offs_m = pid_m * TILE_M + tl.arange(0, TILE_M)
    offs_n = pid_n * TILE_N + tl.arange(0, TILE_N)
    offs_k = tl.arange(0, TILE_K)
    mask_m = offs_m < M
    mask_n = offs_n < N
    K64 = K.to(tl.int64)
    offs_m64 = offs_m.to(tl.int64)
    offs_n64 = offs_n.to(tl.int64)
    sk = sbk.to(tl.int64)
    sn = sbn.to(tl.int64)

    acc = tl.zeros((TILE_M, TILE_N), dtype=tl.float32)
    for k0 in range(0, tl.cdiv(K, TILE_K)):
        kk = k0 * TILE_K + offs_k
        mk = kk < K
        kk64 = kk.to(tl.int64)
        a = tl.load(
            A + offs_m64[:, None] * K64 + kk64[None, :],
            mask=mask_m[:, None] & mk[None, :],
            other=0.0,
        )
        b = tl.load(
            B + kk64[:, None] * sk + offs_n64[None, :] * sn,
            mask=mk[:, None] & mask_n[None, :],
            other=0.0,
        )
        acc += tl.dot(a, b, out_dtype=tl.float32, allow_tf32=False)

    if alpha != 1.0:
        acc = acc * alpha
    if BIAS_MODE == 1:
        bias_n = tl.load(
            bias_ptr + offs_n64 * sbn2.to(tl.int64),
            mask=mask_n,
            other=0.0,
        ).to(tl.float32)
        if beta != 1.0:
            bias_n = bias_n * beta
        acc = acc + bias_n[None, :]
    elif BIAS_MODE == 2:
        bias_m = tl.load(
            bias_ptr + offs_m64 * sbm.to(tl.int64),
            mask=mask_m,
            other=0.0,
        ).to(tl.float32)
        if beta != 1.0:
            bias_m = bias_m * beta
        acc = acc + bias_m[:, None]
    elif BIAS_MODE == 3:
        bias_v = tl.load(
            bias_ptr
            + offs_m64[:, None] * sbm.to(tl.int64)
            + offs_n64[None, :] * sbn2.to(tl.int64),
            mask=mask_m[:, None] & mask_n[None, :],
            other=0.0,
        ).to(tl.float32)
        if beta != 1.0:
            bias_v = bias_v * beta
        acc = acc + bias_v
    tl.store(
        out_ptr
        + offs_m64[:, None] * som.to(tl.int64)
        + offs_n64[None, :] * son.to(tl.int64),
        acc.to(out_ptr.dtype.element_ty),
        mask=mask_m[:, None] & mask_n[None, :],
    )


@libentry()
@triton.jit(
    do_not_specialize=[
        "N",
        "stride_m2_k",
        "stride_m2_n",
        "stride_self_m",
        "stride_self_n",
        "stride_out_m",
        "stride_out_n",
        "alpha",
        "beta",
    ]
)
def _sparse_addmm_row_kernel(
    crow_ptr,
    col_ptr,
    val_ptr,
    mat2_ptr,
    self_ptr,
    out_ptr,
    N,
    stride_m2_k,
    stride_m2_n,
    stride_self_m,
    stride_self_n,
    stride_out_m,
    stride_out_n,
    alpha,
    beta,
    HAS_BIAS: tl.constexpr,
    IS_FP64: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Row-segment SpMM: ``out[r, :] = alpha * sum_e val[e] * mat2[col[e], :]``."""
    row = ext.program_id(0)
    rn = ext.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    rmask = rn < N
    row64 = row.to(tl.int64)
    sk = stride_m2_k.to(tl.int64)
    sn = stride_m2_n.to(tl.int64)
    rn64 = rn.to(tl.int64)

    acc_dtype = tl.float64 if IS_FP64 else tl.float32
    acc = tl.zeros((BLOCK_N,), dtype=acc_dtype)
    start = tl.load(crow_ptr + row64).to(tl.int64)
    end = tl.load(crow_ptr + row64 + 1).to(tl.int64)
    for e in range(start, end):
        c = tl.load(col_ptr + e).to(tl.int64)
        v = tl.load(val_ptr + e).to(acc_dtype)
        b = tl.load(mat2_ptr + c * sk + rn64 * sn, mask=rmask, other=0.0).to(acc_dtype)
        acc += b * v
    if alpha != 1.0:
        acc = acc * alpha

    if HAS_BIAS:
        bias = tl.load(
            self_ptr
            + row64 * stride_self_m.to(tl.int64)
            + rn64 * stride_self_n.to(tl.int64),
            mask=rmask,
            other=0.0,
        ).to(acc_dtype)
        if beta != 1.0:
            bias = bias * beta
        acc += bias

    tl.store(
        out_ptr + row64 * stride_out_m.to(tl.int64) + rn64 * stride_out_n.to(tl.int64),
        acc.to(out_ptr.dtype.element_ty),
        mask=rmask,
    )


@libentry()
@triton.jit(
    do_not_specialize=[
        "N",
        "stride_self_m",
        "stride_self_n",
        "stride_out_m",
        "stride_out_n",
        "beta",
    ]
)
def _sparse_addmm_bias_kernel(
    self_ptr,
    out_ptr,
    N,
    stride_self_m,
    stride_self_n,
    stride_out_m,
    stride_out_n,
    beta,
    IS_FP64: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Broadcast ``beta * self`` into ``out`` when the sparse term vanishes."""
    row = ext.program_id(0)
    rn = ext.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    rmask = rn < N
    row64 = row.to(tl.int64)
    rn64 = rn.to(tl.int64)
    acc_dtype = tl.float64 if IS_FP64 else tl.float32
    bias = tl.load(
        self_ptr
        + row64 * stride_self_m.to(tl.int64)
        + rn64 * stride_self_n.to(tl.int64),
        mask=rmask,
        other=0.0,
    ).to(acc_dtype)
    if beta != 1.0:
        bias = bias * beta
    tl.store(
        out_ptr + row64 * stride_out_m.to(tl.int64) + rn64 * stride_out_n.to(tl.int64),
        bias.to(out_ptr.dtype.element_ty),
        mask=rmask,
    )


@libentry()
@triton.jit(do_not_specialize=["N", "stride_out_m", "stride_out_n"])
def _sparse_addmm_zero_kernel(
    out_ptr,
    N,
    stride_out_m,
    stride_out_n,
    BLOCK_N: tl.constexpr,
):
    """Zero ``out`` (``alpha == 0`` and ``beta == 0``)."""
    row = ext.program_id(0)
    rn = ext.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    rmask = rn < N
    row64 = row.to(tl.int64)
    rn64 = rn.to(tl.int64)
    zero = tl.zeros((BLOCK_N,), dtype=out_ptr.dtype.element_ty)
    tl.store(
        out_ptr + row64 * stride_out_m.to(tl.int64) + rn64 * stride_out_n.to(tl.int64),
        zero,
        mask=rmask,
    )


def _bias_strides(self, M, N):
    """Return (stride_m, stride_n) implementing addmm's bias broadcasting."""
    if self.numel() == 1:
        return 0, 0
    if self.dim() == 1 and self.shape[0] == N:
        return 0, self.stride(0)
    if self.shape != (M, N):
        self = self.broadcast_to((M, N))
    return self.stride(0), self.stride(1)


def _layout_entries(mat1, M, K, nnz):
    """Row-ordered ``(crow, col, val)`` for the row fallback path."""
    layout = mat1.layout
    if layout == torch.sparse_csr:
        return mat1.crow_indices(), mat1.col_indices(), mat1.values()
    if layout == torch.sparse_coo:
        idx = mat1._indices()
        rows, cols, vals = idx[0], idx[1], mat1._values()
        if not mat1.is_coalesced():
            rows, cols, vals = coalesce_triplets(rows, cols, vals, K)
        crow = row_pointers_from_sorted(rows, M)
        return crow, cols, vals
    if layout == torch.sparse_csc:
        rows = mat1.row_indices()
        cols = csc_entry_columns(mat1.ccol_indices(), nnz)
        vals = mat1.values()
        from ..utils.sparse_index import gather
        from .sort import sort as _sort

        sorted_rows, perm = _sort(rows)
        cols = gather(cols, perm.to(torch.int32))
        vals = gather(vals, perm.to(torch.int32))
        crow = row_pointers_from_sorted(sorted_rows, M)
        return crow, cols, vals
    raise RuntimeError(
        f"_sparse_addmm: Expected mat1 to have a sparse layout, "
        f"but got {mat1.layout}"
    )


def _scatter_into_dense(mat1, dense, M, K, nnz):
    """Fill ``dense`` (M x K) from the stored entries of ``mat1``."""
    layout = mat1.layout
    with torch_device_fn.device(mat1.device):
        if layout == torch.sparse_csr:
            _scatter_csr_kernel[(M,)](
                mat1.crow_indices(),
                mat1.col_indices(),
                mat1.values(),
                dense,
                K,
                BLOCK=_SCATTER_BLOCK,
            )
        elif layout == torch.sparse_coo:
            idx = mat1._indices()
            rows, cols, vals = idx[0], idx[1], mat1._values()
            if not mat1.is_coalesced():
                rows, cols, vals = coalesce_triplets(rows, cols, vals, K)
            n_entries = int(rows.numel())
            _scatter_entries_kernel[(triton.cdiv(n_entries, _SCATTER_BLOCK),)](
                rows,
                cols,
                vals,
                dense,
                K,
                n_entries,
                BLOCK=_SCATTER_BLOCK,
            )
        elif layout == torch.sparse_csc:
            rows = mat1.row_indices()
            cols = csc_entry_columns(mat1.ccol_indices(), nnz)
            _scatter_entries_kernel[(triton.cdiv(nnz, _SCATTER_BLOCK),)](
                rows,
                cols,
                mat1.values(),
                dense,
                K,
                nnz,
                BLOCK=_SCATTER_BLOCK,
            )
        else:
            raise RuntimeError(
                f"_sparse_addmm: Expected mat1 to have a sparse layout, "
                f"but got {mat1.layout}"
            )


def _gemm_tiles(M, N, K):
    tile_m = 64 if M <= 64 else 128
    tile_n = 64 if N <= 64 else 128
    tile_k = 32 if K <= 32 else 64
    return tile_m, tile_n, tile_k


def _sparse_addmm_impl(self, mat1, mat2, *, beta=1.0, alpha=1.0, out=None):
    if self.layout != torch.strided:
        raise RuntimeError(
            f"_sparse_addmm: Expected self to have strided layout, "
            f"but got {self.layout}"
        )
    # Dense mat1 falls back to the general FlagGems addmm path, exactly like
    # aten.  Resolve the generic module's symbol at call time so the shared
    # dispatch spy on ``flag_gems.ops._sparse_addmm.addmm`` observes the call.
    if mat1.layout == torch.strided:
        import importlib

        _generic = importlib.import_module("flag_gems.ops._sparse_addmm")
        _generic_addmm = _generic.addmm
        _generic_addmm_out = _generic.addmm_out

        M, N = mat1.shape[0], mat2.shape[1]
        if out is None:
            return _generic_addmm(self, mat1, mat2, beta=beta, alpha=alpha)
        if out.shape != (M, N):
            out.set_(out.untyped_storage(), 0, (M, N))
        return _generic_addmm_out(self, mat1, mat2, beta=beta, alpha=alpha, out=out)

    if mat2.layout != torch.strided:
        raise RuntimeError(
            f"_sparse_addmm: Expected mat2 to have strided layout, "
            f"but got {mat2.layout}"
        )
    if out is not None and out.layout != torch.strided:
        raise RuntimeError(
            f"_sparse_addmm: Expected out to have strided layout, "
            f"but got {out.layout}"
        )

    if mat1.dim() != 2:
        raise RuntimeError(
            f"_sparse_addmm: Expected mat1 to be a 2-D matrix, "
            f"but got {mat1.dim()}-D tensor"
        )
    if mat2.dim() != 2:
        raise RuntimeError(
            f"_sparse_addmm: Expected mat2 to be a 2-D matrix, "
            f"but got {mat2.dim()}-D tensor"
        )
    if mat1.dense_dim() != 0:
        raise RuntimeError("_sparse_addmm: Expected non-hybrid mat1 tensor")

    if mat1.dtype not in _SUPPORTED_DTYPES:
        raise RuntimeError(
            f"_sparse_addmm: Expected mat1 to be floating-point, "
            f"but got {mat1.dtype}"
        )
    if mat1.dtype != self.dtype or mat1.dtype != mat2.dtype:
        raise RuntimeError(
            f"_sparse_addmm: Expected all inputs to have the same dtype, "
            f"but got self={self.dtype}, mat1={mat1.dtype}, mat2={mat2.dtype}"
        )

    M, K = mat1.shape
    if mat2.shape[0] != K:
        raise RuntimeError("_sparse_addmm: mat1 and mat2 shapes cannot be multiplied")
    N = mat2.shape[1]

    if out is None:
        out = torch.empty((M, N), dtype=mat2.dtype, device=mat2.device)
    else:
        if out.dtype != mat2.dtype:
            raise RuntimeError(
                f"_sparse_addmm: Expected out tensor to have dtype "
                f"{mat2.dtype}, but got {out.dtype} instead"
            )
        if out.shape != (M, N):
            # Native resize_out semantics: reuse the caller's storage and
            # write the (M, N) result in place.
            out.set_(out.untyped_storage(), 0, (M, N))

    if M == 0 or N == 0:
        return out

    # ``values()`` rejects an uncoalesced COO tensor; the private accessor
    # exposes the stored buffer, which is all the count needs.
    if mat1.layout == torch.sparse_coo:
        nnz = int(mat1._values().numel())
    else:
        nnz = int(mat1.values().numel())
    has_sparse = bool(alpha != 0.0 and K != 0 and nnz != 0)
    has_bias = bool(beta != 0.0)

    stride_self_m, stride_self_n = _bias_strides(self, M, N)
    if not has_bias:
        stride_self_m, stride_self_n = 0, 0

    if not has_sparse:
        block_n = min(triton.next_power_of_2(N), 256)
        grid = (M, triton.cdiv(N, block_n))
        with torch_device_fn.device(mat2.device):
            if has_bias:
                _sparse_addmm_bias_kernel[grid](
                    self,
                    out,
                    N,
                    stride_self_m,
                    stride_self_n,
                    out.stride(0),
                    out.stride(1),
                    beta,
                    IS_FP64=mat2.dtype == torch.float64,
                    BLOCK_N=block_n,
                )
            else:
                _sparse_addmm_zero_kernel[grid](
                    out,
                    N,
                    out.stride(0),
                    out.stride(1),
                    BLOCK_N=block_n,
                )
        return out

    # The dense GEMM reads a contiguous ``K x N`` operand; a strided view
    # (transposed / sliced / column-major) miscompiles its ``tl.dot`` operand
    # load on this backend.  Route those to the row kernel, which indexes
    # ``mat2`` with explicit strides and is exact for arbitrary strides.
    mat2_contiguous = mat2.stride(1) == 1 and mat2.stride(0) == N
    use_dense = (
        mat2.dtype != torch.float64 and mat2_contiguous and M * K <= _DENSE_LIMIT
    )
    if use_dense:
        dense = torch.zeros((M, K), dtype=mat2.dtype, device=mat2.device)
        _scatter_into_dense(mat1, dense, M, K, nnz)
        tile_m, tile_n, tile_k = _gemm_tiles(M, N, K)
        grid = (triton.cdiv(M, tile_m), triton.cdiv(N, tile_n))
        if not has_bias:
            bias_mode = 0
        elif stride_self_n == 0:
            bias_mode = 2
        elif stride_self_m == 0:
            bias_mode = 1
        else:
            bias_mode = 3
        with torch_device_fn.device(mat2.device):
            _sparse_addmm_gemm_kernel[grid](
                dense,
                mat2,
                self,
                out,
                M,
                N,
                K,
                mat2.stride(0),
                mat2.stride(1),
                stride_self_m,
                stride_self_n,
                out.stride(0),
                out.stride(1),
                alpha,
                beta,
                BIAS_MODE=bias_mode,
                TILE_M=tile_m,
                TILE_N=tile_n,
                TILE_K=tile_k,
            )
        return out

    crow, col, val = _layout_entries(mat1, M, K, nnz)
    block_n = min(triton.next_power_of_2(N), _ROW_BLOCK_N)
    grid = (M, triton.cdiv(N, block_n))
    with torch_device_fn.device(mat2.device):
        _sparse_addmm_row_kernel[grid](
            crow,
            col,
            val,
            mat2,
            self,
            out,
            N,
            mat2.stride(0),
            mat2.stride(1),
            stride_self_m,
            stride_self_n,
            out.stride(0),
            out.stride(1),
            alpha,
            beta,
            HAS_BIAS=has_bias,
            IS_FP64=mat2.dtype == torch.float64,
            BLOCK_N=block_n,
        )
    return out


@libentry()
@triton.jit
def _backward_bias_full_kernel(
    grad_ptr,
    out_ptr,
    beta,
    M,
    N,
    stride_gm,
    stride_gn,
    stride_om,
    stride_on,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    om = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    on = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (om[:, None] < M) & (on[None, :] < N)
    acc = tl.load(
        grad_ptr
        + om[:, None].to(tl.int64) * stride_gm
        + on[None, :].to(tl.int64) * stride_gn,
        mask=mask,
        other=0.0,
    ).to(tl.float32)
    tl.store(
        out_ptr
        + om[:, None].to(tl.int64) * stride_om
        + on[None, :].to(tl.int64) * stride_on,
        (acc * beta).to(out_ptr.dtype.element_ty),
        mask=mask,
    )


@libentry()
@triton.jit
def _backward_bias_row_kernel(
    grad_ptr,
    out_ptr,
    beta,
    M,
    N,
    stride_gm,
    stride_gn,
    BLOCK_N: tl.constexpr,
):
    on = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = on < N
    off = on.to(tl.int64) * stride_gn
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for m in range(0, M):
        acc += tl.load(
            grad_ptr + m.to(tl.int64) * stride_gm + off,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
    tl.store(
        out_ptr + on.to(tl.int64),
        (acc * beta).to(out_ptr.dtype.element_ty),
        mask=mask,
    )


@libentry()
@triton.jit
def _backward_bias_col_kernel(
    grad_ptr,
    out_ptr,
    beta,
    M,
    N,
    stride_gm,
    stride_gn,
    BLOCK_M: tl.constexpr,
):
    om = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    mask = om < M
    off = om.to(tl.int64) * stride_gm
    acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
    for n in range(0, N):
        acc += tl.load(
            grad_ptr + off + n.to(tl.int64) * stride_gn,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
    tl.store(
        out_ptr + om.to(tl.int64),
        (acc * beta).to(out_ptr.dtype.element_ty),
        mask=mask,
    )


@libentry()
@triton.jit
def _backward_bias_scalar_kernel(
    grad_ptr,
    out_ptr,
    beta,
    n_elements,
    BLOCK: tl.constexpr,
):
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for start in range(0, n_elements, BLOCK):
        off = start + tl.arange(0, BLOCK)
        acc += tl.load(
            grad_ptr + off.to(tl.int64), mask=off < n_elements, other=0.0
        ).to(tl.float32)
    total = tl.sum(acc, 0) * beta
    tl.store(out_ptr, total.to(out_ptr.dtype.element_ty))


def _bias_grad_kunlunxin(bias, grad_output, beta):
    """``beta * grad_output`` reduced to ``bias``'s broadcast shape.

    The generic 2D reduce/vector tiles fail TritonXPU lowering
    (``convert_layout`` / ``addptr`` / UnrollControl shape errors), so the row
    and column reductions walk one 64-lane slice at a time.
    """
    M, N = grad_output.shape
    device = grad_output.device
    dtype = grad_output.dtype
    stride_gm, stride_gn = grad_output.stride(0), grad_output.stride(1)
    with torch_device_fn.device(device):
        if bias.shape == grad_output.shape:
            out = torch.empty((M, N), dtype=dtype, device=device)
            if M and N:
                bm = min(triton.next_power_of_2(M), 32)
                bn = min(triton.next_power_of_2(N), 64)
                _backward_bias_full_kernel[(triton.cdiv(M, bm), triton.cdiv(N, bn))](
                    grad_output,
                    out,
                    beta,
                    M,
                    N,
                    stride_gm,
                    stride_gn,
                    out.stride(0),
                    out.stride(1),
                    BLOCK_M=bm,
                    BLOCK_N=bn,
                    num_warps=4,
                )
            return out
        if bias.dim() == 0:
            out = torch.zeros((), dtype=dtype, device=device)
            n = M * N
            if n:
                _backward_bias_scalar_kernel[(1,)](
                    grad_output, out, beta, n, BLOCK=1024, num_warps=8
                )
            return out
        if bias.dim() == 1 and bias.shape[0] == N:
            out = torch.empty((N,), dtype=dtype, device=device)
            if N:
                bn = min(triton.next_power_of_2(N), 64)
                _backward_bias_row_kernel[(triton.cdiv(N, bn),)](
                    grad_output,
                    out,
                    beta,
                    M,
                    N,
                    stride_gm,
                    stride_gn,
                    BLOCK_N=bn,
                    num_warps=4,
                )
            return out
        if bias.dim() == 2 and bias.shape[0] == 1 and bias.shape[1] == N:
            out = torch.empty((1, N), dtype=dtype, device=device)
            if N:
                bn = min(triton.next_power_of_2(N), 64)
                _backward_bias_row_kernel[(triton.cdiv(N, bn),)](
                    grad_output,
                    out,
                    beta,
                    M,
                    N,
                    stride_gm,
                    stride_gn,
                    BLOCK_N=bn,
                    num_warps=4,
                )
            return out
        if bias.dim() == 2 and bias.shape[1] == 1 and bias.shape[0] == M:
            out = torch.empty((M, 1), dtype=dtype, device=device)
            if M:
                bm = min(triton.next_power_of_2(M), 64)
                _backward_bias_col_kernel[(triton.cdiv(M, bm),)](
                    grad_output,
                    out,
                    beta,
                    M,
                    N,
                    stride_gm,
                    stride_gn,
                    BLOCK_M=bm,
                    num_warps=4,
                )
            return out
        raise RuntimeError(
            f"_sparse_addmm_backward: unsupported self shape {tuple(bias.shape)} "
            f"for grad_output {tuple(grad_output.shape)}"
        )


def _transpose_pattern_kunlunxin(csr):
    """Deterministic device transpose of a CSR pattern into CSC order.

    The generic backward helper fills each entry's CSC slot from the return
    value of ``tl.atomic_add``; on TritonXPU that return value is not unique
    when programs race on the same destination column, which drops and
    collides entries.  Sorting the transposed triplets through the backend
    sparse-index helpers (the path used by the forward for uncoalesced COO)
    builds the same ``(crow, row, value)`` arrays without atomics.
    """
    K = csr.shape[1]
    nnz = int(csr.values().numel())
    if nnz == 0:
        crow = torch.zeros(K + 1, dtype=torch.int32, device=csr.device)
        row = torch.empty(0, dtype=torch.int32, device=csr.device)
        value = torch.empty(0, dtype=csr.values().dtype, device=csr.device)
        return crow, row, value
    row_of_entry = csc_entry_columns(csr.crow_indices(), nnz)
    t_rows, t_cols, t_vals = coalesce_triplets(
        csr.col_indices(), row_of_entry, csr.values(), csr.shape[0]
    )
    crow = row_pointers_from_sorted(t_rows, K)
    return crow, t_cols, t_vals


class _SparseAddmmFunction(torch.autograd.Function):
    """Autograd bridge whose forward stays on the vendor ``_sparse_addmm_impl``.

    Reusing the generic ``_SparseAddmmFunction`` would send the differentiable
    forward through the generic ``_sparse_addmm_impl``, whose ``_to_csr`` calls
    the native ``CSC.to_sparse_csr()`` that mis-converts on this stack (and
    faults under device sync).  The backward still routes through the generic
    ``sparse_addmm_backward`` entry, patched in the package for XPU.
    """

    @staticmethod
    def forward(ctx, self, mat1, mat2, beta, alpha):
        ctx.save_for_backward(self, mat1, mat2)
        ctx.beta = beta
        ctx.alpha = alpha
        return _sparse_addmm_impl(self, mat1, mat2, beta=beta, alpha=alpha)

    @staticmethod
    def backward(ctx, grad_output):
        from flag_gems.ops._sparse_addmm_backward import sparse_addmm_backward

        self, mat1, mat2 = ctx.saved_tensors
        grad_self, grad_mat1, grad_mat2 = sparse_addmm_backward(
            grad_output,
            self,
            mat1,
            mat2,
            beta=ctx.beta,
            alpha=ctx.alpha,
            needs_input_grad=ctx.needs_input_grad,
        )
        return grad_self, grad_mat1, grad_mat2, None, None


def _sparse_addmm(self, mat1, mat2, *, beta=1.0, alpha=1.0):
    logger.debug("GEMS_KUNLUNXIN SPARSE_ADDMM")
    if torch.is_grad_enabled() and (
        self.requires_grad or mat1.requires_grad or mat2.requires_grad
    ):
        return _SparseAddmmFunction.apply(self, mat1, mat2, beta, alpha)
    return _sparse_addmm_impl(self, mat1, mat2, beta=beta, alpha=alpha)


def _sparse_addmm_out(self, mat1, mat2, *, beta=1.0, alpha=1.0, out=None):
    logger.debug("GEMS_KUNLUNXIN SPARSE_ADDMM_OUT")
    if out is None:
        raise TypeError("_sparse_addmm(): out must be provided for out variant")
    return _sparse_addmm_impl(self, mat1, mat2, beta=beta, alpha=alpha, out=out)


# YAML operator ids exported by this module (kept as plain aliases so they
# resolve to the same Gems implementations).
sparse_addmm = _sparse_addmm
sparse_addmm_out = _sparse_addmm_out
