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
"""Kunlunxin (XPU) override of ``_sparse_mm`` / ``_sparse_mm.reduce``.

Two defects of the generic implementation on this backend:

1. ``_to_csr`` sends CSC straight to ``sparse.to_sparse_csr()``. The native
   XPU CSC->CSR kernel keeps the structure but permutes the values (every CSC
   accuracy case mismatches 100%). Routing CSC through COO
   (``sparse.to_sparse().to_sparse_csr()``) is exact; COO/BSR/BSC already go
   through COO in the generic code.
2. The row kernel caps the column tile at ``min(next_power_of_2(N), 256)``.
   On XPU3 this sparse row kernel only lowers for tile widths <= 64 or exactly
   1024 (fp16 only <= 64); 128/256/512 fail in ``TritonXPUUnrollControl`` with
   ``OutOfResources: uni_sram``.

The plain SpMM (``reduce is None``) is therefore computed by materialising the
CSR operand into a zero-filled dense M x K buffer with one fused scatter kernel
(binary search over the row pointers per entry) and multiplying it with the
dense operand by a padded ``tl.dot`` GEMM with affine block DMA. That is exact
and stays competitive with a dense baseline, whereas the descriptor-bound row
kernel is 3x-30x slower. The ``.reduce`` overload (and fp64, where ``tl.dot``
is unavailable) keeps the row kernel with a validated column-tile policy.
"""

import logging

import torch
import triton
import triton.language as tl

import flag_gems
from flag_gems.ops._sparse_mm import _sparse_mm as _generic_sparse_mm
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils import triton_lang_extension as ext

logger = logging.getLogger(__name__)


_SPARSE_MM_DTYPES = {
    torch.float16,
    torch.bfloat16,
    torch.float32,
    torch.float64,
}

# Reduction selectors accepted by ``aten::_sparse_mm.reduce`` (same mapping as
# the generic wrapper; max/min are aliases of amax/amin).
_REDUCE_CODES = {
    "sum": 0,
    "mean": 1,
    "amax": 2,
    "amin": 3,
    "max": 2,
    "min": 3,
}

_REDUCE_MEAN = tl.constexpr(1)
_REDUCE_AMAX = tl.constexpr(2)
_REDUCE_AMIN = tl.constexpr(3)

# Largest dense image (M * K elements) the scatter + GEMM path may materialise.
# 1 << 26 fp32 elements is ~256 MiB; beyond that fall back to the row kernel.
_DENSE_LIMIT = 1 << 26

# Entry-parallel scatter lane count (same width the sparse_index helpers use).
_SCATTER_BLOCK = 128


@libentry()
@triton.jit(do_not_specialize=["M", "K", "nnz"])
def _csr_scatter_dense_kernel(
    crow_ptr,
    col_ptr,
    val_ptr,
    dense_ptr,
    M,
    K,
    nnz,
    STEPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Scatter a CSR operand's stored entries into a zero-filled dense M x K.

    Program ``pid`` owns entries ``[pid*BLOCK, (pid+1)*BLOCK)``. Each lane finds
    its row by an upper-bound binary search over ``crow`` (so the row index is
    not materialised on the host) and writes ``val`` at ``row * K + col``.
    Entries of a CSR matrix are unique, so the scatter has no write race.
    """
    pid = ext.program_id(0)
    i = pid * BLOCK + tl.arange(0, BLOCK)
    m = i < nnz
    e = i.to(tl.int64)
    nkeys = (M + 1).to(tl.int64)
    lo = tl.zeros((BLOCK,), dtype=tl.int64)
    hi = tl.zeros((BLOCK,), dtype=tl.int64) + nkeys
    for _ in range(STEPS):
        mid = (lo + hi) >> 1
        inside = m & (mid < nkeys)
        safe_mid = tl.where(inside, mid, 0)
        v = tl.load(crow_ptr + safe_mid, mask=inside, other=0).to(tl.int64)
        c = inside & (v <= e)
        lo = tl.where(c, mid + 1, lo)
        hi = tl.where(c, hi, mid)
    row = lo - 1
    col = tl.load(col_ptr + i, mask=m, other=0).to(tl.int64)
    val = tl.load(val_ptr + i, mask=m, other=0.0)
    tl.store(dense_ptr + row * K.to(tl.int64) + col, val, mask=m)


@libentry()
@triton.jit(
    do_not_specialize=[
        "M",
        "N",
        "K",
        "stride_bk",
        "stride_bn",
        "stride_om",
        "stride_on",
    ]
)
def _sparse_mm_gemm_kernel(
    A,
    B,
    Out,
    M,
    N,
    K,
    stride_bk,
    stride_bn,
    stride_om,
    stride_on,
    TILE_M: tl.constexpr,
    TILE_N: tl.constexpr,
    TILE_K: tl.constexpr,
):
    """``Out[m, n] = sum_k A[m, k] * B[k, n]`` over the dense image of the CSR.

    All addresses are affine in the lane axis; only ``lane < extent`` masks are
    used (no data-dependent address/mask), so every load/store lowers to a
    block DMA. ``acc`` is fp32 (fp16/bf16 inputs accumulate in fp32).
    """
    pid_m = ext.program_id(0)
    pid_n = ext.program_id(1)

    offs_m = pid_m * TILE_M + tl.arange(0, TILE_M)
    offs_n = pid_n * TILE_N + tl.arange(0, TILE_N)
    offs_k = tl.arange(0, TILE_K)
    mask_m = offs_m < M
    mask_n = offs_n < N

    K64 = K.to(tl.int64)
    sbk = stride_bk.to(tl.int64)
    sbn = stride_bn.to(tl.int64)
    om = offs_m.to(tl.int64)
    on = offs_n.to(tl.int64)
    ok = offs_k.to(tl.int64)

    a_ptrs = A + om[:, None] * K64 + ok[None, :]
    b_ptrs = B + ok[:, None] * sbk + on[None, :] * sbn

    acc = tl.zeros((TILE_M, TILE_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, TILE_K)):
        k_left = K - k * TILE_K
        mask_a = mask_m[:, None] & (offs_k[None, :] < k_left)
        mask_b = (offs_k[:, None] < k_left) & mask_n[None, :]
        a = tl.load(a_ptrs, mask=mask_a, other=0.0)
        b = tl.load(b_ptrs, mask=mask_b, other=0.0)
        a_ptrs += TILE_K
        b_ptrs += TILE_K * sbk
        acc += tl.dot(a, b, out_dtype=tl.float32, allow_tf32=False)

    o_ptrs = (
        Out
        + om[:, None] * stride_om.to(tl.int64)
        + on[None, :] * stride_on.to(tl.int64)
    )
    tl.store(
        o_ptrs,
        acc.to(Out.dtype.element_ty),
        mask=mask_m[:, None] & mask_n[None, :],
    )


@libentry()
@triton.jit
def _sparse_mm_kernel(
    crow_ptr,
    col_ptr,
    val_ptr,
    mat2_ptr,
    out_ptr,
    N,
    stride_mat2_k,
    stride_mat2_n,
    stride_out_m,
    stride_out_n,
    IS_FP64: tl.constexpr,
    IS_REDUCE: tl.constexpr,
    REDUCE: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Row kernel for the ``.reduce`` overload (and fp64 / huge dense image).

    Same contract as the generic kernel: one program per (row, column block)
    walks the CSR row ``[crow[row], crow[row + 1])`` and folds the per-nnz
    products. The caller guarantees ``BLOCK_N`` is one of the widths that lower
    on this backend (<= 64 or 1024; fp16 only <= 64).
    """
    row = ext.program_id(0)
    rn = ext.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    rmask = rn < N
    row64 = row.to(tl.int64)
    col_off = rn.to(tl.int64) * stride_mat2_n

    acc_dtype = tl.float64 if IS_FP64 else tl.float32
    acc = tl.zeros((BLOCK_N,), dtype=acc_dtype)

    start = tl.load(crow_ptr + row64).to(tl.int64)
    end = tl.load(crow_ptr + row64 + 1).to(tl.int64)

    if IS_REDUCE:
        if REDUCE == _REDUCE_AMAX or REDUCE == _REDUCE_AMIN:
            for e in range(start, end):
                c = tl.load(col_ptr + e).to(tl.int64)
                v = tl.load(val_ptr + e).to(acc_dtype)
                b = tl.load(
                    mat2_ptr + c * stride_mat2_k + col_off, mask=rmask, other=0.0
                ).to(acc_dtype)
                p = b * v
                if REDUCE == _REDUCE_AMAX:
                    acc = tl.where(e == start, p, tl.maximum(acc, p))
                else:
                    acc = tl.where(e == start, p, tl.minimum(acc, p))
            acc = tl.where(start < end, acc, 0.0)
        else:
            for e in range(start, end):
                c = tl.load(col_ptr + e).to(tl.int64)
                v = tl.load(val_ptr + e).to(acc_dtype)
                b = tl.load(
                    mat2_ptr + c * stride_mat2_k + col_off, mask=rmask, other=0.0
                ).to(acc_dtype)
                acc += b * v
            if REDUCE == _REDUCE_MEAN:
                nnz = (end - start).to(acc_dtype)
                acc = tl.where(nnz > 0, acc / nnz, 0.0)
    else:
        for e in range(start, end):
            c = tl.load(col_ptr + e).to(tl.int64)
            v = tl.load(val_ptr + e).to(acc_dtype)
            b = tl.load(
                mat2_ptr + c * stride_mat2_k + col_off, mask=rmask, other=0.0
            ).to(acc_dtype)
            acc += b * v

    cos = row64 * stride_out_m + rn.to(tl.int64) * stride_out_n
    tl.store(out_ptr + cos, acc.to(out_ptr.dtype.element_ty), mask=rmask)


def _to_csr(sparse):
    if sparse.layout == torch.sparse_csr:
        return sparse
    if sparse.layout == torch.sparse_coo:
        return sparse.to_sparse_csr()
    if sparse.layout in (torch.sparse_csc, torch.sparse_bsr, torch.sparse_bsc):
        # Native XPU ``csc.to_sparse_csr()`` permutes the values; COO->CSR is
        # exact and also covers BSR/BSC (which ``to_sparse_csr`` rejects).
        return sparse.to_sparse().to_sparse_csr()
    raise RuntimeError(
        f"_sparse_mm: Expected sparse to have a sparse layout, but got "
        f"{sparse.layout}"
    )


def _gemm_tiles(M, N, K):
    tile_m = 64 if M <= 64 else 128
    tile_n = 64 if N <= 64 else 128
    tile_k = 32 if K <= 32 else 64
    return tile_m, tile_n, tile_k


def _row_block_n(N, dtype):
    """Column tile validated for the XPU3 sparse row kernel.

    Only <= 64 and exactly 1024 lower; fp16 lowers only <= 64. 128/256/512
    trip ``TritonXPUUnrollControl`` (uni_sram).
    """
    npow2 = triton.next_power_of_2(N)
    if npow2 <= 64:
        return npow2
    if dtype == torch.float16:
        return 64
    return 1024


def _scatter_dense_csr(csr, M, K):
    col = csr.col_indices()
    val = csr.values()
    dense = torch.zeros((M, K), dtype=val.dtype, device=val.device)
    nnz = int(col.numel())
    if nnz:
        steps = max((M + 1).bit_length(), 1)
        with torch_device_fn.device(val.device):
            _csr_scatter_dense_kernel[(triton.cdiv(nnz, _SCATTER_BLOCK),)](
                csr.crow_indices(),
                col,
                val,
                dense,
                M,
                K,
                nnz,
                STEPS=steps,
                BLOCK=_SCATTER_BLOCK,
            )
    return dense


def _sparse_mm_gemm(csr, dense, M, N, K):
    a_dense = _scatter_dense_csr(csr, M, K)
    # The GEMM reads a contiguous K x N operand; a strided view is materialised
    # once on device (only non-contiguous dense inputs hit this).
    if dense.stride(1) != 1 or dense.stride(0) != N:
        dense = dense.contiguous()
    out = torch.empty((M, N), dtype=dense.dtype, device=dense.device)
    tile_m, tile_n, tile_k = _gemm_tiles(M, N, K)
    grid = (triton.cdiv(M, tile_m), triton.cdiv(N, tile_n))
    with torch_device_fn.device(dense.device):
        _sparse_mm_gemm_kernel[grid](
            a_dense,
            dense,
            out,
            M,
            N,
            K,
            dense.stride(0),
            dense.stride(1),
            out.stride(0),
            out.stride(1),
            TILE_M=tile_m,
            TILE_N=tile_n,
            TILE_K=tile_k,
        )
    return out


def _sparse_mm_impl(sparse, dense, reduce=None):
    if sparse.layout == torch.strided:
        raise RuntimeError(
            f"_sparse_mm: Expected sparse to have a sparse layout, but got "
            f"{sparse.layout}"
        )
    if dense.layout != torch.strided:
        raise RuntimeError(
            f"_sparse_mm: Expected dense to have strided layout, but got "
            f"{dense.layout}"
        )

    if sparse.dim() != 2:
        raise RuntimeError(
            f"_sparse_mm: Expected sparse to be a 2-D matrix, but got "
            f"{sparse.dim()}-D tensor"
        )
    if dense.dim() != 2:
        raise RuntimeError(
            f"_sparse_mm: Expected dense to be a 2-D matrix, but got "
            f"{dense.dim()}-D tensor"
        )
    if sparse.dense_dim() != 0:
        raise RuntimeError("_sparse_mm: Expected non-hybrid sparse tensor")

    if sparse.dtype not in _SPARSE_MM_DTYPES:
        raise RuntimeError(
            f"_sparse_mm: Expected sparse to be floating-point, but got "
            f"{sparse.dtype}"
        )
    if sparse.dtype != dense.dtype:
        raise RuntimeError(
            f"_sparse_mm: Expected both inputs to have the same dtype, but got "
            f"sparse={sparse.dtype}, dense={dense.dtype}"
        )

    M, K = sparse.shape
    if dense.shape[0] != K:
        raise RuntimeError("_sparse_mm: sparse and dense shapes cannot be multiplied")
    N = dense.shape[1]

    # The composite registration intercepts every device; CPU inputs keep the
    # generic wrapper (which delegates to ATen's CPU sparse kernel).
    if sparse.device.type != flag_gems.device:
        return _generic_sparse_mm(sparse, dense, reduce=reduce)

    if sparse.requires_grad or dense.requires_grad:
        raise NotImplementedError(
            "_sparse_mm: the FlagGems kernel does not support autograd; the "
            "registered backend kernel bypasses the CompositeImplicitAutograd "
            "decomposition that aten uses for gradients. Use the native aten "
            "path for tensors that require grad."
        )

    if reduce is not None:
        if reduce not in _REDUCE_CODES:
            raise RuntimeError(
                f"_sparse_mm.reduce: reduce argument must be either sum, prod, "
                f"mean, amax or amin, got {reduce}"
            )
        if sparse.layout != torch.sparse_csr:
            raise RuntimeError(
                f"_sparse_mm.reduce: expect sparse to be SparseCsr, got "
                f"{sparse.layout}"
            )

    out = torch.empty((M, N), dtype=dense.dtype, device=dense.device)
    if M == 0 or N == 0:
        return out
    if K == 0:
        return torch.zeros((M, N), dtype=dense.dtype, device=dense.device)

    csr = _to_csr(sparse)

    use_gemm = reduce is None and dense.dtype != torch.float64 and M * K <= _DENSE_LIMIT
    if use_gemm:
        return _sparse_mm_gemm(csr, dense, M, N, K)

    crow = csr.crow_indices()
    col = csr.col_indices()
    val = csr.values()
    block_n = _row_block_n(N, dense.dtype)
    grid = (M, triton.cdiv(N, block_n))
    with torch_device_fn.device(dense.device):
        _sparse_mm_kernel[grid](
            crow,
            col,
            val,
            dense,
            out,
            N,
            dense.stride(0),
            dense.stride(1),
            out.stride(0),
            out.stride(1),
            IS_FP64=dense.dtype == torch.float64,
            IS_REDUCE=reduce is not None,
            REDUCE=_REDUCE_CODES[reduce] if reduce is not None else 0,
            BLOCK_N=block_n,
            num_warps=4,
        )
    return out


def _sparse_mm(sparse, dense, reduce=None):
    """SpMM with an optional reduction over the per-nnz products.

    Registered for both ``aten::_sparse_mm`` and ``aten::_sparse_mm.reduce``.
    """
    logger.debug("GEMS_KUNLUNXIN _SPARSE_MM")
    return _sparse_mm_impl(sparse, dense, reduce=reduce)


# Export alias matching the operator YAML id (``sparse_mm``), alongside the
# aten entry name ``_sparse_mm`` that flag_gems exposes.
sparse_mm = _sparse_mm
