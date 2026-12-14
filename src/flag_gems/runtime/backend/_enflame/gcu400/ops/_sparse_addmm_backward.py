# Copyright 2026, The FlagOS Contributors.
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

"""GCU400 specialization of the ``_sparse_addmm`` autograd backward.

The shared implementation transposes the CSR pattern with a per-row histogram
and scatter whose vector width is fixed at 1024; on GCU400 a typical row stores
far fewer entries, so most lanes sit behind the mask. Smaller vector widths cut
the masked-lane work and the atomic serialization, and the pattern sampling is
rewritten as a block-wise vector gather instead of a one-entry scalar loop. The
reduction kernels (bias, SpMM) are launched with GCU400 tile parameters.
"""

import torch
import triton
import triton.language as tl

import flag_gems.ops._sparse_addmm_backward as _pub
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils import triton_lang_extension as ext

_HIST_BLOCK = 64
_SCATTER_BLOCK = 64
_SCAN_BLOCK = 1024
_SAMPLE_BLOCK = 512
_SPMM_BLOCK_N = 1024
_SPMM_BLOCK_E = 16
_NUM_WARPS = 4


def _spmm_tile(N):
    """Pick the column tile and entry tile for the SpMM on GCU400.

    The widest column tile fits one CSC row's gather in a single wide load,
    which amortises the random-row latency; a narrower entry tile keeps the
    [BLOCK_E, BLOCK_N] operand from exceeding the register budget once
    BLOCK_N reaches 1024.
    """
    block_n = min(triton.next_power_of_2(max(N, 1)), _SPMM_BLOCK_N)
    block_e = _SPMM_BLOCK_E if block_n <= 512 else _SPMM_BLOCK_E // 2
    return block_e, block_n


@libentry()
@triton.jit
def _sab_sample_csr_kernel(
    dense_ptr,
    crow_ptr,
    col_ptr,
    out_ptr,
    alpha,
    stride_dm,
    stride_dk,
    BLOCK: tl.constexpr,
):
    row = ext.program_id(0)
    row64 = row.to(tl.int64)
    start = tl.load(crow_ptr + row64).to(tl.int64)
    end = tl.load(crow_ptr + row64 + 1).to(tl.int64)
    base = row64 * stride_dm
    for e0 in range(start, end, BLOCK):
        e = e0 + tl.arange(0, BLOCK)
        mask = e < end
        col = tl.load(col_ptr + e, mask=mask, other=0).to(tl.int64)
        v = tl.load(dense_ptr + base + col * stride_dk, mask=mask, other=0.0)
        tl.store(out_ptr + e, (v * alpha).to(out_ptr.dtype.element_ty), mask=mask)


@libentry()
@triton.jit
def _sab_sample_csc_kernel(
    dense_ptr,
    ccol_ptr,
    row_ptr,
    out_ptr,
    alpha,
    stride_dm,
    stride_dk,
    BLOCK: tl.constexpr,
):
    col = ext.program_id(0)
    col64 = col.to(tl.int64)
    start = tl.load(ccol_ptr + col64).to(tl.int64)
    end = tl.load(ccol_ptr + col64 + 1).to(tl.int64)
    base = col64 * stride_dk
    for e0 in range(start, end, BLOCK):
        e = e0 + tl.arange(0, BLOCK)
        mask = e < end
        r = tl.load(row_ptr + e, mask=mask, other=0).to(tl.int64)
        v = tl.load(dense_ptr + r * stride_dm + base, mask=mask, other=0.0)
        tl.store(out_ptr + e, (v * alpha).to(out_ptr.dtype.element_ty), mask=mask)


@libentry()
@triton.jit
def _sab_spmm_kernel(
    crow_ptr,
    row_ptr,
    val_ptr,
    grad_ptr,
    out_ptr,
    alpha,
    N,
    stride_gm,
    stride_gn,
    stride_om,
    stride_on,
    BLOCK_E: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """``out = alpha * mat1.T @ grad_output`` over the transposed pattern.

    One program per (row of mat1.T, column block).  Entries are consumed in
    [BLOCK_E, BLOCK_N] tiles so the grad_output gather is issued as one wide
    load per tile instead of one per stored entry.
    """
    k = ext.program_id(0)
    rn = ext.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    rmask = rn < N
    k64 = k.to(tl.int64)
    start = tl.load(crow_ptr + k64).to(tl.int64)
    end = tl.load(crow_ptr + k64 + 1).to(tl.int64)
    goff = (rn * stride_gn).to(tl.int64)
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for e0 in range(start, end, BLOCK_E):
        e = e0 + tl.arange(0, BLOCK_E)
        emask = e < end
        rows = tl.load(row_ptr + e, mask=emask, other=0).to(tl.int64)
        vals = tl.load(val_ptr + e, mask=emask, other=0.0).to(tl.float32)
        g = tl.load(
            grad_ptr + rows[:, None] * stride_gm + goff[None, :],
            mask=emask[:, None] & rmask[None, :],
            other=0.0,
        ).to(tl.float32)
        acc += tl.sum(g * vals[:, None], axis=0)
    tl.store(
        out_ptr + k64 * stride_om + rn.to(tl.int64) * stride_on,
        (acc * alpha).to(out_ptr.dtype.element_ty),
        mask=rmask,
    )


def _transpose_pattern(csr):
    """CSR -> CSC transpose over stored entries with GCU400 block sizes."""
    K = csr.shape[1]
    nnz = csr.values().numel()
    device = csr.device
    crow = torch.zeros(K + 1, dtype=torch.int32, device=device)
    row = torch.empty(nnz, dtype=torch.int32, device=device)
    value = torch.empty(nnz, dtype=csr.values().dtype, device=device)
    if nnz == 0:
        return crow, row, value
    with torch_device_fn.device(device):
        _pub._sparse_addmm_hist_kernel[(csr.shape[0],)](
            csr.crow_indices(), csr.col_indices(), crow, BLOCK=_HIST_BLOCK
        )
        _pub._sparse_addmm_scan_kernel[(1,)](crow, crow, K, BLOCK_K=_SCAN_BLOCK)
        cursor = crow.clone()
        _pub._sparse_addmm_scatter_kernel[(csr.shape[0],)](
            csr.crow_indices(),
            csr.col_indices(),
            csr.values(),
            cursor,
            row,
            value,
            BLOCK=_SCATTER_BLOCK,
        )
    return crow, row, value


def _sample_csr(csr, dense, alpha):
    values = torch.empty(
        csr.values().numel(), dtype=csr.values().dtype, device=csr.device
    )
    if values.numel():
        with torch_device_fn.device(csr.device):
            _sab_sample_csr_kernel[(csr.shape[0],)](
                dense,
                csr.crow_indices(),
                csr.col_indices(),
                values,
                alpha,
                dense.stride(0),
                dense.stride(1),
                BLOCK=_SAMPLE_BLOCK,
            )
    return values


def _sample_csc(csc, dense, alpha):
    values = torch.empty(
        csc.values().numel(), dtype=csc.values().dtype, device=csc.device
    )
    if values.numel():
        with torch_device_fn.device(csc.device):
            _sab_sample_csc_kernel[(csc.shape[1],)](
                dense,
                csc.ccol_indices(),
                csc.row_indices(),
                values,
                alpha,
                dense.stride(0),
                dense.stride(1),
                BLOCK=_SAMPLE_BLOCK,
            )
    return values


def _sparse_mat1_grad(mat1, dense, alpha):
    layout = mat1.layout
    if layout is torch.sparse_coo:
        pattern = mat1.coalesce()
        values = _sample_csr(_pub._csr_of(pattern), dense, alpha)
        return torch.sparse_coo_tensor(
            pattern.indices(),
            values,
            size=mat1.shape,
            dtype=mat1.dtype,
            device=mat1.device,
            is_coalesced=True,
        )
    if layout is torch.sparse_csc:
        values = _sample_csc(mat1, dense, alpha)
        return torch.sparse_csc_tensor(
            mat1.ccol_indices(),
            mat1.row_indices(),
            values,
            size=mat1.shape,
            dtype=mat1.dtype,
            device=mat1.device,
        )
    values = _sample_csr(mat1, dense, alpha)
    return torch.sparse_csr_tensor(
        mat1.crow_indices(),
        mat1.col_indices(),
        values,
        size=mat1.shape,
        dtype=mat1.dtype,
        device=mat1.device,
    )


def _dense_grad_mat2(mat1, grad_output, alpha):
    K, N = mat1.shape[1], grad_output.shape[1]
    out = torch.empty((K, N), dtype=grad_output.dtype, device=grad_output.device)
    if K == 0 or N == 0:
        return out
    if mat1.values().numel() == 0:
        return out.zero_()
    if mat1.layout is torch.sparse_csc:
        crow, row, value = mat1.ccol_indices(), mat1.row_indices(), mat1.values()
    else:
        crow, row, value = _transpose_pattern(_pub._csr_of(mat1))
    block_e, block_n = _spmm_tile(N)
    # Narrow column tiles saturate with two warps on GCU400; wide tiles need four.
    num_warps = 2 if block_n <= 256 else _NUM_WARPS
    with torch_device_fn.device(grad_output.device):
        _sab_spmm_kernel[(K, triton.cdiv(N, block_n))](
            crow,
            row,
            value,
            grad_output,
            out,
            alpha,
            N,
            grad_output.stride(0),
            grad_output.stride(1),
            out.stride(0),
            out.stride(1),
            BLOCK_E=block_e,
            BLOCK_N=block_n,
            num_warps=num_warps,
        )
    return out


def sparse_addmm_backward(
    grad_output, self, mat1, mat2, *, beta=1.0, alpha=1.0, needs_input_grad=None
):
    if needs_input_grad is None:
        needs_input_grad = (True, True, True)
    if mat1.layout not in (torch.sparse_csr, torch.sparse_csc, torch.sparse_coo):
        raise RuntimeError(
            f"_sparse_addmm_backward: mat1 must be CSR, CSC or COO, "
            f"but got {mat1.layout}"
        )

    grad_self = (
        _pub._bias_grad(self, grad_output, beta) if needs_input_grad[0] else None
    )
    grad_mat1 = None
    grad_mat2 = None
    if needs_input_grad[1]:
        dense = _pub._dense_matmul(grad_output, mat2.transpose(0, 1))
        grad_mat1 = _sparse_mat1_grad(mat1, dense, alpha)
    if needs_input_grad[2]:
        grad_mat2 = _dense_grad_mat2(mat1, grad_output, alpha)
    return grad_self, grad_mat1, grad_mat2
