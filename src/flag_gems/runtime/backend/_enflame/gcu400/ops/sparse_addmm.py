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

# GCU400 specialization of the sparse ``addmm`` pair (_sparse_addmm /
# _sparse_addmm_out).
#
# The SpMM kernel is unchanged in shape from the generic version -- one program
# per (row, column block), walking the CSR row and accumulating in fp32 -- but
# it lives in the backend so the GCU400 tile parameters can be tuned
# independently of the other vendors. The two knobs that matter on this target:
#
#   * BLOCK_N is capped at 256. The row walk is a scalar-dependent loop
#     (``col[e]`` feeds the next vector load), so a wider tile only adds
#     register pressure the compiler cannot hide behind prefetch.
#   * num_warps stays at 4: the loop body is one 256-wide vector op, which one
#     warp cannot retire fast enough and eight warps cannot fill.
#
# The dense-mat1 branch must keep going through the FlagGems ``addmm`` kernel
# (never ``torch.addmm``): production operator code does not call torch compute
# APIs. It is looked up on the generic module at call time rather than bound at
# import time so the structural test that spies on
# ``flag_gems.ops.sparse_addmm.addmm`` keeps observing this backend's call.

import importlib
import logging
import warnings

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils import triton_lang_extension as ext

# The generic module object itself (``flag_gems.ops.sparse_addmm`` is shadowed
# by the re-exported function in the package namespace, so a plain import would
# bind the function).
_generic_sparse_addmm = importlib.import_module("flag_gems.ops.sparse_addmm")

logger = logging.getLogger(__name__)


_SPARSE_ADDMM_DTYPES = {
    torch.float16,
    torch.bfloat16,
    torch.float32,
    torch.float64,
}

# Widest column tile the dependent row walk can keep in flight on GCU400.
_BLOCK_N_MAX = 256
_NUM_WARPS = 4


@libentry()
@triton.jit(do_not_specialize=["alpha", "beta"])
def _sparse_addmm_kernel(
    crow_ptr,
    col_ptr,
    val_ptr,
    mat2_ptr,
    self_ptr,
    out_ptr,
    alpha,
    beta,
    M,
    N,
    stride_mat2_k,
    stride_mat2_n,
    stride_self_m,
    stride_self_n,
    stride_out_m,
    stride_out_n,
    HAS_SPARSE: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    IS_FP64: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """One program per (row, column block) of the dense output.

    Walks the CSR row ``[crow[row], crow[row + 1])`` and accumulates
    ``val[e] * mat2[col[e], :]`` in fp32/fp64, then applies the addmm
    epilogue ``alpha * acc + beta * self``.
    """
    row = ext.program_id(0)
    rn = ext.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    rmask = rn < N
    row64 = row.to(tl.int64)
    col_off = (rn * stride_mat2_n).to(tl.int64)

    acc_dtype = tl.float64 if IS_FP64 else tl.float32
    acc = tl.zeros((BLOCK_N,), dtype=acc_dtype)

    if HAS_SPARSE:
        start = tl.load(crow_ptr + row64).to(tl.int64)
        end = tl.load(crow_ptr + row64 + 1).to(tl.int64)
        for e in range(start, end):
            c = tl.load(col_ptr + e).to(tl.int64)
            v = tl.load(val_ptr + e).to(acc_dtype)
            b = tl.load(
                mat2_ptr + c * stride_mat2_k + col_off,
                mask=rmask,
                other=0.0,
            ).to(acc_dtype)
            acc += b * v
        if alpha != 1.0:
            acc *= alpha

    if HAS_BIAS:
        bias = tl.load(
            self_ptr + row64 * stride_self_m + (rn * stride_self_n).to(tl.int64),
            mask=rmask,
            other=0.0,
        ).to(acc_dtype)
        if beta != 1.0:
            bias *= beta
        acc += bias

    cos = (row64 * stride_out_m + (rn * stride_out_n).to(tl.int64)).to(tl.int64)
    tl.store(out_ptr + cos, acc.to(out_ptr.dtype.element_ty), mask=rmask)


def _to_csr(mat1):
    """Normalize every supported sparse layout to CSR.

    The conversion is a torch compute op on the hot path only for non-CSR
    layouts (aten's ``_sparse_addmm`` accepts them too); CSR -- the layout the
    tests and benchmarks use -- is passed through untouched.
    """
    if mat1.layout == torch.sparse_csr:
        return mat1
    if mat1.layout in (
        torch.sparse_coo,
        torch.sparse_csc,
        torch.sparse_bsr,
        torch.sparse_bsc,
    ):
        return mat1.to_sparse_csr()
    raise RuntimeError(
        f"_sparse_addmm: Expected mat1 to have a sparse layout, "
        f"but got {mat1.layout}"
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


def _sparse_addmm_impl(self, mat1, mat2, *, beta=1.0, alpha=1.0, out=None):
    if self.layout != torch.strided:
        raise RuntimeError(
            f"_sparse_addmm: Expected self to have strided layout, "
            f"but got {self.layout}"
        )
    # Dense mat1 falls back to the general FlagGems addmm path, exactly like
    # aten (the Triton kernel only covers the sparse x strided product).
    if mat1.layout == torch.strided:
        M, N = mat1.shape[0], mat2.shape[1]
        if out is None:
            return _generic_sparse_addmm.addmm(self, mat1, mat2, beta=beta, alpha=alpha)
        if out.shape != (M, N):
            # Native resize_out semantics: reuse the caller's storage and
            # write the (M, N) result in place.
            out.set_(out.untyped_storage(), 0, (M, N))
        return _generic_sparse_addmm.addmm_out(
            self, mat1, mat2, beta=beta, alpha=alpha, out=out
        )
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

    if mat1.dtype not in _SPARSE_ADDMM_DTYPES:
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
            out.zero_()

    if M == 0 or N == 0:
        return out

    csr = _to_csr(mat1)
    crow = csr.crow_indices()
    col = csr.col_indices()
    val = csr.values()
    nnz = val.numel()

    has_sparse = bool(alpha != 0.0 and K != 0 and nnz != 0)
    has_bias = bool(beta != 0.0)

    if not has_sparse and not has_bias:
        out.zero_()
        return out

    stride_self_m, stride_self_n = _bias_strides(self, M, N)
    if not has_bias:
        stride_self_m, stride_self_n = 0, 0

    block_n = min(triton.next_power_of_2(N), _BLOCK_N_MAX)
    grid = (M, triton.cdiv(N, block_n))
    with torch_device_fn.device(mat2.device):
        _sparse_addmm_kernel[grid](
            crow,
            col,
            val,
            mat2,
            self,
            out,
            alpha,
            beta,
            M,
            N,
            mat2.stride(0),
            mat2.stride(1),
            stride_self_m,
            stride_self_n,
            out.stride(0),
            out.stride(1),
            HAS_SPARSE=has_sparse,
            HAS_BIAS=has_bias,
            IS_FP64=mat2.dtype == torch.float64,
            BLOCK_N=block_n,
            num_warps=_NUM_WARPS,
        )
    return out


class _SparseAddmmFunction(torch.autograd.Function):
    """Autograd bridge for ``_sparse_addmm``'s engine-derived gradient.

    ATen owns the ``SparseAddmmBackward0`` formula and FlagGems only serves the
    device key, so the native sparse backward would run even when the forward
    kernel is the enflame one. Pairing this wrapper with the dispatch in
    ``_sparse_addmm`` routes the differentiable path through the Triton kernels
    while inference keeps the forward-only entry. The forward stays on the
    enflame kernel; the backward reuses the shared Triton sparse backward.
    """

    @staticmethod
    def forward(ctx, self, mat1, mat2, beta, alpha):
        ctx.save_for_backward(self, mat1, mat2)
        ctx.beta = beta
        ctx.alpha = alpha
        return _sparse_addmm_impl(self, mat1, mat2, beta=beta, alpha=alpha)

    @staticmethod
    def backward(ctx, grad_output):
        self, mat1, mat2 = ctx.saved_tensors
        from ._sparse_addmm_backward import sparse_addmm_backward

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


def sparse_addmm(self, mat1, mat2, *, beta=1.0, alpha=1.0):
    logger.debug("GEMS_ENFLAME_GCU400 SPARSE_ADDMM")
    if torch.is_grad_enabled() and (
        self.requires_grad or mat1.requires_grad or mat2.requires_grad
    ):
        return _SparseAddmmFunction.apply(self, mat1, mat2, beta, alpha)
    return _sparse_addmm_impl(self, mat1, mat2, beta=beta, alpha=alpha)


def sparse_addmm_out(self, mat1, mat2, *, beta=1.0, alpha=1.0, out=None):
    logger.debug("GEMS_ENFLAME_GCU400 SPARSE_ADDMM_OUT")
    if out is None:
        raise TypeError("_sparse_addmm(): out must be provided for out variant")
    return _sparse_addmm_impl(self, mat1, mat2, beta=beta, alpha=alpha, out=out)


def _sparse_addmm(self, mat1, mat2, *, beta=1.0, alpha=1.0):
    warnings.warn(
        "_sparse_addmm is deprecated "
        "and will be removed in a future release; "
        "use sparse_addmm instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return sparse_addmm(self, mat1, mat2, beta=beta, alpha=alpha)


def _sparse_addmm_out(self, mat1, mat2, *, beta=1.0, alpha=1.0, out=None):
    warnings.warn(
        "_sparse_addmm_out is deprecated "
        "and will be removed in a future release; "
        "use sparse_addmm_out instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return sparse_addmm_out(self, mat1, mat2, beta=beta, alpha=alpha, out=out)
