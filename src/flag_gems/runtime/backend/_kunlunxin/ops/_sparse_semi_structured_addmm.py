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

"""Kunlunxin override for ``_sparse_semi_structured_addmm``.

The generic kernel evaluates the 2:4 selection on rank-3 tiles
(``a[:, :, None] * b[None, :, :]``) and reduces them with ``tl.sum(...,
axis=1)`` inside a runtime K loop.  On TritonXPU that fails to lower
(``TritonXPULegalize`` -> "Failures have been detected while processing an MLIR
pass pipeline"), so the operator is unusable on this backend (every case fails
at compile time).

This override reuses the two patterns already proven on XPU3 in
``_sparse_semi_structured_linear``:

1. a flat 1-D 32-bit-word "gate" that materialises the 2:4-masked ``mat1``
   (every access affine: ``g = lane // words_per_group`` is a repeated index);
2. an exact-tiling ``tl.dot`` GEMM that folds the ``alpha``/``beta`` addmm
   epilogue (``alpha * acc + beta * input``) into the store.

A strided fallback (2-D gate + backend ``mm`` + flat epilogue) keeps arbitrary
shapes/strides correct; the fast path additionally requires contiguous
operands and power-of-two tiles that divide M/N/K exactly, because TritonXPU
mis-lowers masked ``tl.dot`` operands.
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn

from ._sparse_semi_structured_linear import _sparse_gate_linear_kernel, _word_gate_mask
from .mm import mm as _gems_mm

logger = logging.getLogger(__name__)


@triton.jit
def _addmm_gemm_epilogue_kernel(
    A,
    B,
    X,
    C,
    stride_am,
    stride_bk,
    stride_xm,
    stride_cm,
    alpha,
    beta,
    K: tl.constexpr,
    IEEE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """``C = alpha * (A @ B) + beta * X`` for exactly tiled operands.

    ``A`` is the gated (M, K) row-major operand, ``B`` a contiguous (K, N),
    ``X`` the contiguous (M, N) addend.  Tiles divide M/N/K exactly, so no
    operand is ever value- or load-masked (masked ``tl.dot`` operands do not
    lower with correct values on XPU3).
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rk = tl.arange(0, BLOCK_K)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, K // BLOCK_K):
        a = tl.load(A + rm[:, None] * stride_am + (k * BLOCK_K + rk)[None, :])
        b = tl.load(B + (k * BLOCK_K + rk)[:, None] * stride_bk + rn[None, :])
        if IEEE:
            # fp32: the default dot truncates to TF32; ieee is fp32-exact and
            # measured the same cost on XPU3.
            acc += tl.dot(a, b, input_precision="ieee")
        else:
            acc += tl.dot(a, b)

    x = tl.load(X + rm[:, None] * stride_xm + rn[None, :]).to(tl.float32)
    out = acc * alpha + x * beta
    tl.store(
        C + rm[:, None] * stride_cm + rn[None, :],
        out.to(C.dtype.element_ty),
    )


@triton.jit
def _addmm_epilogue_kernel(
    X,
    Inp,
    Out,
    MN,
    alpha,
    beta,
    BLOCK: tl.constexpr,
):
    """``Out = alpha * X + beta * Inp`` over contiguous (M, N) buffers."""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < MN
    # Clamp inactive lanes into the allocation: masked accesses whose addresses
    # leave the buffer mis-lower on XPU3.
    oc = tl.minimum(offs, MN - 1)

    x = tl.load(X + oc, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(Inp + oc, mask=mask, other=0.0).to(tl.float32)
    out = x * alpha + b * beta
    tl.store(Out + oc, out.to(Out.dtype.element_ty), mask=mask)


def _pow2_div(n: int, cap: int) -> int:
    """Largest power of two that divides ``n`` and is <= ``cap``."""
    b = 1
    while b * 2 <= cap and n % (b * 2) == 0:
        b *= 2
    return b


def _fast_tiles(M: int, N: int, K: int):
    """Tile shapes for the exact-tiling GEMM, or None when it does not apply.

    ``tl.dot`` needs BLOCK_M/BLOCK_N/BLOCK_K >= 16 and (on XPU3) the operands
    must never be masked, so every tile has to divide its dimension.
    """
    bm = _pow2_div(M, 128)
    bn = _pow2_div(N, 128)
    bk = _pow2_div(K, 64)
    if bm < 16 or bn < 16 or bk < 16:
        return None
    return bm, bn, bk


def _sparse_semi_structured_addmm(
    input_tensor: torch.Tensor,
    mat1: torch.Tensor,
    mat1_meta: torch.Tensor,
    mat2: torch.Tensor,
    *,
    alpha: float = 1.0,
    beta: float = 1.0,
    out_dtype=None,
) -> torch.Tensor:
    """``alpha * (sparse(mat1) @ mat2) + beta * input_tensor`` on XPU3.

    ``mat1`` is (M, 4*K4) dense with the 2:4 pattern, ``mat1_meta`` is the
    (M, K4) mask (True keeps positions 0/1 of each group, False keeps 2/3).
    """
    logger.debug("GEMS_KUNLUNXIN _SPARSE_SEMI_STRUCTURED_ADDMM")

    M = mat1.shape[0]
    K4 = mat1_meta.shape[1]
    N = mat2.shape[1]
    K = 4 * K4

    # Validate shapes
    assert mat1.shape == (
        M,
        K,
    ), f"Expected mat1 shape ({M}, {K}), got {mat1.shape}"
    assert mat2.shape == (
        K,
        N,
    ), f"Expected mat2 shape ({K}, {N}), got {mat2.shape}"
    assert mat1_meta.shape == (
        M,
        K4,
    ), f"Expected mat1_meta shape ({M}, {K4}), got {mat1_meta.shape}"
    assert input_tensor.shape == (
        M,
        N,
    ), f"Expected input_tensor shape ({M}, {N}), got {input_tensor.shape}"

    output_dtype = out_dtype if out_dtype is not None else mat1.dtype

    # Empty extents: return the empty result directly (no zero-grid launches).
    if M == 0 or N == 0:
        return torch.empty((M, N), device=mat1.device, dtype=output_dtype)
    # K == 0 has only the beta * input term.  The dense mm fallback launches a
    # zero-program K grid and leaves its preallocated output uninitialised, so
    # fold the zero product through the existing epilogue explicitly.
    if K == 0:
        acc = torch.zeros((M, N), device=mat1.device, dtype=mat1.dtype)
        return _finish_addmm(acc, input_tensor.contiguous(), alpha, beta, output_dtype)

    contiguous = (
        input_tensor.is_contiguous()
        and mat1.is_contiguous()
        and mat1_meta.is_contiguous()
        and mat2.is_contiguous()
        and mat1.dtype.itemsize in (2, 4)
        and input_tensor.dtype == mat1.dtype
        and mat2.dtype == mat1.dtype
    )

    if contiguous:
        masked, _blk = _word_gate_mask(
            mat1, mat1_meta, M, K, mat1.dtype.itemsize, mat1.device
        )
        tiles = _fast_tiles(M, N, K)
        if masked is not None and tiles is not None:
            bm, bn, bk = tiles
            out = torch.empty((M, N), device=mat1.device, dtype=output_dtype)
            with torch_device_fn.device(mat1.device):
                _addmm_gemm_epilogue_kernel[(M // bm, N // bn)](
                    masked,
                    mat2,
                    input_tensor,
                    out,
                    masked.stride(0),
                    mat2.stride(0),
                    input_tensor.stride(0),
                    out.stride(0),
                    alpha,
                    beta,
                    K,
                    mat1.dtype == torch.float32,
                    BLOCK_M=bm,
                    BLOCK_N=bn,
                    BLOCK_K=bk,
                )
            return out
        if masked is not None:
            # Tiles do not divide M/N/K: dense matmul with the backend mm.
            acc = _gems_mm(masked, mat2)
            return _finish_addmm(acc, input_tensor, alpha, beta, output_dtype)

    # Fallback: arbitrary strides.  Materialise the gated (M, K) mat1 with the
    # strided 2-D gate, then dense matmul + flat epilogue.
    m1 = mat1.contiguous()
    meta = mat1_meta.contiguous()
    m2 = mat2.contiguous()
    x = input_tensor.contiguous()

    masked = torch.empty((M, K), device=m1.device, dtype=m1.dtype)
    BLOCK_M = 16
    BLOCK_C = 512
    grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(K, BLOCK_C))
    with torch_device_fn.device(m1.device):
        _sparse_gate_linear_kernel[grid](
            m1,
            meta,
            masked,
            M,
            K4,
            m1.stride(0),
            m1.stride(1),
            meta.stride(0),
            meta.stride(1),
            masked.stride(0),
            masked.stride(1),
            BLOCK_N=BLOCK_M,
            BLOCK_C=BLOCK_C,
        )

    acc = _gems_mm(masked, m2)
    return _finish_addmm(acc, x, alpha, beta, output_dtype)


def _finish_addmm(acc, input_tensor, alpha, beta, output_dtype):
    """Apply ``alpha * acc + beta * input`` to a dense (M, N) result."""
    M, N = acc.shape
    result = torch.empty((M, N), device=acc.device, dtype=output_dtype)
    MN = M * N
    BLOCK = 1024
    with torch_device_fn.device(acc.device):
        _addmm_epilogue_kernel[(triton.cdiv(MN, BLOCK),)](
            acc,
            input_tensor,
            result,
            MN,
            alpha,
            beta,
            BLOCK=BLOCK,
        )
    return result
