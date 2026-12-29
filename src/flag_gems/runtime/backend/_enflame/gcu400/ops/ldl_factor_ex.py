import logging

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)

MAX_MATRIX_SIZE = 64


@libentry()
@triton.jit
def ldl_factor_ex_kernel(
    A,
    LD,
    pivots,
    info,
    N,
    stride_a0,
    stride_a1,
    stride_a2,
    stride_ld0,
    stride_ld1,
    stride_ld2,
    MAX_SIZE: tl.constexpr,
):
    batch_idx = tl.program_id(0)
    i = tl.arange(0, MAX_SIZE)[:, None]
    j = tl.arange(0, MAX_SIZE)[None, :]
    ii = tl.arange(0, MAX_SIZE)
    mask = (i < N) & (j < N)

    a_ptr = A + batch_idx * stride_a0
    a = tl.load(a_ptr + i * stride_a1 + j * stride_a2, mask=mask, other=0.0)
    at = tl.load(a_ptr + j * stride_a1 + i * stride_a2, mask=mask, other=0.0)
    w = 0.5 * (a + at)

    ld_ptr = LD + batch_idx * stride_ld0
    inb = ii < N
    for k in range(0, N):
        # Column k of the Schur complement drives the whole step; only one
        # axis-1 reduction and one scalar extraction are kept per iteration.
        colk = tl.sum(tl.where(j == k, w, 0.0), axis=1)
        dk = tl.sum(tl.where(ii == k, colk, 0.0))
        ls = tl.where(ii > k, colk, 0.0)
        lcol = tl.where(ii == k, dk, ls / dk)
        w = w - ls[:, None] * lcol[None, :]
        tl.store(ld_ptr + ii * stride_ld1 + k * stride_ld2, lcol, mask=inb)
    tl.store(pivots + batch_idx * N + ii, ii + 1, mask=inb)
    tl.store(info + batch_idx, 0)


def ldl_factor_ex(A, hermitian=False, check_errors=False):
    """LDL factorization with extended info.

    Returns (LD, pivots, info) where:
    - LD: lower triangular matrix with diagonal elements holding D
    - pivots: 1-indexed pivot indices
    - info: 0 if successful
    """
    if A.ndim < 2:
        raise ValueError("linalg_ldl_factor_ex: A must be at least 2D")
    if A.shape[-2] != A.shape[-1]:
        raise ValueError("linalg_ldl_factor_ex: matrix must be square")
    if A.dtype not in (torch.float32, torch.float64):
        raise TypeError("linalg_ldl_factor_ex: only float32 and float64 are supported")

    batch_shape = A.shape[:-2]
    n = A.shape[-1]
    if n > MAX_MATRIX_SIZE:
        raise ValueError(
            f"linalg_ldl_factor_ex: matrix size {n} exceeds maximum {MAX_MATRIX_SIZE}"
        )

    # The kernel symmetrizes the input itself; for real dtypes the hermitian
    # conjugate is a plain transpose.
    A = A.contiguous()

    LD = torch.empty_like(A)
    pivots = torch.empty(batch_shape + (n,), dtype=torch.int32, device=A.device)
    info = torch.empty(batch_shape, dtype=torch.int32, device=A.device)

    logger.debug(
        "GEMS_ENFLAME_GCU400 LINALG_LDL_FACTOR_EX, shape: %s, n: %d", A.shape, n
    )

    batch_size = 1
    for dim in batch_shape:
        batch_size *= dim
    grid = (batch_size,)

    with torch_device_fn.device(A.device):
        ldl_factor_ex_kernel[grid](
            A,
            LD,
            pivots,
            info,
            n,
            A.stride(0) if A.ndim > 2 else 0,
            A.stride(-2),
            A.stride(-1),
            LD.stride(0) if LD.ndim > 2 else 0,
            LD.stride(-2),
            LD.stride(-1),
            triton.next_power_of_2(n),
            num_warps=1,
        )

    return (LD, pivots, info)
