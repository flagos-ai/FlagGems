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

import logging

import torch
import triton
import triton.language as tl

from flag_gems.utils import libentry

logger = logging.getLogger(__name__)


def _select_bmm_config(M, N, K, dtype):
    # Scale-dependent tile/warp selection: large GEMMs need num_warps=2 to keep
    # the DMA engine overlapped, while small tiles run best with 1-2 warps.
    # num_stages stays 3; a bf16 ns=2 config triggers a gcu llvm-link segfault.
    big = max(M, N, K)
    if dtype == torch.float64:
        block_m, block_n, block_k, num_warps, num_stages = 64, 64, 32, 4, 3
    elif big >= 2048:
        block_m, block_n, block_k, num_warps, num_stages = 128, 256, 128, 2, 3
    elif big >= 512:
        block_m, block_n, block_k, num_warps, num_stages = 256, 128, 128, 2, 3
    elif big >= 256:
        if dtype == torch.float32:
            block_m, block_n, block_k, num_warps, num_stages = 64, 64, 64, 1, 3
        else:
            block_m, block_n, block_k, num_warps, num_stages = 64, 128, 64, 2, 3
    else:
        block_m, block_n, block_k, num_warps, num_stages = 64, 64, 32, 4, 3

    # Exact decision: when all three dimensions are divisible by the selected tile, compile an unmasked fast path.
    even = M % block_m == 0 and N % block_n == 0 and K % block_k == 0
    return block_m, block_n, block_k, num_warps, num_stages, even


@libentry()
@triton.jit
def bmm_kernel(
    A,
    B,
    O,
    Batch,
    M,
    N,
    K,
    stride_ab: tl.constexpr,
    stride_am: tl.constexpr,
    stride_ak: tl.constexpr,
    stride_bb: tl.constexpr,
    stride_bk: tl.constexpr,
    stride_bn: tl.constexpr,
    stride_ob: tl.constexpr,
    stride_om: tl.constexpr,
    stride_on: tl.constexpr,
    dot_out_dtype: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    EVEN: tl.constexpr,
):
    pid = tl.program_id(0)
    grid_m = tl.cdiv(M, BLOCK_M)
    grid_n = tl.cdiv(N, BLOCK_N)
    tiles_per_batch = grid_m * grid_n

    pid_b = pid // tiles_per_batch
    pid_mn = pid % tiles_per_batch

    width = GROUP_M * grid_n
    group_id = pid_mn // width
    group_size = min(grid_m - group_id * GROUP_M, GROUP_M)
    pid_m = group_id * GROUP_M + (pid_mn % group_size)
    pid_n = (pid_mn % width) // group_size

    a_base = A + pid_b * stride_ab
    b_base = B + pid_b * stride_bb
    o_base = O + pid_b * stride_ob

    a_bp = tl.make_block_ptr(
        base=a_base,
        shape=(M, K),
        strides=(stride_am, stride_ak),
        offsets=(pid_m * BLOCK_M, 0),
        block_shape=(BLOCK_M, BLOCK_K),
        order=(1, 0),
    )
    b_bp = tl.make_block_ptr(
        base=b_base,
        shape=(K, N),
        strides=(stride_bk, stride_bn),
        offsets=(0, pid_n * BLOCK_N),
        block_shape=(BLOCK_K, BLOCK_N),
        order=(1, 0),
    )

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=dot_out_dtype)
    # EVEN is a compile-time constant: a runtime branch degrades dot to scalar
    # compute, so it must be trimmed statically.
    if EVEN:
        for _ in range(0, tl.cdiv(K, BLOCK_K)):
            a = tl.load(a_bp)
            b = tl.load(b_bp)
            acc += tl.dot(a, b, out_dtype=dot_out_dtype, allow_tf32=False)
            a_bp = tl.advance(a_bp, (0, BLOCK_K))
            b_bp = tl.advance(b_bp, (BLOCK_K, 0))
    else:
        for _ in range(0, tl.cdiv(K, BLOCK_K)):
            a = tl.load(a_bp, boundary_check=(0, 1), padding_option="zero")
            b = tl.load(b_bp, boundary_check=(0, 1), padding_option="zero")
            acc += tl.dot(a, b, out_dtype=dot_out_dtype, allow_tf32=False)
            a_bp = tl.advance(a_bp, (0, BLOCK_K))
            b_bp = tl.advance(b_bp, (BLOCK_K, 0))

    o_bp = tl.make_block_ptr(
        base=o_base,
        shape=(M, N),
        strides=(stride_om, stride_on),
        offsets=(pid_m * BLOCK_M, pid_n * BLOCK_N),
        block_shape=(BLOCK_M, BLOCK_N),
        order=(1, 0),
    )
    o = acc.to(O.dtype.element_ty)
    if EVEN:
        tl.store(o_bp, o)
    else:
        tl.store(o_bp, o, boundary_check=(0, 1))


def _launch_bmm(A, B, out, Batch, M, N, K):
    block_m, block_n, block_k, num_warps, num_stages, even = _select_bmm_config(
        M, N, K, A.dtype
    )
    grid = (Batch * triton.cdiv(M, block_m) * triton.cdiv(N, block_n),)
    dot_out_dtype = tl.float64 if A.dtype == torch.float64 else tl.float32
    bmm_kernel[grid](
        A,
        B,
        out,
        Batch,
        M,
        N,
        K,
        A.stride(0),
        A.stride(1),
        A.stride(2),
        B.stride(0),
        B.stride(1),
        B.stride(2),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        dot_out_dtype=dot_out_dtype,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        GROUP_M=8,
        EVEN=even,
        num_warps=num_warps,
        num_stages=num_stages,
    )


def _bmm(A, B, out=None):
    """Batched matrix multiply for contiguous 3D tensors of shape (batch, M, K) x (batch, K, N)."""
    batch, M, K = A.shape
    N = B.shape[2]
    if out is None:
        out = torch.empty((batch, M, N), dtype=A.dtype, device=A.device)
    _launch_bmm(A, B, out, batch, M, N, K)
    return out


def _matrix_power(A, n, dest=None):
    """Compute A ** n for a batched square matrix using the Triton bmm kernel.

    ``A`` is expected to be a contiguous 3D tensor of shape (batch, M, M).
    When ``dest`` is given (contiguous, non-aliasing), the final bmm writes
    its result directly into it, saving one full-matrix copy.
    """
    batch, M, _ = A.shape

    if n == 0:
        eye = torch.eye(M, dtype=A.dtype, device=A.device)
        eye = eye.unsqueeze(0).expand(batch, M, M)
        if dest is not None:
            dest.copy_(eye)
            return dest
        return eye.contiguous()

    if n < 0:
        # A ** (-k) == inv(A) ** k. Matrix inversion has no efficient Triton
        # equivalent here, so obtain the inverse through an LU factorization
        # and a solve against the identity.
        eye = (
            torch.eye(M, dtype=A.dtype, device=A.device)
            .unsqueeze(0)
            .expand(batch, M, M)
            .contiguous()
        )
        lu, pivots = torch.linalg.lu_factor(A)
        A = torch.linalg.lu_solve(lu, pivots, eye).contiguous()
        n = -n

    if n == 1:
        if dest is not None:
            dest.copy_(A)
            return dest
        return A.clone()

    # Binary exponentiation (repeated squaring) via batched matmuls. Count the
    # launches up front so the final bmm can write straight into ``dest``.
    total_bmm = (n.bit_length() - 1) + (bin(n).count("1") - 1)
    launched = 0
    result = None
    base = A
    while n > 0:
        if n & 1:
            if result is None:
                result = base
            else:
                launched += 1
                result = _bmm(result, base, out=dest if launched == total_bmm else None)
        n >>= 1
        if n > 0:
            launched += 1
            base = _bmm(base, base, out=dest if launched == total_bmm else None)
    return result


def _validate_matrix_power_args(A):
    assert A.ndim >= 2, "matrix_power expects a tensor of at least 2 dimensions"
    assert A.shape[-1] == A.shape[-2], "matrix_power expects square matrices"
    assert A.dtype in [
        torch.float16,
        torch.bfloat16,
        torch.float32,
        torch.float64,
    ], f"matrix_power only supports float16, bfloat16, float32, float64, got {A.dtype}"


def _dest_writable(out, A):
    # The final bmm reads its operand buffers while writing ``dest``; reject
    # any ``out`` that could overlap the input storage, plus shape/dtype/
    # contiguity mismatches, so the copy-based fallback stays available.
    if out.shape != A.shape or out.dtype != A.dtype or out.device != A.device:
        return False
    if not out.is_contiguous():
        return False
    if out.data_ptr() == A.data_ptr():
        return False
    if out.untyped_storage().data_ptr() == A.untyped_storage().data_ptr():
        return False
    return True


def matrix_power(A, n):
    logger.debug("GEMS_ENFLAME_GCU400 MATRIX_POWER")
    _validate_matrix_power_args(A)

    M = A.shape[-1]
    batch_shape = A.shape[:-2]
    A3 = A.reshape(-1, M, M).contiguous()

    out = _matrix_power(A3, n)
    return out.reshape(*batch_shape, M, M)


def matrix_power_out(A, n, *, out):
    logger.debug("GEMS_ENFLAME_GCU400 MATRIX_POWER_OUT")
    _validate_matrix_power_args(A)

    if _dest_writable(out, A):
        M = A.shape[-1]
        A3 = A.reshape(-1, M, M).contiguous()
        _matrix_power(A3, n, dest=out.reshape(-1, M, M))
        return out

    result = matrix_power(A, n)
    out.copy_(result)
    return out
