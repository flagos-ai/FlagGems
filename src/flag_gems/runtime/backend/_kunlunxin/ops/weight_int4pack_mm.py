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

"""XPU override for ``weight_int4pack_mm``.

The generic kernel feeds ``tl.dot`` operands loaded with a stride-2 K index
(the interleaved even/odd columns of the packed weight and of A).  On this XPU
Triton backend a ``tl.dot`` operand produced by a stride-2 load is miscompiled
(verified with an unmasked 16x16x16 single-dot kernel: wrong values, while the
same data loaded contiguously is correct).  The kernel is therefore split in
two launches:

* ``_dequant_kernel`` unpacks and dequantizes the packed weights into a
  contiguous float32 (N, K) workspace, writing even and odd columns to their
  interleaved positions;
* ``_gemm_kernel`` computes ``C = A @ W^T`` with contiguous K stride-1 loads for
  both operands, the accumulation orientation that is verified correct on XPU.

Host-side validation and semantics (packing convention, shapes, output dtype)
match ``flag_gems.ops.weight_int4pack_mm``.
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)

_DEQ_BN = 16
_DEQ_BK2 = 32
_GEMM_BM = 16
_GEMM_BN = 16
_GEMM_BK = 32


@libentry()
@triton.jit
def _dequant_kernel(
    Bp_ptr,
    SZ_ptr,
    W_ptr,
    N,
    K,
    qG,
    BN: tl.constexpr,
    BK2: tl.constexpr,
):
    """Unpack packed int4 weights (N, K//2) into a float32 (N, K) buffer."""
    pid = tl.program_id(0)
    num_pid_k = tl.cdiv(K // 2, BK2)
    pid_n = pid // num_pid_k
    pid_k = pid % num_pid_k
    on = pid_n * BN + tl.arange(0, BN)
    ok2 = pid_k * BK2 + tl.arange(0, BK2)
    K2 = K // 2
    nn = on < N
    km = ok2 < K2
    bp = tl.load(
        Bp_ptr + on[:, None] * K2 + ok2[None, :],
        mask=nn[:, None] & km[None, :],
        other=0,
    ).to(tl.int32)
    low = (bp & 0xF).to(tl.float32)
    high = ((bp >> 4) & 0xF).to(tl.float32)
    # qG is even, so the even/odd column pair sharing a packed byte always
    # falls in the same quantization group.
    g = ok2 // (qG // 2)
    sp = SZ_ptr + g[None, :] * (N * 2) + on[:, None] * 2
    mask = nn[:, None] & km[None, :]
    scale = tl.load(sp, mask=mask, other=0.0).to(tl.float32)
    zero = tl.load(sp + 1, mask=mask, other=0.0).to(tl.float32)
    we = (low - zero) * scale
    wo = (high - zero) * scale
    even = 2 * ok2
    tl.store(W_ptr + on[:, None] * K + even[None, :], we, mask=mask)
    tl.store(W_ptr + on[:, None] * K + (even + 1)[None, :], wo, mask=mask)


@libentry()
@triton.jit
def _gemm_kernel(
    A_ptr,
    W_ptr,
    C_ptr,
    M,
    N,
    K,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    """C = A @ W^T with contiguous K loads for both dot operands."""
    pid = tl.program_id(0)
    num_pid_n = tl.cdiv(N, BN)
    pid_m = pid // num_pid_n
    pid_n = pid % num_pid_n
    om = pid_m * BM + tl.arange(0, BM)
    on = pid_n * BN + tl.arange(0, BN)
    ok = tl.arange(0, BK)
    mm = om < M
    nn = on < N
    acc = tl.zeros((BN, BM), dtype=tl.float32)
    for start in range(0, K, BK):
        kk = start + ok
        km = kk < K
        w = tl.load(
            W_ptr + on[:, None] * K + kk[None, :],
            mask=nn[:, None] & km[None, :],
            other=0.0,
        ).to(tl.float32)
        at = tl.load(
            A_ptr + kk[:, None] + om[None, :] * K,
            mask=km[:, None] & mm[None, :],
            other=0.0,
        ).to(tl.float32)
        acc += tl.dot(w, at, out_dtype=tl.float32, allow_tf32=False)
    tl.store(
        C_ptr + om[None, :] * N + on[:, None],
        acc.to(C_ptr.dtype.element_ty),
        mask=mm[None, :] & nn[:, None],
    )


def weight_int4pack_mm(
    A: torch.Tensor,
    mat2: torch.Tensor,
    qGroupSize: int,
    qScaleAndZeros: torch.Tensor,
) -> torch.Tensor:
    """Int4 packed weight matrix multiplication."""
    logger.debug("GEMS_KUNLUNXIN WEIGHT_INT4PACK_MM")

    M, K = A.shape
    N = mat2.shape[0]
    K_half = mat2.shape[1]
    assert K == K_half * 2, (
        f"mat2 shape[1] ({K_half}) must equal K//2 where K={K} (from A), "
        f"got K_half * 2 = {K_half * 2} != K={K}"
    )
    assert (
        K % qGroupSize == 0
    ), f"K ({K}) must be divisible by qGroupSize ({qGroupSize})"
    assert qGroupSize % 2 == 0, f"qGroupSize ({qGroupSize}) must be even"
    assert mat2.dtype == torch.uint8, f"mat2 must be uint8, got {mat2.dtype}"
    assert A.dtype.is_floating_point, f"A must be a floating point type, got {A.dtype}"

    A = A.contiguous()
    mat2 = mat2.contiguous()
    qScaleAndZeros = qScaleAndZeros.contiguous()

    out = torch.empty((M, N), dtype=A.dtype, device=A.device)
    if out.numel() == 0:
        return out

    W = torch.empty((N, K), dtype=torch.float32, device=A.device)
    with torch_device_fn.device(A.device):
        deq_grid = (triton.cdiv(N, _DEQ_BN) * triton.cdiv(K // 2, _DEQ_BK2),)
        _dequant_kernel[deq_grid](
            mat2,
            qScaleAndZeros,
            W,
            N,
            K,
            qGroupSize,
            BN=_DEQ_BN,
            BK2=_DEQ_BK2,
        )
        gemm_grid = (triton.cdiv(M, _GEMM_BM) * triton.cdiv(N, _GEMM_BN),)
        _gemm_kernel[gemm_grid](
            A,
            W,
            out,
            M,
            N,
            K,
            BM=_GEMM_BM,
            BN=_GEMM_BN,
            BK=_GEMM_BK,
        )

    return out
