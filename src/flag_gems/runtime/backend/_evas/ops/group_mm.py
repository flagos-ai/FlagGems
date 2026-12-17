"""EVAS grouped GEMM with GPU row-tile ownership."""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils.tensor_wrapper import StridedBuffer

from ..utils.readonly_data import prepare_shared_readonly
from .zeros import zero_

logger = logging.getLogger(__name__)


@libentry()
@triton.jit
def _grouped_rows(
    A,
    B,
    Offsets,
    Out,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    GROUPS: tl.constexpr,
    OFFS_STRIDE: tl.constexpr,
    A_M: tl.constexpr,
    A_K: tl.constexpr,
    B_G: tl.constexpr,
    B_K: tl.constexpr,
    B_N: tl.constexpr,
    C_M: tl.constexpr,
    C_N: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    group = tl.program_id(2)
    end = tl.load(Offsets + group * OFFS_STRIDE)
    previous = tl.load(Offsets + tl.maximum(group - 1, 0) * OFFS_STRIDE)
    start = tl.where(group > 0, previous, 0)
    start = tl.maximum(tl.minimum(start, M), 0)
    end = tl.maximum(tl.minimum(end, M), start)
    m_size = end - start
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    if pid_m * BLOCK_M < m_size:
        rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        rk = tl.arange(0, BLOCK_K)
        gm = start + rm
        row_valid = rm < m_size
        col_valid = rn < N
        b_base = B + group * B_G
        accumulator = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
        for base in range(0, K, BLOCK_K):
            k_offs = base + rk
            k_valid = k_offs < K
            av = tl.load(
                A + gm[:, None] * A_M + k_offs[None, :] * A_K,
                mask=row_valid[:, None] & k_valid[None, :],
                other=0.0,
            )
            bv = tl.load(
                b_base + k_offs[:, None] * B_K + rn[None, :] * B_N,
                mask=k_valid[:, None] & col_valid[None, :],
                other=0.0,
            )
            accumulator += tl.dot(av, bv, out_dtype=tl.float32, allow_tf32=False)
        valid = row_valid[:, None] & col_valid[None, :]
        tl.store(
            Out + gm[:, None] * C_M + rn[None, :] * C_N,
            accumulator.to(Out.dtype.element_ty),
            mask=valid,
        )


def group_mm(A, B, offs):
    logger.debug("GEMS_EVAS GROUP_MM")
    if A.ndim != 2 or B.ndim != 3:
        raise RuntimeError("group_mm requires a 2D first input and 3D second input")
    if A.device.type != "lpu" or B.device != A.device or offs.device != A.device:
        raise RuntimeError("group_mm inputs and offsets must share the LPU device")
    if A.dtype != B.dtype or A.dtype not in (
        torch.float16,
        torch.bfloat16,
        torch.float32,
    ):
        raise NotImplementedError(
            "EVAS group_mm requires matching supported floating dtypes"
        )
    M, K = A.shape
    groups, other_k, N = B.shape
    if K != other_k:
        raise RuntimeError("group_mm matrix reduction dimensions must match")
    if (
        offs.ndim != 1
        or offs.numel() != groups
        or offs.dtype not in (torch.int32, torch.int64)
    ):
        raise RuntimeError("group_mm requires one int32/int64 ending offset per group")
    if not groups and M:
        raise RuntimeError("nonempty rows require at least one group")
    result = torch.empty((M, N), dtype=A.dtype, device=A.device)
    if not result.numel():
        return result
    if not K:
        return zero_(result)
    B = prepare_shared_readonly(B, name="B")
    for tensor in (A, B, result):
        span = sum(
            (size - 1) * stride for size, stride in zip(tensor.shape, tensor.stride())
        )
        if max(tensor.numel(), span + 1) > 2147483647:
            raise OverflowError("group_mm offsets exceed int32")
    factor = 2 if offs.dtype == torch.int64 else 1
    offsets = StridedBuffer(offs, dtype=torch.int32, strides=(offs.stride(0) * factor,))
    block_m, block_n, block_k = 32, 64, 64
    with torch_device_fn.device(A.device):
        _grouped_rows[(triton.cdiv(M, block_m), triton.cdiv(N, block_n), groups)](
            A,
            B,
            offsets,
            result,
            M,
            N,
            K,
            groups,
            offs.stride(0) * factor,
            A.stride(0),
            A.stride(1),
            B.stride(0),
            B.stride(1),
            B.stride(2),
            result.stride(0),
            result.stride(1),
            block_m,
            block_n,
            block_k,
            num_warps=1,
            num_stages=1,
        )
    return result
