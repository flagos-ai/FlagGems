# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import logging

import torch
import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor

from flag_gems.ops.bmm_w8a8_fp8 import bmm_w8a8_fp8 as block_scaled_bmm
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

from .mm_w8a8_fp8 import mm_w8a8_fp8_out

logger = logging.getLogger(__name__)


@libentry()
@triton.jit
def _channel_bmm_kernel(
    A,
    B,
    SA,
    SB,
    C,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    A_BATCH: tl.constexpr,
    AM: tl.constexpr,
    AK: tl.constexpr,
    B_BATCH: tl.constexpr,
    BK_STRIDE: tl.constexpr,
    BN_STRIDE: tl.constexpr,
    C_BATCH: tl.constexpr,
    CM: tl.constexpr,
    CN: tl.constexpr,
    SA_BATCH: tl.constexpr,
    SA_ROW: tl.constexpr,
    SB_BATCH: tl.constexpr,
    SB_COL: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    DESCRIPTOR: tl.constexpr,
):
    batch = tl.program_id(2)
    pid = tl.program_id(0)
    grid_m, grid_n = tl.cdiv(M, BM), tl.cdiv(N, BN)
    group = pid // (4 * grid_n)
    first_m = group * 4
    group_m = tl.minimum(grid_m - first_m, 4)
    local_pid = pid % (4 * grid_n)
    pm = first_m + local_pid % group_m
    pn = local_pid // group_m
    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    # A single runtime K partition preserves MUSA's pipelined TME lowering.
    # The launch fixes this axis to one; no split-K workspace is needed.
    blocks = tl.cdiv(K, BK)
    start = tl.program_id(1) * blocks
    for block in tl.range(start, tl.minimum(start + blocks, blocks)):
        if DESCRIPTOR:
            a = tl.load_tensor_descriptor(A, [batch * M + pm * BM, block * BK])
            bt = tl.load_tensor_descriptor(B, [batch * N + pn * BN, block * BK])
        else:
            kk = block * BK + rk
            a = tl.load(
                A + batch.to(tl.int64) * A_BATCH + rm[:, None] * AM + kk[None, :] * AK,
                (rm[:, None] < M) & (kk[None, :] < K),
                0.0,
            )
            bt = tl.load(
                B
                + batch.to(tl.int64) * B_BATCH
                + rn[:, None] * BN_STRIDE
                + kk[None, :] * BK_STRIDE,
                (rn[:, None] < N) & (kk[None, :] < K),
                0.0,
            )
        acc = tl.dot(a, tl.trans(bt), acc)
    sa = tl.load(SA + batch * SA_BATCH + rm * SA_ROW, rm < M, 0.0)
    sb = tl.load(SB + batch * SB_BATCH + rn * SB_COL, rn < N, 0.0)
    acc = acc * sa[:, None] * sb[None, :]
    offset = batch.to(tl.int64) * C_BATCH
    ptr = C + offset + rm[:, None].to(tl.int64) * CM + rn[None, :] * CN
    tl.store(ptr, acc, (rm[:, None] < M) & (rn[None, :] < N))


def _supports_channel_kernel(a, b, out):
    batch, m, k = a.shape
    n = b.shape[2]
    return (
        batch > 0
        and m >= 16
        and n >= 32
        and k >= 32
        and a.dtype == b.dtype == torch.float8_e4m3fn
        and out.dtype == torch.bfloat16
    )


def _launch_channel_bmm(a, b, sa, sb, out):
    batch, m, k = a.shape
    n = b.shape[2]
    if k >= 2048 and m <= 192:
        bm = 16 if m <= 32 else (32 if m <= 96 else 64)
        bn, bk, stages, warps = 64, (512 if m <= 96 else 256), 3, 4
    elif k >= 2048 and m <= 256:
        bm, bn, bk, stages, warps = 64, 64, 256, 3, 4
    elif k >= 2048 and m <= 384:
        bm, bn, bk, stages, warps = 64, 128, 256, 3, 4
    elif k >= 2048 and m <= 512:
        bm, bn, bk, stages, warps = 128, 128, 256, 3, 8
    elif m >= 1024 and n >= 256 and k >= 256:
        bm = 128 if m < 2048 else 256
        bn, bk, stages, warps = 256, 128, 3, (8 if m < 2048 else 16)
    else:
        bm = min(64, triton.next_power_of_2(m))
        bn = 128 if n >= 128 else 64
        bk, stages = 128, (2 if k >= 256 else 1)
        warps = 4
    # Limit TME to validated packed inputs. Padded pitches and strided outputs
    # retain a native masked FP8 dot with their explicit tensor strides.
    descriptor = (
        k % 16 == 0
        and a.is_contiguous()
        and b.stride() == (n * k, 1, k)
        and out.is_contiguous()
        and a.data_ptr() % 16 == b.data_ptr() % 16 == 0
    )
    if not descriptor:
        # Bound masked-load pipelines for unaligned K pitches in MUSA builds.
        bk, stages = min(bk, 256), min(stages, 2)
    if descriptor:
        aa = TensorDescriptor(a, [batch * m, k], [k, 1], [bm, bk])
        bb = TensorDescriptor(b, [batch * n, k], [k, 1], [bn, bk])
    else:
        aa, bb = a, b
    _channel_bmm_kernel[(triton.cdiv(m, bm) * triton.cdiv(n, bn), 1, batch)](
        aa,
        bb,
        sa,
        sb,
        out,
        m,
        n,
        k,
        *a.stride(),
        *b.stride(),
        *out.stride(),
        sa.stride(0),
        sa.stride(1),
        sb.stride(0),
        sb.stride(2),
        bm,
        bn,
        bk,
        descriptor,
        num_warps=warps,
        num_stages=stages,
        **({"enable_backend_opt": True} if descriptor else {}),
    )
    return out


def bmm_w8a8_fp8(
    A: torch.Tensor,
    B: torch.Tensor,
    A_scale: torch.Tensor,
    B_scale: torch.Tensor,
    block_size: tuple[int, int, int] = (128, 128, 128),
    out_dtype: torch.dtype = torch.bfloat16,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """FP8 BMM with channel scales when block_size is (1, 1, K)."""
    logger.debug("GEMS_MTHREADS BMM_W8A8_FP8")
    if A.ndim != 3 or B.ndim != 3:
        raise ValueError("FP8 BMM expects three-dimensional operands")
    batch, rows, reduction = A.shape
    if B.shape[:2] != (batch, reduction):
        raise ValueError("FP8 BMM operands must have matching batch and K dimensions")
    if tuple(block_size) != (1, 1, reduction):
        return block_scaled_bmm(A, B, A_scale, B_scale, block_size, out_dtype, out)

    columns = B.shape[2]
    if A_scale.shape != (batch, rows, 1) or B_scale.shape != (batch, 1, columns):
        raise ValueError("Channel scales must have shapes (B, M, 1) and (B, 1, N)")
    if out is None:
        out = torch.empty((batch, rows, columns), dtype=out_dtype, device=A.device)
    elif out.shape != (batch, rows, columns):
        raise ValueError("FP8 BMM output must have shape (B, M, N)")
    if A.device != B.device or A.device != out.device:
        raise ValueError("FP8 BMM inputs and output must be on the same device")
    for scale in (A_scale, B_scale):
        if scale.device != A.device or scale.dtype != torch.float32:
            raise ValueError("Channel scales must be FP32 tensors on the input device")
    if out.dtype != out_dtype:
        raise ValueError("out_dtype must match out.dtype")
    if _supports_channel_kernel(A, B, out):
        # BMM owns its dispatch and batching; standalone MM retains its policy.
        with torch_device_fn.device(A.device):
            return _launch_channel_bmm(A, B, A_scale, B_scale, out)
    # Preserve MM's existing support for other dtypes and tensor layouts.
    for index in range(batch):
        mm_w8a8_fp8_out(
            A[index],
            B[index],
            A_scale[index],
            B_scale[index],
            out_dtype=out_dtype,
            out=out[index],
        )
    return out
