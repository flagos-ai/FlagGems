import logging

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import triton_lang_extension as ext

from ..utils.double_die import is_double_die_enabled
from ..utils.entry import libentry
from ..utils.readonly_data import preserve_readonly_contiguous

logger = logging.getLogger(__name__)


@libentry()
@triton.jit
def bmm_kernel(
    A,
    B,
    O,
    M,
    N,
    K,
    stride_ab,
    stride_am,
    stride_ak,
    stride_bb,
    stride_bk,
    stride_bn,
    stride_ob,
    stride_om,
    stride_on,
    TILE_M: tl.constexpr,
    TILE_N: tl.constexpr,
    TILE_K: tl.constexpr,
    IS_FP64: tl.constexpr = False,
):
    pid_n = ext.program_id(0)
    pid_m = ext.program_id(1)
    pid_b = ext.program_id(2)

    A_batch = A + pid_b * stride_ab
    B_batch = B + pid_b * stride_bb
    O_batch = O + pid_b * stride_ob

    offs_m = (pid_m * TILE_M + tl.arange(0, TILE_M)).to(tl.int32)
    offs_n = (pid_n * TILE_N + tl.arange(0, TILE_N)).to(tl.int32)
    mask_m = offs_m < M
    mask_n = offs_n < N

    if IS_FP64:
        acc = tl.zeros((TILE_M, TILE_N), dtype=tl.float64)
    else:
        acc = tl.zeros((TILE_M, TILE_N), dtype=tl.float32)

    for start_k in range(0, K, TILE_K):
        offs_k = (start_k + tl.arange(0, TILE_K)).to(tl.int32)
        mask_k = offs_k < K
        a = tl.load(
            A_batch + (offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak),
            mask=mask_m[:, None] & mask_k[None, :],
            other=0.0,
        )
        b = tl.load(
            B_batch + (offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn),
            mask=mask_k[:, None] & mask_n[None, :],
            other=0.0,
        )
        if IS_FP64:
            acc += tl.dot(a, b, allow_tf32=False)
        else:
            acc += tl.dot(a, b, out_dtype=tl.float32, allow_tf32=False)

    tl.store(
        O_batch + (offs_m[:, None] * stride_om + offs_n[None, :] * stride_on),
        acc.to(O.dtype.element_ty),
        mask=mask_m[:, None] & mask_n[None, :],
    )


def _select_bmm_tiles(batch, M, N):
    tile_m = 16 if M <= 32 else 64
    tile_n = (
        128
        if (N >= 1024 and batch * triton.cdiv(N, 128) * triton.cdiv(M, tile_m) >= 32)
        else 64
    )
    if batch * triton.cdiv(N, tile_n) * triton.cdiv(M, tile_m) < 16 and N >= 32:
        tile_n = 32
    return tile_m, tile_n, 64


def _prepare_bmm_input(t):
    if 0 in t.stride():
        return t.contiguous()
    if t.stride(1) == 1 or t.stride(2) == 1:
        return t
    return preserve_readonly_contiguous(t)


def _launch_bmm(A, B, out):
    batch, M, K = A.shape
    _, _, N = B.shape
    if batch == 0 or M == 0 or N == 0:
        return out
    if K == 0:
        out.zero_()
        return out
    A = _prepare_bmm_input(A)
    B = _prepare_bmm_input(B)
    tile_m, tile_n, tile_k = _select_bmm_tiles(batch, M, N)
    grid = (triton.cdiv(N, tile_n), triton.cdiv(M, tile_m), batch)
    with torch_device_fn.device(A.device):
        bmm_kernel[grid](
            A,
            B,
            out,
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
            TILE_M=tile_m,
            TILE_N=tile_n,
            TILE_K=tile_k,
            IS_FP64=A.dtype == torch.float64,
            num_warps=1,
            num_stages=1,
        )
    return out


def bmm(A, B):
    logger.debug("GEMS_EVAS BMM")
    assert A.shape[0] == B.shape[0], "Batch dim mismatch"
    assert A.shape[2] == B.shape[1], "K dim mismatch"
    batch, M, _ = A.shape
    _, _, N = B.shape
    if is_double_die_enabled():
        out = torch.ops.lpu.empty_with_format(
            (batch, M, N),
            dtype=A.dtype,
            device=A.device,
            split_dim=0 if batch > 1 else None,
            die_affinity=0,
        )
    else:
        out = torch.empty((batch, M, N), dtype=A.dtype, device=A.device)
    return _launch_bmm(A, B, out)


def bmm_out(A, B, out):
    logger.debug("GEMS_EVAS BMM_OUT")
    assert A.shape[0] == B.shape[0] == out.shape[0], "Batch dim mismatch"
    assert A.shape[2] == B.shape[1], "K dim mismatch"
    return _launch_bmm(A, B, out)
