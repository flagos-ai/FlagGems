import logging

import torch
import triton
import triton.language as tl

from flag_gems import runtime
from flag_gems.ops.mm import get_higher_dtype, is_syrk_transpose_pair
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libtuner
from flag_gems.utils import triton_lang_extension as ext
from flag_gems.utils.gemm_contract import matrix_contract

from ..utils.double_die import is_double_die_enabled
from ..utils.entry import libentry
from ..utils.readonly_data import (
    _aliases_any,
    prepared_die0,
    preserve_readonly_contiguous,
)

logger = logging.getLogger(__name__)


@triton.jit
def prev_multiple_of(a, b):
    return tl.cdiv(a, b) * b - b


@triton.jit
def _mm_general_body(
    pid_m,
    pid_n,
    A,
    B,
    C,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    IS_FP64: tl.constexpr,
):
    rm = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int32)
    rn = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int32)
    mask_m = rm < M
    mask_n = rn < N

    if IS_FP64:
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float64)
    else:
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for start_k in range(0, K, BLOCK_K):
        rk = (start_k + tl.arange(0, BLOCK_K)).to(tl.int32)
        mask_k = rk < K
        a = tl.load(
            A + (rm[:, None] * stride_am + rk[None, :] * stride_ak),
            mask=mask_m[:, None] & mask_k[None, :],
            other=0.0,
        )
        b = tl.load(
            B + (rk[:, None] * stride_bk + rn[None, :] * stride_bn),
            mask=mask_k[:, None] & mask_n[None, :],
            other=0.0,
        )
        if a.dtype != b.dtype:
            a = a.to(C.dtype.element_ty)
            b = b.to(C.dtype.element_ty)
        if IS_FP64:
            acc += tl.dot(a, b, allow_tf32=False)
        else:
            acc += tl.dot(a, b, out_dtype=tl.float32, allow_tf32=False)

    acc = acc.to(C.dtype.element_ty)
    C = C + (rm[:, None] * stride_cm + rn[None, :] * stride_cn)
    mask = mask_m[:, None] & mask_n[None, :]
    tl.store(C, acc, mask=mask)


@libentry()
@triton.jit
def evas_mm_kernel_general(
    A,
    B,
    C,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    IS_FP64: tl.constexpr = False,
):
    pid_n = ext.program_id(0)
    pid_m = ext.program_id(1)
    _mm_general_body(
        pid_m,
        pid_n,
        A,
        B,
        C,
        M,
        N,
        K,
        stride_am,
        stride_ak,
        stride_bk,
        stride_bn,
        stride_cm,
        stride_cn,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        BLOCK_K=BLOCK_K,
        GROUP_M=GROUP_M,
        IS_FP64=IS_FP64,
    )


def evas_general_mm(a, b, c, M, N, K):
    if M == 0 or N == 0:
        return c
    if K == 0:
        c.zero_()
        return c
    if M <= 32:
        block_m = 16
    else:
        block_m = 64
    block_n = (
        128
        if (N >= 1024 and triton.cdiv(N, 128) * triton.cdiv(M, block_m) >= 32)
        else 64
    )
    if triton.cdiv(N, block_n) * triton.cdiv(M, block_m) < 16 and N >= 32:
        block_n = 32
    block_k = 64
    grid = (triton.cdiv(N, block_n), triton.cdiv(M, block_m))
    with torch_device_fn.device(a.device):
        evas_mm_kernel_general[grid](
            a,
            b,
            c,
            M,
            N,
            K,
            a.stride(0),
            a.stride(1),
            b.stride(0),
            b.stride(1),
            c.stride(0),
            c.stride(1),
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            GROUP_M=8,
            IS_FP64=a.dtype == torch.float64,
            num_warps=1,
            num_stages=1,
        )
    return c


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("mm_self_transpose"),
    key=["M", "K", "stride_am", "stride_ak"],
    strategy=["align32", "align32", "align32", "align32"],
    warmup=None,
    rep=None,
    do_bench=lambda kernel_call, quantiles: (kernel_call(), [0.0, 0.0, 0.0])[1],
)
@triton.jit
def evas_mm_kernel_syrk(
    A,
    C,
    M,
    K,
    stride_am,
    stride_ak,
    stride_cm,
    stride_cn,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)

    # Packed lower-triangular launch domain:
    #   pid = row * (row + 1) / 2 + col, where 0 <= col <= row.
    #
    # Invert by integer Newton sqrt to avoid scalar math::SqrtOp
    #   row^2 + row - 2*pid = 0
    #   => row = floor((-1 + isqrt(1 + 8*pid)) / 2)
    n = 1 + 8 * pid
    # 6 iterations of Newton: x = (x + n // x) // 2
    x = n
    x = (x + n // x) // 2
    x = (x + n // x) // 2
    x = (x + n // x) // 2
    x = (x + n // x) // 2
    x = (x + n // x) // 2
    x = (x + n // x) // 2
    pid_m = (x - 1) // 2

    # Integer correction (same as mm_kernel_syrk in flag_gems/ops/mm.py)
    tri_start = pid_m * (pid_m + 1) // 2
    pid_m = tl.where(tri_start > pid, pid_m - 1, pid_m)
    next_tri_start = (pid_m + 1) * (pid_m + 2) // 2
    pid_m = tl.where(next_tri_start <= pid, pid_m + 1, pid_m)
    tri_start = pid_m * (pid_m + 1) // 2
    pid_n = pid - tri_start

    rm = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int32)
    rn = (pid_n * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int32)
    mask_m = rm < M
    mask_n = rn < M
    acc = tl.zeros((BLOCK_M, BLOCK_M), dtype=tl.float32)

    for start_k in range(0, K, BLOCK_K):
        rk = (start_k + tl.arange(0, BLOCK_K)).to(tl.int32)
        mask_k = rk < K
        a = tl.load(
            A + (rm[:, None] * stride_am + rk[None, :] * stride_ak),
            mask=mask_m[:, None] & mask_k[None, :],
            other=0.0,
        )
        b = tl.load(
            A + (rk[:, None] * stride_ak + rn[None, :] * stride_am),
            mask=mask_k[:, None] & mask_n[None, :],
            other=0.0,
        )
        acc += tl.dot(a, b, out_dtype=tl.float32, allow_tf32=False)

    out = acc.to(C.dtype.element_ty)
    c_ptr = C + (rm[:, None] * stride_cm + rn[None, :] * stride_cn)
    mask = (rm < M)[:, None] & (rn < M)[None, :]
    tl.store(c_ptr, out, mask=mask)

    if pid_m > pid_n:
        c_t_ptr = C + (rn[:, None] * stride_cm + rm[None, :] * stride_cn)
        mask_t = (rn < M)[:, None] & (rm < M)[None, :]
        tl.store(c_t_ptr, tl.trans(out), mask=mask_t)


def evas_syrk_mm(a, c, M, K):
    grid = lambda META: (
        triton.cdiv(M, META["BLOCK_M"]) * (triton.cdiv(M, META["BLOCK_M"]) + 1) // 2,
    )
    with torch_device_fn.device(a.device):
        evas_mm_kernel_syrk[grid](
            a,
            c,
            M,
            K,
            a.stride(0),
            a.stride(1),
            c.stride(0),
            c.stride(1),
        )
    return c


def _resolve_mm_weight(b, out=None):
    if out is not None and _aliases_any(b, out) and prepared_die0(b) is not None:
        raise ValueError("Output buffer must not alias a prepared read-only b")
    if b.stride(0) == 0 or b.stride(1) == 0:
        return b.contiguous()
    if b.stride(0) == 1 or b.stride(1) == 1:
        return b
    return preserve_readonly_contiguous(b)


@matrix_contract(2)
def mm(a, b):
    logger.debug("GEMS_EVAS MM")
    device = a.device
    dual = is_double_die_enabled()
    if not dual and is_syrk_transpose_pair(a, b):
        if a.stride(-1) != 1:
            a = a.contiguous()
        M, K = a.shape
        c = torch.empty((M, M), device=device, dtype=a.dtype)
        return evas_syrk_mm(a, c, M, K)
    if a.stride(0) == 0 or a.stride(1) == 0:
        a = a.contiguous()
    else:
        a = preserve_readonly_contiguous(a)
    b = _resolve_mm_weight(b)
    assert a.shape[1] == b.shape[0], "incompatible dimensions"
    M, K = a.shape
    _, N = b.shape
    c_dtype = get_higher_dtype(a.dtype, b.dtype)
    if dual:
        c = torch.ops.lpu.empty_with_format(
            (M, N),
            dtype=c_dtype,
            device=device,
            split_dim=None if M <= 1 else 0,
            die_affinity=0,
        )
    else:
        c = torch.empty((M, N), device=device, dtype=c_dtype)
    return evas_general_mm(a, b, c, M, N, K)


@matrix_contract(2, out=True, contiguous_out=True)
def mm_out(a, b, *, out):
    logger.debug("GEMS_EVAS MM_OUT")
    dual = is_double_die_enabled()
    if not dual and is_syrk_transpose_pair(a, b):
        if a.stride(-1) != 1:
            a = a.contiguous()
        M, K = a.shape
        return evas_syrk_mm(a, out, M, K)
    if a.stride(0) == 0 or a.stride(1) == 0:
        a = a.contiguous()
    else:
        a = preserve_readonly_contiguous(a)
    b = _resolve_mm_weight(b, out=out)
    assert a.shape[1] == b.shape[0], "incompatible dimensions"
    M, K = a.shape
    _, N = b.shape
    return evas_general_mm(a, b, out, M, N, K)


def router_gemm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Compute the MoE router projection with an FP32 destination."""
    logger.debug("GEMS_EVAS ROUTER_GEMM")
    M = x.shape[0]
    N = weight.shape[0]
    if is_double_die_enabled():
        out = torch.ops.lpu.empty_with_format(
            (M, N),
            dtype=torch.float32,
            device=x.device,
            split_dim=None if M <= 1 else 0,
            die_affinity=0,
        )
    else:
        out = torch.empty((M, N), dtype=torch.float32, device=x.device)
    if x.stride(0) == 0 or x.stride(1) == 0:
        x = x.contiguous()
    else:
        x = preserve_readonly_contiguous(x)
    if weight.stride(0) == 0 or weight.stride(1) == 0:
        weight = weight.contiguous()
    else:
        weight = preserve_readonly_contiguous(weight)
    assert x.shape[1] == weight.shape[1], "incompatible dimensions"
    return evas_general_mm(x, weight.t(), out, M, N, x.shape[1])
