# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Iluvatar BI-V150 (`ivcore11`) Wave64 SME BF16/FP16 `mm` and `mm_out`."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.ops.matmul_perf_model import early_config_prune, estimate_matmul_time

from flag_gems import runtime
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry, libtuner

from .gemm_heuristic import register_iluvatar_gemm_policy, unwrap_jit_function

_MM_POLICY = register_iluvatar_gemm_policy()
_ORDERED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_cuda_get_device = getattr(torch._C, "_cuda_getDevice", torch.cuda.current_device)
_cuda_raw_stream = getattr(torch._C, "_cuda_getCurrentRawStream", None)
_M1_BF16_PAD: dict[tuple[int, int, torch.dtype, int], torch.Tensor] = {}


def get_higher_dtype(a: torch.dtype, b: torch.dtype) -> torch.dtype:
    """Return the wider dtype between `a` and `b`, preferring FP32 > BF16 > FP16."""
    if a is b:
        return a
    for d in _ORDERED_DTYPES:
        if a is d:
            return b
        if b is d:
            return a
    return torch.promote_types(a, b)


def _to_tl_type(ty: torch.dtype):
    """Map a PyTorch dtype to its corresponding `triton.language` scalar dtype."""
    return getattr(tl, str(ty).split(".")[-1])


def _get_m1_bf16_pad(a: torch.Tensor) -> torch.Tensor:
    """Return a stream-local 2-row padded copy of an `M=1` activation for unmasked SME loads.

    Allocates a 64-row backing buffer (sliced to `[:2]`) so `BLOCK_M=64` with `MASK_A=False`
    never reads out of bounds while avoiding per-call allocations outside CUDAGraph capture.
    """
    k = a.shape[1]
    idx = a.device.index if a.device.index is not None else _cuda_get_device()
    key = (
        idx,
        _cuda_raw_stream(idx) if _cuda_raw_stream is not None else 0,
        a.dtype,
        k,
    )
    if (buf := _M1_BF16_PAD.get(key)) is None:
        if torch.cuda.is_current_stream_capturing():
            # Avoid mutating the global cache during CUDAGraph capture.
            tmp = torch.zeros((2, k), dtype=a.dtype, device=a.device)
            tmp[:1].copy_(a)
            return tmp
        buf = torch.zeros((64, k), dtype=a.dtype, device=a.device)[:2]
        _M1_BF16_PAD[key] = buf
    buf[:1].copy_(a)
    return buf


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("mm"),
    key=["M", "N", "K"],
    strategy=["log", "align32", "align32"],
    prune_configs_by={
        "early_config_prune": early_config_prune,
        "perf_model": estimate_matmul_time,
        "top_k": 15,
    },
    policy=_MM_POLICY,
    benchmark_mode="event",
)
@triton.heuristics(runtime.get_heuristic_config("mm"))
@triton.jit
def _mm_general_kernel(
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
    dot_out_dtype: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SPLIT_K: tl.constexpr,
    EVEN_K: tl.constexpr,
    GROUP_M: tl.constexpr = 8,
    MASK_A: tl.constexpr = False,
    input_precision: tl.constexpr = None,
):
    """General Triton GEMM kernel with L2 group-M swizzling and optional Split-K atomics."""
    pid, pid_z = tl.program_id(0), tl.program_id(1)
    grid_m, grid_n = tl.cdiv(M, BLOCK_M), tl.cdiv(N, BLOCK_N)
    if GROUP_M > 1:
        # Swizzle CTAs in `GROUP_M`-tall strips to improve L2 reuse of B tiles.
        width = GROUP_M * grid_n
        group_id = pid // width
        group_size = tl.minimum(grid_m - group_id * GROUP_M, GROUP_M)
        pid_m, pid_n = (
            group_id * GROUP_M + (pid % group_size),
            (pid % width) // group_size,
        )
    else:
        pid_m, pid_n = pid // grid_n, pid % grid_n

    rm, rn = pid_m * BLOCK_M + tl.arange(0, BLOCK_M), pid_n * BLOCK_N + tl.arange(
        0, BLOCK_N
    )
    rbn = tl.max_contiguous(tl.multiple_of(rn % N, BLOCK_N), BLOCK_N)
    rk = pid_z * BLOCK_K + tl.arange(0, BLOCK_K)
    k_step: tl.constexpr = BLOCK_K * SPLIT_K

    if MASK_A:
        a_ptrs = A + (rm[:, None] * stride_am + rk[None, :] * stride_ak)
    else:
        ram = tl.max_contiguous(tl.multiple_of(rm % M, BLOCK_M), BLOCK_M)
        a_ptrs = A + (ram[:, None] * stride_am + rk[None, :] * stride_ak)
    b_ptrs = B + (rk[:, None] * stride_bk + rbn[None, :] * stride_bn)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=dot_out_dtype)
    for k_it in range(0, tl.cdiv(K, BLOCK_K * SPLIT_K)):
        if EVEN_K and not MASK_A:
            a, b = tl.load(a_ptrs), tl.load(b_ptrs)
        else:
            km = rk < (K - k_it * k_step)
            a = tl.load(
                a_ptrs,
                mask=((rm[:, None] < M) & km[None, :]) if MASK_A else km[None, :],
                other=0.0,
            )
            b = tl.load(b_ptrs, mask=km[:, None], other=0.0)
        if a.dtype != b.dtype:
            a, b = a.to(C.dtype.element_ty), b.to(C.dtype.element_ty)
        acc += tl.dot(a, b, out_dtype=dot_out_dtype, input_precision=input_precision)
        a_ptrs += k_step * stride_ak
        b_ptrs += k_step * stride_bk

    cm, cn = pid_m * BLOCK_M + tl.arange(0, BLOCK_M), pid_n * BLOCK_N + tl.arange(
        0, BLOCK_N
    )
    c_ptrs, mask = C + stride_cm * cm[:, None] + stride_cn * cn[None, :], (
        cm[:, None] < M
    ) & (cn[None, :] < N)
    if SPLIT_K == 1:
        tl.store(c_ptrs, acc.to(C.dtype.element_ty), mask=mask)
    else:
        tl.atomic_add(c_ptrs, acc.to(C.dtype.element_ty), mask=mask)


_RAW_MM_KERNEL = unwrap_jit_function(_mm_general_kernel)


def _run_skinny_bf16_mm(
    a: torch.Tensor, b: torch.Tensor, out: torch.Tensor | None
) -> torch.Tensor | None:
    """Direct skinny-M (`1 <= M <= 64`) BF16/FP16 SME fast path bypassing `@libtuner` dispatch.

    Invokes the unwrapped `_RAW_MM_KERNEL` directly with analytically chosen `BLOCK_M`,
    `BLOCK_N`, and `SPLIT_K=4` (for tall `K >= 4096, M <= 16` matrices), padding `M=1`
    to `M=2` (`_get_m1_bf16_pad`) so CoreX `ivcore11` Dual-SME instructions execute
    unmasked loads (`MASK_A=False`).
    """
    m, k = a.shape
    _, n = b.shape
    if (
        a.dtype != b.dtype
        or a.dtype not in (torch.bfloat16, torch.float16)
        or not a.is_cuda
        or not (1 <= m <= 64)
        or (k & 63) != 0
        or (n & 63) != 0
        or (a.stride(1) != 1 and a.stride(0) != 1)
        or (b.stride(0) != 1 and b.stride(1) != 1)
    ):
        return None

    bn = 128 if (n % 128 == 0 and n >= 2048) else 64
    sk = 4 if (k >= 4096 and (k // 64) >= 8 and (n // bn) <= 32 and m <= 16) else 1
    even_k = (k % (64 * sk)) == 0
    if m == 1 and a.stride(1) == 1:
        a_pad = _get_m1_bf16_pad(a)
        c_tmp = (
            torch.zeros((2, n), dtype=a.dtype, device=a.device)
            if sk > 1
            else torch.empty((2, n), dtype=a.dtype, device=a.device)
        )
        with torch_device_fn.device(a.device):
            _RAW_MM_KERNEL[(triton.cdiv(n, bn), sk)](
                a_pad,
                b,
                c_tmp,
                2,
                n,
                k,
                a_pad.stride(0),
                a_pad.stride(1),
                b.stride(0),
                b.stride(1),
                c_tmp.stride(0),
                c_tmp.stride(1),
                dot_out_dtype=tl.float32,
                BLOCK_M=64,
                BLOCK_N=bn,
                BLOCK_K=64,
                GROUP_M=1,
                SPLIT_K=sk,
                EVEN_K=even_k,
                MASK_A=False,
                num_warps=4,
                num_stages=2,
            )
        if out is not None:
            out.copy_(c_tmp[:1])
            return out
        return c_tmp[:1]

    bm = 16 if m <= 16 else (32 if m <= 32 else 64)
    if out is None:
        c = (
            torch.zeros((m, n), dtype=a.dtype, device=a.device)
            if sk > 1
            else torch.empty((m, n), dtype=a.dtype, device=a.device)
        )
    else:
        if sk > 1:
            out.zero_()
        c = out
    with torch_device_fn.device(a.device):
        _RAW_MM_KERNEL[(triton.cdiv(m, bm) * triton.cdiv(n, bn), sk)](
            a,
            b,
            c,
            m,
            n,
            k,
            a.stride(0),
            a.stride(1),
            b.stride(0),
            b.stride(1),
            c.stride(0),
            c.stride(1),
            dot_out_dtype=tl.float32,
            BLOCK_M=bm,
            BLOCK_N=bn,
            BLOCK_K=64,
            GROUP_M=1,
            SPLIT_K=sk,
            EVEN_K=even_k,
            MASK_A=True,
            num_warps=2 if bm <= 16 else 4,
            num_stages=2,
        )
    return c


def _run_general_mm(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """Launch the `@libtuner`-managed general GEMM kernel into preallocated output `c`."""
    m, k = a.shape
    _, n = b.shape
    if a.stride(0) > 1 and a.stride(1) > 1:
        a = a.contiguous()
    if b.stride(0) > 1 and b.stride(1) > 1:
        b = b.contiguous()
    dot_dtype = (
        tl.float32
        if a.dtype in (torch.float16, torch.bfloat16, torch.float32)
        else tl.int32
    )
    grid = lambda meta: (
        triton.cdiv(m, meta["BLOCK_M"]) * triton.cdiv(n, meta["BLOCK_N"]),
        meta["SPLIT_K"],
    )
    with torch_device_fn.device(a.device):
        _mm_general_kernel[grid](
            a,
            b,
            c,
            m,
            n,
            k,
            a.stride(0),
            a.stride(1),
            b.stride(0),
            b.stride(1),
            c.stride(0),
            c.stride(1),
            dot_out_dtype=dot_dtype,
            GROUP_M=8,
            input_precision=None,
        )
    return c


def mm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Compute matrix product `a @ b`, using the skinny-M BF16/FP16 fast path when eligible."""
    if (fast := _run_skinny_bf16_mm(a, b, None)) is not None:
        return fast
    out_dtype = a.dtype if a.dtype == b.dtype else torch.promote_types(a.dtype, b.dtype)
    return _run_general_mm(
        a, b, torch.empty((a.shape[0], b.shape[1]), device=a.device, dtype=out_dtype)
    )


def mm_out(a: torch.Tensor, b: torch.Tensor, *, out: torch.Tensor) -> torch.Tensor:
    """Compute matrix product `a @ b` into `out`, using the skinny-M fast path when eligible."""
    if (fast := _run_skinny_bf16_mm(a, b, out)) is not None:
        return fast
    return _run_general_mm(a, b, out)


__all__ = ["mm", "mm_out"]
