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
"""Fused Dual-Accumulator SwiGLU Linear Projection:

    out = silu(x @ W_gate^T) * (x @ W_up^T),   where W = [W_gate; W_up] of shape [2*I, K].

Each CTA loads X[rm, rk] ONCE into SRAM, accumulates both gate and up tiles in FP32
registers, evaluates silu(gate) * up in exact FP32, and writes [M, I] directly to HBM,
eliminating materialization of the [M, 2*I] intermediate tensor and the separate
SiluAndMul kernel launch.
"""

import contextlib
import logging

import torch
import triton
import triton.language as tl

try:
    from triton.knobs import autotuning as _autotuning_knobs
except ImportError:
    _autotuning_knobs = None

from flag_gems import runtime
from flag_gems.runtime import torch_device_fn

logger = logging.getLogger(__name__)


@contextlib.contextmanager
def _disable_aabs_for_small_dims(M: int, N: int, K: int):
    if min(M, N, K) >= 16 or not hasattr(_autotuning_knobs, "adjust_block_size"):
        yield
        return
    previous = _autotuning_knobs.adjust_block_size
    _autotuning_knobs.adjust_block_size = False
    try:
        yield
    finally:
        _autotuning_knobs.adjust_block_size = previous


@triton.jit(do_not_specialize=["M"])
def _metax_fused_swiglu_kernel(
    A,
    W_GU,
    C,
    M,
    N_OUT: tl.constexpr,
    K: tl.constexpr,
    stride_am,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    EVEN_M: tl.constexpr,
    EVEN_N: tl.constexpr,
    EVEN_K: tl.constexpr,
    pipeline: tl.constexpr,
    scenario: tl.constexpr,
):
    pid = tl.program_id(0)
    grid_m = tl.cdiv(M, BLOCK_M)
    grid_n = tl.cdiv(N_OUT, BLOCK_N)
    width = GROUP_M * grid_n
    group_id = pid // width
    group_size = min(grid_m - group_id * GROUP_M, GROUP_M)
    pid_m = group_id * GROUP_M + (pid % group_size)
    pid_n = (pid % width) // group_size

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    if EVEN_M:
        ram = tl.max_contiguous(tl.multiple_of(rm, BLOCK_M), BLOCK_M)
    else:
        ram = tl.max_contiguous(tl.multiple_of(rm % M, BLOCK_M), BLOCK_M)
    if EVEN_N:
        rbn = tl.max_contiguous(tl.multiple_of(rn, BLOCK_N), BLOCK_N)
    else:
        rbn = tl.max_contiguous(tl.multiple_of(rn % N_OUT, BLOCK_N), BLOCK_N)
    rk = tl.arange(0, BLOCK_K)

    a_ptrs = A + (ram[:, None] * stride_am + rk[None, :])
    wg_ptrs = W_GU + (rk[:, None] + rbn[None, :] * K)
    wu_ptrs = W_GU + (N_OUT * K) + (rk[:, None] + rbn[None, :] * K)

    acc_g = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    acc_u = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        if EVEN_K:
            a = tl.load(a_ptrs)
            wg = tl.load(wg_ptrs)
            wu = tl.load(wu_ptrs)
        else:
            k_rem = K - k * BLOCK_K
            a = tl.load(a_ptrs, mask=rk[None, :] < k_rem, other=0.0)
            wg = tl.load(wg_ptrs, mask=rk[:, None] < k_rem, other=0.0)
            wu = tl.load(wu_ptrs, mask=rk[:, None] < k_rem, other=0.0)
        acc_g = tl.dot(a, wg, acc_g, out_dtype=tl.float32, allow_tf32=False)
        acc_u = tl.dot(a, wu, acc_u, out_dtype=tl.float32, allow_tf32=False)
        a_ptrs += BLOCK_K
        wg_ptrs += BLOCK_K
        wu_ptrs += BLOCK_K

    act = (acc_g / (1.0 + tl.exp(-acc_g))) * acc_u
    out = act.to(C.dtype.element_ty)
    c_ptrs = C + (rm[:, None] * N_OUT + rn[None, :])
    if EVEN_M and EVEN_N:
        tl.store(c_ptrs, out)
    else:
        tl.store(c_ptrs, out, mask=(rm < M)[:, None] & (rn < N_OUT)[None, :])


@triton.jit(do_not_specialize=["M"])
def _generic_fused_swiglu_kernel(
    A,
    W_GU,
    C,
    M,
    N_OUT: tl.constexpr,
    K: tl.constexpr,
    stride_am,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    EVEN_M: tl.constexpr,
    EVEN_N: tl.constexpr,
    EVEN_K: tl.constexpr,
    UPGRADE_OFFS: tl.constexpr,
):
    pid = tl.program_id(0)
    grid_m = tl.cdiv(M, BLOCK_M)
    grid_n = tl.cdiv(N_OUT, BLOCK_N)
    width = GROUP_M * grid_n
    group_id = pid // width
    group_size = min(grid_m - group_id * GROUP_M, GROUP_M)
    pid_m = group_id * GROUP_M + (pid % group_size)
    pid_n = (pid % width) // group_size

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    if EVEN_M:
        ram = tl.max_contiguous(tl.multiple_of(rm, BLOCK_M), BLOCK_M)
    else:
        ram = rm % M
    if EVEN_N:
        rbn = tl.max_contiguous(tl.multiple_of(rn, BLOCK_N), BLOCK_N)
    else:
        rbn = rn % N_OUT
    rk = tl.arange(0, BLOCK_K)

    if UPGRADE_OFFS:
        a_ptrs = A + (ram[:, None].to(tl.int64) * stride_am + rk[None, :])
        wg_ptrs = W_GU + (rk[:, None] + rbn[None, :].to(tl.int64) * K)
        wu_ptrs = W_GU + (N_OUT * K) + (rk[:, None] + rbn[None, :].to(tl.int64) * K)
    else:
        a_ptrs = A + (ram[:, None] * stride_am + rk[None, :])
        wg_ptrs = W_GU + (rk[:, None] + rbn[None, :] * K)
        wu_ptrs = W_GU + (N_OUT * K) + (rk[:, None] + rbn[None, :] * K)

    acc_g = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    acc_u = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        if EVEN_K:
            a = tl.load(a_ptrs)
            wg = tl.load(wg_ptrs)
            wu = tl.load(wu_ptrs)
        else:
            k_rem = K - k * BLOCK_K
            a = tl.load(a_ptrs, mask=rk[None, :] < k_rem, other=0.0)
            wg = tl.load(wg_ptrs, mask=rk[:, None] < k_rem, other=0.0)
            wu = tl.load(wu_ptrs, mask=rk[:, None] < k_rem, other=0.0)
        acc_g = tl.dot(a, wg, acc_g, out_dtype=tl.float32, allow_tf32=False)
        acc_u = tl.dot(a, wu, acc_u, out_dtype=tl.float32, allow_tf32=False)
        a_ptrs += BLOCK_K
        wg_ptrs += BLOCK_K
        wu_ptrs += BLOCK_K

    act = (acc_g / (1.0 + tl.exp(-acc_g))) * acc_u
    out = act.to(C.dtype.element_ty)
    if UPGRADE_OFFS:
        c_ptrs = C + (rm[:, None].to(tl.int64) * N_OUT + rn[None, :])
    else:
        c_ptrs = C + (rm[:, None] * N_OUT + rn[None, :])
    if EVEN_M and EVEN_N:
        tl.store(c_ptrs, out)
    else:
        tl.store(c_ptrs, out, mask=(rm < M)[:, None] & (rn < N_OUT)[None, :])


def fused_swiglu_proj(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Compute silu(x @ W_gate^T) * (x @ W_up^T) with microarchitecture-aware kernel selection."""
    logger.debug("GEMS FUSED_SWIGLU_PROJ")
    batch_dims = x.shape[:-1]
    K = x.shape[-1]
    two_n = weight.shape[0]
    inter_dim = two_n // 2

    if K == 0:
        return torch.zeros((*batch_dims, inter_dim), device=x.device, dtype=x.dtype)
    M = x.numel() // K
    if M == 0 or inter_dim == 0:
        return torch.empty((*batch_dims, inter_dim), device=x.device, dtype=x.dtype)

    if isinstance(weight, torch.nn.Parameter):
        weight = weight.as_subclass(torch.Tensor)
    if x.stride(-1) != 1 or (x.ndim > 2 and not x.is_contiguous()):
        x_2d = x.contiguous().view(M, K)
    else:
        x_2d = x.view(M, K)
    if not weight.is_contiguous():
        weight = weight.contiguous()

    vendor = getattr(runtime.device, "vendor_name", "")

    if vendor == "metax":
        # On MetaX C500 (64 KiB smem): dual-accumulator fused cpasync wins for M <= 128;
        # for M > 128, 4-stage cpasync 128x128x64 avoids register spill across dual 128x128 tiles.
        if M <= 128:
            out_2d = torch.empty((M, inter_dim), device=x.device, dtype=x.dtype)
            bm = 16 if M <= 16 else (32 if M <= 32 else 64)
            bn, bk = 64, 64
            grid = (triton.cdiv(M, bm) * triton.cdiv(inter_dim, bn),)
            with (
                torch_device_fn.device(x_2d.device),
                _disable_aabs_for_small_dims(M, inter_dim, K),
            ):
                _metax_fused_swiglu_kernel[grid](
                    x_2d,
                    weight,
                    out_2d,
                    M,
                    inter_dim,
                    K,
                    x_2d.stride(0),
                    BLOCK_M=bm,
                    BLOCK_N=bn,
                    BLOCK_K=bk,
                    GROUP_M=8,
                    EVEN_M=(M % bm == 0),
                    EVEN_N=(inter_dim % bn == 0),
                    EVEN_K=(K % bk == 0),
                    pipeline="cpasync",
                    scenario="unroll",
                    num_stages=4,
                    num_warps=4,
                )
            return out_2d.view(*batch_dims, inter_dim)

        from flag_gems.modules.activation import gems_silu_and_mul_merged
        from flag_gems.runtime.backend._metax.ops.linear import linear_nt_dispatch

        gu = linear_nt_dispatch(x_2d, weight)
        return gems_silu_and_mul_merged(gu).view(*batch_dims, inter_dim)

    out_2d = torch.empty((M, inter_dim), device=x.device, dtype=x.dtype)
    if vendor == "iluvatar":
        # On Iluvatar BI-V150 (128 KiB smem, 16 SMs): fused dual-accumulator wins across all M.
        if M <= 16:
            bm, bn, bk, gm, ns, nw = 16, 128, 32, 4, 2, 4
        elif M <= 32:
            bm, bn, bk, gm, ns, nw = 32, 128, 32, 4, 2, 4
        elif M <= 64:
            bm, bn, bk, gm, ns, nw = 64, 128, 32, 4, 2, 4
        elif M <= 128:
            bm, bn, bk, gm, ns, nw = 128, 128, 32, 4, 2, 8
        else:
            bm, bn, bk, gm, ns, nw = 256, 128, 32, 4, 2, 8
    else:
        bm = 64 if M <= 64 else 128
        bn, bk, gm, ns, nw = 64, 32, 8, 2, 4

    upgrade = max(M * x_2d.stride(0), two_n * K, M * inter_dim) >= (1 << 31)
    grid = (triton.cdiv(M, bm) * triton.cdiv(inter_dim, bn),)
    with (
        torch_device_fn.device(x_2d.device),
        _disable_aabs_for_small_dims(M, inter_dim, K),
    ):
        _generic_fused_swiglu_kernel[grid](
            x_2d,
            weight,
            out_2d,
            M,
            inter_dim,
            K,
            x_2d.stride(0),
            BLOCK_M=bm,
            BLOCK_N=bn,
            BLOCK_K=bk,
            GROUP_M=gm,
            EVEN_M=(M % bm == 0),
            EVEN_N=(inter_dim % bn == 0),
            EVEN_K=(K % bk == 0),
            UPGRADE_OFFS=upgrade,
            num_stages=ns,
            num_warps=nw,
        )
    return out_2d.view(*batch_dims, inter_dim)


__all__ = ["fused_swiglu_proj"]
