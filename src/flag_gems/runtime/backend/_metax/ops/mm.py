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

"""MetaX C500 Pure-Triton Matrix Multiplication (`mm` / `mm_out`).

Architectural Innovations (Hardware-Aware Analytical Wave-Packing & Co-Residency):
1. **2-CTA/CU Shared-Memory Co-Residency (`LDS <= 32 KiB`) & Dual-Accumulator Sub-Tiles**:
   MetaX C500 provides `64 KiB` LDS per CU and `8` warps (`512` threads, `warp_size=64`)
   per CTA. By decomposing non-power-of-two column widths `BN in {160, 192}` into two
   power-of-two sub-accumulators (`BN = BN0 + BN1`: `160 = 128 + 32`, `192 = 128 + 64`)
   that share the loaded `A[256, 32]` slice in registers (`16 KiB` LDS for `A` at
   `num_stages=2`), per-CTA LDS stays `<= 32 KiB`, enabling **2 CTAs per CU co-residency**
   for hardware inter-CTA memory-compute ping-pong overlap.
2. **1D Diophantine Wave-Packing Solver (`solve_diophantine_wave_pack`)**:
   Instead of static power-of-two tiling (`BN=256` or `BN=128`) which suffers severe
   tail-wave quantization on non-power-of-two CU counts (`C = 104` Active CUs on MetaX C500,
   where `G_M = cdiv(M, 256) = 8` gives `T_wave = C // gcd(G_M, C) = 104 // 8 = 13`
   column tiles per hardware wave), the analytical solver dynamically partitions `N`
   across generalizable 2-region Diophantine wave modes (`R0 * BN0 + R1 * BN1 >= N`,
   `R0 + R1 = W_min * T_wave`) over adjacent 2-CTA/CU co-resident tiles `{256, 192, 160, 128}`
   so launched CTAs form exact integer multiples of `C` with bounded inter-CU wave imbalance,
   plus single-launch residual tail-strip fusion along the 1-Wave Occupancy Frontier.
3. **Wave-Aligned Split-K for Deep-Reduction GEMMs (`solve_wave_splitk_plan`)**:
   When `K >= 3 * N` and `G_M * G_N < C`, splits `K` into `SPLIT_K in {2, 3}` chunks
   instead of shrinking `BM/BN`, preserving L2 cache reuse and `256x256` / `64x64`
   register arithmetic intensity.
"""

import functools
import logging
import math
from pathlib import Path

import torch
import triton
import triton.language as tl

from flag_gems import runtime
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry, libtuner
from flag_gems.utils import triton_lang_extension as ext
from flag_gems.utils.device_info import get_l2_cache_size, get_sm_count

from .gemm_heuristic import (
    get_metax_capabilities,
    launch_compiled_kernel,
    solve_bf16_nt_config,
    solve_diophantine_wave_pack,
    solve_wave_splitk_plan,
    split_subtile,
    verify_lds_co_residency,
)

logger = logging.getLogger("flag_gems." + __name__)


EXPAND_CONFIG_FILENAME = str(
    Path(__file__).parent.parent / "mm_metax_expand.yaml"
)


# -----------------------------------------------------------------------------
# Section 1: Autotuned Generic / Non-Standard Layout Fallback GEMM Kernels
# Used for FP16/FP32, mixed-precision, strided, or unaligned shapes that fall
# outside the analytical BF16 NT monomorphic fast path (Section 3).
# -----------------------------------------------------------------------------


def _prune_mm_dense_configs(configs, named_args, transposed_b=False, **kwargs):
    """Prune autotuner candidates exceeding MetaX C500's 64 KiB LDS budget or M/N regime."""
    configs = list(configs)
    M = named_args["M"]
    N = named_args["N"]
    K = named_args["K"]
    pruned_configs = []

    for config in configs:
        block_m = config.kwargs["BLOCK_M"]
        block_n = config.kwargs["BLOCK_N"]
        block_k = config.kwargs["BLOCK_K"]
        pipeline = config.kwargs["pipeline"]
        warps = config.num_warps
        stages = config.num_stages

        # Under `cpasync`, multi-stage buffering multiplies LDS usage by `num_stages`;
        # cap `BLOCK_K == 128` and `128x*` tiles to prevent >64 KiB LDS compilation failures.
        if block_k == 128:
            if block_m > 128 or block_n > 128 or pipeline != "cpasync":
                continue

        if (
            pipeline == "cpasync"
            and block_k >= 64
            and (block_m == 128 or block_n == 128)
        ):
            continue

        if transposed_b and K % block_k != 0 and block_m == 256 and block_n == 256:
            continue

        if not verify_lds_co_residency(
            block_m,
            block_n,
            block_k,
            stages,
            target_ctas_per_cu=1,
            pipeline="cpasync",
        ):
            continue

        if M >= 1024 and N >= 128:
            if block_m not in (64, 128, 256) or block_n not in (64, 128, 256):
                continue
            if warps not in (4, 8):
                continue
        else:
            if block_m >= 128 or warps == 8:
                continue
            if N <= 64 and (block_m > 64 or block_n > 64):
                continue
            if warps == 2 and not (block_m <= 32 and block_n <= 64):
                continue

        pruned_configs.append(config)

    return pruned_configs or configs


_prune_mm_dense_configs_nt = functools.partial(
    _prune_mm_dense_configs, transposed_b=True
)


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("mm"),
    key=["M", "N", "K", "stride_am", "stride_bk"],
    prune_configs_by={"early_config_prune": _prune_mm_dense_configs},
    flagtune_op_name="mm",
    flagtune_expand_op_name="mm",
    flagtune_yaml_path=EXPAND_CONFIG_FILENAME,
)
@triton.heuristics(runtime.get_heuristic_config("mm"))
@triton.heuristics(
    {
        "EVEN_M": lambda args: args["M"] % args["BLOCK_M"] == 0,
        "EVEN_N": lambda args: args["N"] % args["BLOCK_N"] == 0,
    }
)
@triton.heuristics(
    {
        "UPGRADE": lambda args: math.ceil(
            (args["M"] * args["N"]) / (args["BLOCK_M"] * args["BLOCK_N"])
        ).bit_length()
        > 31,
    }
)
@triton.heuristics(
    {
        "UPGRADE_A_OFFS": lambda args: math.ceil(args["M"] * args["K"]).bit_length()
        > 31,
    }
)
@triton.heuristics(
    {
        "UPGRADE_B_OFFS": lambda args: math.ceil(args["K"] * args["N"]).bit_length()
        > 31,
    }
)
@triton.heuristics(
    {
        "UPGRADE_C_OFFS": lambda args: math.ceil(args["M"] * args["N"]).bit_length()
        > 31,
    }
)
@triton.jit
def mm_kernel(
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
    GROUP_M: tl.constexpr,
    EVEN_M: tl.constexpr,
    EVEN_N: tl.constexpr,
    EVEN_K: tl.constexpr,
    UPGRADE: tl.constexpr,
    UPGRADE_A_OFFS: tl.constexpr,
    UPGRADE_B_OFFS: tl.constexpr,
    UPGRADE_C_OFFS: tl.constexpr,
):
    """Generic arbitrary-stride GEMM (`C = A @ B`) with automatic 64-bit index promotion (`UPGRADE_*`)."""
    # matrix multiplication
    if UPGRADE:
        pid = ext.program_id(0)
    else:
        pid = tl.program_id(0)
    grid_m = tl.cdiv(M, BLOCK_M)
    grid_n = tl.cdiv(N, BLOCK_N)
    # re-order program ID for better L2 performance
    width = GROUP_M * grid_n
    group_id = pid // width
    group_size = min(grid_m - group_id * GROUP_M, GROUP_M)
    pid_m = group_id * GROUP_M + (pid % group_size)
    pid_n = (pid % width) // (group_size)
    # do matrix multiplication
    if UPGRADE_A_OFFS:
        rm = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
        if EVEN_M:
            ram = tl.max_contiguous(tl.multiple_of(rm, BLOCK_M), BLOCK_M).to(tl.int64)
        else:
            ram = tl.max_contiguous(tl.multiple_of(rm % M, BLOCK_M), BLOCK_M).to(
                tl.int64
            )
    else:
        rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        if EVEN_M:
            ram = tl.max_contiguous(tl.multiple_of(rm, BLOCK_M), BLOCK_M)
        else:
            ram = tl.max_contiguous(tl.multiple_of(rm % M, BLOCK_M), BLOCK_M)
    if UPGRADE_B_OFFS:
        rn = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
        if EVEN_N:
            rbn = tl.max_contiguous(tl.multiple_of(rn, BLOCK_N), BLOCK_N).to(tl.int64)
        else:
            rbn = tl.max_contiguous(tl.multiple_of(rn % N, BLOCK_N), BLOCK_N).to(
                tl.int64
            )
    else:
        rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        if EVEN_N:
            rbn = tl.max_contiguous(tl.multiple_of(rn, BLOCK_N), BLOCK_N)
        else:
            rbn = tl.max_contiguous(tl.multiple_of(rn % N, BLOCK_N), BLOCK_N)

    rk = tl.arange(0, BLOCK_K)
    # pointers
    A = A + (ram[:, None] * stride_am + rk[None, :] * stride_ak)
    B = B + (rk[:, None] * stride_bk + rbn[None, :] * stride_bn)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=dot_out_dtype)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        if EVEN_K:
            a = tl.load(A)
            b = tl.load(B)
        else:
            k_remaining = K - k * BLOCK_K
            _0 = tl.zeros((1, 1), dtype=C.dtype.element_ty)
            a = tl.load(A, mask=rk[None, :] < k_remaining, other=_0)
            b = tl.load(B, mask=rk[:, None] < k_remaining, other=_0)
        if a.dtype != b.dtype:
            a = a.to(C.dtype.element_ty)
            b = b.to(C.dtype.element_ty)
        acc = tl.dot(
            a,
            b,
            acc,
            out_dtype=dot_out_dtype,
            allow_tf32=False,
        )
        A += BLOCK_K * stride_ak
        B += BLOCK_K * stride_bk
    acc = acc.to(C.dtype.element_ty)
    # rematerialize rm and rn to save registers
    if UPGRADE_C_OFFS:
        rm = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
        rn = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
        C = C + (rm[:, None] * stride_cm + rn[None, :] * stride_cn).to(tl.int64)
    else:
        rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        C = C + (rm[:, None] * stride_cm + rn[None, :] * stride_cn)
    if EVEN_M and EVEN_N:
        tl.store(C, acc)
    else:
        mask = (rm < M)[:, None] & (rn < N)[None, :]
        tl.store(C, acc, mask=mask)


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("mm_nn"),
    key=["M", "N", "K"],
    prune_configs_by={"early_config_prune": _prune_mm_dense_configs},
    flagtune_op_name="mm",
    flagtune_expand_op_name="mm_nn",
    flagtune_yaml_path=EXPAND_CONFIG_FILENAME,
)
@triton.heuristics(runtime.get_heuristic_config("mm"))
@triton.heuristics(
    {
        "EVEN_M": lambda args: args["M"] % args["BLOCK_M"] == 0,
        "EVEN_N": lambda args: args["N"] % args["BLOCK_N"] == 0,
    }
)
@triton.jit
def mm_kernel_nn(
    A,
    B,
    C,
    M,
    N,
    K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    EVEN_M: tl.constexpr,
    EVEN_N: tl.constexpr,
    EVEN_K: tl.constexpr,
):
    pid = tl.program_id(0)
    grid_m = tl.cdiv(M, BLOCK_M)
    grid_n = tl.cdiv(N, BLOCK_N)

    width = GROUP_M * grid_n
    group_id = pid // width
    group_size = min(grid_m - group_id * GROUP_M, GROUP_M)
    pid_m = group_id * GROUP_M + pid % group_size
    pid_n = pid % width // group_size

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    if EVEN_M:
        ram = tl.max_contiguous(tl.multiple_of(rm, BLOCK_M), BLOCK_M)
    else:
        ram = tl.max_contiguous(tl.multiple_of(rm % M, BLOCK_M), BLOCK_M)
    if EVEN_N:
        rbn = tl.max_contiguous(tl.multiple_of(rn, BLOCK_N), BLOCK_N)
    else:
        rbn = tl.max_contiguous(tl.multiple_of(rn % N, BLOCK_N), BLOCK_N)

    rk = tl.arange(0, BLOCK_K)
    a_ptrs = A + ram[:, None] * K + rk[None, :]
    b_ptrs = B + rk[:, None] * N + rbn[None, :]
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for k in range(0, tl.cdiv(K, BLOCK_K)):
        if EVEN_K:
            a = tl.load(a_ptrs)
            b = tl.load(b_ptrs)
        else:
            k_remaining = K - k * BLOCK_K
            a = tl.load(a_ptrs, mask=rk[None, :] < k_remaining, other=0.0)
            b = tl.load(b_ptrs, mask=rk[:, None] < k_remaining, other=0.0)
        if a.dtype != b.dtype:
            a = a.to(C.dtype.element_ty)
            b = b.to(C.dtype.element_ty)
        acc = tl.dot(a, b, acc, out_dtype=tl.float32, allow_tf32=False)
        a_ptrs += BLOCK_K
        b_ptrs += BLOCK_K * N

    c_ptrs = C + rm[:, None] * N + rn[None, :]
    result = acc.to(C.dtype.element_ty)
    if EVEN_M and EVEN_N:
        tl.store(c_ptrs, result)
    else:
        tl.store(c_ptrs, result, mask=(rm < M)[:, None] & (rn < N)[None, :])


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("mm_nt"),
    key=["M", "N", "K"],
    prune_configs_by={"early_config_prune": _prune_mm_dense_configs_nt},
    flagtune_op_name="mm",
    flagtune_expand_op_name="mm_nt",
    flagtune_yaml_path=EXPAND_CONFIG_FILENAME,
)
@triton.heuristics(runtime.get_heuristic_config("mm"))
@triton.heuristics(
    {
        "EVEN_M": lambda args: args["M"] % args["BLOCK_M"] == 0,
        "EVEN_N": lambda args: args["N"] % args["BLOCK_N"] == 0,
    }
)
@triton.jit
def mm_kernel_nt(
    A,
    B,
    C,
    M,
    N,
    K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    EVEN_M: tl.constexpr,
    EVEN_N: tl.constexpr,
    EVEN_K: tl.constexpr,
):
    pid = tl.program_id(0)
    grid_m = tl.cdiv(M, BLOCK_M)
    grid_n = tl.cdiv(N, BLOCK_N)

    width = GROUP_M * grid_n
    group_id = pid // width
    group_size = min(grid_m - group_id * GROUP_M, GROUP_M)
    pid_m = group_id * GROUP_M + pid % group_size
    pid_n = pid % width // group_size

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    if EVEN_M:
        ram = tl.max_contiguous(tl.multiple_of(rm, BLOCK_M), BLOCK_M)
    else:
        ram = tl.max_contiguous(tl.multiple_of(rm % M, BLOCK_M), BLOCK_M)
    if EVEN_N:
        rbn = tl.max_contiguous(tl.multiple_of(rn, BLOCK_N), BLOCK_N)
    else:
        rbn = tl.max_contiguous(tl.multiple_of(rn % N, BLOCK_N), BLOCK_N)

    rk = tl.arange(0, BLOCK_K)
    a_ptrs = A + ram[:, None] * K + rk[None, :]
    b_ptrs = B + rk[:, None] + rbn[None, :] * K
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for k in range(0, tl.cdiv(K, BLOCK_K)):
        if EVEN_K:
            a = tl.load(a_ptrs)
            b = tl.load(b_ptrs)
        else:
            k_remaining = K - k * BLOCK_K
            a = tl.load(a_ptrs, mask=rk[None, :] < k_remaining, other=0.0)
            b = tl.load(b_ptrs, mask=rk[:, None] < k_remaining, other=0.0)
        if a.dtype != b.dtype:
            a = a.to(C.dtype.element_ty)
            b = b.to(C.dtype.element_ty)
        acc = tl.dot(a, b, acc, out_dtype=tl.float32, allow_tf32=False)
        a_ptrs += BLOCK_K
        b_ptrs += BLOCK_K

    c_ptrs = C + rm[:, None] * N + rn[None, :]
    result = acc.to(C.dtype.element_ty)
    if EVEN_M and EVEN_N:
        tl.store(c_ptrs, result)
    else:
        tl.store(c_ptrs, result, mask=(rm < M)[:, None] & (rn < N)[None, :])


# -----------------------------------------------------------------------------
# Section 2: Specialized GEMV (`N == 1`) & Generic Atomic Split-K Fallbacks
# -----------------------------------------------------------------------------


def _prune_gemv_configs(configs, named_args, **kwargs):
    """Restrict `N == 1` GEMV autotuning to `BLOCK_K=256` coalesced Wave64 reduction configs."""
    configs = list(configs)
    pruned_configs = [
        config
        for config in configs
        if config.kwargs["BLOCK_K"] == 256 and config.num_warps in (4, 8)
    ]
    return pruned_configs or configs


@libentry()
@libtuner(
    configs=[triton.Config({"BLOCK_M": 32, "BLOCK_K": 256})],
    key=["M", "K", "stride_am", "stride_bk"],
    prune_configs_by={"early_config_prune": _prune_gemv_configs},
    flagtune_op_name="mm",
    flagtune_expand_op_name="gemv",
    flagtune_yaml_path=EXPAND_CONFIG_FILENAME,
)
@triton.jit
def gemv_kernel(
    A,
    B,
    C,
    M,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_cm,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Single-stage FP32-accumulated matrix-vector product (`N == 1`) for moderate `K`."""
    pid = tl.program_id(0)
    offsets_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offsets_m < M

    acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
    for k_start in range(0, K, BLOCK_K):
        offsets_k = k_start + tl.arange(0, BLOCK_K)
        mask_k = offsets_k < K
        a = tl.load(
            A + offsets_m[:, None] * stride_am + offsets_k[None, :] * stride_ak,
            mask=mask_m[:, None] & mask_k[None, :],
            other=0.0,
        )
        b = tl.load(B + offsets_k * stride_bk, mask=mask_k, other=0.0)
        acc += tl.sum(a.to(tl.float32) * b.to(tl.float32)[None, :], axis=1)

    tl.store(C + offsets_m * stride_cm, acc.to(C.dtype.element_ty), mask=mask_m)


def gemv_mm(a, b, c, M, K):
    grid = lambda META: (triton.cdiv(M, META["BLOCK_M"]),)
    with torch_device_fn.device(a.device):
        gemv_kernel[grid](
            a,
            b,
            c,
            M,
            K,
            a.stride(0),
            a.stride(1),
            b.stride(0),
            c.stride(0),
        )
    return c


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("gemv_k_parallel"),
    key=["M", "K", "stride_am", "stride_bk"],
    flagtune_op_name="mm",
    flagtune_expand_op_name="gemv_k_parallel",
    flagtune_yaml_path=EXPAND_CONFIG_FILENAME,
)
@triton.jit
def gemv_kernel_k_parallel_partial(
    A,
    B,
    P,
    M,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    SPLIT_K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)
    offsets_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offsets_m < M

    total_k_iters = tl.cdiv(K, BLOCK_K)
    k_per_split = tl.cdiv(total_k_iters, SPLIT_K)
    k_start = pid_k * k_per_split
    k_end = min((pid_k + 1) * k_per_split, total_k_iters)

    acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
    for k_iter in range(k_start, k_end):
        offsets_k = k_iter * BLOCK_K + tl.arange(0, BLOCK_K)
        mask_k = offsets_k < K
        a = tl.load(
            A + offsets_m[:, None] * stride_am + offsets_k[None, :] * stride_ak,
            mask=mask_m[:, None] & mask_k[None, :],
            other=0.0,
        )
        b = tl.load(B + offsets_k * stride_bk, mask=mask_k, other=0.0)
        acc += tl.sum(a.to(tl.float32) * b.to(tl.float32)[None, :], axis=1)

    tl.store(P + pid_k * M + offsets_m, acc, mask=mask_m)


@libentry()
@triton.jit
def gemv_kernel_k_parallel_reduce(
    P,
    C,
    M,
    stride_cm,
    SPLIT_K: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    offsets_m = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask_m = offsets_m < M
    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)

    for split_id in range(0, SPLIT_K):
        acc += tl.load(P + split_id * M + offsets_m, mask=mask_m, other=0.0)

    tl.store(
        C + offsets_m * stride_cm,
        acc.to(C.dtype.element_ty),
        mask=mask_m,
    )


_GEMV_BLOCK_M = 32
_GEMV_K_PARALLEL_BLOCK_K = 128
_GEMV_K_PARALLEL_MAX_SPLITS = 16
_GEMV_K_PARALLEL_TARGET_SM_NUMERATOR = 1
_GEMV_K_PARALLEL_TARGET_SM_DENOMINATOR = 2


def _floor_power_of_two(value):
    if value < 1:
        return 0
    return 1 << (int(value).bit_length() - 1)


def _ceil_power_of_two(value):
    if value <= 1:
        return 1
    return 1 << (int(value - 1).bit_length())


def _gemv_k_parallel_split_k(M, K):
    base_programs = max(1, triton.cdiv(M, _GEMV_BLOCK_M))
    target_programs = max(
        1,
        get_sm_count()
        * _GEMV_K_PARALLEL_TARGET_SM_NUMERATOR
        // _GEMV_K_PARALLEL_TARGET_SM_DENOMINATOR,
    )
    occupancy_splits = target_programs // base_programs
    k_splits = max(1, triton.cdiv(K, _GEMV_K_PARALLEL_BLOCK_K))

    split_k = min(
        _GEMV_K_PARALLEL_MAX_SPLITS,
        k_splits,
        _floor_power_of_two(occupancy_splits),
    )
    return max(1, split_k)


def gemv_mm_k_parallel(a, b, c, M, K):
    split_k = _gemv_k_parallel_split_k(M, K)
    partials = torch.empty((split_k, M), device=a.device, dtype=torch.float32)
    partial_grid = lambda META: (
        triton.cdiv(M, META["BLOCK_M"]),
        split_k,
    )
    reduce_block_size = 256
    reduce_grid = (triton.cdiv(M, reduce_block_size),)

    with torch_device_fn.device(a.device):
        gemv_kernel_k_parallel_partial[partial_grid](
            a,
            b,
            partials,
            M,
            K,
            a.stride(0),
            a.stride(1),
            b.stride(0),
            SPLIT_K=split_k,
        )
        gemv_kernel_k_parallel_reduce[reduce_grid](
            partials,
            c,
            M,
            c.stride(0),
            SPLIT_K=split_k,
            BLOCK_SIZE=reduce_block_size,
            num_warps=4,
        )
    return c


def _reset_splitk_output(args, reset_only=False):
    c = args["C"] if isinstance(args, dict) else args[2]
    c.zero_()


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("mm_splitk"),
    key=["M", "N", "K", "stride_am", "stride_bk"],
    pre_hook=_reset_splitk_output,
    flagtune_op_name="mm",
    flagtune_expand_op_name="mm_splitk",
    flagtune_yaml_path=EXPAND_CONFIG_FILENAME,
)
@triton.jit
def mm_kernel_splitk(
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
    SPLIT_K: tl.constexpr,
):
    pid = tl.program_id(0)
    pid_k = tl.program_id(1)

    grid_n = tl.cdiv(N, BLOCK_N)
    pid_m = pid // grid_n
    pid_n = pid % grid_n

    offsets_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offsets_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    total_k_iters = tl.cdiv(K, BLOCK_K)
    k_per_split = tl.cdiv(total_k_iters, SPLIT_K)
    k_start = pid_k * k_per_split
    k_end = min((pid_k + 1) * k_per_split, total_k_iters)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(k_start, k_end):
        offsets_k = k * BLOCK_K + tl.arange(0, BLOCK_K)
        a = tl.load(
            A + offsets_m[:, None] * stride_am + offsets_k[None, :] * stride_ak,
            mask=(offsets_m[:, None] < M) & (offsets_k[None, :] < K),
            other=0.0,
        )
        b = tl.load(
            B + offsets_k[:, None] * stride_bk + offsets_n[None, :] * stride_bn,
            mask=(offsets_k[:, None] < K) & (offsets_n[None, :] < N),
            other=0.0,
        )
        acc += tl.dot(a, b, out_dtype=tl.float32, allow_tf32=False)

    c_ptrs = C + offsets_m[:, None] * stride_cm + offsets_n[None, :] * stride_cn
    mask = (offsets_m < M)[:, None] & (offsets_n < N)[None, :]
    tl.atomic_add(c_ptrs, acc, mask=mask)


def splitk_mm(a, b, c, M, N, K):
    grid = lambda META: (
        triton.cdiv(M, META["BLOCK_M"]) * triton.cdiv(N, META["BLOCK_N"]),
        META["SPLIT_K"],
    )
    with torch_device_fn.device(a.device):
        mm_kernel_splitk[grid](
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
        )
    return c


_ordered_datatypes = [torch.float16, torch.bfloat16, torch.float32]


def get_higher_dtype(a, b):
    if a is b:
        return a

    assert a in _ordered_datatypes
    assert b in _ordered_datatypes

    for d in _ordered_datatypes:
        if a is d:
            return b
        if b is d:
            return a


def general_mm(a, b, c, M, N, K):
    dot_out_dtype = tl.float32
    grid = lambda META: (
        triton.cdiv(M, META["BLOCK_M"]) * triton.cdiv(N, META["BLOCK_N"]),
    )
    with torch_device_fn.device(a.device):
        mm_kernel[grid](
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
            dot_out_dtype=dot_out_dtype,
            GROUP_M=8,
        )
    return c


def general_mm_nn(a, b, c, M, N, K):
    grid = lambda META: (
        triton.cdiv(M, META["BLOCK_M"]) * triton.cdiv(N, META["BLOCK_N"]),
    )
    with torch_device_fn.device(a.device):
        mm_kernel_nn[grid](
            a,
            b,
            c,
            M,
            N,
            K,
            GROUP_M=8,
        )
    return c


# -----------------------------------------------------------------------------
# Section 3: Analytical BF16 NT Monomorphic Fast Path (`xcore1000` Wave64)
# Implements 2-CTA/CU co-resident large tiles (`256x160`, composite `256x256 + 256x192`,
# and single-launch tail-strip `256x192 + 32x64`), 104-CU wave-aligned Split-K, and
# C-level pre-bound monomorphic launcher closures.
# -----------------------------------------------------------------------------


@triton.jit(do_not_specialize=["M"])
def _fast_mm_nt_kernel(
    A,
    B,
    C,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GM: tl.constexpr,
    EVEN_M: tl.constexpr,
    EVEN_N: tl.constexpr,
    USE_INT64: tl.constexpr = False,
):
    """Single-region BF16 NT GEMM (`C = A @ B.T`, `K % BK == 0`) with Direct-Operand `HBM -> LDS` DMA.

    `A[M, K]` and `B[N, K]` (viewed as `[K, N]` with `stride_bk == 1`) both have unit inner stride
    along `K`, satisfying `xcore1000` `global_load_lds_dwordx4` alignment when `BM/BN/BK` are
    annotated via `tl.multiple_of` + `tl.max_contiguous`. Accumulates in FP32 MFMA registers (`allow_tf32=False`).
    """
    pid = tl.program_id(0)
    grid_m = tl.cdiv(M, BM)
    grid_n = tl.cdiv(N, BN)
    if GM == 1:
        pid_m = pid // grid_n
        pid_n = pid % grid_n
    elif GM == 2 and grid_m == 2:
        pid_m = pid % 2
        pid_n = pid // 2
    else:
        width = GM * grid_n
        group_id = pid // width
        first_m = group_id * GM
        gsz = tl.minimum(grid_m - first_m, GM)
        pid_m = first_m + (pid % gsz)
        pid_n = (pid % width) // gsz

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    if EVEN_M:
        ram = tl.max_contiguous(tl.multiple_of(rm, BM), BM)
    else:
        ram = tl.max_contiguous(tl.multiple_of(rm % M, BM), BM)
    if EVEN_N:
        rbn = tl.max_contiguous(tl.multiple_of(rn, BN), BN)
    else:
        al_n: tl.constexpr = (
            64
            if (N % 64 == 0 and BN >= 64)
            else (32 if (N % 32 == 0 and BN >= 32) else 8)
        )
        rbn = tl.max_contiguous(tl.multiple_of(rn % N, al_n), al_n)
    if USE_INT64:
        ram = ram.to(tl.int64)
        rbn = rbn.to(tl.int64)
    rk = tl.max_contiguous(tl.multiple_of(tl.arange(0, BK), BK), BK)

    a_ptrs = A + (ram[:, None] * K + rk[None, :])
    b_ptrs = B + (rk[:, None] + rbn[None, :] * K)
    # Direct homogeneous BF16 `tl.dot` loop anchors `acc` to MFMA register layout (0 BlockedLayout LDS spills).
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K // BK):
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        acc = tl.dot(a, b, acc, out_dtype=tl.float32, allow_tf32=False)
        a_ptrs += BK
        b_ptrs += BK
    res = acc.to(C.dtype.element_ty)

    if USE_INT64:
        c_ptrs = C + (rm[:, None].to(tl.int64) * N + rn[None, :])
    else:
        c_ptrs = C + (rm[:, None] * N + rn[None, :])
    if EVEN_M and EVEN_N:
        tl.store(c_ptrs, res)
    elif EVEN_N:
        tl.store(c_ptrs, res, mask=(rm < M)[:, None])
    elif EVEN_M:
        tl.store(c_ptrs, res, mask=(rn < N)[None, :])
    else:
        tl.store(c_ptrs, res, mask=(rm < M)[:, None] & (rn < N)[None, :])


@triton.jit
def _bf16_swizzle_pid_2d(pid, grid_m, grid_n: tl.constexpr, GM: tl.constexpr):
    """Swizzle 1D `pid` into `(pid_m, pid_n)` in `GM`-row L2-reuse groups."""
    if GM == 1:
        return pid // grid_n, pid % grid_n
    width: tl.constexpr = GM * grid_n
    group_id = pid // width
    first_m = group_id * GM
    gsz = tl.minimum(grid_m - first_m, GM)
    return first_m + (pid % gsz), (pid % width) // gsz


@triton.jit
def _bf16_gemm_region_body(
    A, B, C, M, N: tl.constexpr, K: tl.constexpr,
    pid_m, pid_n, COL_BASE: tl.constexpr,
    BM: tl.constexpr, SUB_N0: tl.constexpr, SUB_N1: tl.constexpr, BK: tl.constexpr,
    EVEN_M: tl.constexpr, EVEN_N: tl.constexpr,
):
    """Compute one BF16 NT tile `[BM, SUB_N0 (+ SUB_N1)]` with 2-CTA/CU LDS co-residency (`<= 32 KiB`).

    When `SUB_N1 > 0` (`160 = 128 + 32` or `192 = 128 + 64`), `a = tl.load(a_ptrs)` (`256x32` BF16 = `16 KiB`)
    is loaded once per K-step and shared across two power-of-two FP32 MFMA accumulators (`acc0`, `acc1`),
    keeping total `1x`-buffer LDS at `(256 + 192) * 32 * 2 = 28 KiB <= 32 KiB` (`2 CTAs/CU`).
    """
    BN: tl.constexpr = SUB_N0 + SUB_N1
    rm = pid_m * BM + tl.arange(0, BM)
    ram = tl.max_contiguous(tl.multiple_of(rm, BM), BM) if EVEN_M else tl.max_contiguous(tl.multiple_of(rm % M, BM), BM)
    rk = tl.max_contiguous(tl.multiple_of(tl.arange(0, BK), BK), BK)
    a_ptrs = A + (ram[:, None] * K + rk[None, :])

    if SUB_N1 == 0:
        rn = COL_BASE + pid_n * SUB_N0 + tl.arange(0, SUB_N0)
        rbn = tl.max_contiguous(tl.multiple_of(rn, SUB_N0), SUB_N0) if EVEN_N else tl.max_contiguous(tl.multiple_of(rn % N, 32), 32)
        b_ptrs = B + (rk[:, None] + rbn[None, :] * K)
        acc = tl.zeros((BM, SUB_N0), dtype=tl.float32)
        for _ in range(0, K // BK):
            acc = tl.dot(tl.load(a_ptrs), tl.load(b_ptrs), acc, out_dtype=tl.float32, allow_tf32=False)
            a_ptrs += BK
            b_ptrs += BK
        res = acc.to(C.dtype.element_ty)
        c_ptrs = C + (rm[:, None] * N + rn[None, :])
        if EVEN_M and EVEN_N:
            tl.store(c_ptrs, res)
        elif EVEN_N:
            tl.store(c_ptrs, res, mask=(rm < M)[:, None])
        elif EVEN_M:
            tl.store(c_ptrs, res, mask=(rn < N)[None, :])
        else:
            tl.store(c_ptrs, res, mask=(rm < M)[:, None] & (rn < N)[None, :])
    else:
        # Dual-accumulator sub-tile path: reuse `a` across `SUB_N0` (128) and `SUB_N1` (32 or 64).
        align_n: tl.constexpr = 64 if (SUB_N1 == 64 and COL_BASE % 64 == 0) else 32
        rn0 = COL_BASE + pid_n * BN + tl.arange(0, SUB_N0)
        rn1 = COL_BASE + pid_n * BN + SUB_N0 + tl.arange(0, SUB_N1)
        if EVEN_N:
            rbn0 = tl.max_contiguous(tl.multiple_of(rn0, align_n), SUB_N0)
            rbn1 = tl.max_contiguous(tl.multiple_of(rn1, align_n), SUB_N1)
        elif ((N % 64) == 0 and (COL_BASE % 64) == 0) and (BN % 64) == 0:
            rbn0 = tl.max_contiguous(tl.multiple_of(rn0 % N, 64), SUB_N0)
            rbn1 = tl.max_contiguous(tl.multiple_of(rn1 % N, 64), SUB_N1)
        else:
            rbn0 = tl.max_contiguous(tl.multiple_of(rn0 % N, 32), 32)
            rbn1 = tl.max_contiguous(tl.multiple_of(rn1 % N, 32), 32)
        b0_ptrs = B + (rk[:, None] + rbn0[None, :] * K)
        b1_ptrs = B + (rk[:, None] + rbn1[None, :] * K)
        acc0 = tl.zeros((BM, SUB_N0), dtype=tl.float32)
        acc1 = tl.zeros((BM, SUB_N1), dtype=tl.float32)
        for _ in range(0, K // BK):
            a = tl.load(a_ptrs)
            acc0 = tl.dot(a, tl.load(b0_ptrs), acc0, out_dtype=tl.float32, allow_tf32=False)
            acc1 = tl.dot(a, tl.load(b1_ptrs), acc1, out_dtype=tl.float32, allow_tf32=False)
            a_ptrs += BK
            b0_ptrs += BK
            b1_ptrs += BK
        res0 = acc0.to(C.dtype.element_ty)
        res1 = acc1.to(C.dtype.element_ty)
        c0_ptrs = C + (rm[:, None] * N + rn0[None, :])
        c1_ptrs = C + (rm[:, None] * N + rn1[None, :])
        if EVEN_M and EVEN_N:
            tl.store(c0_ptrs, res0)
            tl.store(c1_ptrs, res1)
        elif EVEN_N:
            tl.store(c0_ptrs, res0, mask=(rm < M)[:, None])
            tl.store(c1_ptrs, res1, mask=(rm < M)[:, None])
        elif EVEN_M:
            tl.store(c0_ptrs, res0, mask=(rn0 < N)[None, :])
            tl.store(c1_ptrs, res1, mask=(rn1 < N)[None, :])
        else:
            tl.store(c0_ptrs, res0, mask=(rm < M)[:, None] & (rn0 < N)[None, :])
            tl.store(c1_ptrs, res1, mask=(rm < M)[:, None] & (rn1 < N)[None, :])


@triton.jit(do_not_specialize=["M"])
def _mm_nt_2region_composite_kernel(
    A, B, C, M,
    N: tl.constexpr, K: tl.constexpr,
    BM: tl.constexpr,
    SUB_N0_A: tl.constexpr, SUB_N1_A: tl.constexpr, R0: tl.constexpr,
    SUB_N0_B: tl.constexpr, SUB_N1_B: tl.constexpr, R1: tl.constexpr,
    BK: tl.constexpr, GM: tl.constexpr,
    EVEN_M: tl.constexpr, EVEN_N: tl.constexpr,
):
    """Single-launch 2-region composite BF16 NT GEMM aligned to `104` MetaX CUs.

    Covers shapes like `gate_up_proj` (`M=2048, N=12288`: `R0=36` tiles of `256x256` + `R1=16` tiles
    of `256x192` = `416` CTAs = `4.00` waves) and `o_proj`/`down_proj` (`N=2048`: `12x160 + 1x128` =
    `104` CTAs = `1.00` wave) in a single kernel launch.
    """
    pid = tl.program_id(0)
    grid_m = tl.cdiv(M, BM)
    if R1 == 0:
        pid_m, pid_n = _bf16_swizzle_pid_2d(pid, grid_m, R0, GM)
        _bf16_gemm_region_body(A, B, C, M, N, K, pid_m, pid_n, 0, BM, SUB_N0_A, SUB_N1_A, BK, EVEN_M, EVEN_N)
    elif SUB_N1_A > 0 and SUB_N1_B == 0:
        ctas_r0 = grid_m * R0
        col_b: tl.constexpr = R0 * (SUB_N0_A + SUB_N1_A)
        if pid >= ctas_r0:
            pid_m1, pid_n1 = _bf16_swizzle_pid_2d(pid - ctas_r0, grid_m, R1, GM)
            _bf16_gemm_region_body(A, B, C, M, N, K, pid_m1, pid_n1, col_b, BM, SUB_N0_B, 0, BK, EVEN_M, EVEN_N)
            return
        pid_m0, pid_n0 = _bf16_swizzle_pid_2d(pid, grid_m, R0, GM)
        _bf16_gemm_region_body(A, B, C, M, N, K, pid_m0, pid_n0, 0, BM, SUB_N0_A, SUB_N1_A, BK, EVEN_M, EVEN_N)
    else:
        ctas_r0 = grid_m * R0
        col_b: tl.constexpr = R0 * (SUB_N0_A + SUB_N1_A)
        if pid < ctas_r0:
            pid_m0, pid_n0 = _bf16_swizzle_pid_2d(pid, grid_m, R0, GM)
            _bf16_gemm_region_body(A, B, C, M, N, K, pid_m0, pid_n0, 0, BM, SUB_N0_A, SUB_N1_A, BK, EVEN_M, EVEN_N)
            return
        pid_m1, pid_n1 = _bf16_swizzle_pid_2d(pid - ctas_r0, grid_m, R1, GM)
        _bf16_gemm_region_body(A, B, C, M, N, K, pid_m1, pid_n1, col_b, BM, SUB_N0_B, SUB_N1_B, BK, EVEN_M, EVEN_N)


@triton.jit(do_not_specialize=["M"])
def _mm_nt_2region_tail_strip_kernel(
    A, B, C, M,
    N: tl.constexpr, K: tl.constexpr,
    BM: tl.constexpr, SUB_N0: tl.constexpr, SUB_N1: tl.constexpr, R0: tl.constexpr,
    TAIL_BM: tl.constexpr, TAIL_BN: tl.constexpr, TAIL_BK: tl.constexpr,
    BK: tl.constexpr, GM: tl.constexpr,
    EVEN_M: tl.constexpr, EVEN_M_TAIL: tl.constexpr,
):
    """Single-launch 1-wave primary grid + fine-M residual column strip (e.g. `qkv_proj` `N=2560`).

    CTAs `[0, grid_m * R0)` run `13` tiles of `256x192` (`104` CTAs = `1.00` wave covering `2496` cols),
    while trailing CTAs tile the remaining `64` columns at `TAIL_BM=32, TAIL_BN=64` so all `104` CUs
    share the small tail strip evenly instead of stalling on `8` long `256x64` tail CTAs.
    """
    pid = tl.program_id(0)
    grid_m = tl.cdiv(M, BM)
    ctas_r0 = grid_m * R0
    col_b: tl.constexpr = R0 * (SUB_N0 + SUB_N1)
    if pid < ctas_r0:
        pid_m, pid_n = _bf16_swizzle_pid_2d(pid, grid_m, R0, GM)
        _bf16_gemm_region_body(A, B, C, M, N, K, pid_m, pid_n, 0, BM, SUB_N0, SUB_N1, BK, EVEN_M, True)
        return
    _bf16_gemm_region_body(A, B, C, M, N, K, pid - ctas_r0, 0, col_b, TAIL_BM, TAIL_BN, 0, TAIL_BK, EVEN_M_TAIL, True)



@triton.jit(do_not_specialize=["M"])
def _splitk_mm_nt_kernel(
    A,
    B,
    Partial,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GM: tl.constexpr,
    EVEN_M: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    """Stage-1 wave-aligned BF16 NT Split-K kernel writing `[SPLIT_K, M, N]` partial slices."""
    pid_all = tl.program_id(0)
    pid = pid_all // SPLIT_K
    pid_k = pid_all % SPLIT_K
    grid_m = tl.cdiv(M, BM)
    grid_n = tl.cdiv(N, BN)
    if GM == 1:
        pid_m = pid // grid_n
        pid_n = pid % grid_n
    else:
        width = GM * grid_n
        group_id = pid // width
        first_m = group_id * GM
        gsz = tl.minimum(grid_m - first_m, GM)
        pid_m = first_m + (pid % gsz)
        pid_n = (pid % width) // gsz

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    if EVEN_M:
        ram = tl.max_contiguous(tl.multiple_of(rm, BM), BM)
    else:
        ram = tl.max_contiguous(tl.multiple_of(rm % M, BM), BM)
    rbn = tl.max_contiguous(tl.multiple_of(rn, BN), BN)
    k_per_split: tl.constexpr = K // SPLIT_K
    k_start = tl.multiple_of(pid_k * k_per_split, BK)
    rk = tl.max_contiguous(tl.multiple_of(k_start + tl.arange(0, BK), BK), BK)

    a_ptrs = A + (ram[:, None] * K + rk[None, :])
    b_ptrs = B + (rk[:, None] + rbn[None, :] * K)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, k_per_split // BK):
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        acc = tl.dot(a, b, acc, out_dtype=tl.float32, allow_tf32=False)
        a_ptrs += BK
        b_ptrs += BK

    c_ptrs = Partial + pid_k * (M * N) + (rm[:, None] * N + rn[None, :])
    if EVEN_M:
        tl.store(c_ptrs, acc.to(Partial.dtype.element_ty))
    else:
        tl.store(c_ptrs, acc.to(Partial.dtype.element_ty), mask=(rm < M)[:, None])


@triton.jit(do_not_specialize=["M", "total_elements"])
def _reduce_splitk_kernel(
    Partial,
    C,
    M,
    total_elements,
    SPLIT_K: tl.constexpr,
    BLOCK: tl.constexpr,
    EVEN_TOTAL: tl.constexpr = False,
):
    """Stage-2 FP32 reduction across `SPLIT_K` BF16 partial buffers (`BLOCK=1024` coalesced)."""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    if EVEN_TOTAL:
        offs = tl.max_contiguous(tl.multiple_of(offs, BLOCK), BLOCK)
        s_sk = tl.multiple_of(total_elements, BLOCK)
        acc = tl.zeros((BLOCK,), dtype=tl.float32)
        for k in tl.static_range(0, SPLIT_K):
            v = tl.load(Partial + k * s_sk + offs).to(tl.float32)
            acc += v
        tl.store(C + offs, acc.to(C.dtype.element_ty))
    else:
        mask = offs < total_elements
        acc = tl.zeros((BLOCK,), dtype=tl.float32)
        for k in tl.static_range(0, SPLIT_K):
            v = tl.load(
                Partial + k * total_elements + offs, mask=mask, other=0.0
            ).to(tl.float32)
            acc += v
        tl.store(C + offs, acc.to(C.dtype.element_ty), mask=mask)


_SPLITK_PARTIAL_BUFS = {}


def _get_splitk_partial_buf(device: torch.device, needed: int):
    """Return per-device persistent BF16 Split-K workspace (`>= 2 * L2` to avoid repeated reallocs)."""
    alloc_elems = max(needed, 2 * get_metax_capabilities().l2_cache_bytes)
    buf = _SPLITK_PARTIAL_BUFS.get(device)
    if buf is None or buf.numel() < alloc_elems:
        buf = torch.empty((alloc_elems,), dtype=torch.bfloat16, device=device)
        _SPLITK_PARTIAL_BUFS[device] = buf
    return buf


_MONOMORPHIC_NT_CACHE = {}


def _compile_monomorphic_nt_launcher(M: int, N: int, K: int):
    """Synthesize a zero-branch monomorphic BF16 launcher closure for `(M, N, K)`.

    Priority cascade:
    1. `solve_diophantine_wave_pack`: 104-CU wave-aligned 2-region / tail-strip `BM=256, BK=32` (`M > 256`).
    2. `solve_wave_splitk_plan`: 2-stage wave-aligned Split-K (`SPLIT_K in {2, 3}`) for deep-K (`K >= 3*N`).
    3. `solve_bf16_nt_config`: single-region `pipeline="basic"` fallback across Decode & Prefill.
    """
    num_cus = get_metax_capabilities().num_cus
    wave_plan = solve_diophantine_wave_pack(M, N, K, num_cus)
    if wave_plan is not None:
        kind, grid, bk, gm, even_m, r0, bn0, r1, bn1, extra = wave_plan
        s0a, s1a = split_subtile(bn0)
        g0 = grid[0]
        meta_2r = {"pipeline": "basic", "num_warps": 8, "num_stages": 2, **extra}
        scen_tag = extra.get("scenario", "")
        if kind == "2region_tail_strip":
            even_mt = (M % r1) == 0
            tail_bk = 128 if (K % 128 == 0 and verify_lds_co_residency(r1, bn1, 128, 2, target_ctas_per_cu=2)) else bk

            def _launch_tail_strip(a, b, c):
                """Launch fused 1-wave primary grid + fine-M residual tail strip (`tag=14`)."""
                dev = c.device.index or 0
                al = ((a.data_ptr() | b.data_ptr() | c.data_ptr()) & 15) == 0
                launch_compiled_kernel(
                    (dev, 14, N, K, s0a, s1a, r0, r1, bn1, tail_bk, bk, gm, even_m, even_mt, scen_tag),
                    g0, dev, al, _mm_nt_2region_tail_strip_kernel,
                    (a, b, c, M),
                    (a, b, c, M, N, K, 256, s0a, s1a, r0, r1, bn1, tail_bk, bk, gm, even_m, even_mt),
                    meta_2r,
                )
                return c

            return _launch_tail_strip

        s0b, s1b = split_subtile(bn1)
        even_n = (r0 * bn0 + r1 * bn1) == N

        def _launch_2region(a, b, c):
            """Launch 104-CU wave-aligned 2-region composite BF16 NT kernel (`tag=11`)."""
            dev = c.device.index or 0
            al = ((a.data_ptr() | b.data_ptr() | c.data_ptr()) & 15) == 0
            launch_compiled_kernel(
                (dev, 11, N, K, s0a, s1a, r0, s0b, s1b, r1, bk, gm, even_m, even_n, scen_tag),
                g0, dev, al, _mm_nt_2region_composite_kernel,
                (a, b, c, M),
                (a, b, c, M, N, K, 256, s0a, s1a, r0, s0b, s1b, r1, bk, gm, even_m, even_n),
                meta_2r,
            )
            return c

        return _launch_2region

    sk_plan = solve_wave_splitk_plan(M, N, K, num_cus)
    if sk_plan is not None:
        sk, bm, bn, bk, gm, warps, stages, even_m, grid_sk, sk_kwargs = sk_plan
        g_sk = grid_sk[0]
        total_e = M * N
        needed_e = sk * total_e
        even_total = (total_e % 1024) == 0
        g_red = triton.cdiv(total_e, 1024)
        meta_sk = {"pipeline": "basic", "num_warps": warps, "num_stages": stages, **sk_kwargs}
        meta_red = {"num_warps": 4}
        scen_tag = sk_kwargs.get("scenario", "")
        aabs = min(M, N, K) < 16

        def _launch_sk(a, b, c):
            """Launch 2-stage wave-aligned BF16 Split-K (`tag=12`) followed by FP32 reduction (`tag=13`)."""
            dev = c.device.index or 0
            part_buf = _get_splitk_partial_buf(a.device, needed_e)
            al = ((a.data_ptr() | b.data_ptr() | c.data_ptr() | part_buf.data_ptr()) & 15) == 0
            launch_compiled_kernel(
                (dev, 12, N, K, bm, bn, bk, gm, even_m, sk, warps, stages, scen_tag),
                g_sk, dev, al, _splitk_mm_nt_kernel,
                (a, b, part_buf, M),
                (a, b, part_buf, M, N, K, bm, bn, bk, gm, even_m, sk),
                meta_sk, aabs,
            )
            launch_compiled_kernel(
                (dev, 13, sk, even_total),
                g_red, dev, al, _reduce_splitk_kernel,
                (part_buf, c, M, total_e),
                (part_buf, c, M, total_e, sk, 1024, even_total),
                meta_red,
            )
            return c

        return _launch_sk

    bm, bn, bk, gm, warps, stages, pipe, scen, pln = solve_bf16_nt_config(M, N, K)
    g0 = triton.cdiv(M, bm) * triton.cdiv(N, bn)
    even_m = (M % bm) == 0
    even_n = (N % bn) == 0
    use_int64 = (max(M, N) * K >= (1 << 31)) or (M * N >= (1 << 31))
    meta_gen = {"pipeline": pipe, "pipeline_load_num": pln, "num_warps": warps, "num_stages": stages}
    if scen:
        meta_gen["scenario"] = scen
    aabs = min(M, N, K) < 16

    def _launch_generic(a, b, c):
        """Launch single-region BF16 NT kernel (`tag=14`, fallback for Decode/intermediate `M`)."""
        dev = c.device.index or 0
        al = ((a.data_ptr() | b.data_ptr() | c.data_ptr()) & 15) == 0
        launch_compiled_kernel(
            (dev, 14, N, K, bm, bn, bk, gm, even_m, even_n, use_int64, pipe, pln, warps, stages, scen),
            g0, dev, al, _fast_mm_nt_kernel,
            (a, b, c, M),
            (a, b, c, M, N, K, bm, bn, bk, gm, even_m, even_n, use_int64),
            meta_gen, aabs,
        )
        return c

    return _launch_generic


def _launch_fast_mm_nt(a, b, c, M: int, N: int, K: int):
    """Look up or synthesize a cached monomorphic BF16 NT launcher for `(M, N, K)` and execute it."""
    key = (M, N, K)
    launcher = _MONOMORPHIC_NT_CACHE.get(key)
    if launcher is None:
        launcher = _compile_monomorphic_nt_launcher(M, N, K)
        _MONOMORPHIC_NT_CACHE[key] = launcher
    return launcher(a, b, c)


def general_mm_nt(a, b, c, M, N, K):
    """Dispatch NT GEMM (`C = A @ B.T`) to the monomorphic BF16 fast path or generic autotuned `mm_kernel_nt`."""
    if (
        a.dtype == torch.bfloat16
        and b.dtype == torch.bfloat16
        and c.dtype == torch.bfloat16
        and K >= 64
        and (K % 64 == 0)
        and N >= 64
        and (N % 8 == 0)
    ):
        return _launch_fast_mm_nt(a, b, c, M, N, K)
    grid = lambda META: (
        triton.cdiv(M, META["BLOCK_M"]) * triton.cdiv(N, META["BLOCK_N"]),
    )
    with torch_device_fn.device(a.device):
        mm_kernel_nt[grid](
            a,
            b,
            c,
            M,
            N,
            K,
            GROUP_M=8,
        )
    return c


@functools.lru_cache(maxsize=1)
def _dense_output_tile_candidates():
    tile_candidates = set()
    for config_name in ("mm", "mm_nn", "mm_nt"):
        tile_candidates.update(
            (config.kwargs["BLOCK_M"], config.kwargs["BLOCK_N"])
            for config in runtime.get_tuned_config(config_name)
            if "BLOCK_M" in config.kwargs and "BLOCK_N" in config.kwargs
        )

        expand_config = runtime.get_expand_config(
            config_name,
            yaml_path=EXPAND_CONFIG_FILENAME,
        )
        if expand_config != -1:
            ranges = expand_config["ranges"]
            block_ms = ranges.get("BLOCK_M", ())
            block_ns = ranges.get("BLOCK_N", ())
            tile_candidates.update(
                (block_m, block_n) for block_m in block_ms for block_n in block_ns
            )

    return tuple(sorted(tile_candidates))


def _max_general_mm_programs(M, N):
    tile_candidates = _dense_output_tile_candidates()
    if not tile_candidates:
        return get_sm_count()

    return max(
        triton.cdiv(M, block_m) * triton.cdiv(N, block_n)
        for block_m, block_n in tile_candidates
    )


def splitk_mm_scenario(M, N, K):
    if K < 2048:
        return False

    max_general_programs = _max_general_mm_programs(M, N)
    parallelism_budget = max(1, get_sm_count() * 3 // 4)

    atomic_working_set = M * N * 4
    atomic_l2_budget = max(1, get_l2_cache_size() // 32)

    return (
        max_general_programs <= parallelism_budget
        and atomic_working_set <= atomic_l2_budget
    )


def _gemv_k_parallel_scenario(M, K):
    return K >= 2048 and _gemv_k_parallel_split_k(M, K) > 1


def nn_mm_scenario(a, b, c, M, N, K):
    return (
        M > 0
        and N > 0
        and K > 0
        and a.dtype in _ordered_datatypes
        and b.dtype in _ordered_datatypes
        and c.dtype in _ordered_datatypes
        and a.stride(0) == K
        and a.stride(1) == 1
        and b.stride(0) == N
        and b.stride(1) == 1
        and c.stride(0) == N
        and c.stride(1) == 1
        and M * K < 2**31
        and K * N < 2**31
        and M * N < 2**31
    )


def nt_mm_scenario(a, b, c, M, N, K):
    return (
        M > 0
        and N > 0
        and K > 0
        and a.dtype in _ordered_datatypes
        and b.dtype in _ordered_datatypes
        and c.dtype in _ordered_datatypes
        and a.stride(0) == K
        and a.stride(1) == 1
        and b.stride(0) == 1
        and b.stride(1) == K
        and c.stride(0) == N
        and c.stride(1) == 1
        and M * K < 2**31
        and K * N < 2**31
        and M * N < 2**31
    )


# -----------------------------------------------------------------------------
# Section 4: Top-Level `mm` / `mm_out` Dispatchers
# Note on FlagGems dual `sys.modules` imports (`P3`): callers patching or inspecting
# module-level caches (`_MONOMORPHIC_NT_CACHE`) at runtime should resolve
# `sys.modules[flag_gems.mm_out.__module__]` because FlagGems loads backend ops dynamically.
# -----------------------------------------------------------------------------


def mm(a, b):
    """Compute `a @ b` on MetaX C500, fast-pathing contiguous BF16 NT (`b` transposed `[N, K]`) projections."""
    M, K = a.shape
    K_b, N = b.shape
    assert K == K_b, "incompatible dimensions"
    device = a.device
    # Inline zero-overhead fast path for standard Transformer Linear (`A[M, K] @ W[N, K].T`, 32-bit indexable).
    if (
        a.dtype is torch.bfloat16
        and b.dtype is torch.bfloat16
        and K >= 64
        and (K & 63) == 0
        and N >= 64
        and (N & 7) == 0
        and M > 0
        and a.stride(1) == 1
        and a.stride(0) == K
        and b.stride(0) == 1
        and b.stride(1) == K
        and M * K < 2147483648
        and K * N < 2147483648
        and M * N < 2147483648
    ):
        c = torch.empty((M, N), device=device, dtype=torch.bfloat16)
        key = (M, N, K)
        launcher = _MONOMORPHIC_NT_CACHE.get(key)
        if launcher is None:
            launcher = _compile_monomorphic_nt_launcher(M, N, K)
            _MONOMORPHIC_NT_CACHE[key] = launcher
        return launcher(a, b, c)
    # handle non-contiguous inputs if necessary
    if a.stride(1) > 1 and a.stride(0) > 1:
        a = a.contiguous()
    if b.stride(0) > 1 and b.stride(1) > 1:
        b = b.contiguous()
    # allocates output
    c_dtype = get_higher_dtype(a.dtype, b.dtype)
    c = torch.empty((M, N), device=device, dtype=c_dtype)
    if N == 1:
        if _gemv_k_parallel_scenario(M, K):
            return gemv_mm_k_parallel(a, b, c, M, K)
        return gemv_mm(a, b, c, M, K)
    if (
        a.dtype == torch.bfloat16
        and b.dtype == torch.bfloat16
        and c_dtype == torch.bfloat16
        and K >= 64
        and (K % 64 == 0)
        and N >= 64
        and (N % 8 == 0)
        and nt_mm_scenario(a, b, c, M, N, K)
    ):
        return _launch_fast_mm_nt(a, b, c, M, N, K)
    if splitk_mm_scenario(M, N, K):
        c.zero_()
        return splitk_mm(a, b, c, M, N, K)
    if nn_mm_scenario(a, b, c, M, N, K):
        return general_mm_nn(a, b, c, M, N, K)
    if nt_mm_scenario(a, b, c, M, N, K):
        return general_mm_nt(a, b, c, M, N, K)
    return general_mm(a, b, c, M, N, K)


def mm_out(a, b, *, out):
    """In-place output `mm_out(a, b, out=c)` invoked by TorchInductor `extern_kernels.mm` (`168` GEMMs/step)."""
    M, K = a.shape
    K_b, N = b.shape
    assert K == K_b, "incompatible dimensions"
    c = out
    # Primary TorchInductor `extern_kernels.mm` fast path: bypasses scenario helpers via `_MONOMORPHIC_NT_CACHE`.
    if (
        a.dtype is torch.bfloat16
        and b.dtype is torch.bfloat16
        and c.dtype is torch.bfloat16
        and K >= 64
        and (K & 63) == 0
        and N >= 64
        and (N & 7) == 0
        and M > 0
        and a.stride(1) == 1
        and a.stride(0) == K
        and b.stride(0) == 1
        and b.stride(1) == K
        and c.stride(1) == 1
        and c.stride(0) == N
        and M * K < 2147483648
        and K * N < 2147483648
        and M * N < 2147483648
    ):
        key = (M, N, K)
        launcher = _MONOMORPHIC_NT_CACHE.get(key)
        if launcher is None:
            launcher = _compile_monomorphic_nt_launcher(M, N, K)
            _MONOMORPHIC_NT_CACHE[key] = launcher
        return launcher(a, b, c)
    # handle non-contiguous inputs if necessary
    if a.stride(1) > 1 and a.stride(0) > 1:
        a = a.contiguous()
    if b.stride(0) > 1 and b.stride(1) > 1:
        b = b.contiguous()
    if N == 1:
        if _gemv_k_parallel_scenario(M, K):
            return gemv_mm_k_parallel(a, b, c, M, K)
        return gemv_mm(a, b, c, M, K)
    if (
        a.dtype == torch.bfloat16
        and b.dtype == torch.bfloat16
        and c.dtype == torch.bfloat16
        and K >= 64
        and (K % 64 == 0)
        and N >= 64
        and (N % 8 == 0)
        and nt_mm_scenario(a, b, c, M, N, K)
    ):
        return _launch_fast_mm_nt(a, b, c, M, N, K)
    if splitk_mm_scenario(M, N, K):
        c.zero_()
        return splitk_mm(a, b, c, M, N, K)
    if nn_mm_scenario(a, b, c, M, N, K):
        return general_mm_nn(a, b, c, M, N, K)
    if nt_mm_scenario(a, b, c, M, N, K):
        return general_mm_nt(a, b, c, M, N, K)
    return general_mm(a, b, c, M, N, K)
