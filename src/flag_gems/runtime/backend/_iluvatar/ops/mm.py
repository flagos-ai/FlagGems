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
import math
import os

import torch
import triton
import triton.language as tl
from triton.ops.matmul_perf_model import early_config_prune, estimate_matmul_time

from flag_gems import runtime
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry, libtuner
from flag_gems.utils import triton_lang_extension as tle

logger = logging.getLogger(__name__)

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
    raise AssertionError("unreachable")


def _to_tl_type(ty):
    return getattr(tl, str(ty).split(".")[-1])


def _mm_tune_m_bucket(m):
    """Bucket the GEMM M dimension for the libtuner config-cache key.

    Under FULL_DECODE_ONLY every mixed (chunked-prefill) step runs eagerly
    with the exact scheduled token count as M (1..max_num_batched_tokens), so
    an exact-M key starts a new autotune sweep for almost every new step
    size.  M only changes the number of row tiles, so a config tuned for the
    upper end of a bucket is reused for the whole bucket.

    Buckets: powers of two up to 16, then four buckets per octave rounded up
    (16, 20, 24, 28, 32, 40, ..., 1792, 2048, 2560, ...).  Each bucket value
    maps to itself, so tuning at the bucket value fills the cache row that
    the whole bucket uses (decode M=64 and full-budget M=2048 keep their
    exact-M configs).

    Only the config-cache key and the perf-model pruning see the bucket.  The
    launch grid uses the exact M, A rows are loaded with ``rm % M`` and C is
    always stored with the ``rm < M`` mask, so any config is correct for any
    M.  The autotune space keeps split_k == 1 (tune_configs.yaml), so the
    atomic_add path is not reachable.
    """
    m = int(m)
    if m <= 16:
        return m if m <= 1 else 1 << (m - 1).bit_length()
    step = 1 << ((m - 1).bit_length() - 3)
    return -(-m // step) * step


def _estimate_matmul_time_m_bucket(*args, **kwargs):
    # Rank candidates for the bucket, not for the first M that reached it, so
    # every M of a bucket benchmarks the same top_k configs.
    if "M" in kwargs:
        kwargs["M"] = _mm_tune_m_bucket(kwargs["M"])
    return estimate_matmul_time(*args, **kwargs)


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("mm"),
    key=["M", "N", "K"],
    strategy=[_mm_tune_m_bucket, "default", "default"],
    prune_configs_by={
        "early_config_prune": early_config_prune,
        "perf_model": _estimate_matmul_time_m_bucket,
        "top_k": 15,
    },
    warmup=5,
    rep=10,
)
@triton.heuristics(
    {
        "EVEN_K": lambda args: args["K"] % (args["BLOCK_K"] * args["SPLIT_K"]) == 0,
        "UPGRADE": lambda args: math.ceil(
            (args["M"] * args["N"]) / (args["BLOCK_M"] * args["BLOCK_N"])
        ).bit_length()
        > 31,
        "UPGRADE_A_OFFS": lambda args: math.ceil(args["M"] * args["K"]).bit_length()
        > 31,
        "UPGRADE_B_OFFS": lambda args: math.ceil(args["K"] * args["N"]).bit_length()
        > 31,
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
    acc_dtype: tl.constexpr,
    input_precision: tl.constexpr,
    fp8_fast_accum: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    SPLIT_K: tl.constexpr,
    EVEN_K: tl.constexpr,
    AB_DTYPE: tl.constexpr,
    UPGRADE: tl.constexpr,
    UPGRADE_A_OFFS: tl.constexpr,
    UPGRADE_B_OFFS: tl.constexpr,
    UPGRADE_C_OFFS: tl.constexpr,
):
    # matrix multiplication
    if UPGRADE:
        pid = tle.program_id(0)
        pid_z = tle.program_id(1)
    else:
        pid = tl.program_id(0)
        pid_z = tl.program_id(1)
    # grid_m = tl.cdiv(M, BLOCK_M)
    grid_n = tl.cdiv(N, BLOCK_N)
    # # re-order program ID for better L2 performance
    # width = GROUP_M * grid_n
    # group_id = pid // width
    # group_size = min(grid_m - group_id * GROUP_M, GROUP_M)
    # pid_m = group_id * GROUP_M + (pid % group_size)
    # pid_n = (pid % width) // (group_size)
    pid_m = pid // grid_n
    pid_n = pid % grid_n
    # do matrix multiplication
    if UPGRADE_A_OFFS:
        rm = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
        ram = (tl.max_contiguous(tl.multiple_of(rm % M, BLOCK_M), BLOCK_M)).to(tl.int64)
    else:
        rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        ram = tl.max_contiguous(tl.multiple_of(rm % M, BLOCK_M), BLOCK_M)
    if UPGRADE_B_OFFS:
        rn = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
        rbn = (tl.max_contiguous(tl.multiple_of(rn % N, BLOCK_N), BLOCK_N)).to(tl.int64)
    else:
        rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        rbn = tl.max_contiguous(tl.multiple_of(rn % N, BLOCK_N), BLOCK_N)
    rk = pid_z * BLOCK_K + tl.arange(0, BLOCK_K)
    # pointers
    A = A + (ram[:, None] * stride_am + rk[None, :] * stride_ak)
    B = B + (rk[:, None] * stride_bk + rbn[None, :] * stride_bn)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=acc_dtype)
    if EVEN_K:
        for k in range(0, tl.cdiv(K, BLOCK_K * SPLIT_K)):
            a = tl.load(A)
            b = tl.load(B)
            if AB_DTYPE is not None:
                a = a.to(AB_DTYPE)
                b = b.to(AB_DTYPE)
            if fp8_fast_accum:
                acc = tl.dot(
                    a, b, acc, out_dtype=acc_dtype, input_precision=input_precision
                )
            else:
                acc += tl.dot(
                    a, b, out_dtype=acc_dtype, input_precision=input_precision
                )
            A += BLOCK_K * SPLIT_K * stride_ak
            B += BLOCK_K * SPLIT_K * stride_bk
    else:
        loop_num = tl.cdiv(K, BLOCK_K * SPLIT_K) - 1
        for k in range(0, loop_num):
            a = tl.load(A)
            b = tl.load(B)
            if AB_DTYPE is not None:
                a = a.to(AB_DTYPE)
                b = b.to(AB_DTYPE)
            if fp8_fast_accum:
                acc = tl.dot(
                    a, b, acc, out_dtype=acc_dtype, input_precision=input_precision
                )
            else:
                acc += tl.dot(
                    a, b, out_dtype=acc_dtype, input_precision=input_precision
                )
            A += BLOCK_K * SPLIT_K * stride_ak
            B += BLOCK_K * SPLIT_K * stride_bk

        _0 = tl.zeros((1, 1), dtype=C.dtype.element_ty)
        k_remaining = K - loop_num * (BLOCK_K * SPLIT_K)
        a = tl.load(A, mask=rk[None, :] < k_remaining, other=_0)
        b = tl.load(B, mask=rk[:, None] < k_remaining, other=_0)
        if fp8_fast_accum:
            acc = tl.dot(
                a, b, acc, out_dtype=acc_dtype, input_precision=input_precision
            )
        else:
            acc += tl.dot(a, b, out_dtype=acc_dtype, input_precision=input_precision)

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
    mask = (rm < M)[:, None] & (rn < N)[None, :]
    # handles write-back with reduction-splitting
    if SPLIT_K == 1:
        tl.store(C, acc, mask=mask)
    else:
        tl.atomic_add(C, acc, mask=mask)


@triton.jit
def _mm_pinned_tile_ids(
    pid, grid_m, grid_n, GROUP_M: tl.constexpr, SWIZZLE: tl.constexpr
):
    """Map the 1-D program id to (pid_m, pid_n).

    SWIZZLE 0: row-major, the order of mm_kernel (pid_m = pid // grid_n).
    SWIZZLE 1: GROUP_M grouped order (GROUP_M consecutive M tiles share the
               same B columns while they are L2 resident).
    SWIZZLE 2: column-major (pid_n = pid // grid_m): consecutive CTAs walk M
               and share one B tile.
    """
    if SWIZZLE == 1:
        num_pid_in_group = GROUP_M * grid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_M
        group_size_m = tl.minimum(grid_m - first_pid_m, GROUP_M)
        pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
        pid_n = (pid % num_pid_in_group) // group_size_m
    elif SWIZZLE == 2:
        pid_m = pid % grid_m
        pid_n = pid // grid_m
    else:
        pid_m = pid // grid_n
        pid_n = pid % grid_n
    return pid_m, pid_n


@libentry()
@triton.jit
def mm_kernel_pinned(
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
    ACC_DTYPE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    SWIZZLE: tl.constexpr,
    EVEN_K: tl.constexpr,
    I64_OFFS: tl.constexpr,
):
    """mm_kernel's body (SPLIT_K == 1) with a selectable program-id order.

    Launched only with a config from the ``mm_pinned`` table, never
    autotuned.  As in mm_kernel, A rows and B columns are wrapped with
    ``% M`` / ``% N`` so the K loop needs no row/column mask, and C is stored
    under ``(rm < M) & (rn < N)``: a config is correct for every M, which is
    what makes one config per M bucket legal.
    """
    pid = tl.program_id(0)
    grid_m = tl.cdiv(M, BLOCK_M)
    grid_n = tl.cdiv(N, BLOCK_N)
    pid_m, pid_n = _mm_pinned_tile_ids(pid, grid_m, grid_n, GROUP_M, SWIZZLE)

    if I64_OFFS:
        rm = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
        rn = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
    else:
        rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    ram = tl.max_contiguous(tl.multiple_of(rm % M, BLOCK_M), BLOCK_M)
    rbn = tl.max_contiguous(tl.multiple_of(rn % N, BLOCK_N), BLOCK_N)
    rk = tl.arange(0, BLOCK_K)

    Ap = A + (ram[:, None] * stride_am + rk[None, :] * stride_ak)
    Bp = B + (rk[:, None] * stride_bk + rbn[None, :] * stride_bn)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=ACC_DTYPE)

    if EVEN_K:
        for _ in range(0, tl.cdiv(K, BLOCK_K)):
            a = tl.load(Ap)
            b = tl.load(Bp)
            acc = tl.dot(a, b, acc, out_dtype=ACC_DTYPE)
            Ap += BLOCK_K * stride_ak
            Bp += BLOCK_K * stride_bk
    else:
        loop_num = tl.cdiv(K, BLOCK_K) - 1
        for _ in range(0, loop_num):
            a = tl.load(Ap)
            b = tl.load(Bp)
            acc = tl.dot(a, b, acc, out_dtype=ACC_DTYPE)
            Ap += BLOCK_K * stride_ak
            Bp += BLOCK_K * stride_bk
        _0 = tl.zeros((1, 1), dtype=C.dtype.element_ty)
        k_remaining = K - loop_num * BLOCK_K
        a = tl.load(Ap, mask=rk[None, :] < k_remaining, other=_0)
        b = tl.load(Bp, mask=rk[:, None] < k_remaining, other=_0)
        acc = tl.dot(a, b, acc, out_dtype=ACC_DTYPE)

    acc = acc.to(C.dtype.element_ty)
    Cp = C + (rm[:, None] * stride_cm + rn[None, :] * stride_cn)
    mask = (rm < M)[:, None] & (rn < N)[None, :]
    tl.store(Cp, acc, mask=mask)


_MM_PINNED_TILE_KEYS = ("BLOCK_M", "BLOCK_N", "BLOCK_K", "GROUP_M", "SWIZZLE")


def _load_mm_pinned_table():
    """Read the ``mm_pinned`` entries of tune_configs.yaml.

    Each entry pins one config of mm_kernel_pinned for one (N, K, M bucket),
    where the bucket is ``_mm_tune_m_bucket(M)``.  The table only holds the
    buckets that were measured on BI-V150 to beat the autotuned mm_kernel;
    every other (N, K, M) keeps the libtuner path.  Setting
    FLAGGEMS_ILUVATAR_MM_PINNED=0 disables the table.
    """
    if os.environ.get("FLAGGEMS_ILUVATAR_MM_PINNED", "1") == "0":
        return {}
    table = {}
    launch_of_tile = {}
    for cfg in runtime.get_tuned_config("mm_pinned"):
        meta = dict(cfg.kwargs)
        try:
            key = (int(meta.pop("N")), int(meta.pop("K")), int(meta.pop("M_BUCKET")))
            meta.setdefault("GROUP_M", 8)
            meta.setdefault("SWIZZLE", 0)
            meta = {k: int(meta[k]) for k in _MM_PINNED_TILE_KEYS}
        except (KeyError, TypeError, ValueError):
            logger.warning("GEMS_ILUVATAR MM: ignoring malformed mm_pinned %s", cfg)
            continue
        launch = (int(cfg.num_warps), int(cfg.num_stages))
        tile = tuple(meta[k] for k in _MM_PINNED_TILE_KEYS)
        # libentry caches compiled kernels by constexpr values only, so one
        # tile must always launch with the same num_warps / num_stages.
        if (
            key[2] != _mm_tune_m_bucket(key[2])
            or key in table
            or launch_of_tile.setdefault(tile, launch) != launch
        ):
            logger.warning("GEMS_ILUVATAR MM: ignoring conflicting mm_pinned %s", cfg)
            continue
        table[key] = (meta, launch[0], launch[1])
    return table


_MM_PINNED = _load_mm_pinned_table()


def _mm_pinned_lookup(a, b, c, M, N, K):
    """Pinned config for this call, or None to keep the autotuned mm_kernel.

    Only the measured case is pinned: bf16, A and C row-major, B K-contiguous
    (B is the transposed weight view that F.linear passes, stride (1, K)).
    """
    if not _MM_PINNED:
        return None
    if not (a.dtype == b.dtype == c.dtype == torch.bfloat16):
        return None
    if a.stride(1) != 1 or b.stride(0) != 1 or c.stride(1) != 1:
        return None
    return _MM_PINNED.get((N, K, _mm_tune_m_bucket(M)))


def _launch_mm_pinned(a, b, c, M, N, K, pin):
    meta, num_warps, num_stages = pin
    grid = (triton.cdiv(M, meta["BLOCK_M"]) * triton.cdiv(N, meta["BLOCK_N"]),)
    with torch_device_fn.device(a.device):
        mm_kernel_pinned[grid](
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
            ACC_DTYPE=tl.float32,
            EVEN_K=K % meta["BLOCK_K"] == 0,
            I64_OFFS=max(M * K, K * N, M * N).bit_length() > 31,
            num_warps=num_warps,
            num_stages=num_stages,
            **meta,
        )
    return c


def _launch_mm(a, b, c, M, N, K):
    """Launch Triton matmul _kernel; c must be pre-allocated."""
    pin = _mm_pinned_lookup(a, b, c, M, N, K)
    if pin is not None:
        return _launch_mm_pinned(a, b, c, M, N, K, pin)
    ab_dtype = get_higher_dtype(a.dtype, b.dtype)
    acc_dtype_tl = tl.float32
    ab_dtype_tl = _to_tl_type(ab_dtype)

    grid = lambda META: (
        triton.cdiv(M, META["BLOCK_M"]) * triton.cdiv(N, META["BLOCK_N"]),
        META["SPLIT_K"],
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
            acc_dtype=acc_dtype_tl,
            input_precision=None,
            fp8_fast_accum=True,
            GROUP_M=8,
            AB_DTYPE=ab_dtype_tl,
        )
    return c


def mm(a, b):
    logger.debug("GEMS_ILUVATAR MM")
    device = a.device
    if a.stride(0) > 1 and a.stride(1) > 1:
        a = a.contiguous()
    if b.stride(0) > 1 and b.stride(1) > 1:
        b = b.contiguous()
    assert a.shape[1] == b.shape[0], "incompatible dimensions"
    M, K = a.shape
    _, N = b.shape
    c_dtype = get_higher_dtype(a.dtype, b.dtype)
    c = torch.empty((M, N), device=device, dtype=c_dtype)
    return _launch_mm(a, b, c, M, N, K)


def mm_out(a, b, *, out):
    logger.debug("GEMS_ILUVATAR MM_OUT")
    if a.stride(0) > 1 and a.stride(1) > 1:
        a = a.contiguous()
    if b.stride(0) > 1 and b.stride(1) > 1:
        b = b.contiguous()
    assert a.shape[1] == b.shape[0], "incompatible dimensions"
    M, K = a.shape
    _, N = b.shape
    return _launch_mm(a, b, out, M, N, K)
