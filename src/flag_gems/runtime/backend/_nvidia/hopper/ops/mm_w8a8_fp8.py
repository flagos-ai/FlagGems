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

from collections import OrderedDict
from functools import lru_cache

import torch
import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor

from flag_gems.runtime import torch_device_fn
from flag_gems.utils.triton_version_utils import has_triton_tle

_FP8_DTYPES = (torch.float8_e4m3fn, torch.float8_e5m2)
_SUPPORTED_OUT_DTYPES = (
    torch.float8_e4m3fn,
    torch.float8_e5m2,
    torch.float16,
    torch.bfloat16,
    torch.float32,
)
_ALLOCATOR_READY = False
_COMPILED_CACHE = OrderedDict()
_COMPILED_CACHE_LIMIT = 512
_SCRATCH_CACHE = OrderedDict()
_SCRATCH_CACHE_LIMIT = 16
_MAX_SCRATCH_ELEMS = 16 * 1024 * 1024  # 64 MiB FP32 upper bound
_PAD_SCRATCH_CACHE = OrderedDict()
_PAD_SCRATCH_CACHE_LIMIT = 16
_MAX_PAD_SCRATCH_BYTES = 4 * 1024 * 1024  # 4 MiB uint8 upper bound

if has_triton_tle(3, 6, 0):
    try:
        import triton.experimental.tle.language as tle

        _ = (
            tle.gpu.READY,
            tle.gpu.alloc,
            tle.gpu.alloc_barriers,
            tle.gpu.barrier_arrive,
            tle.gpu.barrier_wait,
            tle.gpu.copy,
            tle.gpu.smem,
            tle.gpu.warp_specialize,
            tle.gpu.wgmma,
            tle.gpu.wgmma_wait,
        )
        HAS_TLE_W8A8_FP8_MM = True
    except (ImportError, AttributeError):
        tle = None
        HAS_TLE_W8A8_FP8_MM = False
else:
    tle = None
    HAS_TLE_W8A8_FP8_MM = False


@lru_cache(maxsize=16)
def _get_num_sms(device: torch.device) -> int:
    return torch.cuda.get_device_properties(device).multi_processor_count


def _ensure_tma_allocator() -> None:
    global _ALLOCATOR_READY
    if _ALLOCATOR_READY:
        return

    def alloc_fn(size: int, align: int, stream):
        _ = align
        _ = stream
        return torch.empty(size, dtype=torch.int8, device=torch.cuda.current_device())

    triton.set_allocator(alloc_fn)
    _ALLOCATOR_READY = True


def _get_zeroed_scratch(device: torch.device, needed_elems: int) -> torch.Tensor:
    """Return a stream-scoped FP32 scratch buffer guaranteed to be zeroed.

    Every Split-K epilogue resets every touched element back to 0.0 on the same
    stream, so repeat launches and CUDA Graph replays see a clean zero buffer
    without per-call memset overhead.
    """
    stream_id = torch._C._cuda_getCurrentRawStream(device.index)
    key = (device.index, stream_id)
    buf = _SCRATCH_CACHE.get(key)
    if buf is not None and buf.numel() >= needed_elems:
        _SCRATCH_CACHE.move_to_end(key)
        return buf
    alloc_elems = max(needed_elems, 4 * 1024 * 1024)
    buf = torch.zeros((alloc_elems,), device=device, dtype=torch.float32)
    _SCRATCH_CACHE[key] = buf
    if len(_SCRATCH_CACHE) > _SCRATCH_CACHE_LIMIT:
        _SCRATCH_CACHE.popitem(last=False)
    return buf


def _get_pad_scratch(device: torch.device, needed_bytes: int) -> torch.Tensor:
    """Return a stream-scoped uint8 scratch buffer for unaligned-K TMA padding."""
    stream_id = torch._C._cuda_getCurrentRawStream(device.index)
    key = (device.index, stream_id)
    buf = _PAD_SCRATCH_CACHE.get(key)
    if buf is not None and buf.numel() >= needed_bytes:
        _PAD_SCRATCH_CACHE.move_to_end(key)
        return buf
    alloc_bytes = max(needed_bytes, 1024 * 1024)
    buf = torch.empty((alloc_bytes,), device=device, dtype=torch.uint8)
    _PAD_SCRATCH_CACHE[key] = buf
    if len(_PAD_SCRATCH_CACHE) > _PAD_SCRATCH_CACHE_LIMIT:
        _PAD_SCRATCH_CACHE.popitem(last=False)
    return buf


def _launch_compiled(key, jit_fn, grid, args, num_warps: int, num_stages: int) -> None:
    compiled = _COMPILED_CACHE.get(key)
    if compiled is not None:
        compiled[grid](*args)
        return
    compiled = jit_fn[grid](*args, num_warps=num_warps, num_stages=num_stages)
    if len(_COMPILED_CACHE) >= _COMPILED_CACHE_LIMIT:
        _COMPILED_CACHE.popitem(last=False)
    _COMPILED_CACHE[key] = compiled


# ---------------------------------------------------------------------------
# 1. Skinny-M GEMV kernel (M <= 4, N >= 16, row-major A, col-major B)
# ---------------------------------------------------------------------------
@triton.jit
def _mm_w8a8_fp8_skinny_m_kernel(
    A,
    B,
    C,
    SA,
    SB,
    M,
    N,
    K: tl.constexpr,
    stride_am,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    AS: tl.constexpr,
    BS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pn = tl.program_id(0)
    pm = tl.program_id(1)
    rn = pn * BLOCK_N + tl.arange(0, BLOCK_N)
    rk = tl.arange(0, BLOCK_K)
    n_mask = rn < N
    acc = tl.zeros((BLOCK_N, BLOCK_K), tl.float32)
    for k0 in range(0, K, BLOCK_K):
        kk = k0 + rk
        km = kk < K
        a = tl.load(A + pm.to(tl.int64) * stride_am + kk, mask=km, other=0.0).to(
            tl.float32
        )
        b = tl.load(
            B + rn.to(tl.int64)[:, None] * stride_bn + kk[None, :] * stride_bk,
            mask=n_mask[:, None] & km[None, :],
            other=0.0,
        ).to(tl.float32)
        acc = tl.fma(a[None, :], b, acc)
    val = tl.sum(acc, axis=1)
    sa = tl.load(SA + pm * AS) if AS != 0 else tl.load(SA)
    sb = tl.load(SB + rn * BS, mask=n_mask, other=0.0) if BS != 0 else tl.load(SB)
    out_val = val * sa * sb
    tl.store(
        C + pm.to(tl.int64) * stride_cm + rn * stride_cn,
        out_val.to(C.dtype.element_ty),
        mask=n_mask,
    )


# ---------------------------------------------------------------------------
# 2. Narrow-N GEMV kernels (N <= 4, row-major A, col-major B)
# ---------------------------------------------------------------------------
@triton.jit
def _mm_w8a8_fp8_narrow_n_1k_kernel(
    A,
    B,
    C,
    SA,
    SB,
    K: tl.constexpr,
    stride_am,
    stride_bn,
    stride_cm,
    stride_cn,
    AS: tl.constexpr,
    BS: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # 1 CTA per (m, n) output element for small M <= 64, N <= 4.
    # Single-launch FP32 vector reduction avoids Split-K atomics and epilogue overhead.
    pm = tl.program_id(0)
    pn = tl.program_id(1)
    rk = tl.arange(0, BLOCK_K)
    a_base = A + pm.to(tl.int64) * stride_am
    b_base = B + pn.to(tl.int64) * stride_bn
    acc = tl.zeros((BLOCK_K,), tl.float32)
    for k0 in range(0, K, BLOCK_K):
        kk = k0 + rk
        km = kk < K
        a = tl.load(a_base + kk, mask=km, other=0.0).to(tl.float32)
        b = tl.load(b_base + kk, mask=km, other=0.0).to(tl.float32)
        acc = tl.fma(a, b, acc)
    sa = tl.load(SA + pm * AS) if AS != 0 else tl.load(SA)
    sb = tl.load(SB + pn * BS) if BS != 0 else tl.load(SB)
    val = tl.sum(acc, axis=0) * sa * sb
    tl.store(
        C + pm.to(tl.int64) * stride_cm + pn * stride_cn,
        val.to(C.dtype.element_ty),
    )


@triton.jit
def _mm_w8a8_fp8_narrow_n_kernel(
    A,
    B,
    C,
    SA,
    SB,
    M,
    N: tl.constexpr,
    N_PAD: tl.constexpr,
    K: tl.constexpr,
    stride_am,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    AS: tl.constexpr,
    BS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = rm < M
    rk = tl.arange(0, BLOCK_K)

    if N == 1:
        acc = tl.zeros((BLOCK_M,), tl.float32)
        for k0 in range(0, K, BLOCK_K):
            kk = k0 + rk
            km = kk < K
            a = tl.load(
                A + rm.to(tl.int64)[:, None] * stride_am + kk[None, :],
                mask=m_mask[:, None] & km[None, :],
                other=0.0,
            ).to(tl.float32)
            b = tl.load(B + kk * stride_bk, mask=km, other=0.0).to(tl.float32)
            acc += tl.sum(a * b[None, :], axis=1)
        sa = tl.load(SA + rm * AS, mask=m_mask, other=0.0) if AS != 0 else tl.load(SA)
        sb = tl.load(SB)
        tl.store(
            C + rm.to(tl.int64) * stride_cm,
            (acc * sa * sb).to(C.dtype.element_ty),
            mask=m_mask,
        )
    else:
        rn = tl.arange(0, N_PAD)
        n_mask = rn < N
        acc = tl.zeros((BLOCK_M, N_PAD), tl.float32)
        for k0 in range(0, K, BLOCK_K):
            kk = k0 + rk
            km = kk < K
            a = tl.load(
                A + rm.to(tl.int64)[:, None] * stride_am + kk[None, :],
                mask=m_mask[:, None] & km[None, :],
                other=0.0,
            ).to(tl.float32)
            for j in tl.static_range(N_PAD):
                if j < N:
                    bj = tl.load(
                        B + kk * stride_bk + j * stride_bn, mask=km, other=0.0
                    ).to(tl.float32)
                    pj = tl.sum(a * bj[None, :], axis=1)
                    acc = tl.where(rn[None, :] == j, acc + pj[:, None], acc)
        sa = tl.load(SA + rm * AS, mask=m_mask, other=0.0) if AS != 0 else tl.load(SA)
        sb = tl.load(SB + rn * BS, mask=n_mask, other=0.0) if BS != 0 else tl.load(SB)
        val = acc * (sa[:, None] if AS != 0 else sa) * (sb[None, :] if BS != 0 else sb)
        tl.store(
            C + rm.to(tl.int64)[:, None] * stride_cm + rn[None, :] * stride_cn,
            val.to(C.dtype.element_ty),
            mask=m_mask[:, None] & n_mask[None, :],
        )


# ---------------------------------------------------------------------------
# 3. 2-Consumer Cooperative TLE Warp-Specialized TMA GEMM (large GEMMs)
# ---------------------------------------------------------------------------
if HAS_TLE_W8A8_FP8_MM:

    @triton.jit
    def _tle_ws_load_partition(
        A_desc,
        B_desc,
        a_smem,
        b_smem,
        empty,
        full_a,
        full_b,
        M,
        N,
        K: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        GROUP_M: tl.constexpr,
        STAGES: tl.constexpr,
        NUM_SMS: tl.constexpr,
    ):
        grid_m = tl.cdiv(M, BLOCK_M)
        grid_n = tl.cdiv(N, BLOCK_N)
        total = grid_m * grid_n
        num_k: tl.constexpr = (K + BLOCK_K - 1) // BLOCK_K
        ctr = 0
        for pid in range(tl.program_id(0), total, NUM_SMS):
            width = GROUP_M * grid_n
            gid = pid // width
            gs = tl.minimum(grid_m - gid * GROUP_M, GROUP_M)
            pm = gid * GROUP_M + pid % gs
            pn = (pid % width) // gs
            m0 = pm * BLOCK_M
            n0 = pn * BLOCK_N
            for kk in range(0, num_k):
                idx = ctr % STAGES
                ph = ctr // STAGES
                k0 = kk * BLOCK_K
                tle.gpu.barrier_wait(empty[idx], phaseIdx=ph)
                tle.gpu.copy(
                    A_desc,
                    a_smem.slot(idx),
                    [BLOCK_M, BLOCK_K],
                    [m0, k0],
                    barrier=full_a[idx],
                )
                tle.gpu.copy(
                    B_desc,
                    b_smem.slot(idx),
                    [BLOCK_N, BLOCK_K],
                    [n0, k0],
                    barrier=full_b[idx],
                )
                ctr += 1

    @triton.jit
    def _tle_ws_compute_partition(
        a_smem,
        b_smem,
        empty,
        full_a,
        full_b,
        C_desc,
        C_ptr,
        SA,
        SB,
        M,
        N,
        stride_cm,
        stride_cn,
        K: tl.constexpr,
        AS: tl.constexpr,
        BS: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        GROUP_M: tl.constexpr,
        STAGES: tl.constexpr,
        NUM_SMS: tl.constexpr,
        IMPR_ACC: tl.constexpr,
        TMA_CSTORE: tl.constexpr,
        WG: tl.constexpr,
    ):
        grid_m = tl.cdiv(M, BLOCK_M)
        grid_n = tl.cdiv(N, BLOCK_N)
        total = grid_m * grid_n
        num_k: tl.constexpr = (K + BLOCK_K - 1) // BLOCK_K
        SUB_M: tl.constexpr = BLOCK_M // 2
        ctr = 0
        if AS == 0 and BS == 0:
            s_scalar = tl.load(SA) * tl.load(SB)
        for pid in range(tl.program_id(0), total, NUM_SMS):
            width = GROUP_M * grid_n
            gid = pid // width
            gs = tl.minimum(grid_m - gid * GROUP_M, GROUP_M)
            pm = gid * GROUP_M + pid % gs
            pn = (pid % width) // gs
            m0 = pm * BLOCK_M + WG * SUB_M
            n0 = pn * BLOCK_N
            acc = tl.zeros((SUB_M, BLOCK_N), tl.float32)
            for kk in range(0, num_k):
                idx = ctr % STAGES
                ph = ctr // STAGES
                tle.gpu.barrier_wait(full_a[idx], phaseIdx=ph)
                tle.gpu.barrier_wait(full_b[idx], phaseIdx=ph)
                a_sub = a_smem.slot(idx).subslice(WG * SUB_M, SUB_M, 0)
                b_slot = b_smem.slot(idx)
                if IMPR_ACC == -1:
                    acc = tle.gpu.wgmma(a_sub, b_slot, acc, trans_b=True)
                else:
                    acc = tle.gpu.wgmma(
                        a_sub,
                        b_slot,
                        acc,
                        trans_b=True,
                        max_num_imprecise_acc=IMPR_ACC,
                    )
                acc = tle.gpu.wgmma_wait(0, acc)
                tle.gpu.barrier_arrive(empty[idx], phaseIdx=ph)
                ctr += 1
            rm = m0 + tl.arange(0, SUB_M)
            rn = n0 + tl.arange(0, BLOCK_N)
            if AS == 0 and BS == 0:
                val = acc * s_scalar
            else:
                sa = (
                    tl.load(SA + rm * AS, mask=rm < M, other=0.0)
                    if AS != 0
                    else tl.load(SA)
                )
                sb = (
                    tl.load(SB + rn * BS, mask=rn < N, other=0.0)
                    if BS != 0
                    else tl.load(SB)
                )
                val = (
                    acc
                    * (sa[:, None] if AS != 0 else sa)
                    * (sb[None, :] if BS != 0 else sb)
                )
            if TMA_CSTORE:
                C_desc.store([m0, n0], val.to(C_desc.dtype))
            else:
                mask = (rm[:, None] < M) & (rn[None, :] < N)
                tl.store(
                    C_ptr
                    + rm.to(tl.int64)[:, None] * stride_cm
                    + rn[None, :] * stride_cn,
                    val.to(C_ptr.dtype.element_ty),
                    mask=mask,
                )

    @triton.jit
    def _mm_w8a8_fp8_tle_ws_kernel(
        A_desc,
        B_desc,
        C_desc,
        C_ptr,
        SA,
        SB,
        M,
        N,
        stride_cm,
        stride_cn,
        K: tl.constexpr,
        AS: tl.constexpr,
        BS: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        GROUP_M: tl.constexpr,
        STAGES: tl.constexpr,
        NUM_SMS: tl.constexpr,
        IMPR_ACC: tl.constexpr,
        TMA_CSTORE: tl.constexpr,
    ):
        # STAGES=4 + direct tl.store (192 KiB SMEM) maximizes K-loop throughput
        # for K >= 1536; STAGES=2 + TMA C.store (160 KiB SMEM) accelerates
        # epilogue-heavy short-K wide-C shapes (K <= 1024).
        a_smem = tle.gpu.alloc(
            [STAGES, BLOCK_M, BLOCK_K],
            dtype=A_desc.dtype,
            layout=None,
            scope=tle.gpu.smem,
        )
        b_smem = tle.gpu.alloc(
            [STAGES, BLOCK_N, BLOCK_K],
            dtype=B_desc.dtype,
            layout=None,
            scope=tle.gpu.smem,
        )
        empty = tle.gpu.alloc_barriers(
            num_barriers=STAGES, arrive_count=2, init=tle.gpu.READY
        )
        full_a = tle.gpu.alloc_barriers(
            num_barriers=STAGES, arrive_count=1, expect_bytes=BLOCK_M * BLOCK_K
        )
        full_b = tle.gpu.alloc_barriers(
            num_barriers=STAGES, arrive_count=1, expect_bytes=BLOCK_N * BLOCK_K
        )
        tle.gpu.warp_specialize(
            [
                (
                    _tle_ws_load_partition,
                    (
                        A_desc,
                        B_desc,
                        a_smem,
                        b_smem,
                        empty,
                        full_a,
                        full_b,
                        M,
                        N,
                        K,
                        BLOCK_M,
                        BLOCK_N,
                        BLOCK_K,
                        GROUP_M,
                        STAGES,
                        NUM_SMS,
                    ),
                ),
                (
                    _tle_ws_compute_partition,
                    (
                        a_smem,
                        b_smem,
                        empty,
                        full_a,
                        full_b,
                        C_desc,
                        C_ptr,
                        SA,
                        SB,
                        M,
                        N,
                        stride_cm,
                        stride_cn,
                        K,
                        AS,
                        BS,
                        BLOCK_M,
                        BLOCK_N,
                        BLOCK_K,
                        GROUP_M,
                        STAGES,
                        NUM_SMS,
                        IMPR_ACC,
                        TMA_CSTORE,
                        0,
                    ),
                ),
                (
                    _tle_ws_compute_partition,
                    (
                        a_smem,
                        b_smem,
                        empty,
                        full_a,
                        full_b,
                        C_desc,
                        C_ptr,
                        SA,
                        SB,
                        M,
                        N,
                        stride_cm,
                        stride_cn,
                        K,
                        AS,
                        BS,
                        BLOCK_M,
                        BLOCK_N,
                        BLOCK_K,
                        GROUP_M,
                        STAGES,
                        NUM_SMS,
                        IMPR_ACC,
                        TMA_CSTORE,
                        1,
                    ),
                ),
            ],
            [4, 4],
            [232, 232],
        )


# ---------------------------------------------------------------------------
# 4. Standard Triton TMA WGMMA kernel (SPLIT_K=1, direct tl.store or TMA C)
# ---------------------------------------------------------------------------
@triton.jit
def _mm_w8a8_fp8_tma_kernel(
    A_desc,
    B_desc,
    C_desc,
    C_ptr,
    SA,
    SB,
    M,
    N,
    stride_cm,
    stride_cn,
    K: tl.constexpr,
    AS: tl.constexpr,
    BS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    SWAP_AB: tl.constexpr,
    IMPR_ACC: tl.constexpr,
    TMA_CSTORE: tl.constexpr,
):
    pid = tl.program_id(0)
    grid_m = tl.cdiv(M, BLOCK_M)
    grid_n = tl.cdiv(N, BLOCK_N)
    if GROUP_M > 1:
        width = GROUP_M * grid_n
        gid = pid // width
        gs = tl.minimum(grid_m - gid * GROUP_M, GROUP_M)
        pm = gid * GROUP_M + pid % gs
        pn = (pid % width) // gs
    else:
        pm = pid // grid_n
        pn = pid % grid_n
    m0 = pm * BLOCK_M
    n0 = pn * BLOCK_N
    num_k: tl.constexpr = (K + BLOCK_K - 1) // BLOCK_K

    if SWAP_AB:
        acc = tl.zeros((BLOCK_N, BLOCK_M), tl.float32)
    else:
        acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)

    for kk in range(0, num_k):
        a = A_desc.load([m0, kk * BLOCK_K])
        b = B_desc.load([n0, kk * BLOCK_K])
        if SWAP_AB:
            if IMPR_ACC == -1:
                acc = tl.dot(b, a.T, acc=acc)
            else:
                acc = tl.dot(b, a.T, acc=acc, max_num_imprecise_acc=IMPR_ACC)
        else:
            if IMPR_ACC == -1:
                acc = tl.dot(a, b.T, acc=acc)
            else:
                acc = tl.dot(a, b.T, acc=acc, max_num_imprecise_acc=IMPR_ACC)

    out_acc = tl.trans(acc) if SWAP_AB else acc
    rm = m0 + tl.arange(0, BLOCK_M)
    rn = n0 + tl.arange(0, BLOCK_N)
    if AS == 0 and BS == 0:
        val = out_acc * (tl.load(SA) * tl.load(SB))
    else:
        sa = tl.load(SA + rm * AS, mask=rm < M, other=0.0) if AS != 0 else tl.load(SA)
        sb = tl.load(SB + rn * BS, mask=rn < N, other=0.0) if BS != 0 else tl.load(SB)
        val = (
            out_acc
            * (sa[:, None] if AS != 0 else sa)
            * (sb[None, :] if BS != 0 else sb)
        )
    if TMA_CSTORE:
        C_desc.store([m0, n0], val.to(C_desc.dtype))
    else:
        tl.store(
            C_ptr + rm.to(tl.int64)[:, None] * stride_cm + rn[None, :] * stride_cn,
            val.to(C_ptr.dtype.element_ty),
            mask=(rm[:, None] < M) & (rn[None, :] < N),
        )


# ---------------------------------------------------------------------------
# 5. L2-Atomic TMA Split-K WGMMA + Self-Zeroing Scale/Cast Epilogue
# ---------------------------------------------------------------------------
@triton.jit
def _mm_w8a8_fp8_tma_splitk_kernel(
    A_desc,
    B_desc,
    Partial,
    M,
    N,
    N_PAD: tl.constexpr,
    K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SPLIT_K: tl.constexpr,
    SWAP_AB: tl.constexpr,
    IMPR_ACC: tl.constexpr,
):
    pid_mn = tl.program_id(0)
    pid_k = tl.program_id(1)
    grid_n = tl.cdiv(N, BLOCK_N)
    pm = pid_mn // grid_n
    pn = pid_mn % grid_n
    m0 = pm * BLOCK_M
    n0 = pn * BLOCK_N

    total_kb: tl.constexpr = (K + BLOCK_K - 1) // BLOCK_K
    kb_per_split: tl.constexpr = (total_kb + SPLIT_K - 1) // SPLIT_K
    k_start = pid_k * kb_per_split
    k_end = tl.minimum(k_start + kb_per_split, total_kb)

    if SWAP_AB:
        acc = tl.zeros((BLOCK_N, BLOCK_M), tl.float32)
    else:
        acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)

    for kb in range(k_start, k_end):
        k0 = kb * BLOCK_K
        a = A_desc.load([m0, k0])
        b = B_desc.load([n0, k0])
        if SWAP_AB:
            if IMPR_ACC == -1:
                acc = tl.dot(b, a.T, acc=acc)
            else:
                acc = tl.dot(b, a.T, acc=acc, max_num_imprecise_acc=IMPR_ACC)
        else:
            if IMPR_ACC == -1:
                acc = tl.dot(a, b.T, acc=acc)
            else:
                acc = tl.dot(a, b.T, acc=acc, max_num_imprecise_acc=IMPR_ACC)

    out_acc = tl.trans(acc) if SWAP_AB else acc
    rm = m0 + tl.arange(0, BLOCK_M)
    rn = n0 + tl.arange(0, BLOCK_N)
    mask = (rm[:, None] < M) & (rn[None, :] < N)
    tl.atomic_add(
        Partial + rm.to(tl.int64)[:, None] * N_PAD + rn[None, :],
        out_acc,
        mask=mask,
        sem="relaxed",
    )


@triton.jit
def _mm_w8a8_fp8_epilogue_zero_kernel(
    Partial,
    C,
    SA,
    SB,
    M,
    N,
    N_PAD: tl.constexpr,
    stride_cm,
    stride_cn,
    AS: tl.constexpr,
    BS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pm = tl.program_id(0)
    pn = tl.program_id(1)
    rm = pm * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pn * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (rm[:, None] < M) & (rn[None, :] < N)
    p_ptrs = Partial + rm.to(tl.int64)[:, None] * N_PAD + rn[None, :]
    val = tl.load(p_ptrs, mask=mask, other=0.0)
    # Triton can assign distinct blocked layouts to the fp32 load (used in the
    # bf16/fp16 store) and the constant 0.0 store; synchronize the CTA so no
    # warp zeroes a slot before another warp finishes reading it.
    tl.debug_barrier()
    tl.store(p_ptrs, 0.0, mask=mask)
    if AS == 0 and BS == 0:
        out_val = val * (tl.load(SA) * tl.load(SB))
    else:
        sa = tl.load(SA + rm * AS, mask=rm < M, other=0.0) if AS != 0 else tl.load(SA)
        sb = tl.load(SB + rn * BS, mask=rn < N, other=0.0) if BS != 0 else tl.load(SB)
        out_val = (
            val * (sa[:, None] if AS != 0 else sa) * (sb[None, :] if BS != 0 else sb)
        )
    tl.store(
        C + rm.to(tl.int64)[:, None] * stride_cm + rn[None, :] * stride_cn,
        out_val.to(C.dtype.element_ty),
        mask=mask,
    )


# ---------------------------------------------------------------------------
# 6. General Load WGMMA kernel (arbitrary strides, unaligned K, tiny K < 32)
# ---------------------------------------------------------------------------
@triton.jit
def _mm_w8a8_fp8_load_kernel(
    A,
    B,
    C,
    Partial,
    SA,
    SB,
    M,
    N,
    N_PAD: tl.constexpr,
    K: tl.constexpr,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    AS: tl.constexpr,
    BS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SPLIT_K: tl.constexpr,
    IMPR_ACC: tl.constexpr,
):
    pid_mn = tl.program_id(0)
    pid_k = tl.program_id(1)
    grid_n = tl.cdiv(N, BLOCK_N)
    pm = pid_mn // grid_n
    pn = pid_mn % grid_n
    rm = pm * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pn * BLOCK_N + tl.arange(0, BLOCK_N)
    rk = tl.arange(0, BLOCK_K)
    m_ok = rm[:, None] < M
    n_ok = rn[None, :] < N

    total_kb: tl.constexpr = (K + BLOCK_K - 1) // BLOCK_K
    kb_per_split: tl.constexpr = (total_kb + SPLIT_K - 1) // SPLIT_K
    k_start = pid_k * kb_per_split
    k_end = tl.minimum(k_start + kb_per_split, total_kb)

    acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
    for kb in range(k_start, k_end):
        kk = kb * BLOCK_K + rk
        a = tl.load(
            A + rm.to(tl.int64)[:, None] * stride_am + kk[None, :] * stride_ak,
            mask=m_ok & (kk[None, :] < K),
            other=0.0,
        )
        b = tl.load(
            B + kk[:, None] * stride_bk + rn.to(tl.int64)[None, :] * stride_bn,
            mask=(kk[:, None] < K) & n_ok,
            other=0.0,
        )
        if IMPR_ACC == -1:
            acc = tl.dot(a, b, acc=acc)
        else:
            acc = tl.dot(a, b, acc=acc, max_num_imprecise_acc=IMPR_ACC)

    mask = m_ok & n_ok
    if SPLIT_K == 1:
        if AS == 0 and BS == 0:
            val = acc * (tl.load(SA) * tl.load(SB))
        else:
            sa = (
                tl.load(SA + rm * AS, mask=rm < M, other=0.0)
                if AS != 0
                else tl.load(SA)
            )
            sb = (
                tl.load(SB + rn * BS, mask=rn < N, other=0.0)
                if BS != 0
                else tl.load(SB)
            )
            val = (
                acc
                * (sa[:, None] if AS != 0 else sa)
                * (sb[None, :] if BS != 0 else sb)
            )
        tl.store(
            C + rm.to(tl.int64)[:, None] * stride_cm + rn[None, :] * stride_cn,
            val.to(C.dtype.element_ty),
            mask=mask,
        )
    else:
        tl.atomic_add(
            Partial + rm.to(tl.int64)[:, None] * N_PAD + rn[None, :],
            acc,
            mask=mask,
            sem="relaxed",
        )


@triton.jit
def _mm_w8a8_fp8_pad_ab_kernel(
    A_u8,
    BT_u8,
    A_pad_u8,
    B_pad_u8,
    M,
    K: tl.constexpr,
    K_PAD: tl.constexpr,
    stride_am,
    stride_bn,
    BLOCK_K: tl.constexpr,
):
    # Fused 1D row copy of raw FP8 bytes (0x00 == +0.0 for both e4m3fn and e5m2)
    # into 16B-aligned rows so unaligned-K inputs (e.g. K=2049) can run TMA.
    row = tl.program_id(0)
    kb = tl.program_id(1)
    kk = kb * BLOCK_K + tl.arange(0, BLOCK_K)
    km = kk < K
    kp = kk < K_PAD
    if row < M:
        val = tl.load(A_u8 + row.to(tl.int64) * stride_am + kk, mask=km, other=0)
        tl.store(A_pad_u8 + row.to(tl.int64) * K_PAD + kk, val, mask=kp)
    else:
        r = row - M
        val = tl.load(BT_u8 + r.to(tl.int64) * stride_bn + kk, mask=km, other=0)
        tl.store(B_pad_u8 + r.to(tl.int64) * K_PAD + kk, val, mask=kp)


@triton.jit
def _mm_w8a8_fp8_scaled_epilogue(
    Acc,
    Out,
    Bias,
    M: tl.constexpr,
    N: tl.constexpr,
    OM: tl.constexpr,
    ON: tl.constexpr,
    BIAS_STRIDE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    x = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    value = tl.load(Acc + x, x < M * N, 0.0)
    value += tl.load(Bias + (x % N) * BIAS_STRIDE, x < M * N, 0.0).to(tl.float32)
    tl.store(Out + (x // N) * OM + (x % N) * ON, value, x < M * N)


def _clamp_impr(impr_acc: int, bk: int) -> int:
    """Keep max_num_imprecise_acc strictly below BLOCK_K so Triton promotes."""
    if impr_acc <= 0:
        return impr_acc
    if bk <= 32:
        return 0
    return min(impr_acc, bk // 2)


def _select_tma_tile(
    m: int,
    n: int,
    k: int,
    high_prec_out: bool,
    impr_acc: int,
    num_sms: int,
    c: torch.Tensor,
):
    """Select (bm, bn, bk, num_warps, stages, swap_ab, group_m, use_cstore)."""
    if high_prec_out or impr_acc >= 0:
        if not high_prec_out and impr_acc > 0 and m <= 128 and n > num_sms * 128:
            return 128, 128, 256, 8, 3, 0, 1, False
        bm, bn = (128, 128) if (m >= 128 and n >= 128) else (64, 64)
        bk = 128 if k >= 128 else max(32, 1 << (k - 1).bit_length())
        num_warps = 8 if (bm == 128 and bn == 128) else 4
        stages = 3 if k >= 256 else 2
        return bm, bn, bk, num_warps, stages, 0, 8, False
    if m >= 1024 and n >= 1024:
        return 128, 256, 128, 8, 3, 0, 16, _tma_aligned(c)
    if m >= 1024 and n <= 128:
        bn = 64 if n <= 64 else 128
        bk = 256 if k >= 2048 else 128
        stages = 3 if bk == 256 else 4
        return 64, bn, bk, 4, stages, 0, 8, False
    if m <= 64 and n >= 255 and k >= 2048:
        bn = 16 if n <= 512 else 32
        stages = 4 if n > 512 else 3
        group_m = 1 if n > 512 else 8
        return 64, bn, 256, 4, stages, 0, group_m, False
    if m <= 512 and n <= 512 and k >= 2048:
        return 64, 16, 256, 4, 3, 0, 8, False
    if m <= 256 and n >= 1024 and k >= 1024:
        return 64, 64, 256, 4, 3, 0, 8, False
    if m <= 256 and n >= 1024 and k >= 512:
        return 64, 128, 128, 4, 4, 0, 8, False
    bm = 16 if m <= 16 else (32 if m <= 32 else 64)
    swap_ab = 1 if bm < 64 else 0
    bn = 64 if (swap_ab or n >= 64) else (32 if n >= 32 else 16)
    bk = 128 if k >= 128 else (64 if k >= 64 else 32)
    stages = 4 if k >= 256 else 2
    return bm, bn, bk, 4, stages, swap_ab, 8, False


def _tma_aligned(tensor: torch.Tensor) -> bool:
    return (
        tensor.stride(1) == 1
        and (tensor.data_ptr() & 15) == 0
        and tensor.stride(0) > 0
        and ((tensor.stride(0) * tensor.element_size()) & 15) == 0
    )


def _launch_epilogue_zero(
    partial: torch.Tensor,
    c: torch.Tensor,
    sa: torch.Tensor,
    sb: torch.Tensor,
    m: int,
    n: int,
    n_pad: int,
    as_: int,
    bs: int,
) -> None:
    bm = 1 if m == 1 else (16 if m <= 16 else 32)
    bn = 16 if n <= 16 else 64
    grid = (triton.cdiv(m, bm), triton.cdiv(n, bn), 1)
    c_sm, c_sn = c.stride()
    key = (
        "epi",
        c.device.index,
        c.dtype,
        (c.data_ptr() & 15) == 0,
        (sa.data_ptr() & 15) == 0,
        (sb.data_ptr() & 15) == 0,
        n_pad,
        c_sm,
        c_sn,
        as_,
        bs,
        bm,
        bn,
        m * n_pad < 0x7FFFFFFF,
    )
    args = (partial, c, sa, sb, m, n, n_pad, c_sm, c_sn, as_, bs, bm, bn)
    _launch_compiled(
        key, _mm_w8a8_fp8_epilogue_zero_kernel, grid, args, num_warps=4, num_stages=1
    )


def _scaled_matmul(a, b, c, sa, sb):
    m, k = a.shape
    n = b.shape[1]
    device = a.device
    dev_idx = device.index
    as_ = 0 if sa.numel() == 1 else sa.stride(0)
    bs = 0 if sb.numel() == 1 else sb.stride(0)
    a_sm, a_sk = a.stride()
    b_sk, b_sn = b.stride()
    c_sm, c_sn = c.stride()

    # Precision policy:
    # - FP32 / FP8 outputs and very deep K > 8192 use max_num_imprecise_acc=0
    #   (exact FP32 WGMMA promotion every K-step, avoiding any K=1 fallback).
    # - BF16 / FP16 outputs with 4096 < K <= 8192 or strided output views use
    #   max_num_imprecise_acc=32 (clamped strictly below BLOCK_K so Triton
    #   promotes within every K-tile), passing strict rtol=0.016, atol=0.01.
    # - Contiguous BF16 / FP16 outputs with K <= 4096 use default accumulation
    #   (-1), matching Hopper peak throughput.
    high_prec_out = c.dtype not in (torch.float16, torch.bfloat16)
    if high_prec_out or k > 8192:
        impr_acc = 0
    elif k > 4096 or c_sn != 1:
        impr_acc = 32
    else:
        impr_acc = -1

    # 1. Narrow-N GEMV (N <= 4, contiguous K on both A and B.T).
    #    FP32 vector accumulation is exact across all output dtypes and K.
    if n <= 4 and a_sk == 1 and b_sk == 1 and k >= 64:
        if m <= 64:
            bk = (
                2048
                if k >= 4096
                else (1024 if k >= 1024 else max(64, 1 << (k - 1).bit_length()))
            )
            num_warps = 8 if bk >= 2048 else 4
            grid = (m, n, 1)
            key = (
                "narrow_n_1k",
                dev_idx,
                a.dtype,
                b.dtype,
                c.dtype,
                (a.data_ptr() & 15) == 0,
                (b.data_ptr() & 15) == 0,
                (c.data_ptr() & 15) == 0,
                a_sm,
                b_sn,
                c_sm,
                c_sn,
                as_,
                bs,
                k,
                bk,
                num_warps,
            )
            args = (a, b, c, sa, sb, k, a_sm, b_sn, c_sm, c_sn, as_, bs, bk)
            _launch_compiled(
                key,
                _mm_w8a8_fp8_narrow_n_1k_kernel,
                grid,
                args,
                num_warps=num_warps,
                num_stages=1,
            )
            return
        n_pad = 1 if n == 1 else (2 if n == 2 else 4)
        bm = 16
        bk = 512 if k >= 512 else max(64, 1 << (k - 1).bit_length())
        num_warps = 4
        grid = (triton.cdiv(m, bm), 1, 1)
        key = (
            "narrow_n",
            dev_idx,
            a.dtype,
            b.dtype,
            c.dtype,
            (a.data_ptr() & 15) == 0,
            (b.data_ptr() & 15) == 0,
            (c.data_ptr() & 15) == 0,
            a_sm,
            b_sk,
            b_sn,
            c_sm,
            c_sn,
            as_,
            bs,
            n,
            n_pad,
            k,
            bm,
            bk,
            num_warps,
        )
        args = (
            a,
            b,
            c,
            sa,
            sb,
            m,
            n,
            n_pad,
            k,
            a_sm,
            b_sk,
            b_sn,
            c_sm,
            c_sn,
            as_,
            bs,
            bm,
            bk,
        )
        _launch_compiled(
            key,
            _mm_w8a8_fp8_narrow_n_kernel,
            grid,
            args,
            num_warps=num_warps,
            num_stages=2,
        )
        return

    # 2. Skinny-M GEMV (M <= 4, N >= 16, contiguous K on A and B.T).
    #    FP32 vector accumulation is exact across all output dtypes and K.
    if m <= 4 and n >= 16 and a_sk == 1 and b_sk == 1 and k >= 64:
        if n <= 512 and k >= 1024:
            bn, bk, num_warps = 1, 1024, 4
        elif n <= 1024 and k >= 1024:
            bn, bk, num_warps = 2, 1024, 4
        elif n >= 1024 and k <= 256:
            bn = 64
            bk = max(64, 1 << (k - 1).bit_length())
            num_warps = 8
        else:
            bn = 16 if n >= 256 else 4
            bk = min(1024, max(64, 1 << (k - 1).bit_length()))
            num_warps = 4
        grid = (triton.cdiv(n, bn), m, 1)
        key = (
            "skinny_m",
            dev_idx,
            a.dtype,
            b.dtype,
            c.dtype,
            (a.data_ptr() & 15) == 0,
            (b.data_ptr() & 15) == 0,
            (c.data_ptr() & 15) == 0,
            a_sm,
            b_sk,
            b_sn,
            c_sm,
            c_sn,
            as_,
            bs,
            k,
            bn,
            bk,
            num_warps,
        )
        args = (
            a,
            b,
            c,
            sa,
            sb,
            m,
            n,
            k,
            a_sm,
            b_sk,
            b_sn,
            c_sm,
            c_sn,
            as_,
            bs,
            bn,
            bk,
        )
        _launch_compiled(
            key,
            _mm_w8a8_fp8_skinny_m_kernel,
            grid,
            args,
            num_warps=num_warps,
            num_stages=1,
        )
        return

    # Check TMA eligibility for A and B.T (C does not need TMA alignment because
    # masked tl.store handles arbitrary C strides like N=255 or out[:, ::2]).
    tma_ab = k >= 32 and _tma_aligned(a) and _tma_aligned(b.T)
    num_sms = _get_num_sms(device)

    if tma_ab:
        _ensure_tma_allocator()
        bt = b.T

        # 3. Large GEMMs: 2-consumer persistent TLE warp-specialized TMA WGMMA
        #    for BF16/FP16 when the grid saturates Hopper SMs and K >= 512.
        #    Avoid 2-wave TLE 128x128 when IMPR_ACC >= 0 on M <= 128 with
        #    132 < cdiv(N, 128) <= 264 (e.g. 100x20480x7168), where non-persistent
        #    TMA 128x128x256 with BK=256 has higher throughput at IMPR_ACC=32.
        avoid_tle_2wave = (
            impr_acc >= 0 and m <= 128 and num_sms < triton.cdiv(n, 128) <= 2 * num_sms
        )
        if (
            HAS_TLE_W8A8_FP8_MM
            and not high_prec_out
            and not avoid_tle_2wave
            and k >= 512
            and n >= 256
            and (m >= 100 or n >= 4096)
            and triton.cdiv(m, 128) * triton.cdiv(n, 256) >= 64
        ):
            # 128x256 with IMPR_ACC >= 0 spills in 3-partition TLE (232-reg cap),
            # while 128x128 has 0 spills. For M <= 128 wide-N shapes (e.g.
            # M=100, N=16160/248320), 128x128 also hits full waves cleanly.
            use_128x128 = (impr_acc >= 0) or (
                m <= 128
                and (
                    triton.cdiv(n, 128) <= num_sms or triton.cdiv(n, 128) >= 4 * num_sms
                )
            )
            bm = 128
            bn = 128 if use_128x128 else 256
            bk = 128
            use_cstore = (
                k <= 1024 and _tma_aligned(c) and impr_acc == -1 and not use_128x128
            )
            stages = 2 if use_cstore else 4
            group_m = 1 if m <= 128 else (16 if (use_cstore and n <= 4096) else 8)
            eff_impr = _clamp_impr(impr_acc, bk)
            num_tiles = triton.cdiv(m, bm) * triton.cdiv(n, bn)
            grid = (min(num_sms, num_tiles), 1, 1)
            ad = TensorDescriptor(a, a.shape, a.stride(), [bm, bk])
            bd = TensorDescriptor(bt, bt.shape, bt.stride(), [bn, bk])
            cd = (
                TensorDescriptor(c, c.shape, c.stride(), [bm // 2, bn])
                if use_cstore
                else ad
            )
            key = (
                "tle_ws",
                dev_idx,
                a.dtype,
                b.dtype,
                c.dtype,
                (c.data_ptr() & 15) == 0,
                (sa.data_ptr() & 15) == 0,
                (sb.data_ptr() & 15) == 0,
                c_sm,
                c_sn,
                k,
                as_,
                bs,
                bm,
                bn,
                bk,
                group_m,
                stages,
                num_sms,
                eff_impr,
                use_cstore,
            )
            args = (
                ad,
                bd,
                cd,
                c,
                sa,
                sb,
                m,
                n,
                c_sm,
                c_sn,
                k,
                as_,
                bs,
                bm,
                bn,
                bk,
                group_m,
                stages,
                num_sms,
                eff_impr,
                use_cstore,
            )
            _launch_compiled(
                key, _mm_w8a8_fp8_tle_ws_kernel, grid, args, num_warps=4, num_stages=1
            )
            return

        # 4. Low-grid / large-K TMA Split-K (L2-atomic + self-zeroing epilogue).
        #    When M*N tiles underfill SMs and K is large, splitting K saturates
        #    SMs and promotes every split in FP32.
        bm_sk = 16 if m <= 16 else (32 if m <= 32 else 64)
        swap_ab_sk = 1 if bm_sk < 64 else 0
        bn_sk = 16 if (n <= 16 and not swap_ab_sk) else 64
        base_tiles = triton.cdiv(m, bm_sk) * triton.cdiv(n, bn_sk)
        bk_sk = 256 if (swap_ab_sk and k == 4096 and base_tiles <= 16) else 128
        n_pad = triton.cdiv(n, 16) * 16
        use_tma_splitk = (
            k >= 2048
            and base_tiles <= 36
            and not (m >= 63 and n >= 255 and k <= 2048)
            and m * n_pad <= _MAX_SCRATCH_ELEMS
            and not high_prec_out
        )
        if use_tma_splitk:
            total_kb = triton.cdiv(k, bk_sk)
            # Fill 1-2 waves to hide cold-L2 HBM3 latency across splits.
            target_sk = max(2, min(32, num_sms // max(1, base_tiles), total_kb))
            if base_tiles <= 4 and total_kb >= 16:
                target_sk = min(32, total_kb)
            elif base_tiles <= 8 and total_kb >= 16:
                target_sk = min(16, total_kb)
            elif base_tiles >= 16 and k > 4096:
                target_sk = min(8, total_kb)
            split_k = target_sk
            kb_per_split = triton.cdiv(total_kb, split_k)
            sk_impr = _clamp_impr(impr_acc, bk_sk)
            stages = 2 if (bk_sk == 256 or kb_per_split <= 2) else 3
            partial = _get_zeroed_scratch(device, m * n_pad)
            ad = TensorDescriptor(a, a.shape, a.stride(), [bm_sk, bk_sk])
            bd = TensorDescriptor(bt, bt.shape, bt.stride(), [bn_sk, bk_sk])
            grid = (base_tiles, split_k, 1)
            key = (
                "tma_sk",
                dev_idx,
                a.dtype,
                b.dtype,
                n_pad,
                k,
                bm_sk,
                bn_sk,
                bk_sk,
                split_k,
                swap_ab_sk,
                sk_impr,
                stages,
            )
            args = (
                ad,
                bd,
                partial,
                m,
                n,
                n_pad,
                k,
                bm_sk,
                bn_sk,
                bk_sk,
                split_k,
                swap_ab_sk,
                sk_impr,
            )
            _launch_compiled(
                key,
                _mm_w8a8_fp8_tma_splitk_kernel,
                grid,
                args,
                num_warps=4,
                num_stages=stages,
            )
            _launch_epilogue_zero(partial, c, sa, sb, m, n, n_pad, as_, bs)
            return

        # 5. Standard single-launch TMA WGMMA (medium/small BK=256 shapes,
        #    wide-N K=7168 TMA, FP32/FP8 TMA, or non-TLE fallback).
        bm, bn, bk, num_warps, stages, swap_ab, group_m, use_cstore = _select_tma_tile(
            m, n, k, high_prec_out, impr_acc, num_sms, c
        )

        eff_impr = _clamp_impr(impr_acc, bk)
        ad = TensorDescriptor(a, a.shape, a.stride(), [bm, bk])
        bd = TensorDescriptor(bt, bt.shape, bt.stride(), [bn, bk])
        cd = TensorDescriptor(c, c.shape, c.stride(), [bm, bn]) if use_cstore else ad
        grid = (triton.cdiv(m, bm) * triton.cdiv(n, bn), 1, 1)
        key = (
            "tma",
            dev_idx,
            a.dtype,
            b.dtype,
            c.dtype,
            (c.data_ptr() & 15) == 0,
            (sa.data_ptr() & 15) == 0,
            (sb.data_ptr() & 15) == 0,
            c_sm,
            c_sn,
            k,
            as_,
            bs,
            bm,
            bn,
            bk,
            group_m,
            swap_ab,
            eff_impr,
            use_cstore,
            num_warps,
            stages,
        )
        args = (
            ad,
            bd,
            cd,
            c,
            sa,
            sb,
            m,
            n,
            c_sm,
            c_sn,
            k,
            as_,
            bs,
            bm,
            bn,
            bk,
            group_m,
            swap_ab,
            eff_impr,
            use_cstore,
        )
        _launch_compiled(
            key,
            _mm_w8a8_fp8_tma_kernel,
            grid,
            args,
            num_warps=num_warps,
            num_stages=stages,
        )
        return

    # 6. General load fallback (non-16B-aligned K, row-major B, transposed A,
    #    or tiny K < 32). For contiguous unaligned-K shapes with > 4 tiles
    #    (e.g. 65x257x2049), fused byte-padding into a 16B-aligned scratch
    #    buffer unlocks TMA without byte-by-byte scalar loads.
    bm = 64
    bn = 64 if n >= 32 else 16
    bk = 128 if k >= 128 else (64 if k >= 64 else 32)
    unaligned_row = (a_sm & 15) != 0 or (b_sn & 15) != 0
    base_tiles = triton.cdiv(m, bm) * triton.cdiv(n, bn)
    k_pad = triton.cdiv(k, 16) * 16
    if (
        unaligned_row
        and not high_prec_out
        and 512 <= k <= 4096
        and a_sk == 1
        and b_sk == 1
        and base_tiles > 4
        and (m + n) * k_pad <= _MAX_PAD_SCRATCH_BYTES
    ):
        _ensure_tma_allocator()
        pad_buf = _get_pad_scratch(device, (m + n) * k_pad)
        a_pad_u8 = pad_buf[: m * k_pad].view(m, k_pad)
        b_pad_u8 = pad_buf[m * k_pad : (m + n) * k_pad].view(n, k_pad)
        a_u8 = a.view(torch.uint8)
        bt_u8 = b.T.view(torch.uint8)
        pad_bk = 1024
        pad_grid = (m + n, triton.cdiv(k_pad, pad_bk), 1)
        pad_key = (
            "pad_ab",
            dev_idx,
            (a_u8.data_ptr() & 15) == 0,
            (bt_u8.data_ptr() & 15) == 0,
            a_sm,
            b_sn,
            k,
            k_pad,
            pad_bk,
        )
        _launch_compiled(
            pad_key,
            _mm_w8a8_fp8_pad_ab_kernel,
            pad_grid,
            (a_u8, bt_u8, a_pad_u8, b_pad_u8, m, k, k_pad, a_sm, b_sn, pad_bk),
            num_warps=4,
            num_stages=1,
        )
        a_pad = a_pad_u8.view(a.dtype)
        b_pad = b_pad_u8.view(b.dtype)
        tma_bm, tma_bn, tma_bk = 64, 32, 256
        eff_impr = _clamp_impr(impr_acc, tma_bk)
        ad = TensorDescriptor(a_pad, a_pad.shape, a_pad.stride(), [tma_bm, tma_bk])
        bd = TensorDescriptor(b_pad, b_pad.shape, b_pad.stride(), [tma_bn, tma_bk])
        tma_grid = (triton.cdiv(m, tma_bm) * triton.cdiv(n, tma_bn), 1, 1)
        tma_key = (
            "tma",
            dev_idx,
            a.dtype,
            b.dtype,
            c.dtype,
            (c.data_ptr() & 15) == 0,
            (sa.data_ptr() & 15) == 0,
            (sb.data_ptr() & 15) == 0,
            c_sm,
            c_sn,
            k_pad,
            as_,
            bs,
            tma_bm,
            tma_bn,
            tma_bk,
            8,
            0,
            eff_impr,
            False,
            4,
            3,
        )
        _launch_compiled(
            tma_key,
            _mm_w8a8_fp8_tma_kernel,
            tma_grid,
            (
                ad,
                bd,
                ad,
                c,
                sa,
                sb,
                m,
                n,
                c_sm,
                c_sn,
                k_pad,
                as_,
                bs,
                tma_bm,
                tma_bn,
                tma_bk,
                8,
                0,
                eff_impr,
                False,
            ),
            num_warps=4,
            num_stages=3,
        )
        return

    n_pad = triton.cdiv(n, 16) * 16
    if (
        not high_prec_out
        and k >= 512
        and base_tiles <= 32
        and m * n_pad <= _MAX_SCRATCH_ELEMS
    ):
        if unaligned_row and k <= 4096:
            # 1-iteration Split-K eliminates the software-pipelined loop on
            # unaligned row strides (e.g. K=2047).
            bk = 64 if base_tiles <= 4 else 128
            split_k = triton.cdiv(k, bk)
            num_stages = 1
        else:
            split_k = max(2, min(16, num_sms // max(1, base_tiles), triton.cdiv(k, bk)))
            num_stages = 1 if unaligned_row else 3
        load_impr = _clamp_impr(impr_acc, bk)
    else:
        split_k = 1
        num_stages = 1 if (unaligned_row or k < 128) else 2
        load_impr = _clamp_impr(impr_acc, bk)

    partial = _get_zeroed_scratch(device, m * n_pad) if split_k > 1 else c
    grid = (base_tiles, split_k, 1)
    key = (
        "load",
        dev_idx,
        a.dtype,
        b.dtype,
        c.dtype,
        (a.data_ptr() & 15) == 0,
        (b.data_ptr() & 15) == 0,
        (c.data_ptr() & 15) == 0,
        a_sm,
        a_sk,
        b_sk,
        b_sn,
        c_sm,
        c_sn,
        as_,
        bs,
        n_pad,
        k,
        bm,
        bn,
        bk,
        split_k,
        load_impr,
        num_stages,
    )
    args = (
        a,
        b,
        c,
        partial,
        sa,
        sb,
        m,
        n,
        n_pad,
        k,
        a_sm,
        a_sk,
        b_sk,
        b_sn,
        c_sm,
        c_sn,
        as_,
        bs,
        bm,
        bn,
        bk,
        split_k,
        load_impr,
    )
    _launch_compiled(
        key,
        _mm_w8a8_fp8_load_kernel,
        grid,
        args,
        num_warps=4,
        num_stages=num_stages,
    )
    if split_k > 1:
        _launch_epilogue_zero(partial, c, sa, sb, m, n, n_pad, as_, bs)


def _mm_w8a8_fp8_scale_vector(scale, x, axis, name):
    if not isinstance(scale, torch.Tensor) or scale.dtype != torch.float32:
        raise TypeError(f"{name} must be a float32 tensor")
    if scale.device != x.device:
        raise ValueError(f"{name} must be on the same device as the inputs")
    ndim = scale.ndim
    if scale.numel() == 1 and ndim <= 2:
        return scale
    size = x.shape[axis]
    shape = (size, 1) if axis == 0 else (1, size)
    if scale.shape == (size,) or scale.shape == shape:
        return scale if ndim == 1 else scale.reshape(size)
    raise ValueError(f"{name} must be a scalar, ({size},), or {shape}")


def mm_w8a8_fp8(
    input,
    mat2,
    scale_a,
    scale_b,
    bias=None,
    scale_result=None,
    out_dtype=None,
    use_fast_accum=False,
    *,
    out=None,
):
    """FP8-only matmul with the torch._scaled_mm argument interface.

    Input scales are required FP32 tensors: scalar or per-row A/per-column B.
    Output defaults to input.dtype. Like CUDA torch._scaled_mm in PyTorch 2.11,
    scale_result is validated but does not affect the result.
    use_fast_accum is accepted; both settings retain FP32 accumulation.
    """
    a, b = input, mat2
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError("mm_w8a8_fp8 expects two-dimensional inputs")
    if out is None:
        dtype = a.dtype if out_dtype is None else out_dtype
        out = torch.empty((a.shape[0], b.shape[1]), device=a.device, dtype=dtype)
    return mm_w8a8_fp8_out(
        a, b, scale_a, scale_b, bias, scale_result, out_dtype, use_fast_accum, out=out
    )


def mm_w8a8_fp8_out(
    input,
    mat2,
    scale_a,
    scale_b,
    bias=None,
    scale_result=None,
    out_dtype=None,
    use_fast_accum=False,
    *,
    out,
):
    """Out variant with the same required scales and optional arguments."""
    a, b = input, mat2
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]:
        raise ValueError("mm_w8a8_fp8 expects compatible two-dimensional inputs")
    device = a.device
    if b.device != device or out.device != device:
        raise ValueError("inputs and out must be on the same device")
    if a.dtype not in _FP8_DTYPES or b.dtype not in _FP8_DTYPES:
        raise TypeError("mm_w8a8_fp8 requires FP8 inputs")
    if a.dtype == b.dtype == torch.float8_e5m2:
        raise TypeError("Hopper does not support E5M2 x E5M2")
    if out.dtype not in _SUPPORTED_OUT_DTYPES:
        raise TypeError("unsupported output dtype")
    if out_dtype is not None and out_dtype != out.dtype:
        raise ValueError("out_dtype must match out.dtype")
    if not isinstance(use_fast_accum, bool):
        raise TypeError("use_fast_accum must be a bool")
    sa = _mm_w8a8_fp8_scale_vector(scale_a, a, 0, "scale_a")
    sb = _mm_w8a8_fp8_scale_vector(scale_b, b, 1, "scale_b")
    if scale_result is not None:
        _mm_w8a8_fp8_scale_vector(scale_result, a, 0, "scale_result")
        if scale_result.numel() != 1:
            raise ValueError("scale_result must be a float32 scalar")
    if bias is not None:
        if out.dtype == torch.float32:
            raise TypeError(
                "CUDA torch._scaled_mm does not support bias with FP32 output"
            )
        bias_dtypes = (
            (torch.float16, torch.bfloat16)
            if out.dtype in _FP8_DTYPES
            else (out.dtype,)
        )
        if not isinstance(bias, torch.Tensor) or bias.dtype not in bias_dtypes:
            raise TypeError("bias has an unsupported dtype for the output")
        if bias.device != device or bias.numel() != b.shape[1]:
            raise ValueError("bias must contain N elements on the input device")
        bias = bias.reshape(-1)
    m, k = a.shape
    n = b.shape[1]
    if out.shape != (m, n):
        out.resize_(m, n)
    if out.numel() == 0:
        return out
    if k == 0:
        return out.zero_()

    # Avoid device-guard context manager overhead when already on the input device.
    need_ctx = device.index != torch.cuda.current_device()
    if need_ctx:
        with torch_device_fn.device(device):
            _dispatch_scaled_matmul_with_bias(a, b, out, sa, sb, bias, m, n)
    else:
        _dispatch_scaled_matmul_with_bias(a, b, out, sa, sb, bias, m, n)
    return out


def _dispatch_scaled_matmul_with_bias(a, b, out, sa, sb, bias, m, n):
    if bias is None:
        _scaled_matmul(a, b, out, sa, sb)
        return
    acc = torch.empty((m, n), device=a.device, dtype=torch.float32)
    _scaled_matmul(a, b, acc, sa, sb)
    _mm_w8a8_fp8_scaled_epilogue[(triton.cdiv(m * n, 512),)](
        acc, out, bias, m, n, *out.stride(), bias.stride(0), 512
    )
