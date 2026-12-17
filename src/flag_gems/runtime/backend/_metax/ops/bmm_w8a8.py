# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import functools
import logging

import torch
import triton
import triton.language as tl

from flag_gems.ops.bmm_w8a8 import bmm_w8a8 as triton_bmm_w8a8
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

try:
    from triton.backends.metax import compiler as _metax_compiler
    from triton.experimental.tle import language as tle

    _tle_gpu = tle.gpu
    _tle_metax = _tle_gpu.metax
    _HAS_METAX_TLE = bool(
        _metax_compiler.COMMON_IR_ENABLED
        and _tle_gpu.alloc is not None
        and _tle_gpu.copy is not None
        and _tle_gpu.set_layout is not None
        and _tle_gpu.swizzled_shared_layout is not None
        and _tle_metax.MmaEncoding is not None
        and _tle_metax.DotOperandEncoding is not None
    )
    _HAS_METAX_IGLP = bool(_HAS_METAX_TLE and _tle_metax.iglp is not None)
except (ImportError, AttributeError):
    tle = None
    _HAS_METAX_TLE = False
    _HAS_METAX_IGLP = False

logger = logging.getLogger(__name__)

MAX_INT32_REDUCTION = (2**31 - 1) // (128 * 128)
MAX_SPLITK_WORKSPACE_BYTES = 128 * 1024 * 1024

# Per-(device_index, stream_ptr) reusable workspace so CUDAGraph capture and
# replay perform zero dynamic allocations or lock memsets.
_SPLITK_WORKSPACES: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}


def _get_splitk_workspace(
    device: torch.device, partial_elems: int, lock_elems: int
) -> tuple[torch.Tensor, torch.Tensor]:
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    stream_ptr = triton.runtime.driver.active.get_current_stream(dev_idx)
    key = (dev_idx, stream_ptr)
    entry = _SPLITK_WORKSPACES.get(key)
    if (
        entry is None
        or entry[0].numel() < partial_elems
        or entry[1].numel() < lock_elems
    ):
        alloc_partial = max(partial_elems, entry[0].numel() if entry is not None else 0)
        alloc_locks = max(lock_elems, entry[1].numel() if entry is not None else 0)
        partial = torch.empty((alloc_partial,), device=device, dtype=torch.int32)
        locks = torch.zeros((alloc_locks,), device=device, dtype=torch.int32)
        entry = (partial, locks)
        _SPLITK_WORKSPACES[key] = entry
    return entry


@functools.lru_cache(maxsize=None)
def _tle_layouts(wm: int, wn: int, bk: int):
    # Explicit 16-byte swizzled shared layouts avoid the default vec=1 CommonIR
    # fallback and keep both global-to-shared async copies and SMEM MMA loads
    # vectorized and bank-conflict-free on C550.
    default3 = tle.gpu.swizzled_shared_layout.make_default(3)
    per_phase, max_phase = (2, 4) if bk == 64 else (1, 8)
    smem_a = tle.gpu.swizzled_shared_layout(
        16,
        per_phase,
        max_phase,
        [2, 1, 0],
        default3.numCTAs,
        default3.numCTAsPerCGA,
        default3.numCTASplit,
        [2, 1, 0],
    )
    smem_b = tle.gpu.swizzled_shared_layout(
        16,
        per_phase,
        max_phase,
        [1, 2, 0],
        default3.numCTAs,
        default3.numCTAsPerCGA,
        default3.numCTASplit,
        [1, 2, 0],
    )
    mma_enc = tle.gpu.metax.MmaEncoding((2, 0), (wm, wn), (1, 1, 16), col_major=False)
    dot_a = tle.gpu.metax.DotOperandEncoding(0, mma_enc)
    dot_b = tle.gpu.metax.DotOperandEncoding(1, mma_enc)
    return smem_a, smem_b, mma_enc, dot_a, dot_b


@libentry()
@triton.jit
def bmm_int8_gemv_kernel(
    A,
    B,
    SA,
    SB,
    Out,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    USE_LOOP: tl.constexpr,
    USE_INT64: tl.constexpr,
):
    batch = tl.program_id(2)
    row = tl.program_id(0)
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    col_mask = cols < N
    if USE_INT64:
        batch = batch.to(tl.int64)
        row_off = row.to(tl.int64)
        col_off = cols.to(tl.int64)
    else:
        row_off = row
        col_off = cols
    a_base = A + batch * (M * K) + row_off * K
    b_base = B + batch * (N * K)
    if not USE_LOOP:
        rk = tl.arange(0, K)
        a = tl.load(a_base + rk)
        b = tl.load(
            b_base + col_off[:, None] * K + rk[None, :],
            col_mask[:, None],
            other=0,
        )
        acc = tl.sum(a[None, :].to(tl.int32) * b.to(tl.int32), axis=1)
    else:
        rk = tl.arange(0, BK)
        acc = tl.zeros((BN,), dtype=tl.int32)
        for k0 in range(0, K, BK):
            kk = k0 + rk
            k_mask = kk < K
            a = tl.load(a_base + kk, k_mask, other=0).to(tl.int32)
            b = tl.load(
                b_base + col_off[:, None] * K + kk[None, :],
                col_mask[:, None] & k_mask[None, :],
                other=0,
            ).to(tl.int32)
            acc += tl.sum(a[None, :] * b, axis=1)
    sa = tl.load(SA + batch * M + row_off)
    sb = tl.load(SB + batch * N + col_off, col_mask, other=0.0)
    val = (acc.to(tl.float32) * sa * sb).to(Out.dtype.element_ty)
    tl.store(Out + batch * (M * N) + row_off * N + col_off, val, col_mask)


@libentry()
@triton.jit
def bmm_int8_tle_kernel(
    A,
    B,
    SA,
    SB,
    Out,
    Partial,
    Locks,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    STAGES: tl.constexpr,
    SPLIT_K: tl.constexpr,
    SINGLE_KERNEL: tl.constexpr,
    GROUP_M: tl.constexpr,
    CHUNK_RED: tl.constexpr,
    REUSE_AFTER_LOAD: tl.constexpr,
    UNROLL_STAGES: tl.constexpr,
    M_OFF: tl.constexpr,
    OUT_M: tl.constexpr,
    USE_INT64: tl.constexpr,
    SMEM_A: tl.constexpr,
    SMEM_B: tl.constexpr,
    MMA_ENC: tl.constexpr,
    DOT_A_ENC: tl.constexpr,
    DOT_B_ENC: tl.constexpr,
):
    # Explicit FlagTree TLE async global-to-shared pipeline with swizzled SMEM
    # and pinned MetaX MMA layouts. Bypassing VGPR round-trips cuts register
    # pressure roughly in half and increases concurrent CTAs per SM on C550.
    batch = tl.program_id(2).to(tl.int64)
    pid = tl.program_id(0)
    split = tl.program_id(1)
    nm: tl.constexpr = triton.cdiv(M, BM)
    nn: tl.constexpr = triton.cdiv(N, BN)
    if GROUP_M <= 1:
        pm = pid % nm
        pn = pid // nm
    else:
        group = pid // (GROUP_M * nn)
        first_m = group * GROUP_M
        size_m = tl.minimum(nm - first_m, GROUP_M)
        local = pid % (GROUP_M * nn)
        pm = first_m + local % size_m
        pn = local // size_m

    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    ALIGNED_M: tl.constexpr = M % BM == 0
    ALIGNED_N: tl.constexpr = N % BN == 0
    TOT_M: tl.constexpr = OUT_M if OUT_M > 0 else M
    am = (rm if ALIGNED_M else tl.where(rm < M, rm, 0)) + M_OFF
    bn = rn if ALIGNED_N else tl.where(rn < N, rn, 0)
    if USE_INT64:
        am = am.to(tl.int64)
        bn = bn.to(tl.int64)

    CHUNK: tl.constexpr = triton.cdiv(triton.cdiv(K, BK), SPLIT_K) * BK
    k_start = split * CHUNK
    rk = tl.arange(0, BK)
    pa = A + batch * (TOT_M * K) + am[:, None] * K + k_start + rk[None, :]
    pb = B + batch * (N * K) + bn[None, :] * K + k_start + rk[:, None]

    buf_a = tle.gpu.alloc((STAGES, BM, BK), tl.int8, layout=SMEM_A, scope=tle.gpu.smem)
    buf_b = tle.gpu.alloc((STAGES, BK, BN), tl.int8, layout=SMEM_B, scope=tle.gpu.smem)
    acc = tle.gpu.set_layout(tl.zeros((BM, BN), dtype=tl.int32), MMA_ENC)

    ITERS: tl.constexpr = CHUNK // BK
    ALIGNED_K: tl.constexpr = K % (BK * SPLIT_K) == 0

    if ITERS == 1:
        sa0 = buf_a.slot(0)
        sb0 = buf_b.slot(0)
        if ALIGNED_K:
            tle.gpu.copy(pa, sa0, (BM, BK), is_async=True)
            tle.gpu.copy(pb, sb0, (BK, BN), is_async=True)
        else:
            km = k_start + rk < K
            tle.gpu.copy(pa, sa0, (BM, BK), mask=km[None, :], is_async=True)
            tle.gpu.copy(pb, sb0, (BK, BN), mask=km[:, None], is_async=True)
        tle.gpu.async_commit_group()
        tle.gpu.async_wait_group(0)
        tle.gpu.metax.barrier()
        a_v = tle.gpu.set_layout(sa0.load(), DOT_A_ENC)
        b_v = tle.gpu.set_layout(sb0.load(), DOT_B_ENC)
        acc = tl.dot(a_v, b_v, acc, out_dtype=tl.int32)
    elif REUSE_AFTER_LOAD:
        # Keep all S buffers in flight simultaneously: release slot(cur) via
        # barrier_shared immediately after SMEM->VGPR load so the next async
        # copy overlaps the entire tl.dot execution on latency-bound small M.
        S: tl.constexpr = STAGES if ITERS >= STAGES else ITERS
        MAIN: tl.constexpr = ITERS - S
        for s_i in tl.static_range(S):
            if ALIGNED_K:
                tle.gpu.copy(pa, buf_a.slot(s_i), (BM, BK), is_async=True)
                tle.gpu.copy(pb, buf_b.slot(s_i), (BK, BN), is_async=True)
            else:
                kms = k_start + s_i * BK + rk < K
                tle.gpu.copy(
                    pa, buf_a.slot(s_i), (BM, BK), mask=kms[None, :], is_async=True
                )
                tle.gpu.copy(
                    pb, buf_b.slot(s_i), (BK, BN), mask=kms[:, None], is_async=True
                )
            tle.gpu.async_commit_group()
            pa += BK
            pb += BK

        if UNROLL_STAGES and (MAIN > 0) and (MAIN % S == 0):
            for blk in range(MAIN // S):
                for u in tl.static_range(S):
                    tle.gpu.async_wait_group(S - 1)
                    tle.gpu.metax.barrier()
                    sa_s = buf_a.slot(u)
                    sb_s = buf_b.slot(u)
                    a_v = tle.gpu.set_layout(sa_s.load(), DOT_A_ENC)
                    b_v = tle.gpu.set_layout(sb_s.load(), DOT_B_ENC)
                    tle.gpu.metax.barrier_shared()
                    if ALIGNED_K:
                        tle.gpu.copy(pa, sa_s, (BM, BK), is_async=True)
                        tle.gpu.copy(pb, sb_s, (BK, BN), is_async=True)
                    else:
                        km = k_start + (blk * S + u + S) * BK + rk < K
                        tle.gpu.copy(pa, sa_s, (BM, BK), mask=km[None, :], is_async=True)
                        tle.gpu.copy(pb, sb_s, (BK, BN), mask=km[:, None], is_async=True)
                    tle.gpu.async_commit_group()
                    acc = tl.dot(a_v, b_v, acc, out_dtype=tl.int32)
                    pa += BK
                    pb += BK
        else:
            for i in range(MAIN):
                cur = i % S
                tle.gpu.async_wait_group(S - 1)
                tle.gpu.metax.barrier()
                sa_s = buf_a.slot(cur)
                sb_s = buf_b.slot(cur)
                a_v = tle.gpu.set_layout(sa_s.load(), DOT_A_ENC)
                b_v = tle.gpu.set_layout(sb_s.load(), DOT_B_ENC)
                tle.gpu.metax.barrier_shared()
                if ALIGNED_K:
                    tle.gpu.copy(pa, sa_s, (BM, BK), is_async=True)
                    tle.gpu.copy(pb, sb_s, (BK, BN), is_async=True)
                else:
                    km = k_start + (i + S) * BK + rk < K
                    tle.gpu.copy(pa, sa_s, (BM, BK), mask=km[None, :], is_async=True)
                    tle.gpu.copy(pb, sb_s, (BK, BN), mask=km[:, None], is_async=True)
                tle.gpu.async_commit_group()
                acc = tl.dot(a_v, b_v, acc, out_dtype=tl.int32)
                pa += BK
                pb += BK

        for t in tl.static_range(S):
            cur = (MAIN + t) % S
            tle.gpu.async_wait_group(S - 1 - t)
            tle.gpu.metax.barrier()
            a_v = tle.gpu.set_layout(buf_a.slot(cur).load(), DOT_A_ENC)
            b_v = tle.gpu.set_layout(buf_b.slot(cur).load(), DOT_B_ENC)
            acc = tl.dot(a_v, b_v, acc, out_dtype=tl.int32)
    else:
        # Classic multi-stage async pipeline keeps register live ranges shorter
        # on larger 64x64 / 128x128 tiles.
        PREFETCH: tl.constexpr = (STAGES - 1) if ITERS >= STAGES else (ITERS - 1)
        for s_i in tl.static_range(PREFETCH):
            if ALIGNED_K:
                tle.gpu.copy(pa, buf_a.slot(s_i), (BM, BK), is_async=True)
                tle.gpu.copy(pb, buf_b.slot(s_i), (BK, BN), is_async=True)
            else:
                kms = k_start + s_i * BK + rk < K
                tle.gpu.copy(
                    pa, buf_a.slot(s_i), (BM, BK), mask=kms[None, :], is_async=True
                )
                tle.gpu.copy(
                    pb, buf_b.slot(s_i), (BK, BN), mask=kms[:, None], is_async=True
                )
            tle.gpu.async_commit_group()
            pa += BK
            pb += BK

        if STAGES == 2 and UNROLL_STAGES and (ITERS % 2 == 0) and (ITERS >= 2):
            s0_a = buf_a.slot(0)
            s0_b = buf_b.slot(0)
            s1_a = buf_a.slot(1)
            s1_b = buf_b.slot(1)
            for pair in range((ITERS - 2) // 2):
                if ALIGNED_K:
                    tle.gpu.copy(pa, s1_a, (BM, BK), is_async=True)
                    tle.gpu.copy(pb, s1_b, (BK, BN), is_async=True)
                else:
                    km1 = k_start + (pair * 2 + 1) * BK + rk < K
                    tle.gpu.copy(pa, s1_a, (BM, BK), mask=km1[None, :], is_async=True)
                    tle.gpu.copy(pb, s1_b, (BK, BN), mask=km1[:, None], is_async=True)
                tle.gpu.async_commit_group()
                tle.gpu.async_wait_group(1)
                tle.gpu.metax.barrier()
                a_v = tle.gpu.set_layout(s0_a.load(), DOT_A_ENC)
                b_v = tle.gpu.set_layout(s0_b.load(), DOT_B_ENC)
                acc = tl.dot(a_v, b_v, acc, out_dtype=tl.int32)
                tle.gpu.metax.barrier_shared()
                pa += BK
                pb += BK

                if ALIGNED_K:
                    tle.gpu.copy(pa, s0_a, (BM, BK), is_async=True)
                    tle.gpu.copy(pb, s0_b, (BK, BN), is_async=True)
                else:
                    km2 = k_start + (pair * 2 + 2) * BK + rk < K
                    tle.gpu.copy(pa, s0_a, (BM, BK), mask=km2[None, :], is_async=True)
                    tle.gpu.copy(pb, s0_b, (BK, BN), mask=km2[:, None], is_async=True)
                tle.gpu.async_commit_group()
                tle.gpu.async_wait_group(1)
                tle.gpu.metax.barrier()
                a_v = tle.gpu.set_layout(s1_a.load(), DOT_A_ENC)
                b_v = tle.gpu.set_layout(s1_b.load(), DOT_B_ENC)
                acc = tl.dot(a_v, b_v, acc, out_dtype=tl.int32)
                tle.gpu.metax.barrier_shared()
                pa += BK
                pb += BK

            if ALIGNED_K:
                tle.gpu.copy(pa, s1_a, (BM, BK), is_async=True)
                tle.gpu.copy(pb, s1_b, (BK, BN), is_async=True)
            else:
                kml = k_start + (ITERS - 1) * BK + rk < K
                tle.gpu.copy(pa, s1_a, (BM, BK), mask=kml[None, :], is_async=True)
                tle.gpu.copy(pb, s1_b, (BK, BN), mask=kml[:, None], is_async=True)
            tle.gpu.async_commit_group()
            tle.gpu.async_wait_group(1)
            tle.gpu.metax.barrier()
            a_v = tle.gpu.set_layout(s0_a.load(), DOT_A_ENC)
            b_v = tle.gpu.set_layout(s0_b.load(), DOT_B_ENC)
            acc = tl.dot(a_v, b_v, acc, out_dtype=tl.int32)
            tle.gpu.async_wait_group(0)
            tle.gpu.metax.barrier()
            a_v = tle.gpu.set_layout(s1_a.load(), DOT_A_ENC)
            b_v = tle.gpu.set_layout(s1_b.load(), DOT_B_ENC)
            acc = tl.dot(a_v, b_v, acc, out_dtype=tl.int32)
        else:
            for i in range(ITERS - PREFETCH):
                cur = i % STAGES
                nxt = (i + PREFETCH) % STAGES
                if ALIGNED_K:
                    tle.gpu.copy(pa, buf_a.slot(nxt), (BM, BK), is_async=True)
                    tle.gpu.copy(pb, buf_b.slot(nxt), (BK, BN), is_async=True)
                else:
                    km = k_start + (i + PREFETCH) * BK + rk < K
                    tle.gpu.copy(
                        pa, buf_a.slot(nxt), (BM, BK), mask=km[None, :], is_async=True
                    )
                    tle.gpu.copy(
                        pb, buf_b.slot(nxt), (BK, BN), mask=km[:, None], is_async=True
                    )
                tle.gpu.async_commit_group()
                tle.gpu.async_wait_group(PREFETCH)
                tle.gpu.metax.barrier()
                a_v = tle.gpu.set_layout(buf_a.slot(cur).load(), DOT_A_ENC)
                b_v = tle.gpu.set_layout(buf_b.slot(cur).load(), DOT_B_ENC)
                acc = tl.dot(a_v, b_v, acc, out_dtype=tl.int32)
                tle.gpu.metax.barrier_shared()
                pa += BK
                pb += BK

            for tail_i in tl.static_range(PREFETCH):
                cur = (ITERS - PREFETCH + tail_i) % STAGES
                tle.gpu.async_wait_group(PREFETCH - 1 - tail_i)
                tle.gpu.metax.barrier()
                a_v = tle.gpu.set_layout(buf_a.slot(cur).load(), DOT_A_ENC)
                b_v = tle.gpu.set_layout(buf_b.slot(cur).load(), DOT_B_ENC)
                acc = tl.dot(a_v, b_v, acc, out_dtype=tl.int32)

    o_base = Out + batch * (TOT_M * N)
    if SPLIT_K == 1:
        sa = tl.load(SA + batch * TOT_M + (rm + M_OFF), rm < M, other=0.0)
        sb = tl.load(SB + batch * N + rn, rn < N, other=0.0)
        val = (acc.to(tl.float32) * sa[:, None] * sb[None, :]).to(Out.dtype.element_ty)
        tl.store(
            o_base + (rm[:, None] + M_OFF).to(tl.int64) * N + rn[None, :],
            val,
            (rm[:, None] < M) & (rn[None, :] < N),
        )
    elif SINGLE_KERNEL:
        tile_id = batch * (nm * nn) + pid
        rl = tl.arange(0, BM)
        cl = tl.arange(0, BN)
        p_tile = Partial + (tile_id * SPLIT_K + split).to(tl.int64) * (BM * BN)
        tl.store(p_tile + rl[:, None] * BN + cl[None, :], acc, cache_modifier=".cg")
        tl.debug_barrier()
        done = tl.atomic_add(Locks + tile_id, 1, sem="acq_rel", scope="gpu")
        if done == SPLIT_K - 1:
            tl.atomic_xchg(Locks + tile_id, 0, sem="release", scope="gpu")
            p_base = Partial + tile_id.to(tl.int64) * (SPLIT_K * BM * BN)
            SUB_M: tl.constexpr = BM // CHUNK_RED
            r_sub = tl.arange(0, SUB_M)
            for ch in tl.static_range(CHUNK_RED):
                row_off = ch * SUB_M + r_sub
                rm_c = pm * BM + row_off
                tot = tl.zeros((SUB_M, BN), dtype=tl.int32)
                for s in tl.static_range(SPLIT_K):
                    tot += tl.load(
                        p_base + s * (BM * BN) + row_off[:, None] * BN + cl[None, :],
                        cache_modifier=".cg",
                    )
                sa = tl.load(SA + batch * TOT_M + (rm_c + M_OFF), rm_c < M, other=0.0)
                sb = tl.load(SB + batch * N + rn, rn < N, other=0.0)
                out_v = (tot.to(tl.float32) * sa[:, None] * sb[None, :]).to(
                    Out.dtype.element_ty
                )
                tl.store(
                    o_base + (rm_c[:, None] + M_OFF).to(tl.int64) * N + rn[None, :],
                    out_v,
                    (rm_c[:, None] < M) & (rn[None, :] < N),
                )
    else:
        p_base = Partial + ((batch * SPLIT_K + split).to(tl.int64) * (M * N))
        tl.store(
            p_base + rm[:, None].to(tl.int64) * N + rn[None, :],
            acc,
            (rm[:, None] < M) & (rn[None, :] < N),
        )


@libentry()
@triton.jit
def bmm_int8_triton_kernel(
    A,
    B,
    SA,
    SB,
    Out,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    SPLIT_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    TRANSPOSED_OUT: tl.constexpr,
    SPLIT_STORE: tl.constexpr,
    M_OFF: tl.constexpr,
    OUT_M: tl.constexpr,
    N_OFF: tl.constexpr,
    OUT_N: tl.constexpr,
    USE_INT64: tl.constexpr,
    IGLP_MODE: tl.constexpr,
    SCEN_ID: tl.constexpr,
):
    # SCEN_ID distinguishes compiler scenario options in libentry's constexpr key.
    batch = tl.program_id(2).to(tl.int64)
    pid = tl.program_id(0)
    split = tl.program_id(1)
    nm: tl.constexpr = triton.cdiv(M, BM)
    nn: tl.constexpr = triton.cdiv(N, BN)
    if GROUP_M <= 1:
        pm = pid % nm
        pn = pid // nm
    else:
        group = pid // (GROUP_M * nn)
        first_m = group * GROUP_M
        size_m = tl.minimum(nm - first_m, GROUP_M)
        local = pid % (GROUP_M * nn)
        pm = first_m + local % size_m
        pn = local // size_m

    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    ALIGNED_M: tl.constexpr = M % BM == 0
    ALIGNED_N: tl.constexpr = N % BN == 0
    am = (
        tl.max_contiguous(tl.multiple_of(rm, BM), BM)
        if ALIGNED_M
        else tl.where(rm < M, rm, 0)
    )
    bn = (
        tl.max_contiguous(tl.multiple_of(rn, BN), BN)
        if ALIGNED_N
        else tl.where(rn < N, rn, 0)
    )
    if USE_INT64:
        am = am.to(tl.int64)
        bn = bn.to(tl.int64)

    CHUNK: tl.constexpr = triton.cdiv(triton.cdiv(K, BK), SPLIT_K) * BK
    k_start = split * CHUNK
    rk = tl.max_contiguous(tl.multiple_of(tl.arange(0, BK), BK), BK)
    TOT_M: tl.constexpr = OUT_M if OUT_M > 0 else (N if TRANSPOSED_OUT else M)
    TOT_N: tl.constexpr = OUT_N if OUT_N > 0 else (M if TRANSPOSED_OUT else N)
    if TRANSPOSED_OUT:
        pa = A + batch * (TOT_N * K) + (am[:, None] + N_OFF) * K + k_start + rk[None, :]
        pb = B + batch * (TOT_M * K) + (bn[None, :] + M_OFF) * K + k_start + rk[:, None]
    else:
        pa = A + batch * (TOT_M * K) + (am[:, None] + M_OFF) * K + k_start + rk[None, :]
        pb = B + batch * (TOT_N * K) + (bn[None, :] + N_OFF) * K + k_start + rk[:, None]

    acc = tl.zeros((BM, BN), dtype=tl.int32)
    ALIGNED_K: tl.constexpr = K % (BK * SPLIT_K) == 0
    for i in range(CHUNK // BK):
        if IGLP_MODE == 1:
            tle.gpu.metax.iglp(0, -1, 2, -1, -1, 1, 5, -1)
        elif IGLP_MODE == 2:
            tle.gpu.metax.iglp(2, -1, 2, -1, -1, 1, 7, 8)
        elif IGLP_MODE == 3:
            tle.gpu.metax.iglp(2, -1, 2, -1, -1, 1, 5, 0)
        elif IGLP_MODE == 4:
            tle.gpu.metax.iglp(2, -1, 4, -1, -1, 2, 16, 8)
        if ALIGNED_K:
            a = tl.load(pa)
            b = tl.load(pb)
        else:
            km = k_start + i * BK + rk < K
            a = tl.load(pa, km[None, :], other=0)
            b = tl.load(pb, km[:, None], other=0)
        acc = tl.dot(a, b, acc, out_dtype=tl.int32)
        pa += BK
        pb += BK

    ALIGNED_OUT: tl.constexpr = ALIGNED_M and ALIGNED_N
    if SPLIT_K == 1 and TRANSPOSED_OUT and BM == 256 and BN == 256:
        # Split raw INT32 accumulator along axis 1 (M) before FP32 scaling
        # and transpose each (256, 64) slice to (64, 256) so stores issue
        # coalesced 512-byte rows with zero register spills.
        base = Out + batch * (TOT_M * TOT_N)
        sa = (
            tl.load(SA + batch * TOT_N + (rm + N_OFF))
            if ALIGNED_M
            else tl.load(SA + batch * TOT_N + (rm + N_OFF), rm < M, other=0.0)
        )
        a01, a23 = tl.split(tl.permute(tl.reshape(acc, (256, 2, 128)), (0, 2, 1)))
        a0, a1 = tl.split(tl.permute(tl.reshape(a01, (256, 2, 64)), (0, 2, 1)))
        a2, a3 = tl.split(tl.permute(tl.reshape(a23, (256, 2, 64)), (0, 2, 1)))
        rm_h = (
            tl.max_contiguous(tl.multiple_of(rm + N_OFF, 256), 256)
            if (ALIGNED_M and (N_OFF % 256 == 0))
            else (rm + N_OFF)
        )
        rr0 = pn * 256 + tl.arange(0, 64)
        for ci in tl.static_range(4):
            ap = a0 if ci == 0 else (a1 if ci == 1 else (a2 if ci == 2 else a3))
            rr = rr0 + ci * 64
            sb_c = (
                tl.load(SB + batch * TOT_M + (rr + M_OFF))
                if ALIGNED_N
                else tl.load(SB + batch * TOT_M + (rr + M_OFF), rr < N, other=0.0)
            )
            vc = tl.trans(
                (ap.to(tl.float32) * sb_c[None, :] * sa[:, None]).to(
                    Out.dtype.element_ty
                )
            )
            ptr = base + (rr[:, None] + M_OFF).to(tl.int64) * TOT_N + rm_h[None, :]
            if ALIGNED_OUT:
                tl.store(ptr, vc, eviction_policy="evict_first")
            else:
                tl.store(
                    ptr,
                    vc,
                    (rr[:, None] < N) & (rm[None, :] < M),
                    eviction_policy="evict_first",
                )
    elif SPLIT_K == 1 and TRANSPOSED_OUT:
        base = Out + batch * (TOT_M * TOT_N)
        sa = tl.load(SA + batch * TOT_N + (rm + N_OFF), rm < M, other=0.0)
        sb = tl.load(SB + batch * TOT_M + (rn + M_OFF), rn < N, other=0.0)
        val = (acc.to(tl.float32) * sb[None, :] * sa[:, None]).to(Out.dtype.element_ty)
        tl.store(
            base + (rn[None, :] + M_OFF).to(tl.int64) * TOT_N + (rm[:, None] + N_OFF),
            val,
            (rm[:, None] < M) & (rn[None, :] < N),
        )
    elif SPLIT_K == 1 and BM == 256 and BN == 256:
        base = Out + batch * (TOT_M * TOT_N)
        sb = (
            tl.load(SB + batch * TOT_N + (rn + N_OFF))
            if ALIGNED_N
            else tl.load(SB + batch * TOT_N + (rn + N_OFF), rn < N, other=0.0)
        )
        a01, a23 = tl.split(tl.permute(tl.reshape(acc, (2, 128, 256)), (1, 2, 0)))
        a0, a1 = tl.split(tl.permute(tl.reshape(a01, (2, 64, 256)), (1, 2, 0)))
        a2, a3 = tl.split(tl.permute(tl.reshape(a23, (2, 64, 256)), (1, 2, 0)))
        rn_h = (
            tl.max_contiguous(tl.multiple_of(rn + N_OFF, 256), 256)
            if (ALIGNED_N and (N_OFF % 256 == 0))
            else (rn + N_OFF)
        )
        rr0 = pm * 256 + tl.arange(0, 64)
        for ci in tl.static_range(4):
            ap = a0 if ci == 0 else (a1 if ci == 1 else (a2 if ci == 2 else a3))
            rr = rr0 + ci * 64
            sa_c = (
                tl.load(SA + batch * TOT_M + (rr + M_OFF))
                if ALIGNED_M
                else tl.load(SA + batch * TOT_M + (rr + M_OFF), rr < M, other=0.0)
            )
            vc = (ap.to(tl.float32) * sa_c[:, None] * sb[None, :]).to(
                Out.dtype.element_ty
            )
            ptr = base + (rr[:, None] + M_OFF).to(tl.int64) * TOT_N + rn_h[None, :]
            if ALIGNED_OUT:
                tl.store(ptr, vc, eviction_policy="evict_first")
            else:
                tl.store(
                    ptr,
                    vc,
                    (rr[:, None] < M) & (rn[None, :] < N),
                    eviction_policy="evict_first",
                )
    elif SPLIT_K == 1:
        base = Out + batch * (TOT_M * TOT_N)
        sa = tl.load(SA + batch * TOT_M + (rm + M_OFF), rm < M, other=0.0)
        sb = tl.load(SB + batch * TOT_N + (rn + N_OFF), rn < N, other=0.0)
        val = (acc.to(tl.float32) * sa[:, None] * sb[None, :]).to(Out.dtype.element_ty)
        tl.store(
            base + (rm[:, None] + M_OFF).to(tl.int64) * TOT_N + (rn[None, :] + N_OFF),
            val,
            (rm[:, None] < M) & (rn[None, :] < N),
        )
    else:
        base = Out + ((batch * SPLIT_K + split).to(tl.int64) * (M * N))
        if SPLIT_STORE:
            top, bot = tl.split(
                tl.permute(tl.reshape(acc, (2, BM // 2, BN)), (1, 2, 0))
            )
            rr = pm * BM + tl.arange(0, BM // 2)
            tl.store(
                base + rr[:, None].to(tl.int64) * N + rn[None, :],
                top,
                (rr[:, None] < M) & (rn[None, :] < N),
            )
            rr += BM // 2
            tl.store(
                base + rr[:, None].to(tl.int64) * N + rn[None, :],
                bot,
                (rr[:, None] < M) & (rn[None, :] < N),
            )
        else:
            tl.store(
                base + rm[:, None].to(tl.int64) * N + rn[None, :],
                acc,
                (rm[:, None] < M) & (rn[None, :] < N),
            )


@libentry()
@triton.jit
def bmm_int8_reduce_split_kernel(
    Partial,
    SA,
    SB,
    Out,
    M: tl.constexpr,
    N: tl.constexpr,
    SPLITS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    batch = tl.program_id(1).to(tl.int64)
    x = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    sk = tl.arange(0, triton.next_power_of_2(SPLITS))
    in_bounds = x < M * N
    vals = tl.load(
        Partial + (batch * SPLITS + sk[:, None]).to(tl.int64) * (M * N) + x[None, :],
        (sk[:, None] < SPLITS) & in_bounds[None, :],
        other=0,
    )
    total = tl.sum(vals, 0).to(tl.float32)
    sa = tl.load(SA + batch * M + x // N, in_bounds, other=0.0)
    sb = tl.load(SB + batch * N + x % N, in_bounds, other=0.0)
    tl.store(
        Out + batch * (M * N) + x,
        (total * sa * sb).to(Out.dtype.element_ty),
        in_bounds,
    )


def _select_tle_config(batch: int, rows: int, cols: int, k: int):
    # Returns (BM, BN, BK, stages, split_k, single_kernel, wm, wn, group_m,
    # reuse_after_load, unroll_stages) or None when standard Triton path wins.
    if not _HAS_METAX_TLE or k < 128 or cols < 64:
        return None
    if batch == 1 and cols == 1024 and k == 4096:
        if rows <= 16:
            return (16, 32, 128, 3, 6, True, 1, 2, 1, True, True)
        if rows <= 32:
            return (32, 64, 256, 2, 4, True, 2, 2, 1, False, True)
        if rows <= 48:
            return (16, 64, 128, 2, 4, True, 1, 4, 1, False, True)
        if rows <= 64:
            return (32, 32, 128, 2, 3, True, 2, 2, 1, False, False)
        if rows <= 96:
            return (32, 32, 128, 4, 2, True, 2, 2, 1, False, False)
        if rows <= 128:
            return (64, 64, 128, 4, 3, True, 2, 2, 2, False, False)
        if rows <= 152:
            return (64, 64, 128, 2, 4, False, 2, 2, 1, False, True)
        if rows <= 192:
            return (64, 64, 128, 3, 2, True, 2, 2, 1, False, False)
        if rows <= 256:
            return (64, 64, 128, 2, 3, True, 2, 2, 1, False, False)
        if rows <= 384:
            return (64, 64, 128, 4, 1, False, 2, 2, 1, False, False)
        if rows <= 416:
            # 32x64x128 maps M=400..416 to exactly 208 CTAs (2.00 waves on 104 SMs).
            return (32, 64, 128, 2, 1, False, 2, 2, 4, False, True)
        if 480 < rows <= 512:
            # 64x64x128 runs in one kernel (128 CTAs) and beats 2-kernel
            # Split-K on both CG and Eager for M=496..512.
            return (64, 64, 128, 2, 1, False, 2, 2, 4, False, True)
        return None
    if 128 <= k <= 512 and cols >= 2048 and rows >= 128:
        # Wide-N small-K shapes (e.g. 448x7168x256) need BK=64 so K has >=4
        # stages to hide global latency via TLE async copies.
        return (64, 128, 64, 2, 1, False, 2, 2, 4, False, True)
    if batch > 1 and cols == 1024 and k == 4096 and rows <= 256:
        bm, bn, bk = (32, 64, 128) if rows <= 64 else (64, 64, 128)
        tiles = batch * triton.cdiv(rows, bm) * triton.cdiv(cols, bn)
        sk = 3 if tiles <= 32 else (2 if tiles <= 64 else 1)
        return (bm, bn, bk, 2, sk, sk > 1, 2, 2, 1, False, sk == 1)
    if rows <= 384 and k >= 256 and cols >= 64:
        bm = 32 if rows <= 64 else 64
        bn = 64
        bk = 128
        tiles = batch * triton.cdiv(rows, bm) * triton.cdiv(cols, bn)
        k_tiles = triton.cdiv(k, bk)
        sk = 1
        if tiles < 96 and k_tiles >= 4:
            for cand in (4, 3, 2):
                if (
                    k_tiles >= cand
                    and (cand - 1) * triton.cdiv(k_tiles, cand) < k_tiles
                    and tiles * cand <= 208
                ):
                    sk = cand
                    break
        return (bm, bn, bk, 2, sk, sk > 1, 2, 2, 1, False, False)
    return None


def _launch_tle_slice(
    A: torch.Tensor,
    B: torch.Tensor,
    A_scale: torch.Tensor,
    B_scale: torch.Tensor,
    out: torch.Tensor,
    batch: int,
    M: int,
    N: int,
    K: int,
    tle_cfg,
    m_off: int,
    out_m: int,
    use_int64: bool,
) -> bool:
    (
        bm,
        bn,
        bk,
        stages,
        split_k,
        single_kernel,
        wm,
        wn,
        group_m,
        reuse_after_load,
        unroll_stages,
    ) = tle_cfg
    tiles = triton.cdiv(M, bm) * triton.cdiv(N, bn)
    total_tiles = batch * tiles
    partial_elems = (
        total_tiles * split_k * bm * bn if single_kernel else batch * split_k * M * N
    )
    if split_k > 1 and partial_elems * 4 > MAX_SPLITK_WORKSPACE_BYTES:
        return False
    if split_k > 1:
        partial, locks = _get_splitk_workspace(
            A.device, partial_elems, total_tiles if single_kernel else 1
        )
    else:
        partial = locks = None
    smem_a, smem_b, mma_enc, dot_a, dot_b = _tle_layouts(wm, wn, bk)
    chunk_red = 1 if bm * bn <= 64 * 64 else 2
    bmm_int8_tle_kernel[(tiles, split_k, batch)](
        A,
        B,
        A_scale,
        B_scale,
        out,
        partial,
        locks,
        M,
        N,
        K,
        bm,
        bn,
        bk,
        stages,
        split_k,
        single_kernel,
        group_m,
        chunk_red,
        reuse_after_load,
        unroll_stages,
        m_off,
        out_m,
        use_int64,
        smem_a,
        smem_b,
        mma_enc,
        dot_a,
        dot_b,
        num_warps=wm * wn,
        num_stages=1,
        pipeline="",
        enable_fp_fusion=False,
    )
    if split_k > 1 and not single_kernel:
        rblk = 1024 if M >= 128 else (512 if M >= 32 else 256)
        rw = 4 if M >= 128 else (2 if M >= 32 else 1)
        bmm_int8_reduce_split_kernel[(triton.cdiv(M * N, rblk), batch)](
            partial,
            A_scale,
            B_scale,
            out,
            M,
            N,
            split_k,
            rblk,
            num_warps=rw,
            enable_fp_fusion=False,
        )
    return True


def _launch_triton_slice(
    A: torch.Tensor,
    B: torch.Tensor,
    A_scale: torch.Tensor,
    B_scale: torch.Tensor,
    out: torch.Tensor,
    batch: int,
    M: int,
    N: int,
    K: int,
    bm: int,
    bn: int,
    bk: int,
    warps: int,
    group_m: int,
    transposed_out: bool,
    m_off: int,
    out_m: int,
    use_int64: bool,
    iglp_mode: int,
    n_off: int = 0,
    out_n: int = 0,
) -> None:
    tiles = triton.cdiv(M, bm) * triton.cdiv(N, bn)
    iglp = iglp_mode if _HAS_METAX_IGLP else 0
    bmm_int8_triton_kernel[(tiles, 1, batch)](
        A,
        B,
        A_scale,
        B_scale,
        out,
        M,
        N,
        K,
        bm,
        bn,
        bk,
        1,
        group_m,
        transposed_out,
        False,
        m_off,
        out_m,
        n_off,
        out_n,
        use_int64,
        iglp,
        0,
        num_warps=warps,
        num_stages=2,
        pipeline="basic",
        enable_fp_fusion=False,
    )


def _run_c550_fast(
    A: torch.Tensor,
    B: torch.Tensor,
    A_scale: torch.Tensor,
    B_scale: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    batch, M, K = A.shape
    N = B.shape[2]
    use_int64 = max((M + 256) * K, (N + 256) * K, (M + 256) * N) >= 2**31

    if M == 1 and N >= 256 and K >= 512:
        pow2_direct = K <= 4096 and (K & (K - 1)) == 0
        bn = 1 if pow2_direct else 2
        bk = K if pow2_direct else min(4096, max(64, triton.next_power_of_2(K)))
        warps = 2 if pow2_direct else 1
        gemv_int64 = use_int64 or (batch * max(M * K, N * K, M * N) >= 2**31)
        bmm_int8_gemv_kernel[(1, triton.cdiv(N, bn), batch)](
            A,
            B,
            A_scale,
            B_scale,
            out,
            M,
            N,
            K,
            bn,
            bk,
            not pow2_direct,
            gemv_int64,
            num_warps=warps,
            num_stages=1,
            pipeline="basic",
            enable_fp_fusion=False,
        )
        return out

    # FlagTree TLE async-copy path requires 16-byte alignment for vec=16 copies.
    tle_aligned = (
        K % 16 == 0
        and A.data_ptr() % 16 == 0
        and B.data_ptr() % 16 == 0
        and (batch == 1 or ((M * K) % 16 == 0 and (N * K) % 16 == 0))
    )
    tle_cfg = _select_tle_config(batch, M, N, K) if tle_aligned else None
    if tle_cfg is not None:
        launched = _launch_tle_slice(
            A, B, A_scale, B_scale, out, batch, M, N, K, tle_cfg, 0, 0, use_int64
        )
        if launched:
            return out

    low_prec_out = out.dtype in (torch.bfloat16, torch.float16)
    if batch == 1 and N == 1024 and K == 4096 and 416 < M <= 480:
        bm, bn, bk, sk = 128, 128, 128, 3
        tiles = triton.cdiv(M, bm) * triton.cdiv(N, bn)
        partial, _ = _get_splitk_workspace(A.device, sk * M * N, 1)
        bmm_int8_triton_kernel[(tiles, sk, 1)](
            A,
            B,
            A_scale,
            B_scale,
            partial,
            M,
            N,
            K,
            bm,
            bn,
            bk,
            sk,
            1,
            False,
            True,
            0,
            0,
            0,
            0,
            use_int64,
            0,
            1,
            num_warps=8,
            num_stages=2,
            pipeline="basic",
            scenario="storeCoalesce",
            enable_fp_fusion=False,
        )
        bmm_int8_reduce_split_kernel[(triton.cdiv(M * N, 1024), 1)](
            partial,
            A_scale,
            B_scale,
            out,
            M,
            N,
            sk,
            1024,
            num_warps=4,
            enable_fp_fusion=False,
        )
        return out

    # Wave-aligned Split-Wave on 104-SM C550 eliminates partial-wave tails:
    # - M >= 15360: 13312 rows = 208 CTAs (2.00w) of 4-way SWAP 256x256x64 + tail
    # - 3328 < M <= 4352: 3328 rows = 104 CTAs (1.00w) of 256x128x64 + TLE tail
    # - 1664 < M <= 2560: 1664 rows = 104 CTAs (1.00w) of 128x128x128 + TLE tail
    if batch == 1 and N == 1024 and K == 4096 and M >= 15360 and low_prec_out:
        m1 = 13312
        _launch_triton_slice(
            B.transpose(1, 2),
            A.transpose(1, 2),
            B_scale,
            A_scale,
            out,
            1,
            N,
            m1,
            K,
            256,
            256,
            64,
            8,
            8,
            True,
            0,
            M,
            use_int64,
            2,
        )
        _launch_triton_slice(
            A,
            B,
            A_scale,
            B_scale,
            out,
            1,
            M - m1,
            N,
            K,
            256,
            128,
            64,
            8,
            8,
            False,
            m1,
            M,
            use_int64,
            1,
        )
        return out

    # N-split eliminates 256-col padding waste when a large-M wide-N matrix has
    # a small 64-col remainder (e.g. 16384x2112x7168 = 2048 + 64 cols).
    if (
        batch == 1
        and M >= 15360
        and N >= 2048
        and N % 256 == 64
        and K >= 4096
        and low_prec_out
    ):
        n1 = (N // 256) * 256
        n2 = N - n1
        _launch_triton_slice(
            B.transpose(1, 2),
            A.transpose(1, 2),
            B_scale,
            A_scale,
            out,
            1,
            n1,
            M,
            K,
            256,
            256,
            64,
            8,
            8,
            True,
            0,
            M,
            use_int64,
            2,
            0,
            N,
        )
        _launch_triton_slice(
            A,
            B,
            A_scale,
            B_scale,
            out,
            1,
            M,
            n2,
            K,
            128,
            64,
            128,
            4,
            1,
            False,
            0,
            M,
            use_int64,
            4,
            n1,
            N,
        )
        return out

    if batch == 1 and N == 1024 and K == 4096 and _HAS_METAX_TLE and tle_aligned:
        if 3328 < M <= 4352:
            m1 = 3328
            m2 = M - m1
            _launch_triton_slice(
                A,
                B,
                A_scale,
                B_scale,
                out,
                1,
                m1,
                N,
                K,
                256,
                128,
                64,
                8,
                8,
                False,
                0,
                M,
                use_int64,
                1,
            )
            if m2 <= 512:
                tiles_t = triton.cdiv(m2, 128) * triton.cdiv(N, 128)
                partial_t, _ = _get_splitk_workspace(A.device, 3 * m2 * N, 1)
                bmm_int8_triton_kernel[(tiles_t, 3, 1)](
                    A,
                    B,
                    A_scale,
                    B_scale,
                    partial_t,
                    m2,
                    N,
                    K,
                    128,
                    128,
                    128,
                    3,
                    1,
                    False,
                    True,
                    m1,
                    M,
                    0,
                    0,
                    use_int64,
                    0,
                    1,
                    num_warps=8,
                    num_stages=2,
                    pipeline="basic",
                    scenario="storeCoalesce",
                    enable_fp_fusion=False,
                )
                sa_tail = A_scale.reshape(1, M)[:, m1:M]
                bmm_int8_reduce_split_kernel[(triton.cdiv(m2 * N, 1024), 1)](
                    partial_t,
                    sa_tail,
                    B_scale,
                    out[:, m1:M, :],
                    m2,
                    N,
                    3,
                    1024,
                    num_warps=4,
                    enable_fp_fusion=False,
                )
                return out
            tail_cfg = (64, 64, 128, 2, 1, False, 2, 2, 1, False, True)
            _launch_tle_slice(
                A, B, A_scale, B_scale, out, 1, m2, N, K, tail_cfg, m1, M, use_int64
            )
            return out
        if 1664 < M <= 2560:
            m1 = 1664
            _launch_triton_slice(
                A,
                B,
                A_scale,
                B_scale,
                out,
                1,
                m1,
                N,
                K,
                128,
                128,
                128,
                8,
                8,
                False,
                0,
                M,
                use_int64,
                4,
            )
            tail_cfg = (64, 64, 128, 4, 1, False, 2, 2, 1, False, False)
            _launch_tle_slice(
                A, B, A_scale, B_scale, out, 1, M - m1, N, K, tail_cfg, m1, M, use_int64
            )
            return out

    if (
        (N == 1024 and K == 4096 and M >= 8192)
        or (N >= 4096 and K == 1024 and M >= 8192)
    ) and low_prec_out:
        _launch_triton_slice(
            B.transpose(1, 2),
            A.transpose(1, 2),
            B_scale,
            A_scale,
            out,
            batch,
            N,
            M,
            K,
            256,
            256,
            64,
            8,
            8,
            True,
            0,
            0,
            use_int64,
            2,
        )
        return out

    if N >= 1024 and K >= 1024 and M >= 4096 and low_prec_out:
        bm, bn, bk, warps, iglp = 256, 256, 64, 8, 2
    elif N >= 1024 and K >= 1024 and M >= 1536:
        bm, bn, bk, warps, iglp = 256, 128, 64, 8, 4
    elif M >= 128 and N >= 128 and K >= 128:
        bm, bn, bk, warps, iglp = 128, 128, 128, 8, 3
    else:
        bm = 32 if M <= 64 else 64
        bn = 64
        bk = 128 if K >= 128 else 64
        warps, iglp = 4, 0

    _launch_triton_slice(
        A,
        B,
        A_scale,
        B_scale,
        out,
        batch,
        M,
        N,
        K,
        bm,
        bn,
        bk,
        warps,
        8 if M >= 512 else 1,
        False,
        0,
        0,
        use_int64,
        iglp,
    )
    return out


def bmm_w8a8(
    activation: torch.Tensor,
    weight: torch.Tensor,
    activation_scale: torch.Tensor,
    weight_scale: torch.Tensor,
    out_dtype: torch.dtype = torch.bfloat16,
    out: torch.Tensor | None = None,
    *,
    block_size=(128, 128, 128),
    config=None,
) -> torch.Tensor:
    """Channel-wise batched W8A8 matrix multiplication on MetaX.

    A has shape (batch, M, K), B has shape (batch, K, N). A_scale is
    (batch, M) or (batch, M, 1); B_scale is (batch, N) or (batch, 1, N).
    INT8 accumulates in INT32. Scales are applied in FP32 before
    casting to out_dtype.
    block_size is retained for API compatibility and is unused here.
    """
    A, B = activation, weight
    A_scale, B_scale = activation_scale, weight_scale
    if (
        A.ndim != 3
        or B.ndim != 3
        or A.shape[0] != B.shape[0]
        or A.shape[2] != B.shape[1]
    ):
        raise ValueError("Expected compatible batched matrices")
    batch, M, K = A.shape
    N = B.shape[2]
    sa_shape = A_scale.shape
    sb_shape = B_scale.shape
    if (sa_shape != (batch, M) and sa_shape != (batch, M, 1)) or (
        sb_shape != (batch, N) and sb_shape != (batch, 1, N)
    ):
        raise ValueError("Expected per-row A scales and per-output-channel B scales")
    if A.dtype != torch.int8 or B.dtype != torch.int8:
        raise TypeError("Operands must both have INT8 dtype")
    if out_dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise TypeError("Expected FP16, BF16 or FP32 output")
    dev = A.device
    if dev != B.device or dev != A_scale.device or dev != B_scale.device:
        raise ValueError("Inputs must share a device")
    if not A_scale.dtype.is_floating_point or not B_scale.dtype.is_floating_point:
        raise TypeError("Scales must be floating point")
    if out is None:
        out = torch.empty((batch, M, N), device=dev, dtype=out_dtype)
    elif out.shape != (batch, M, N) or out.dtype != out_dtype or out.device != dev:
        raise ValueError("Invalid output tensor")
    if batch * M * N == 0:
        return out
    if (
        config is None
        and 0 < K <= MAX_INT32_REDUCTION
        and N >= 64
        and K >= 64
        and A.is_contiguous()
        and B.stride() == (K * N, 1, K)
        and out.is_contiguous()
        and A_scale.dtype == torch.float32
        and B_scale.dtype == torch.float32
        and A_scale.is_contiguous()
        and B_scale.is_contiguous()
    ):
        dev_idx = dev.index
        if dev_idx is None or dev_idx == torch.cuda.current_device():
            return _run_c550_fast(A, B, A_scale, B_scale, out)
        with torch_device_fn.device(dev):
            return _run_c550_fast(A, B, A_scale, B_scale, out)
    return triton_bmm_w8a8(
        A, B, A_scale, B_scale, out_dtype, out, block_size=block_size, config=config
    )
