# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from contextlib import contextmanager
import logging

import torch
import triton
import triton.language as tl

from flag_gems.ops.zeros import zero_
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

try:
    from triton import knobs as _triton_knobs

    _HCU_KNOBS = _triton_knobs.hcu
except (ImportError, AttributeError):
    _HCU_KNOBS = None

logger = logging.getLogger(__name__)

MAX_INT32_REDUCTION = (2**31 - 1) // (128 * 128)
MAX_SPLITK_WORKSPACE_BYTES = 128 * 1024 * 1024

# Per-(device_index, stream_ptr) reusable workspace for single-kernel Split-K so
# HIPGraph capture and replay perform zero dynamic allocations or lock memsets.
_SPLITK_WORKSPACES: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}


@contextmanager
def _block_pingpong_scope(enabled: bool):
    # Temporarily enable Triton HCU block ping-pong scheduling during kernel
    # compilation so 2-CTA/CU warps emit overlapped s_setprio pipelines without
    # mutating global compiler knobs for unrelated operators.
    if not enabled or _HCU_KNOBS is None:
        yield
        return
    prev = _HCU_KNOBS.use_block_pingpong
    _HCU_KNOBS.use_block_pingpong = True
    try:
        yield
    finally:
        _HCU_KNOBS.use_block_pingpong = prev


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


@libentry()
@triton.jit
def bmm_int8_gemv_kernel(
    A,
    W,
    AS,
    WS,
    O,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    batch = tl.program_id(2)
    row = tl.program_id(0)
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    a_base = A + batch.to(tl.int64) * (M * K) + row.to(tl.int64) * K
    w_base = W + batch.to(tl.int64) * (N * K)
    col_mask = cols < N
    acc = tl.zeros((BN,), dtype=tl.int32)
    for k0 in range(0, K, BK):
        kk = k0 + rk
        k_mask = kk < K
        a = tl.load(a_base + kk, k_mask, other=0).to(tl.int32)
        w = tl.load(
            w_base + cols[:, None].to(tl.int64) * K + kk[None, :],
            col_mask[:, None] & k_mask[None, :],
            other=0,
        ).to(tl.int32)
        acc += tl.sum(a[None, :] * w, axis=1)
    a_scale = tl.load(AS + batch * M + row)
    w_scale = tl.load(WS + batch * N + cols, col_mask, other=0.0)
    val = (acc.to(tl.float32) * a_scale * w_scale).to(O.dtype.element_ty)
    tl.store(
        O + batch.to(tl.int64) * (M * N) + row.to(tl.int64) * N + cols, val, col_mask
    )


@libentry()
@triton.jit
def bmm_int8_splitk_kernel(
    A,
    W,
    AS,
    WS,
    O,
    Partial,
    Locks,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    SPLIT_K: tl.constexpr,
    STAGES: tl.constexpr,
    GROUP_M: tl.constexpr,
    DUAL_ACC: tl.constexpr,
    ROW_OFF: tl.constexpr,
    OUT_M: tl.constexpr,
    USE_INT64: tl.constexpr,
):
    # Supports both single-accumulator (for 2-CTA/CU block ping-pong) and
    # dual-accumulator (HK = BK // 2) K-loops on gfx936. When SPLIT_K > 1,
    # each split commits its INT32 tile via L2-coherent .cg store and the last
    # arriving split fuses INT32 reduction, FP32 scaling, and lock reset.
    batch = tl.program_id(2)
    pid = tl.program_id(0)
    split = tl.program_id(1)
    pm_n: tl.constexpr = triton.cdiv(M, BM)
    pn_n: tl.constexpr = triton.cdiv(N, BN)
    if GROUP_M <= 1:
        im = pid % pm_n
        jn = pid // pm_n
    else:
        group = pid // (GROUP_M * pn_n)
        first = group * GROUP_M
        size = tl.minimum(pm_n - first, GROUP_M)
        im = first + (pid % (GROUP_M * pn_n)) % size
        jn = (pid % (GROUP_M * pn_n)) // size

    rm = im * BM + tl.arange(0, BM)
    rn = jn * BN + tl.arange(0, BN)
    TOT_M: tl.constexpr = OUT_M if OUT_M > 0 else M
    CHUNK: tl.constexpr = triton.cdiv(triton.cdiv(K, BK), SPLIT_K) * BK
    k_start = split * CHUNK
    ALIGNED_K: tl.constexpr = K % (BK * SPLIT_K) == 0
    ALIGNED_M: tl.constexpr = M % BM == 0
    ALIGNED_N: tl.constexpr = N % BN == 0

    am = (rm if ALIGNED_M else tl.where(rm < M, rm, 0)) + ROW_OFF
    bn = rn if ALIGNED_N else tl.where(rn < N, rn, 0)
    if USE_INT64:
        am = am.to(tl.int64)
        bn = bn.to(tl.int64)
    a_base = A + batch.to(tl.int64) * (TOT_M * K)
    w_base = W + batch.to(tl.int64) * (N * K)
    o_base = O + batch.to(tl.int64) * (TOT_M * N)

    if DUAL_ACC:
        HK: tl.constexpr = BK // 2
        rk = tl.arange(0, HK)
        acc0 = tl.zeros((BM, BN), dtype=tl.int32)
        acc1 = tl.zeros((BM, BN), dtype=tl.int32)
        for start in tl.range(0, CHUNK // BK, num_stages=STAGES):
            k0 = k_start + start * BK + rk
            k1 = k0 + HK
            if ALIGNED_K:
                a0 = tl.load(a_base + am[:, None] * K + k0[None, :])
                w0 = tl.load(w_base + bn[None, :] * K + k0[:, None])
                a1 = tl.load(a_base + am[:, None] * K + k1[None, :])
                w1 = tl.load(w_base + bn[None, :] * K + k1[:, None])
            else:
                a0 = tl.load(
                    a_base + am[:, None] * K + k0[None, :], k0[None, :] < K, other=0
                )
                w0 = tl.load(
                    w_base + bn[None, :] * K + k0[:, None], k0[:, None] < K, other=0
                )
                a1 = tl.load(
                    a_base + am[:, None] * K + k1[None, :], k1[None, :] < K, other=0
                )
                w1 = tl.load(
                    w_base + bn[None, :] * K + k1[:, None], k1[:, None] < K, other=0
                )
            acc0 = tl.dot(a0, w0, acc0, out_dtype=tl.int32)
            acc1 = tl.dot(a1, w1, acc1, out_dtype=tl.int32)
        acc = acc0 + acc1
    else:
        rk = tl.arange(0, BK)
        pa = a_base + am[:, None] * K + k_start + rk[None, :]
        pw = w_base + bn[None, :] * K + k_start + rk[:, None]
        acc = tl.zeros((BM, BN), dtype=tl.int32)
        for start in tl.range(0, CHUNK // BK, num_stages=STAGES):
            if ALIGNED_K:
                a = tl.load(pa)
                w = tl.load(pw)
            else:
                kk = k_start + start * BK + rk
                a = tl.load(pa, kk[None, :] < K, other=0)
                w = tl.load(pw, kk[:, None] < K, other=0)
            acc = tl.dot(a, w, acc, out_dtype=tl.int32)
            pa += BK
            pw += BK

    rm_g = rm + ROW_OFF
    rm_o = rm_g.to(tl.int64) if USE_INT64 else rm_g
    rn_o = rn.to(tl.int64) if USE_INT64 else rn
    tile_id = batch * (pm_n * pn_n) + pid
    rl = tl.arange(0, BM)
    cl = tl.arange(0, BN)
    p_tile = Partial + (tile_id * SPLIT_K + split).to(tl.int64) * (BM * BN)
    tl.store(p_tile + rl[:, None] * BN + cl[None, :], acc, cache_modifier=".cg")
    tl.debug_barrier()

    done = tl.atomic_add(Locks + tile_id, 1, sem="acq_rel", scope="gpu")
    if done == SPLIT_K - 1:
        tl.atomic_xchg(Locks + tile_id, 0, sem="release", scope="gpu")
        tot = tl.zeros((BM, BN), dtype=tl.int32)
        p_base = Partial + tile_id.to(tl.int64) * (SPLIT_K * BM * BN)
        for s in tl.static_range(SPLIT_K):
            tot += tl.load(
                p_base + s * (BM * BN) + rl[:, None] * BN + cl[None, :],
                cache_modifier=".cg",
            )
        a_scale = tl.load(AS + batch * TOT_M + rm_g, rm < M, other=0.0)
        w_scale = tl.load(WS + batch * N + rn, rn < N, other=0.0)
        val = (tot.to(tl.float32) * a_scale[:, None] * w_scale[None, :]).to(
            O.dtype.element_ty
        )
        if ALIGNED_M and ALIGNED_N:
            tl.store(o_base + rm_o[:, None] * N + rn_o[None, :], val)
        else:
            tl.store(
                o_base + rm_o[:, None] * N + rn_o[None, :],
                val,
                (rm[:, None] < M) & (rn[None, :] < N),
            )


@libentry()
@triton.jit
def bmm_channel_int8_kernel(
    A,
    W,
    AS,
    WS,
    O,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GROUP_M: tl.constexpr,
    STAGES: tl.constexpr,
    ALIGNED_M: tl.constexpr,
    ALIGNED_N: tl.constexpr,
    ALIGNED_K: tl.constexpr,
    ROW_OFF: tl.constexpr,
    OUT_M: tl.constexpr,
    USE_INT64: tl.constexpr,
):
    batch = tl.program_id(1)
    pid = tl.program_id(0)
    nm: tl.constexpr = triton.cdiv(M, BM)
    nn: tl.constexpr = triton.cdiv(N, BN)
    group = pid // (GROUP_M * nn)
    first_m = group * GROUP_M
    size_m = tl.minimum(nm - first_m, GROUP_M)
    local = pid % (GROUP_M * nn)
    pm = first_m + local % size_m
    pn = local // size_m

    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    TOT_M: tl.constexpr = OUT_M if OUT_M > 0 else M
    am = (rm if ALIGNED_M else tl.where(rm < M, rm, 0)) + ROW_OFF
    bn = rn if ALIGNED_N else tl.where(rn < N, rn, 0)
    if USE_INT64:
        am = am.to(tl.int64)
        bn = bn.to(tl.int64)

    a_base = A + batch.to(tl.int64) * (TOT_M * K)
    w_base = W + batch.to(tl.int64) * (N * K)
    o_base = O + batch.to(tl.int64) * (TOT_M * N)

    pa = a_base + am[:, None] * K + rk[None, :]
    pw = w_base + bn[None, :] * K + rk[:, None]
    acc = tl.zeros((BM, BN), dtype=tl.int32)
    for kb in tl.range(0, triton.cdiv(K, BK), num_stages=STAGES):
        if ALIGNED_K:
            a = tl.load(pa)
            w = tl.load(pw)
        else:
            kk = kb * BK + rk
            a = tl.load(pa, kk[None, :] < K, other=0)
            w = tl.load(pw, kk[:, None] < K, other=0)
        acc = tl.dot(a, w, acc, out_dtype=tl.int32)
        pa += BK
        pw += BK

    rm_g = rm + ROW_OFF
    a_scale = tl.load(AS + batch * TOT_M + rm_g, rm < M, other=0.0)
    w_scale = tl.load(WS + batch * N + rn, rn < N, other=0.0)
    val = (acc.to(tl.float32) * a_scale[:, None] * w_scale[None, :]).to(
        O.dtype.element_ty
    )
    rm_o = rm_g.to(tl.int64) if USE_INT64 else rm_g
    rn_o = rn.to(tl.int64) if USE_INT64 else rn
    if ALIGNED_M and ALIGNED_N:
        tl.store(o_base + rm_o[:, None] * N + rn_o[None, :], val)
    else:
        tl.store(
            o_base + rm_o[:, None] * N + rn_o[None, :],
            val,
            (rm[:, None] < M) & (rn[None, :] < N),
        )


@libentry()
@triton.jit
def bmm_channel_int8_persist_swap_kernel(
    W,
    A,
    WS,
    AS,
    O,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    NUM_CTAS: tl.constexpr,
    ALIGNED_M: tl.constexpr,
    ALIGNED_N: tl.constexpr,
    ROW_OFF: tl.constexpr,
):
    # Persistent 160-CTA (2 CTAs/CU on 80-CU BW1000) N-pinned swapped GEMM for
    # batch=1 narrow-N shapes keeps 4 MiB weights L2-resident across M tiles
    # and removes wave-boundary stalls while keeping VGPRs <= 198 (32 KiB LDS).
    pid = tl.program_id(0)
    nm: tl.constexpr = triton.cdiv(M, 128)
    nn: tl.constexpr = triton.cdiv(N, 128)
    total_tiles: tl.constexpr = nm * nn
    rk = tl.max_contiguous(tl.multiple_of(tl.arange(0, 128), 128), 128)

    tile_id = pid
    while tile_id < total_tiles:
        pn = tile_id % nn
        pm = tile_id // nn
        rn = pn * 128 + tl.arange(0, 128)
        rm = pm * 128 + tl.arange(0, 128)
        am = (
            tl.max_contiguous(tl.multiple_of(rn, 128), 128)
            if ALIGNED_N
            else tl.where(rn < N, rn, 0)
        )
        bn = (
            tl.max_contiguous(tl.multiple_of(rm, 128), 128)
            if ALIGNED_M
            else tl.where(rm < M, rm, 0)
        ) + ROW_OFF
        pw = W + am[:, None].to(tl.int64) * K + rk[None, :]
        pa = A + bn[None, :].to(tl.int64) * K + rk[:, None]
        acc = tl.zeros((128, 128), dtype=tl.int32)
        for _ in tl.range(0, K // 128, num_stages=2):
            w = tl.load(pw)
            a = tl.load(pa)
            acc = tl.dot(w, a, acc, out_dtype=tl.int32)
            pw += 128
            pa += 128

        rm_g = rm + ROW_OFF
        w_scale = (
            tl.load(WS + rn) if ALIGNED_N else tl.load(WS + rn, rn < N, other=0.0)
        )
        a_scale = (
            tl.load(AS + rm_g) if ALIGNED_M else tl.load(AS + rm_g, rm < M, other=0.0)
        )
        val = (acc.to(tl.float32) * a_scale[None, :] * w_scale[:, None]).to(
            O.dtype.element_ty
        )
        rn_h = tl.max_contiguous(tl.multiple_of(rn, 128), 128) if ALIGNED_N else rn
        if ALIGNED_M and ALIGNED_N:
            tl.store(O + rm_g[None, :].to(tl.int64) * N + rn_h[:, None], val)
        else:
            tl.store(
                O + rm_g[None, :].to(tl.int64) * N + rn[:, None],
                val,
                (rn[:, None] < N) & (rm[None, :] < M),
            )
        tile_id += NUM_CTAS


@libentry()
@triton.jit
def bmm_channel_int8_swap_kernel(
    W,
    A,
    WS,
    AS,
    O,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    GROUP_M: tl.constexpr,
    ALIGNED_M: tl.constexpr,
    ALIGNED_N: tl.constexpr,
    ROW_OFF: tl.constexpr,
):
    # Swapped 128x128x128 batch=1 kernel with zero-cost INT32 accumulator
    # transpose aligns MFMA output fragments horizontally along N for vectorized
    # stores on short-K wide-N shapes (e.g. 16384x7168x1024, 14429x7168x1024).
    pid = tl.program_id(0)
    nm: tl.constexpr = triton.cdiv(M, 128)
    nn: tl.constexpr = triton.cdiv(N, 128)
    group = pid // (GROUP_M * nn)
    first_m = group * GROUP_M
    size_m = tl.minimum(nm - first_m, GROUP_M)
    local = pid % (GROUP_M * nn)
    pm = first_m + local % size_m
    pn = local // size_m

    rn = pn * 128 + tl.arange(0, 128)
    rm = pm * 128 + tl.arange(0, 128)
    rk = tl.max_contiguous(tl.multiple_of(tl.arange(0, 128), 128), 128)
    am = (
        tl.max_contiguous(tl.multiple_of(rn, 128), 128)
        if ALIGNED_N
        else tl.where(rn < N, rn, 0)
    )
    bn = (
        tl.max_contiguous(tl.multiple_of(rm, 128), 128)
        if ALIGNED_M
        else tl.where(rm < M, rm, 0)
    ) + ROW_OFF
    pw = W + am[:, None].to(tl.int64) * K + rk[None, :]
    pa = A + bn[None, :].to(tl.int64) * K + rk[:, None]
    acc = tl.zeros((128, 128), dtype=tl.int32)
    for _ in tl.range(0, K // 128, num_stages=2):
        w = tl.load(pw)
        a = tl.load(pa)
        acc = tl.dot(w, a, acc, out_dtype=tl.int32)
        pw += 128
        pa += 128

    acc_t = tl.trans(acc)
    rm_g = rm + ROW_OFF
    a_scale = (
        tl.load(AS + rm_g) if ALIGNED_M else tl.load(AS + rm_g, rm < M, other=0.0)
    )
    w_scale = (
        tl.load(WS + rn) if ALIGNED_N else tl.load(WS + rn, rn < N, other=0.0)
    )
    val = (acc_t.to(tl.float32) * a_scale[:, None] * w_scale[None, :]).to(
        O.dtype.element_ty
    )
    rn_h = tl.max_contiguous(tl.multiple_of(rn, 128), 128) if ALIGNED_N else rn
    if ALIGNED_M and ALIGNED_N:
        tl.store(O + rm_g[:, None].to(tl.int64) * N + rn_h[None, :], val)
    else:
        tl.store(
            O + rm_g[:, None].to(tl.int64) * N + rn[None, :],
            val,
            (rm[:, None] < M) & (rn[None, :] < N),
        )


def _select_splitk_config(batch: int, rows: int, columns: int, reduction: int):
    """Return (BM, BN, BK, split_k, warps, stages, group_m, dual, kpack, pingpong)."""
    if reduction < 256:
        return None
    if columns == 1024 and reduction == 4096 and batch == 1 and rows <= 368:
        # BK=256/512 with 4 warps and single accumulator stays <= 32 KiB LDS so
        # two CTAs share each CU in block ping-pong while minimizing K barriers.
        if rows <= 16:
            return (16, 64, 256, 8, 4, 2, 1, True, 2, True)
        if rows <= 32:
            return (32, 32, 256, 4, 4, 2, 1, False, 2, True)
        if rows <= 64:
            # 32x32x512 sk=2 maps M=40..64 to 128 CTAs (0.80 wave) in 4 K-iters.
            return (32, 32, 512, 2, 4, 2, 1, False, 2, True)
        if rows <= 128:
            return (64, 64, 256, 4, 4, 2, 1, False, 2, True)
        if rows <= 192:
            return (64, 64, 256, 3, 4, 2, 1, False, 2, True)
        if rows <= 320:
            return (64, 64, 256, 2, 4, 2, 1, False, 2, True)
        return (128, 64, 128, 3, 4, 2, 1, False, 2, True)
    if batch > 1 and columns == 1024 and reduction == 4096 and rows <= 256:
        bm, bn, bk = (32, 64, 256) if rows <= 64 else (64, 64, 256)
        tiles = batch * triton.cdiv(rows, bm) * triton.cdiv(columns, bn)
        split_k = 4 if tiles <= 32 else (2 if tiles <= 64 else 1)
        if split_k == 1:
            return None
        return (bm, bn, bk, split_k, 4, 2, 1, False, 2, True)
    return None


def _select_large_config(batch: int, rows: int, columns: int, reduction: int):
    """Return (BM, BN, BK, warps, stages, group_m, kpack, pingpong)."""
    default_bk = min(128, max(32, triton.next_power_of_2(reduction)))
    use_pp = reduction >= 256
    kp = 2 if use_pp else 1
    if columns == 1024 and reduction >= 4096:
        if batch == 1 and rows <= 640:
            # 64x64x256 maps M=384..640 into <= 160 CTAs (one 2-CTA/CU wave)
            # with 32 KiB LDS and half the K-loop barriers of BK=128.
            return (64, 64, 256, 4, 2, 4, 2, True)
        if batch == 1 and 3500 <= rows <= 5120:
            # 256x128x64 fits in 24 KiB LDS (2 CTAs/CU ping-pong) and maps
            # M=4100 into a single 136-CTA wave on 80-CU BW1000 with group_m=4.
            return (256, 128, 64, 4, 2, 4, 2, True)
        if batch == 1 and rows < 1536:
            return (64, 128, 128, 4, 2, 8, 2, True)
        return (128, 128, 128, 4, 2, 8, 2, True)
    if columns >= 2048 and rows >= 128:
        if reduction <= 256:
            return (64, 64, default_bk, 4, 2, 1, kp, use_pp)
        if rows >= 8192 and columns >= 4096 and reduction == 1024:
            # Short-K wide-N shapes (e.g. 14429/16384 x 7168 x 1024) are
            # launch/epilogue heavy at 128x128; 256x128x128 halves CTA count.
            return (256, 128, 128, 4, 1, 8, 2, False)
        return (128, 128, 128, 4, 2, 8, 2, True)
    if rows <= 64:
        return (32, 64, default_bk, 4, 2, 1, kp, use_pp)
    if reduction >= 1024 and columns >= 512:
        return (128, 128, 128, 4, 2, 8, 2, True)
    return (64, 64, default_bk, 4, 2, 4, kp, use_pp)


def _launch_persist_swap_gemm(
    activation: torch.Tensor,
    weight: torch.Tensor,
    activation_scale: torch.Tensor,
    weight_scale: torch.Tensor,
    out: torch.Tensor,
    rows: int,
    columns: int,
    reduction: int,
    row_off: int,
) -> None:
    with _block_pingpong_scope(True):
        bmm_channel_int8_persist_swap_kernel[(160,)](
            weight,
            activation,
            weight_scale,
            activation_scale,
            out,
            rows,
            columns,
            reduction,
            160,
            rows % 128 == 0,
            columns % 128 == 0,
            row_off,
            num_warps=4,
            num_stages=2,
            kpack=2,
            enable_fp_fusion=False,
        )


def _launch_swap_gemm(
    activation: torch.Tensor,
    weight: torch.Tensor,
    activation_scale: torch.Tensor,
    weight_scale: torch.Tensor,
    out: torch.Tensor,
    rows: int,
    columns: int,
    reduction: int,
    group_m: int,
    row_off: int,
) -> None:
    tiles = triton.cdiv(rows, 128) * triton.cdiv(columns, 128)
    with _block_pingpong_scope(True):
        bmm_channel_int8_swap_kernel[(tiles,)](
            weight,
            activation,
            weight_scale,
            activation_scale,
            out,
            rows,
            columns,
            reduction,
            group_m,
            rows % 128 == 0,
            columns % 128 == 0,
            row_off,
            num_warps=4,
            num_stages=2,
            kpack=2,
            enable_fp_fusion=False,
        )


def _launch_channel_gemm(
    activation: torch.Tensor,
    weight: torch.Tensor,
    activation_scale: torch.Tensor,
    weight_scale: torch.Tensor,
    out: torch.Tensor,
    batch: int,
    rows: int,
    columns: int,
    reduction: int,
    bm: int,
    bn: int,
    bk: int,
    warps: int,
    stages: int,
    group_m: int,
    kpack: int,
    pingpong: bool,
    row_off: int,
    out_m: int,
    use_int64: bool,
) -> None:
    tiles_per_batch = triton.cdiv(rows, bm) * triton.cdiv(columns, bn)
    with _block_pingpong_scope(pingpong):
        bmm_channel_int8_kernel[(tiles_per_batch, batch)](
            activation,
            weight,
            activation_scale,
            weight_scale,
            out,
            rows,
            columns,
            reduction,
            bm,
            bn,
            bk,
            group_m,
            stages,
            rows % bm == 0,
            columns % bn == 0,
            reduction % bk == 0,
            row_off,
            out_m,
            use_int64,
            num_warps=warps,
            num_stages=stages,
            kpack=kpack,
            enable_fp_fusion=False,
        )


def _launch_splitk_gemm(
    activation: torch.Tensor,
    weight: torch.Tensor,
    activation_scale: torch.Tensor,
    weight_scale: torch.Tensor,
    out: torch.Tensor,
    batch: int,
    rows: int,
    columns: int,
    reduction: int,
    bm: int,
    bn: int,
    bk: int,
    split_k: int,
    warps: int,
    stages: int,
    group_m: int,
    dual_acc: bool,
    kpack: int,
    pingpong: bool,
    row_off: int,
    out_m: int,
    use_int64: bool,
) -> bool:
    tiles_per_batch = triton.cdiv(rows, bm) * triton.cdiv(columns, bn)
    total_tiles = batch * tiles_per_batch
    partial_elems = total_tiles * split_k * bm * bn
    if split_k > 1 and partial_elems * 4 > MAX_SPLITK_WORKSPACE_BYTES:
        return False
    if split_k > 1:
        partial, locks = _get_splitk_workspace(
            activation.device, partial_elems, total_tiles
        )
    else:
        partial = locks = None
    with _block_pingpong_scope(pingpong):
        bmm_int8_splitk_kernel[(tiles_per_batch, split_k, batch)](
            activation,
            weight,
            activation_scale,
            weight_scale,
            out,
            partial,
            locks,
            rows,
            columns,
            reduction,
            bm,
            bn,
            bk,
            split_k,
            stages,
            group_m,
            dual_acc,
            row_off,
            out_m,
            use_int64,
            num_warps=warps,
            num_stages=stages,
            kpack=kpack,
            enable_fp_fusion=False,
        )
    return True


def _dispatch_hygon_bmm(
    activation: torch.Tensor,
    weight: torch.Tensor,
    activation_scale: torch.Tensor,
    weight_scale: torch.Tensor,
    out: torch.Tensor,
    batch: int,
    rows: int,
    columns: int,
    reduction: int,
    use_int64: bool,
) -> torch.Tensor:
    if reduction == 0:
        return zero_(out)

    if rows <= 2 and columns >= 256 and reduction >= 512:
        bn, warps = (2, 1) if rows == 1 else (4, 4)
        bk = min(4096, max(64, triton.next_power_of_2(reduction)))
        bmm_int8_gemv_kernel[(rows, triton.cdiv(columns, bn), batch)](
            activation,
            weight,
            activation_scale,
            weight_scale,
            out,
            rows,
            columns,
            reduction,
            bn,
            bk,
            num_warps=warps,
            num_stages=1,
        )
        return out

    sk_cfg = _select_splitk_config(batch, rows, columns, reduction)
    if sk_cfg is not None:
        launched = _launch_splitk_gemm(
            activation,
            weight,
            activation_scale,
            weight_scale,
            out,
            batch,
            rows,
            columns,
            reduction,
            *sk_cfg,
            0,
            0,
            use_int64,
        )
        if launched:
            return out

    # Wave-aligned Split-Wave for N=1024 large-M shapes with a small tail
    # past an exact 160-CTA (2560-row) wave multiple on 80-CU BW1000.
    wave_rows = (rows // 2560) * 2560
    tail_rows = rows - wave_rows
    if (
        batch == 1
        and columns == 1024
        and reduction >= 4096
        and wave_rows >= 5120
        and 0 < tail_rows <= 512
    ):
        if reduction % 128 == 0:
            _launch_persist_swap_gemm(
                activation,
                weight,
                activation_scale,
                weight_scale,
                out,
                wave_rows,
                columns,
                reduction,
                0,
            )
        else:
            _launch_channel_gemm(
                activation,
                weight,
                activation_scale,
                weight_scale,
                out,
                1,
                wave_rows,
                columns,
                reduction,
                128,
                128,
                128,
                4,
                2,
                8,
                2,
                True,
                0,
                rows,
                use_int64,
            )
        _launch_splitk_gemm(
            activation,
            weight,
            activation_scale,
            weight_scale,
            out,
            1,
            tail_rows,
            columns,
            reduction,
            64,
            64,
            256,
            2,
            4,
            2,
            1,
            False,
            2,
            True,
            wave_rows,
            rows,
            use_int64,
        )
        return out

    # Persistent 160-CTA N-pinned swapped GEMM keeps 4 MiB narrow-N weights
    # L2-resident across M tiles on large N=1024 shapes (e.g. 3805, 16384).
    if (
        batch == 1
        and columns == 1024
        and reduction >= 4096
        and reduction % 128 == 0
        and (rows >= 15360 or 3500 <= rows <= 3968)
    ):
        _launch_persist_swap_gemm(
            activation,
            weight,
            activation_scale,
            weight_scale,
            out,
            rows,
            columns,
            reduction,
            0,
        )
        return out

    # Short-K wide-N shapes (e.g. 16384x7168x1024, 14429x7168x1024) are
    # epilogue-bandwidth heavy; swapped 128x128x128 with INT32 MFMA transpose
    # emits vectorized horizontal stores, splitting unaligned M into an aligned
    # main body plus a small tail so the main kernel avoids predicated stores.
    if (
        batch == 1
        and rows >= 8192
        and columns >= 4096
        and reduction == 1024
    ):
        main_rows_wide = (rows // 128) * 128
        rem_rows_wide = rows - main_rows_wide
        _launch_swap_gemm(
            activation,
            weight,
            activation_scale,
            weight_scale,
            out,
            main_rows_wide,
            columns,
            reduction,
            8,
            0,
        )
        if rem_rows_wide > 0:
            _launch_channel_gemm(
                activation,
                weight,
                activation_scale,
                weight_scale,
                out,
                1,
                rem_rows_wide,
                columns,
                reduction,
                64,
                128,
                128,
                4,
                2,
                4,
                2,
                True,
                main_rows_wide,
                rows,
                use_int64,
            )
        return out

    # Wave-aligned Split-Wave for wide-N large-K shapes whose unaligned row
    # remainder spills only a few CTAs into an extra 160-CTA wave (e.g.
    # 14429x2112x7168 has 113*17 = 1921 = 12*160 + 1 tiles).
    n_tiles_128 = triton.cdiv(columns, 128)
    m_tiles_128 = triton.cdiv(rows, 128)
    rem_tiles = (m_tiles_128 * n_tiles_128) % 160
    main_rows = (rows // 128) * 128
    rem_rows = rows - main_rows
    if (
        batch == 1
        and columns >= 2048
        and reduction >= 4096
        and main_rows >= 4096
        and 0 < rem_rows < 128
        and 0 < rem_tiles <= n_tiles_128
    ):
        _launch_channel_gemm(
            activation,
            weight,
            activation_scale,
            weight_scale,
            out,
            1,
            main_rows,
            columns,
            reduction,
            128,
            128,
            128,
            4,
            2,
            8,
            2,
            True,
            0,
            rows,
            use_int64,
        )
        launched = _launch_splitk_gemm(
            activation,
            weight,
            activation_scale,
            weight_scale,
            out,
            1,
            rem_rows,
            columns,
            reduction,
            64,
            64,
            256,
            2,
            4,
            2,
            1,
            False,
            2,
            True,
            main_rows,
            rows,
            use_int64,
        )
        if not launched:
            _launch_channel_gemm(
                activation,
                weight,
                activation_scale,
                weight_scale,
                out,
                1,
                rem_rows,
                columns,
                reduction,
                64,
                64,
                256,
                4,
                2,
                1,
                2,
                True,
                main_rows,
                rows,
                use_int64,
            )
        return out

    bm, bn, bk, warps, stages, group_m, kpack, pingpong = _select_large_config(
        batch, rows, columns, reduction
    )
    _launch_channel_gemm(
        activation,
        weight,
        activation_scale,
        weight_scale,
        out,
        batch,
        rows,
        columns,
        reduction,
        bm,
        bn,
        bk,
        warps,
        stages,
        group_m,
        kpack,
        pingpong,
        0,
        0,
        use_int64,
    )
    return out


def bmm_w8a8(
    activation: torch.Tensor,
    weight: torch.Tensor,
    activation_scale: torch.Tensor,
    weight_scale: torch.Tensor,
    out_dtype: torch.dtype = torch.bfloat16,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Channel-scaled INT8 BMM with INT32 accumulation on Hygon.

    A[B,M,K] is contiguous; W[B,K,N] is a transpose view of [B,N,K].
    FP32 scales have shapes [B,M] / [B,N], optionally [B,M,1] / [B,1,N].
    Inputs are prequantized; batch broadcasting and autograd are unsupported.
    """
    if activation.ndim != 3 or weight.ndim != 3:
        raise ValueError("expected activation[B,M,K] and weight[B,K,N]")
    batch, rows, reduction = activation.shape
    columns = weight.shape[2]
    if weight.shape[:2] != (batch, reduction):
        raise ValueError("batch and reduction dimensions must match")
    if activation.dtype != torch.int8 or weight.dtype != torch.int8:
        raise TypeError("activation and weight must be signed INT8 tensors")
    dev = activation.device
    if dev.type != "cuda" or (
        weight.device != dev
        or activation_scale.device != dev
        or weight_scale.device != dev
    ):
        raise ValueError("inputs and scales must be on the same Hygon device")
    if not activation.is_contiguous() or not weight.transpose(1, 2).is_contiguous():
        raise ValueError("expected contiguous activation and column-major weight")
    if activation_scale.shape not in ((batch, rows), (batch, rows, 1)):
        raise ValueError("activation_scale must have shape [B,M] or [B,M,1]")
    if weight_scale.shape not in ((batch, columns), (batch, 1, columns)):
        raise ValueError("weight_scale must have shape [B,N] or [B,1,N]")
    if (
        activation_scale.dtype != torch.float32
        or weight_scale.dtype != torch.float32
        or not activation_scale.is_contiguous()
        or not weight_scale.is_contiguous()
    ):
        raise TypeError("scales must be contiguous FP32 tensors")
    if activation_scale.requires_grad or weight_scale.requires_grad:
        raise NotImplementedError("bmm_w8a8 is forward-only")
    if out_dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise TypeError("output dtype must be bfloat16, float16 or float32")
    if out is None:
        out = torch.empty((batch, rows, columns), dtype=out_dtype, device=dev)
    elif (
        out.shape != (batch, rows, columns)
        or out.dtype != out_dtype
        or out.device != dev
        or not out.is_contiguous()
        or out.requires_grad
    ):
        raise ValueError("out must be contiguous with matching shape, dtype and device")
    elif out.numel() and (
        out.untyped_storage().data_ptr()
        in (
            activation.untyped_storage().data_ptr(),
            weight.untyped_storage().data_ptr(),
            activation_scale.untyped_storage().data_ptr(),
            weight_scale.untyped_storage().data_ptr(),
        )
    ):
        raise ValueError("out must not share storage with an input")
    if out.numel() == 0:
        return out
    if reduction > MAX_INT32_REDUCTION:
        raise NotImplementedError("reduction may overflow signed INT32 accumulation")

    use_int64 = (
        max(
            (rows + 256) * reduction,
            (columns + 256) * reduction,
            (rows + 256) * columns,
        )
        >= 2**31
    )
    dev_idx = dev.index
    if dev_idx is None or dev_idx == torch.cuda.current_device():
        return _dispatch_hygon_bmm(
            activation,
            weight,
            activation_scale,
            weight_scale,
            out,
            batch,
            rows,
            columns,
            reduction,
            use_int64,
        )
    with torch_device_fn.device(dev):
        return _dispatch_hygon_bmm(
            activation,
            weight,
            activation_scale,
            weight_scale,
            out,
            batch,
            rows,
            columns,
            reduction,
            use_int64,
        )
