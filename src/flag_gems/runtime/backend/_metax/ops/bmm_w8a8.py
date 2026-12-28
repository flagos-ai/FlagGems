# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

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


def _make_smem_layouts(per_phase: int, max_phase: int):
    # Explicit 16-byte swizzled shared layouts avoid the default vec=1 CommonIR
    # fallback and keep global-to-shared async copies and SMEM MMA loads
    # vectorized and bank-conflict-free on C550.
    default3 = tle.gpu.swizzled_shared_layout.make_default(3)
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
    return tl.constexpr(smem_a), tl.constexpr(smem_b)


def _make_mma_layouts(wm: int, wn: int):
    mma_enc = tle.gpu.metax.MmaEncoding((2, 0), (wm, wn), (1, 1, 16), col_major=False)
    dot_a = tle.gpu.metax.DotOperandEncoding(0, mma_enc)
    dot_b = tle.gpu.metax.DotOperandEncoding(1, mma_enc)
    return tl.constexpr(mma_enc), tl.constexpr(dot_a), tl.constexpr(dot_b)


# Module-level TLE layout constexprs keep bmm_int8_tle_kernel arguments
# restricted to tensors and plain scalars so libentry(cache_binding=True) hits
# _run_cached on every warm eager launch.
if _HAS_METAX_TLE:
    _TLE_SMEM_A_64, _TLE_SMEM_B_64 = _make_smem_layouts(2, 4)
    _TLE_SMEM_A_128, _TLE_SMEM_B_128 = _make_smem_layouts(1, 8)
    _TLE_MMA_22, _TLE_DOTA_22, _TLE_DOTB_22 = _make_mma_layouts(2, 2)
    _TLE_MMA_11, _TLE_DOTA_11, _TLE_DOTB_11 = _make_mma_layouts(1, 1)
    _TLE_MMA_12, _TLE_DOTA_12, _TLE_DOTB_12 = _make_mma_layouts(1, 2)
    _TLE_MMA_14, _TLE_DOTA_14, _TLE_DOTB_14 = _make_mma_layouts(1, 4)
    _TLE_MMA_21, _TLE_DOTA_21, _TLE_DOTB_21 = _make_mma_layouts(2, 1)
else:
    _TLE_NONE = tl.constexpr(None)
    _TLE_SMEM_A_64 = _TLE_SMEM_B_64 = _TLE_NONE
    _TLE_SMEM_A_128 = _TLE_SMEM_B_128 = _TLE_NONE
    _TLE_MMA_22 = _TLE_DOTA_22 = _TLE_DOTB_22 = _TLE_NONE
    _TLE_MMA_11 = _TLE_DOTA_11 = _TLE_DOTB_11 = _TLE_NONE
    _TLE_MMA_12 = _TLE_DOTA_12 = _TLE_DOTB_12 = _TLE_NONE
    _TLE_MMA_14 = _TLE_DOTA_14 = _TLE_DOTB_14 = _TLE_NONE
    _TLE_MMA_21 = _TLE_DOTA_21 = _TLE_DOTB_21 = _TLE_NONE


@libentry(cache_binding=True)
@triton.jit
def _bmm_int8_single_row_kernel(A, B, SA, SB, Out, K: tl.constexpr):
    # One program per column. The grid and the power-of-two K cover both
    # dimensions exactly, so the reduction needs no masks or row offsets.
    col = tl.program_id(0)
    sa = tl.load(SA)
    sb = tl.load(SB + col)
    rk = tl.arange(0, K)
    b = tl.load(B + col * K + rk)
    a = tl.load(A + rk)
    acc = tl.sum(a.to(tl.int32) * b.to(tl.int32), axis=0)
    tl.store(Out + col, acc.to(tl.float32) * sa * sb)


@libentry(cache_binding=True)
@triton.jit
def _bmm_int8_single_row_packed_kernel(
    A,
    B,
    SA,
    SB,
    Out,
    K4: tl.constexpr,
    BK4: tl.constexpr,
):
    # One program per output column. Loads 4 signed INT8 elements per 32-bit
    # word, marks streaming weight loads evict_first so the shared activation
    # vector stays hot in L1, and unpacks via int8 sign-extension so LLVM emits
    # bfe_i32 + mad_i24 without register pressure.
    col = tl.program_id(0)
    sa = tl.load(SA)
    sb = tl.load(SB + col)
    a_ptr = tl.multiple_of(A.to(tl.pointer_type(tl.int32)), 4)
    b_ptr = tl.multiple_of(B.to(tl.pointer_type(tl.int32)), 4) + col * K4
    rk = tl.max_contiguous(tl.multiple_of(tl.arange(0, BK4), BK4), BK4)
    acc = tl.zeros((BK4,), dtype=tl.int32)
    ITERS: tl.constexpr = K4 // BK4
    for j in tl.static_range(ITERS):
        off = j * BK4 + rk
        bw = tl.load(b_ptr + off, eviction_policy="evict_first")
        aw = tl.load(a_ptr + off)
        a0 = aw.to(tl.int8).to(tl.int32)
        b0 = bw.to(tl.int8).to(tl.int32)
        a1 = (aw >> 8).to(tl.int8).to(tl.int32)
        b1 = (bw >> 8).to(tl.int8).to(tl.int32)
        a2 = (aw >> 16).to(tl.int8).to(tl.int32)
        b2 = (bw >> 16).to(tl.int8).to(tl.int32)
        a3 = (aw >> 24).to(tl.int8).to(tl.int32)
        b3 = (bw >> 24).to(tl.int8).to(tl.int32)
        acc += a0 * b0 + a1 * b1 + a2 * b2 + a3 * b3
    total = tl.sum(acc, axis=0)
    tl.store(Out + col, (total.to(tl.float32) * sa * sb).to(Out.dtype.element_ty))


@libentry(cache_binding=True)
@triton.jit
def _bmm_int8_tle_des_sk3_kernel(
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
    WM: tl.constexpr,
    WN: tl.constexpr,
    REUSE_AFTER_LOAD: tl.constexpr,
    BATCHED: tl.constexpr,
    SCEN_ID: tl.constexpr,
):
    # Deadlock-free 3D-grid designated-reducer Split-K=3 CommonIR TLE kernel
    # for 1-wave aligned tiles (72..102 CTAs on 104-AP C550, e.g. 64x64x256 for
    # (1,128,1024,4096), 32x64x256 for (1,64,1024,4096), 128x64x128 for
    # (2,128,1024,4096)). Grid (*, *, 3) guarantees z=0,1 producers dispatch
    # before z=2 reducers on any AP count >= 1. Producers write only 2 partials
    # per tile (-33% workspace traffic) and release Locks[pid]; the designated
    # reducer keeps its own accumulator in registers, hoists scale loads ahead
    # of atomic_cas(2 -> 0), then reduces and stores directly to Out.
    MMA_ENC: tl.constexpr = _TLE_MMA_14 if (WM == 1 and WN == 4) else _TLE_MMA_22
    DOT_A_ENC: tl.constexpr = _TLE_DOTA_14 if (WM == 1 and WN == 4) else _TLE_DOTA_22
    DOT_B_ENC: tl.constexpr = _TLE_DOTB_14 if (WM == 1 and WN == 4) else _TLE_DOTB_22

    K_ITERS: tl.constexpr = K // BK
    IT_PROD: tl.constexpr = K_ITERS // 3
    EXTRA_RED: tl.constexpr = K_ITERS - 3 * IT_PROD

    nm: tl.constexpr = M // BM
    nn: tl.constexpr = N // BN
    split = tl.program_id(2)
    if BATCHED:
        tile_in_b = tl.program_id(0)
        b = tl.program_id(1)
        pm = tile_in_b % nm
        pn = tile_in_b // nm
        pid = b * (nm * nn) + tile_in_b
    else:
        pm = tl.program_id(0)
        pn = tl.program_id(1)
        b = 0
        pid = pn * nm + pm

    rl = tl.arange(0, BM)
    cl = tl.arange(0, BN)
    rk = tl.arange(0, BK)
    rn = pn * BN + cl
    k0 = split * (IT_PROD * BK)

    a_base = A + (b * (M * K) + pm * (BM * K) + k0)
    b_base = B + (b * (N * K) + pn * (BN * K) + k0)
    pa = a_base + (rl[:, None] * K + rk[None, :])
    pb = b_base + (cl[None, :] * K + rk[:, None])

    buf_a = tle.gpu.alloc(
        (2, BM, BK), tl.int8, layout=_TLE_SMEM_A_128, scope=tle.gpu.smem
    )
    buf_b = tle.gpu.alloc(
        (2, BK, BN), tl.int8, layout=_TLE_SMEM_B_128, scope=tle.gpu.smem
    )
    acc = tle.gpu.set_layout(tl.zeros((BM, BN), dtype=tl.int32), MMA_ENC)

    if REUSE_AFTER_LOAD:
        tle.gpu.copy(pa, buf_a.slot(0), (BM, BK), is_async=True)
        tle.gpu.copy(pb, buf_b.slot(0), (BK, BN), is_async=True)
        tle.gpu.async_commit_group()
        tle.gpu.copy(pa + BK, buf_a.slot(1), (BM, BK), is_async=True)
        tle.gpu.copy(pb + BK, buf_b.slot(1), (BK, BN), is_async=True)
        tle.gpu.async_commit_group()
        for i in tl.static_range(IT_PROD - 2):
            cur = i % 2
            step_k = (i + 2) * BK
            tle.gpu.async_wait_group(1)
            tle.gpu.metax.barrier()
            a_v = tle.gpu.set_layout(buf_a.slot(cur).load(), DOT_A_ENC)
            b_v = tle.gpu.set_layout(buf_b.slot(cur).load(), DOT_B_ENC)
            tle.gpu.metax.barrier_shared()
            tle.gpu.copy(pa + step_k, buf_a.slot(cur), (BM, BK), is_async=True)
            tle.gpu.copy(pb + step_k, buf_b.slot(cur), (BK, BN), is_async=True)
            tle.gpu.async_commit_group()
            acc = tl.dot(a_v, b_v, acc, out_dtype=tl.int32)

        if EXTRA_RED > 0 and split == 2:
            for e in tl.static_range(EXTRA_RED):
                cur = (IT_PROD - 2 + e) % 2
                step_k = (IT_PROD + e) * BK
                tle.gpu.async_wait_group(1)
                tle.gpu.metax.barrier()
                a_v = tle.gpu.set_layout(buf_a.slot(cur).load(), DOT_A_ENC)
                b_v = tle.gpu.set_layout(buf_b.slot(cur).load(), DOT_B_ENC)
                tle.gpu.metax.barrier_shared()
                tle.gpu.copy(pa + step_k, buf_a.slot(cur), (BM, BK), is_async=True)
                tle.gpu.copy(pb + step_k, buf_b.slot(cur), (BK, BN), is_async=True)
                tle.gpu.async_commit_group()
                acc = tl.dot(a_v, b_v, acc, out_dtype=tl.int32)
            r0: tl.constexpr = (IT_PROD + EXTRA_RED - 2) % 2
            r1: tl.constexpr = (IT_PROD + EXTRA_RED - 1) % 2
            tle.gpu.async_wait_group(1)
            tle.gpu.metax.barrier()
            acc = tl.dot(
                tle.gpu.set_layout(buf_a.slot(r0).load(), DOT_A_ENC),
                tle.gpu.set_layout(buf_b.slot(r0).load(), DOT_B_ENC),
                acc,
                out_dtype=tl.int32,
            )
            tle.gpu.async_wait_group(0)
            tle.gpu.metax.barrier()
            acc = tl.dot(
                tle.gpu.set_layout(buf_a.slot(r1).load(), DOT_A_ENC),
                tle.gpu.set_layout(buf_b.slot(r1).load(), DOT_B_ENC),
                acc,
                out_dtype=tl.int32,
            )
        else:
            p0: tl.constexpr = (IT_PROD - 2) % 2
            p1: tl.constexpr = (IT_PROD - 1) % 2
            tle.gpu.async_wait_group(1)
            tle.gpu.metax.barrier()
            acc = tl.dot(
                tle.gpu.set_layout(buf_a.slot(p0).load(), DOT_A_ENC),
                tle.gpu.set_layout(buf_b.slot(p0).load(), DOT_B_ENC),
                acc,
                out_dtype=tl.int32,
            )
            tle.gpu.async_wait_group(0)
            tle.gpu.metax.barrier()
            acc = tl.dot(
                tle.gpu.set_layout(buf_a.slot(p1).load(), DOT_A_ENC),
                tle.gpu.set_layout(buf_b.slot(p1).load(), DOT_B_ENC),
                acc,
                out_dtype=tl.int32,
            )
    else:
        tle.gpu.copy(pa, buf_a.slot(0), (BM, BK), is_async=True)
        tle.gpu.copy(pb, buf_b.slot(0), (BK, BN), is_async=True)
        tle.gpu.async_commit_group()
        for i in tl.static_range(IT_PROD - 1):
            cur = i % 2
            nxt = (i + 1) % 2
            step_k = (i + 1) * BK
            tle.gpu.copy(pa + step_k, buf_a.slot(nxt), (BM, BK), is_async=True)
            tle.gpu.copy(pb + step_k, buf_b.slot(nxt), (BK, BN), is_async=True)
            tle.gpu.async_commit_group()
            tle.gpu.async_wait_group(1)
            tle.gpu.metax.barrier()
            a_v = tle.gpu.set_layout(buf_a.slot(cur).load(), DOT_A_ENC)
            b_v = tle.gpu.set_layout(buf_b.slot(cur).load(), DOT_B_ENC)
            acc = tl.dot(a_v, b_v, acc, out_dtype=tl.int32)
            tle.gpu.metax.barrier_shared()

        if EXTRA_RED > 0 and split == 2:
            for e in tl.static_range(EXTRA_RED):
                cur = (IT_PROD - 1 + e) % 2
                nxt = (IT_PROD + e) % 2
                step_k = (IT_PROD + e) * BK
                tle.gpu.copy(pa + step_k, buf_a.slot(nxt), (BM, BK), is_async=True)
                tle.gpu.copy(pb + step_k, buf_b.slot(nxt), (BK, BN), is_async=True)
                tle.gpu.async_commit_group()
                tle.gpu.async_wait_group(1)
                tle.gpu.metax.barrier()
                a_v = tle.gpu.set_layout(buf_a.slot(cur).load(), DOT_A_ENC)
                b_v = tle.gpu.set_layout(buf_b.slot(cur).load(), DOT_B_ENC)
                acc = tl.dot(a_v, b_v, acc, out_dtype=tl.int32)
                tle.gpu.metax.barrier_shared()
            last_r: tl.constexpr = (IT_PROD + EXTRA_RED - 1) % 2
            tle.gpu.async_wait_group(0)
            tle.gpu.metax.barrier()
            a_v = tle.gpu.set_layout(buf_a.slot(last_r).load(), DOT_A_ENC)
            b_v = tle.gpu.set_layout(buf_b.slot(last_r).load(), DOT_B_ENC)
            acc = tl.dot(a_v, b_v, acc, out_dtype=tl.int32)
        else:
            last_p: tl.constexpr = (IT_PROD - 1) % 2
            tle.gpu.async_wait_group(0)
            tle.gpu.metax.barrier()
            a_v = tle.gpu.set_layout(buf_a.slot(last_p).load(), DOT_A_ENC)
            b_v = tle.gpu.set_layout(buf_b.slot(last_p).load(), DOT_B_ENC)
            acc = tl.dot(a_v, b_v, acc, out_dtype=tl.int32)

    if split < 2:
        p_tile = Partial + ((pid << 1) | split) * (BM * BN)
        tl.store(p_tile + (rl[:, None] * BN + cl[None, :]), acc)
        tl.debug_barrier()
        tl.atomic_add(Locks + pid, 1, sem="release", scope="gpu")
    else:
        out_base = Out + (b * (M * N) + pm * (BM * N) + pn * BN)
        p_base = Partial + pid * (2 * BM * BN)
        sb = tl.load(SB + (b * N + rn))
        if BM == 32:
            sa = tl.load(SA + (b * M + pm * BM + rl))
            while tl.atomic_cas(Locks + pid, 2, 0, sem="acq_rel", scope="gpu") != 2:
                pass
            off_p = rl[:, None] * BN + cl[None, :]
            off_o = rl[:, None] * N + cl[None, :]
            v0 = tl.load(p_base + off_p)
            v1 = tl.load(p_base + (BM * BN) + off_p)
            ov = ((acc + (v0 + v1)).to(tl.float32) * sa[:, None] * sb[None, :]).to(
                Out.dtype.element_ty
            )
            tl.store(out_base + off_o, ov)
        else:
            HALF_M: tl.constexpr = BM // 2
            rh = tl.arange(0, HALF_M)
            sa0 = tl.load(SA + (b * M + pm * BM + rh))
            sa1 = tl.load(SA + (b * M + pm * BM + HALF_M + rh))
            a0, a1 = tl.split(tl.permute(tl.reshape(acc, (2, HALF_M, BN)), (1, 2, 0)))

            while tl.atomic_cas(Locks + pid, 2, 0, sem="acq_rel", scope="gpu") != 2:
                pass

            off_ph = rh[:, None] * BN + cl[None, :]
            off_oh = rh[:, None] * N + cl[None, :]
            v00 = tl.load(p_base + off_ph)
            v01 = tl.load(p_base + (BM * BN) + off_ph)
            ov0 = ((a0 + (v00 + v01)).to(tl.float32) * sa0[:, None] * sb[None, :]).to(
                Out.dtype.element_ty
            )
            tl.store(out_base + off_oh, ov0)

            v10 = tl.load(p_base + (HALF_M * BN) + off_ph)
            v11 = tl.load(p_base + (BM * BN + HALF_M * BN) + off_ph)
            ov1 = ((a1 + (v10 + v11)).to(tl.float32) * sa1[:, None] * sb[None, :]).to(
                Out.dtype.element_ty
            )
            tl.store(out_base + (HALF_M * N) + off_oh, ov1)


@libentry(cache_binding=True)
@triton.jit
def _bmm_int8_tle_m16_lfw_sk3_kernel(
    A,
    B,
    SA,
    SB,
    Out,
    Partial,
    Locks,
    N: tl.constexpr,
    K: tl.constexpr,
    BK: tl.constexpr,
    STAGES: tl.constexpr,
    REUSE_AFTER_LOAD: tl.constexpr,
):
    # 1-warp 16x16xBK lock-free balanced Split-K=3 CommonIR TLE kernel
    # (32 KiB SMEM for 2-stage BK=512 or 24 KiB for 3-stage BK=256 -> 2 CTAs/AP
    # on C550, 192 CTAs for N=1024). Balanced K split avoids spin-wait and
    # overlaps async copies with MMA.
    SK: tl.constexpr = 3
    K_ITERS: tl.constexpr = K // BK
    BASE: tl.constexpr = K_ITERS // SK
    REM: tl.constexpr = K_ITERS % SK

    pid = tl.program_id(0)
    sp = tl.program_id(1)
    it0 = sp * BASE + tl.minimum(sp, REM)
    has_extra = sp < REM

    rm = tl.arange(0, 16)
    rn = tl.arange(0, 16)
    rk = tl.max_contiguous(tl.multiple_of(tl.arange(0, BK), BK), BK)
    pa = A + it0 * BK + (rm[:, None] * K + rk[None, :])
    pb = B + pid * (16 * K) + it0 * BK + (rn[None, :] * K + rk[:, None])

    ba = tle.gpu.alloc(
        (STAGES, 16, BK), tl.int8, layout=_TLE_SMEM_A_128, scope=tle.gpu.smem
    )
    bb = tle.gpu.alloc(
        (STAGES, BK, 16), tl.int8, layout=_TLE_SMEM_B_128, scope=tle.gpu.smem
    )
    acc = tle.gpu.set_layout(tl.zeros((16, 16), dtype=tl.int32), _TLE_MMA_11)

    if REUSE_AFTER_LOAD:
        for p in tl.static_range(STAGES):
            tle.gpu.copy(pa + p * BK, ba.slot(p), (16, BK), is_async=True)
            tle.gpu.copy(pb + p * BK, bb.slot(p), (BK, 16), is_async=True)
            tle.gpu.async_commit_group()
        for i in tl.static_range(BASE - STAGES):
            cur = i % STAGES
            step = (i + STAGES) * BK
            tle.gpu.async_wait_group(STAGES - 1)
            tle.gpu.metax.barrier()
            av = tle.gpu.set_layout(ba.slot(cur).load(), _TLE_DOTA_11)
            bv = tle.gpu.set_layout(bb.slot(cur).load(), _TLE_DOTB_11)
            tle.gpu.metax.barrier_shared()
            tle.gpu.copy(pa + step, ba.slot(cur), (16, BK), is_async=True)
            tle.gpu.copy(pb + step, bb.slot(cur), (BK, 16), is_async=True)
            tle.gpu.async_commit_group()
            acc = tl.dot(av, bv, acc, out_dtype=tl.int32)
        if REM > 0 and has_extra:
            cur = (BASE - STAGES) % STAGES
            step = BASE * BK
            tle.gpu.async_wait_group(STAGES - 1)
            tle.gpu.metax.barrier()
            av = tle.gpu.set_layout(ba.slot(cur).load(), _TLE_DOTA_11)
            bv = tle.gpu.set_layout(bb.slot(cur).load(), _TLE_DOTB_11)
            tle.gpu.metax.barrier_shared()
            tle.gpu.copy(pa + step, ba.slot(cur), (16, BK), is_async=True)
            tle.gpu.copy(pb + step, bb.slot(cur), (BK, 16), is_async=True)
            tle.gpu.async_commit_group()
            acc = tl.dot(av, bv, acc, out_dtype=tl.int32)
            for d in tl.static_range(STAGES):
                ds = (BASE + 1 - STAGES + d) % STAGES
                tle.gpu.async_wait_group(STAGES - 1 - d)
                tle.gpu.metax.barrier()
                acc = tl.dot(
                    tle.gpu.set_layout(ba.slot(ds).load(), _TLE_DOTA_11),
                    tle.gpu.set_layout(bb.slot(ds).load(), _TLE_DOTB_11),
                    acc,
                    out_dtype=tl.int32,
                )
        else:
            for d in tl.static_range(STAGES):
                ds = (BASE - STAGES + d) % STAGES
                tle.gpu.async_wait_group(STAGES - 1 - d)
                tle.gpu.metax.barrier()
                acc = tl.dot(
                    tle.gpu.set_layout(ba.slot(ds).load(), _TLE_DOTA_11),
                    tle.gpu.set_layout(bb.slot(ds).load(), _TLE_DOTB_11),
                    acc,
                    out_dtype=tl.int32,
                )
    else:
        for p in tl.static_range(STAGES - 1):
            tle.gpu.copy(pa + p * BK, ba.slot(p), (16, BK), is_async=True)
            tle.gpu.copy(pb + p * BK, bb.slot(p), (BK, 16), is_async=True)
            tle.gpu.async_commit_group()
        for i in tl.static_range(BASE - (STAGES - 1)):
            cur = i % STAGES
            nxt = (i + STAGES - 1) % STAGES
            step = (i + STAGES - 1) * BK
            tle.gpu.copy(pa + step, ba.slot(nxt), (16, BK), is_async=True)
            tle.gpu.copy(pb + step, bb.slot(nxt), (BK, 16), is_async=True)
            tle.gpu.async_commit_group()
            tle.gpu.async_wait_group(STAGES - 1)
            tle.gpu.metax.barrier()
            acc = tl.dot(
                tle.gpu.set_layout(ba.slot(cur).load(), _TLE_DOTA_11),
                tle.gpu.set_layout(bb.slot(cur).load(), _TLE_DOTB_11),
                acc,
                out_dtype=tl.int32,
            )
            tle.gpu.metax.barrier_shared()
        if REM > 0 and has_extra:
            cur = (BASE - (STAGES - 1)) % STAGES
            nxt = BASE % STAGES
            step = BASE * BK
            tle.gpu.copy(pa + step, ba.slot(nxt), (16, BK), is_async=True)
            tle.gpu.copy(pb + step, bb.slot(nxt), (BK, 16), is_async=True)
            tle.gpu.async_commit_group()
            tle.gpu.async_wait_group(STAGES - 1)
            tle.gpu.metax.barrier()
            acc = tl.dot(
                tle.gpu.set_layout(ba.slot(cur).load(), _TLE_DOTA_11),
                tle.gpu.set_layout(bb.slot(cur).load(), _TLE_DOTB_11),
                acc,
                out_dtype=tl.int32,
            )
            tle.gpu.metax.barrier_shared()
            for d in tl.static_range(STAGES - 1):
                ds = (BASE + 1 - (STAGES - 1) + d) % STAGES
                tle.gpu.async_wait_group(STAGES - 2 - d)
                tle.gpu.metax.barrier()
                acc = tl.dot(
                    tle.gpu.set_layout(ba.slot(ds).load(), _TLE_DOTA_11),
                    tle.gpu.set_layout(bb.slot(ds).load(), _TLE_DOTB_11),
                    acc,
                    out_dtype=tl.int32,
                )
        else:
            for d in tl.static_range(STAGES - 1):
                ds = (BASE - (STAGES - 1) + d) % STAGES
                tle.gpu.async_wait_group(STAGES - 2 - d)
                tle.gpu.metax.barrier()
                acc = tl.dot(
                    tle.gpu.set_layout(ba.slot(ds).load(), _TLE_DOTA_11),
                    tle.gpu.set_layout(bb.slot(ds).load(), _TLE_DOTB_11),
                    acc,
                    out_dtype=tl.int32,
                )

    off = rm[:, None] * 16 + rn[None, :]
    p_out = Partial + (pid * SK + sp) * 256 + off
    tl.store(p_out, acc, eviction_policy="evict_first")
    tl.debug_barrier()
    done = tl.atomic_add(Locks + pid, 1, sem="acq_rel", scope="gpu")
    if done == SK - 1:
        tl.store(Locks + pid, 0)
        tot = tl.zeros((16, 16), dtype=tl.int32)
        p_base = Partial + (pid * SK) * 256 + off
        for s_i in tl.static_range(SK):
            tot += tl.load(p_base + s_i * 256, eviction_policy="evict_first")
        sa = tl.load(SA + rm)
        sb = tl.load(SB + pid * 16 + rn)
        ob = Out + rm[:, None] * N + (pid * 16 + rn[None, :])
        tl.store(
            ob,
            (tot.to(tl.float32) * sa[:, None] * sb[None, :]).to(Out.dtype.element_ty),
            eviction_policy="evict_first",
        )


@libentry(cache_binding=True)
@triton.jit
def _bmm_int8_tle_des_sk3_s1_64_kernel(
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
):
    # Deadlock-free 1-stage 64x64x256 designated-reducer Split-K=3 CommonIR TLE
    # kernel (32 KiB SMEM -> 2 CTAs/AP, 192 CTAs for 64 batched 64x64 tiles).
    # Grid (total_tiles, 3) ensures sp=0,1 producers dispatch before sp=2
    # reducers on any AP count >= 1; extra remainder K-iters go to sp=2 so
    # producers complete and release Locks ahead of the reducer.
    BK: tl.constexpr = 256
    K_ITERS: tl.constexpr = K // BK
    IT_PROD: tl.constexpr = K_ITERS // 3
    EXTRA_RED: tl.constexpr = K_ITERS - 3 * IT_PROD
    nm: tl.constexpr = M // 64
    nn: tl.constexpr = N // 64
    tpb: tl.constexpr = nm * nn

    pid = tl.program_id(0)
    sp = tl.program_id(1)
    b = pid // tpb
    tile_in_b = pid % tpb
    pm = tile_in_b % nm
    pn = tile_in_b // nm

    rl = tl.arange(0, 64)
    cl = tl.arange(0, 64)
    rk = tl.max_contiguous(tl.multiple_of(tl.arange(0, BK), BK), BK)
    k0 = sp * (IT_PROD * BK)
    pa = A + b * (M * K) + pm * (64 * K) + k0 + (rl[:, None] * K + rk[None, :])
    pb = B + b * (N * K) + pn * (64 * K) + k0 + (cl[None, :] * K + rk[:, None])

    buf_a = tle.gpu.alloc(
        (1, 64, BK), tl.int8, layout=_TLE_SMEM_A_128, scope=tle.gpu.smem
    )
    buf_b = tle.gpu.alloc(
        (1, BK, 64), tl.int8, layout=_TLE_SMEM_B_128, scope=tle.gpu.smem
    )
    sa = buf_a.slot(0)
    sb = buf_b.slot(0)
    acc = tle.gpu.set_layout(tl.zeros((64, 64), dtype=tl.int32), _TLE_MMA_22)

    tle.gpu.copy(pa, sa, (64, BK), is_async=True)
    tle.gpu.copy(pb, sb, (BK, 64), is_async=True)
    tle.gpu.async_commit_group()
    for i in tl.static_range(IT_PROD - 1):
        step = (i + 1) * BK
        tle.gpu.async_wait_group(0)
        tle.gpu.metax.barrier()
        av = tle.gpu.set_layout(sa.load(), _TLE_DOTA_22)
        bv = tle.gpu.set_layout(sb.load(), _TLE_DOTB_22)
        tle.gpu.metax.barrier_shared()
        tle.gpu.copy(pa + step, sa, (64, BK), is_async=True)
        tle.gpu.copy(pb + step, sb, (BK, 64), is_async=True)
        tle.gpu.async_commit_group()
        acc = tl.dot(av, bv, acc, out_dtype=tl.int32)
    if EXTRA_RED > 0 and sp == 2:
        for e in tl.static_range(EXTRA_RED):
            step = (IT_PROD + e) * BK
            tle.gpu.async_wait_group(0)
            tle.gpu.metax.barrier()
            av = tle.gpu.set_layout(sa.load(), _TLE_DOTA_22)
            bv = tle.gpu.set_layout(sb.load(), _TLE_DOTB_22)
            tle.gpu.metax.barrier_shared()
            tle.gpu.copy(pa + step, sa, (64, BK), is_async=True)
            tle.gpu.copy(pb + step, sb, (BK, 64), is_async=True)
            tle.gpu.async_commit_group()
            acc = tl.dot(av, bv, acc, out_dtype=tl.int32)
    tle.gpu.async_wait_group(0)
    tle.gpu.metax.barrier()
    acc = tl.dot(
        tle.gpu.set_layout(sa.load(), _TLE_DOTA_22),
        tle.gpu.set_layout(sb.load(), _TLE_DOTB_22),
        acc,
        out_dtype=tl.int32,
    )

    off_p = rl[:, None] * 64 + cl[None, :]
    if sp < 2:
        tl.store(
            Partial + ((pid << 1) | sp) * 4096 + off_p,
            acc,
            eviction_policy="evict_first",
        )
        tl.debug_barrier()
        tl.atomic_add(Locks + pid, 1, sem="release", scope="gpu")
    else:
        s_a = tl.load(SA + b * M + pm * 64 + rl)
        s_b = tl.load(SB + b * N + pn * 64 + cl)
        while tl.atomic_cas(Locks + pid, 2, 0, sem="acq_rel", scope="gpu") != 2:
            pass
        pb0 = Partial + (pid * 2) * 4096 + off_p
        v0 = tl.load(pb0, eviction_policy="evict_first")
        v1 = tl.load(pb0 + 4096, eviction_policy="evict_first")
        ob = Out + b * (M * N) + pm * (64 * N) + pn * 64 + rl[:, None] * N + cl[None, :]
        tl.store(
            ob,
            ((acc + v0 + v1).to(tl.float32) * s_a[:, None] * s_b[None, :]).to(
                Out.dtype.element_ty
            ),
            eviction_policy="evict_first",
        )


@libentry(cache_binding=True)
@triton.jit
def _bmm_int8_tle_2x2_64x256_q_kernel(
    A,
    B,
    SA,
    SB,
    Out,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    SPLIT_FROM: tl.constexpr,
    GROUP_M: tl.constexpr,
    UF: tl.constexpr,
):
    # 2x2 sub-tile interleaved 64x64x256 CommonIR TLE kernel (32 KiB SMEM ->
    # 2 CTAs/AP) with zero-Split-K quarter-tile (32x32) spatial tail splitting.
    # For 104 < T64 <= 130 (e.g. 512x1024 -> 128 tiles), 104 full 64x64 CTAs
    # pair concurrently with 4*(T64-104) quarter 32x32 CTAs in a single wave
    # with zero workspace and zero atomics.
    BK: tl.constexpr = 256
    nm: tl.constexpr = M // 64
    nn: tl.constexpr = N // 64
    pid = tl.program_id(0)
    is_full = pid < SPLIT_FROM
    rem_p = pid - SPLIT_FROM
    tid = pid if is_full else (SPLIT_FROM + (rem_p >> 2))
    qm = ((rem_p >> 1) & 1) * 32
    qn = (rem_p & 1) * 32

    if GROUP_M <= 1:
        pm = tid % nm
        pn = tid // nm
    else:
        g = tid // (GROUP_M * nn)
        fm = g * GROUP_M
        sm = tl.minimum(nm - fm, GROUP_M)
        loc = tid % (GROUP_M * nn)
        pm = fm + loc % sm
        pn = loc // sm

    r32 = tl.arange(0, 32)
    c32 = tl.arange(0, 32)
    rk = tl.max_contiguous(tl.multiple_of(tl.arange(0, BK), BK), BK)
    m0 = pm * 64
    n0 = pn * 64

    ba0 = tle.gpu.alloc(
        (1, 32, BK), tl.int8, layout=_TLE_SMEM_A_128, scope=tle.gpu.smem
    )
    ba1 = tle.gpu.alloc(
        (1, 32, BK), tl.int8, layout=_TLE_SMEM_A_128, scope=tle.gpu.smem
    )
    bb0 = tle.gpu.alloc(
        (1, BK, 32), tl.int8, layout=_TLE_SMEM_B_128, scope=tle.gpu.smem
    )
    bb1 = tle.gpu.alloc(
        (1, BK, 32), tl.int8, layout=_TLE_SMEM_B_128, scope=tle.gpu.smem
    )
    sa0 = ba0.slot(0)
    sa1 = ba1.slot(0)
    sb0 = bb0.slot(0)
    sb1 = bb1.slot(0)

    if is_full:
        pa0 = A + m0 * K + (r32[:, None] * K + rk[None, :])
        pa1 = A + (m0 + 32) * K + (r32[:, None] * K + rk[None, :])
        pb0 = B + n0 * K + (c32[None, :] * K + rk[:, None])
        pb1 = B + (n0 + 32) * K + (c32[None, :] * K + rk[:, None])
        acc00 = tle.gpu.set_layout(tl.zeros((32, 32), dtype=tl.int32), _TLE_MMA_22)
        acc01 = tle.gpu.set_layout(tl.zeros((32, 32), dtype=tl.int32), _TLE_MMA_22)
        acc10 = tle.gpu.set_layout(tl.zeros((32, 32), dtype=tl.int32), _TLE_MMA_22)
        acc11 = tle.gpu.set_layout(tl.zeros((32, 32), dtype=tl.int32), _TLE_MMA_22)
        tle.gpu.copy(pa0, sa0, (32, BK), is_async=True)
        tle.gpu.copy(pb0, sb0, (BK, 32), is_async=True)
        tle.gpu.async_commit_group()
        tle.gpu.copy(pa1, sa1, (32, BK), is_async=True)
        tle.gpu.copy(pb1, sb1, (BK, 32), is_async=True)
        tle.gpu.async_commit_group()
        pa0 += BK
        pa1 += BK
        pb0 += BK
        pb1 += BK
        for _ in tl.range(K // BK - 1, loop_unroll_factor=UF):
            tle.gpu.async_wait_group(1)
            tle.gpu.metax.barrier()
            a0v = tle.gpu.set_layout(sa0.load(), _TLE_DOTA_22)
            b0v = tle.gpu.set_layout(sb0.load(), _TLE_DOTB_22)
            acc00 = tl.dot(a0v, b0v, acc00, out_dtype=tl.int32)
            tle.gpu.metax.barrier_shared()
            tle.gpu.copy(pa0, sa0, (32, BK), is_async=True)
            tle.gpu.copy(pb0, sb0, (BK, 32), is_async=True)
            tle.gpu.async_commit_group()
            tle.gpu.async_wait_group(1)
            tle.gpu.metax.barrier()
            a1v = tle.gpu.set_layout(sa1.load(), _TLE_DOTA_22)
            acc10 = tl.dot(a1v, b0v, acc10, out_dtype=tl.int32)
            b1v = tle.gpu.set_layout(sb1.load(), _TLE_DOTB_22)
            acc01 = tl.dot(a0v, b1v, acc01, out_dtype=tl.int32)
            tle.gpu.metax.barrier_shared()
            tle.gpu.copy(pa1, sa1, (32, BK), is_async=True)
            tle.gpu.copy(pb1, sb1, (BK, 32), is_async=True)
            tle.gpu.async_commit_group()
            acc11 = tl.dot(a1v, b1v, acc11, out_dtype=tl.int32)
            pa0 += BK
            pa1 += BK
            pb0 += BK
            pb1 += BK
        tle.gpu.async_wait_group(1)
        tle.gpu.metax.barrier()
        a0v = tle.gpu.set_layout(sa0.load(), _TLE_DOTA_22)
        b0v = tle.gpu.set_layout(sb0.load(), _TLE_DOTB_22)
        acc00 = tl.dot(a0v, b0v, acc00, out_dtype=tl.int32)
        tle.gpu.async_wait_group(0)
        tle.gpu.metax.barrier()
        a1v = tle.gpu.set_layout(sa1.load(), _TLE_DOTA_22)
        acc10 = tl.dot(a1v, b0v, acc10, out_dtype=tl.int32)
        b1v = tle.gpu.set_layout(sb1.load(), _TLE_DOTB_22)
        acc01 = tl.dot(a0v, b1v, acc01, out_dtype=tl.int32)
        acc11 = tl.dot(a1v, b1v, acc11, out_dtype=tl.int32)
        s_a0 = tl.load(SA + m0 + r32)
        s_a1 = tl.load(SA + m0 + 32 + r32)
        s_b0 = tl.load(SB + n0 + c32)
        s_b1 = tl.load(SB + n0 + 32 + c32)
        ob = Out + m0 * N + n0
        off = r32[:, None] * N + c32[None, :]
        tl.store(
            ob + off,
            (acc00.to(tl.float32) * s_a0[:, None] * s_b0[None, :]).to(
                Out.dtype.element_ty
            ),
            eviction_policy="evict_first",
        )
        tl.store(
            ob + 32 + off,
            (acc01.to(tl.float32) * s_a0[:, None] * s_b1[None, :]).to(
                Out.dtype.element_ty
            ),
            eviction_policy="evict_first",
        )
        tl.store(
            ob + 32 * N + off,
            (acc10.to(tl.float32) * s_a1[:, None] * s_b0[None, :]).to(
                Out.dtype.element_ty
            ),
            eviction_policy="evict_first",
        )
        tl.store(
            ob + 32 * N + 32 + off,
            (acc11.to(tl.float32) * s_a1[:, None] * s_b1[None, :]).to(
                Out.dtype.element_ty
            ),
            eviction_policy="evict_first",
        )
    else:
        mq = m0 + qm
        nq = n0 + qn
        pa = A + mq * K + (r32[:, None] * K + rk[None, :])
        pb = B + nq * K + (c32[None, :] * K + rk[:, None])
        acc = tle.gpu.set_layout(tl.zeros((32, 32), dtype=tl.int32), _TLE_MMA_22)
        tle.gpu.copy(pa, sa0, (32, BK), is_async=True)
        tle.gpu.copy(pb, sb0, (BK, 32), is_async=True)
        tle.gpu.async_commit_group()
        pa += BK
        pb += BK
        for _ in tl.range(K // BK - 1, loop_unroll_factor=UF):
            tle.gpu.async_wait_group(0)
            tle.gpu.metax.barrier()
            av = tle.gpu.set_layout(sa0.load(), _TLE_DOTA_22)
            bv = tle.gpu.set_layout(sb0.load(), _TLE_DOTB_22)
            tle.gpu.metax.barrier_shared()
            tle.gpu.copy(pa, sa0, (32, BK), is_async=True)
            tle.gpu.copy(pb, sb0, (BK, 32), is_async=True)
            tle.gpu.async_commit_group()
            acc = tl.dot(av, bv, acc, out_dtype=tl.int32)
            pa += BK
            pb += BK
        tle.gpu.async_wait_group(0)
        tle.gpu.metax.barrier()
        acc = tl.dot(
            tle.gpu.set_layout(sa0.load(), _TLE_DOTA_22),
            tle.gpu.set_layout(sb0.load(), _TLE_DOTB_22),
            acc,
            out_dtype=tl.int32,
        )
        sa_v = tl.load(SA + mq + r32)
        sb_v = tl.load(SB + nq + c32)
        ob_q = Out + mq * N + nq + r32[:, None] * N + c32[None, :]
        tl.store(
            ob_q,
            (acc.to(tl.float32) * sa_v[:, None] * sb_v[None, :]).to(
                Out.dtype.element_ty
            ),
            eviction_policy="evict_first",
        )


@libentry(cache_binding=True)
@triton.jit
def _bmm_int8_tle_2x2_128_kernel(
    A,
    B,
    SA,
    SB,
    Out,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    SPLIT_FROM: tl.constexpr,
    GROUP_M: tl.constexpr,
    SPLIT_MODE: tl.constexpr,
    BATCHED: tl.constexpr,
    TRANSPOSED_OUT: tl.constexpr,
    UF: tl.constexpr,
):
    # 2x2 sub-tile interleaved 128x128x128 CommonIR TLE kernel (32 KiB SMEM ->
    # 2 CTAs/AP on 104-AP C550, ~348 TOPS steady state). Removing the redundant
    # barrier_shared() before acc00/acc01 allows mxcc to interleave lds_b128
    # and mma_16x16x16i8 without stalls.
    # SPLIT_MODE:
    #   0 = pure full 128x128 tiles (zero divergence)
    #   1 = quarter-tile 64x64 tail (104 < T <= 130 -> <= 208 CTAs, 1.0 wave)
    #   2 = half-M 64x128 tail (e.g. T=448 -> 416 full + 64 half = 480 CTAs)
    BK: tl.constexpr = 128
    nm: tl.constexpr = M // 128
    nn: tl.constexpr = N // 128
    tpb: tl.constexpr = nm * nn
    pid = tl.program_id(0)

    if SPLIT_MODE == 0:
        is_full = True
        tid = pid
        qm = 0
        qn = 0
    else:
        is_full = pid < SPLIT_FROM
        rem_p = pid - SPLIT_FROM
        if SPLIT_MODE == 1:
            tid = pid if is_full else (SPLIT_FROM + (rem_p >> 2))
            qm = ((rem_p >> 1) & 1) * 64
            qn = (rem_p & 1) * 64
        else:
            tid = pid if is_full else (SPLIT_FROM + (rem_p >> 1))
            qm = (rem_p & 1) * 64
            qn = 0

    if BATCHED:
        b = tid // tpb
        loc_b = tid % tpb
    else:
        b = 0
        loc_b = tid
    if GROUP_M <= 1:
        pm = loc_b % nm
        pn = loc_b // nm
    else:
        g = loc_b // (GROUP_M * nn)
        fm = g * GROUP_M
        sm = tl.minimum(nm - fm, GROUP_M)
        loc = loc_b % (GROUP_M * nn)
        pm = fm + loc % sm
        pn = loc // sm

    r64 = tl.arange(0, 64)
    c64 = tl.arange(0, 64)
    rk = tl.max_contiguous(tl.multiple_of(tl.arange(0, BK), BK), BK)
    m0 = pm * 128
    n0 = pn * 128
    a_b = A + b * (M * K)
    b_b = B + b * (N * K)

    ba0 = tle.gpu.alloc(
        (1, 64, BK), tl.int8, layout=_TLE_SMEM_A_128, scope=tle.gpu.smem
    )
    ba1 = tle.gpu.alloc(
        (1, 64, BK), tl.int8, layout=_TLE_SMEM_A_128, scope=tle.gpu.smem
    )
    bb0 = tle.gpu.alloc(
        (1, BK, 64), tl.int8, layout=_TLE_SMEM_B_128, scope=tle.gpu.smem
    )
    bb1 = tle.gpu.alloc(
        (1, BK, 64), tl.int8, layout=_TLE_SMEM_B_128, scope=tle.gpu.smem
    )
    sa0 = ba0.slot(0)
    sa1 = ba1.slot(0)
    sb0 = bb0.slot(0)
    sb1 = bb1.slot(0)

    if SPLIT_MODE == 0 or is_full:
        pa0 = a_b + m0 * K + (r64[:, None] * K + rk[None, :])
        pa1 = a_b + (m0 + 64) * K + (r64[:, None] * K + rk[None, :])
        pb0 = b_b + n0 * K + (c64[None, :] * K + rk[:, None])
        pb1 = b_b + (n0 + 64) * K + (c64[None, :] * K + rk[:, None])
        acc00 = tle.gpu.set_layout(tl.zeros((64, 64), dtype=tl.int32), _TLE_MMA_22)
        acc01 = tle.gpu.set_layout(tl.zeros((64, 64), dtype=tl.int32), _TLE_MMA_22)
        acc10 = tle.gpu.set_layout(tl.zeros((64, 64), dtype=tl.int32), _TLE_MMA_22)
        acc11 = tle.gpu.set_layout(tl.zeros((64, 64), dtype=tl.int32), _TLE_MMA_22)
        tle.gpu.copy(pa0, sa0, (64, BK), is_async=True)
        tle.gpu.copy(pb0, sb0, (BK, 64), is_async=True)
        tle.gpu.async_commit_group()
        tle.gpu.copy(pa1, sa1, (64, BK), is_async=True)
        tle.gpu.copy(pb1, sb1, (BK, 64), is_async=True)
        tle.gpu.async_commit_group()
        pa0 += BK
        pa1 += BK
        pb0 += BK
        pb1 += BK
        for _ in tl.range(K // BK - 1, loop_unroll_factor=UF):
            tle.gpu.async_wait_group(1)
            tle.gpu.metax.barrier()
            a0v = tle.gpu.set_layout(sa0.load(), _TLE_DOTA_22)
            b0v = tle.gpu.set_layout(sb0.load(), _TLE_DOTB_22)
            acc00 = tl.dot(a0v, b0v, acc00, out_dtype=tl.int32)
            tle.gpu.metax.barrier_shared()
            tle.gpu.copy(pa0, sa0, (64, BK), is_async=True)
            tle.gpu.copy(pb0, sb0, (BK, 64), is_async=True)
            tle.gpu.async_commit_group()
            tle.gpu.async_wait_group(1)
            tle.gpu.metax.barrier()
            a1v = tle.gpu.set_layout(sa1.load(), _TLE_DOTA_22)
            acc10 = tl.dot(a1v, b0v, acc10, out_dtype=tl.int32)
            b1v = tle.gpu.set_layout(sb1.load(), _TLE_DOTB_22)
            acc01 = tl.dot(a0v, b1v, acc01, out_dtype=tl.int32)
            tle.gpu.metax.barrier_shared()
            tle.gpu.copy(pa1, sa1, (64, BK), is_async=True)
            tle.gpu.copy(pb1, sb1, (BK, 64), is_async=True)
            tle.gpu.async_commit_group()
            acc11 = tl.dot(a1v, b1v, acc11, out_dtype=tl.int32)
            pa0 += BK
            pa1 += BK
            pb0 += BK
            pb1 += BK
        tle.gpu.async_wait_group(1)
        tle.gpu.metax.barrier()
        a0v = tle.gpu.set_layout(sa0.load(), _TLE_DOTA_22)
        b0v = tle.gpu.set_layout(sb0.load(), _TLE_DOTB_22)
        acc00 = tl.dot(a0v, b0v, acc00, out_dtype=tl.int32)
        tle.gpu.async_wait_group(0)
        tle.gpu.metax.barrier()
        a1v = tle.gpu.set_layout(sa1.load(), _TLE_DOTA_22)
        acc10 = tl.dot(a1v, b0v, acc10, out_dtype=tl.int32)
        b1v = tle.gpu.set_layout(sb1.load(), _TLE_DOTB_22)
        acc01 = tl.dot(a0v, b1v, acc01, out_dtype=tl.int32)
        acc11 = tl.dot(a1v, b1v, acc11, out_dtype=tl.int32)
        s_a0 = tl.load(SA + b * M + m0 + r64)
        s_a1 = tl.load(SA + b * M + m0 + 64 + r64)
        s_b0 = tl.load(SB + b * N + n0 + c64)
        s_b1 = tl.load(SB + b * N + n0 + 64 + c64)
        if TRANSPOSED_OUT:
            ob = Out + b * (M * N) + n0 * M + m0
            off = r64[:, None] + c64[None, :] * M
            tl.store(
                ob + off,
                (acc00.to(tl.float32) * s_b0[None, :] * s_a0[:, None]).to(
                    Out.dtype.element_ty
                ),
                eviction_policy="evict_first",
            )
            tl.store(
                ob + 64 * M + off,
                (acc01.to(tl.float32) * s_b1[None, :] * s_a0[:, None]).to(
                    Out.dtype.element_ty
                ),
                eviction_policy="evict_first",
            )
            tl.store(
                ob + 64 + off,
                (acc10.to(tl.float32) * s_b0[None, :] * s_a1[:, None]).to(
                    Out.dtype.element_ty
                ),
                eviction_policy="evict_first",
            )
            tl.store(
                ob + 64 * M + 64 + off,
                (acc11.to(tl.float32) * s_b1[None, :] * s_a1[:, None]).to(
                    Out.dtype.element_ty
                ),
                eviction_policy="evict_first",
            )
        else:
            ob = Out + b * (M * N) + m0 * N + n0
            off = r64[:, None] * N + c64[None, :]
            tl.store(
                ob + off,
                (acc00.to(tl.float32) * s_a0[:, None] * s_b0[None, :]).to(
                    Out.dtype.element_ty
                ),
                eviction_policy="evict_first",
            )
            tl.store(
                ob + 64 + off,
                (acc01.to(tl.float32) * s_a0[:, None] * s_b1[None, :]).to(
                    Out.dtype.element_ty
                ),
                eviction_policy="evict_first",
            )
            tl.store(
                ob + 64 * N + off,
                (acc10.to(tl.float32) * s_a1[:, None] * s_b0[None, :]).to(
                    Out.dtype.element_ty
                ),
                eviction_policy="evict_first",
            )
            tl.store(
                ob + 64 * N + 64 + off,
                (acc11.to(tl.float32) * s_a1[:, None] * s_b1[None, :]).to(
                    Out.dtype.element_ty
                ),
                eviction_policy="evict_first",
            )
    elif SPLIT_MODE == 1:
        mq = m0 + qm
        nq = n0 + qn
        pa = a_b + mq * K + (r64[:, None] * K + rk[None, :])
        pb = b_b + nq * K + (c64[None, :] * K + rk[:, None])
        acc = tle.gpu.set_layout(tl.zeros((64, 64), dtype=tl.int32), _TLE_MMA_22)
        tle.gpu.copy(pa, sa0, (64, BK), is_async=True)
        tle.gpu.copy(pb, sb0, (BK, 64), is_async=True)
        tle.gpu.async_commit_group()
        pa += BK
        pb += BK
        for _ in tl.range(K // BK - 1, loop_unroll_factor=UF):
            tle.gpu.async_wait_group(0)
            tle.gpu.metax.barrier()
            av = tle.gpu.set_layout(sa0.load(), _TLE_DOTA_22)
            bv = tle.gpu.set_layout(sb0.load(), _TLE_DOTB_22)
            tle.gpu.metax.barrier_shared()
            tle.gpu.copy(pa, sa0, (64, BK), is_async=True)
            tle.gpu.copy(pb, sb0, (BK, 64), is_async=True)
            tle.gpu.async_commit_group()
            acc = tl.dot(av, bv, acc, out_dtype=tl.int32)
            pa += BK
            pb += BK
        tle.gpu.async_wait_group(0)
        tle.gpu.metax.barrier()
        acc = tl.dot(
            tle.gpu.set_layout(sa0.load(), _TLE_DOTA_22),
            tle.gpu.set_layout(sb0.load(), _TLE_DOTB_22),
            acc,
            out_dtype=tl.int32,
        )
        sa_v = tl.load(SA + b * M + mq + r64)
        sb_v = tl.load(SB + b * N + nq + c64)
        if TRANSPOSED_OUT:
            ob_q = Out + b * (M * N) + nq * M + mq + r64[:, None] + c64[None, :] * M
            tl.store(
                ob_q,
                (acc.to(tl.float32) * sb_v[None, :] * sa_v[:, None]).to(
                    Out.dtype.element_ty
                ),
                eviction_policy="evict_first",
            )
        else:
            ob_q = Out + b * (M * N) + mq * N + nq + r64[:, None] * N + c64[None, :]
            tl.store(
                ob_q,
                (acc.to(tl.float32) * sa_v[:, None] * sb_v[None, :]).to(
                    Out.dtype.element_ty
                ),
                eviction_policy="evict_first",
            )
    else:
        mh = m0 + qm
        pa = a_b + mh * K + (r64[:, None] * K + rk[None, :])
        pb0 = b_b + n0 * K + (c64[None, :] * K + rk[:, None])
        pb1 = b_b + (n0 + 64) * K + (c64[None, :] * K + rk[:, None])
        acc0 = tle.gpu.set_layout(tl.zeros((64, 64), dtype=tl.int32), _TLE_MMA_22)
        acc1 = tle.gpu.set_layout(tl.zeros((64, 64), dtype=tl.int32), _TLE_MMA_22)
        tle.gpu.copy(pa, sa0, (64, BK), is_async=True)
        tle.gpu.copy(pb0, sb0, (BK, 64), is_async=True)
        tle.gpu.async_commit_group()
        tle.gpu.copy(pb1, sb1, (BK, 64), is_async=True)
        tle.gpu.async_commit_group()
        pa += BK
        pb0 += BK
        pb1 += BK
        for _ in tl.range(K // BK - 1, loop_unroll_factor=UF):
            tle.gpu.async_wait_group(1)
            tle.gpu.metax.barrier()
            av = tle.gpu.set_layout(sa0.load(), _TLE_DOTA_22)
            b0v = tle.gpu.set_layout(sb0.load(), _TLE_DOTB_22)
            acc0 = tl.dot(av, b0v, acc0, out_dtype=tl.int32)
            tle.gpu.metax.barrier_shared()
            tle.gpu.copy(pa, sa0, (64, BK), is_async=True)
            tle.gpu.copy(pb0, sb0, (BK, 64), is_async=True)
            tle.gpu.async_commit_group()
            tle.gpu.async_wait_group(1)
            tle.gpu.metax.barrier()
            b1v = tle.gpu.set_layout(sb1.load(), _TLE_DOTB_22)
            acc1 = tl.dot(av, b1v, acc1, out_dtype=tl.int32)
            tle.gpu.metax.barrier_shared()
            tle.gpu.copy(pb1, sb1, (BK, 64), is_async=True)
            tle.gpu.async_commit_group()
            pa += BK
            pb0 += BK
            pb1 += BK
        tle.gpu.async_wait_group(1)
        tle.gpu.metax.barrier()
        av = tle.gpu.set_layout(sa0.load(), _TLE_DOTA_22)
        b0v = tle.gpu.set_layout(sb0.load(), _TLE_DOTB_22)
        acc0 = tl.dot(av, b0v, acc0, out_dtype=tl.int32)
        tle.gpu.async_wait_group(0)
        tle.gpu.metax.barrier()
        acc1 = tl.dot(
            av, tle.gpu.set_layout(sb1.load(), _TLE_DOTB_22), acc1, out_dtype=tl.int32
        )
        sa_v = tl.load(SA + b * M + mh + r64)
        s_b0 = tl.load(SB + b * N + n0 + c64)
        s_b1 = tl.load(SB + b * N + n0 + 64 + c64)
        if TRANSPOSED_OUT:
            ob_h = Out + b * (M * N) + n0 * M + mh
            off = r64[:, None] + c64[None, :] * M
            tl.store(
                ob_h + off,
                (acc0.to(tl.float32) * s_b0[None, :] * sa_v[:, None]).to(
                    Out.dtype.element_ty
                ),
                eviction_policy="evict_first",
            )
            tl.store(
                ob_h + 64 * M + off,
                (acc1.to(tl.float32) * s_b1[None, :] * sa_v[:, None]).to(
                    Out.dtype.element_ty
                ),
                eviction_policy="evict_first",
            )
        else:
            ob_h = Out + b * (M * N) + mh * N + n0
            off = r64[:, None] * N + c64[None, :]
            tl.store(
                ob_h + off,
                (acc0.to(tl.float32) * sa_v[:, None] * s_b0[None, :]).to(
                    Out.dtype.element_ty
                ),
                eviction_policy="evict_first",
            )
            tl.store(
                ob_h + 64 + off,
                (acc1.to(tl.float32) * sa_v[:, None] * s_b1[None, :]).to(
                    Out.dtype.element_ty
                ),
                eviction_policy="evict_first",
            )


@libentry(cache_binding=True)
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


@libentry(cache_binding=True)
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
    TRANSPOSED_OUT: tl.constexpr,
    M_OFF: tl.constexpr,
    OUT_M: tl.constexpr,
    N_OFF: tl.constexpr,
    OUT_N: tl.constexpr,
    USE_INT64: tl.constexpr,
    WM: tl.constexpr,
    WN: tl.constexpr,
    SCEN_ID: tl.constexpr,
):
    # Explicit FlagTree TLE async global-to-shared pipeline with swizzled SMEM
    # and pinned MetaX MMA layouts. Bypassing VGPR round-trips cuts register
    # pressure roughly in half and fits 2 CTAs/SM (32 KiB) or 4 CTAs/SM (16 KiB)
    # on C550. SCEN_ID distinguishes compiler options in libentry's cache key.
    SMEM_A: tl.constexpr = _TLE_SMEM_A_64 if BK == 64 else _TLE_SMEM_A_128
    SMEM_B: tl.constexpr = _TLE_SMEM_B_64 if BK == 64 else _TLE_SMEM_B_128
    MMA_ENC: tl.constexpr = (
        _TLE_MMA_12
        if (WM == 1 and WN == 2)
        else (
            _TLE_MMA_14
            if (WM == 1 and WN == 4)
            else (_TLE_MMA_21 if (WM == 2 and WN == 1) else _TLE_MMA_22)
        )
    )
    DOT_A_ENC: tl.constexpr = (
        _TLE_DOTA_12
        if (WM == 1 and WN == 2)
        else (
            _TLE_DOTA_14
            if (WM == 1 and WN == 4)
            else (_TLE_DOTA_21 if (WM == 2 and WN == 1) else _TLE_DOTA_22)
        )
    )
    DOT_B_ENC: tl.constexpr = (
        _TLE_DOTB_12
        if (WM == 1 and WN == 2)
        else (
            _TLE_DOTB_14
            if (WM == 1 and WN == 4)
            else (_TLE_DOTB_21 if (WM == 2 and WN == 1) else _TLE_DOTB_22)
        )
    )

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
    ALIGNED_OUT: tl.constexpr = ALIGNED_M and ALIGNED_N
    TOT_M: tl.constexpr = OUT_M if OUT_M > 0 else (N if TRANSPOSED_OUT else M)
    TOT_N: tl.constexpr = OUT_N if OUT_N > 0 else (M if TRANSPOSED_OUT else N)
    am = (
        tl.max_contiguous(tl.multiple_of(rm, BM), BM)
        if (STAGES == 1 and ALIGNED_M)
        else (rm if ALIGNED_M else tl.where(rm < M, rm, 0))
    )
    bn = (
        tl.max_contiguous(tl.multiple_of(rn, BN), BN)
        if (STAGES == 1 and ALIGNED_N)
        else (rn if ALIGNED_N else tl.where(rn < N, rn, 0))
    )
    if USE_INT64:
        am = am.to(tl.int64)
        bn = bn.to(tl.int64)

    CHUNK: tl.constexpr = triton.cdiv(triton.cdiv(K, BK), SPLIT_K) * BK
    k_start = split * CHUNK
    rk = (
        tl.max_contiguous(tl.multiple_of(tl.arange(0, BK), BK), BK)
        if STAGES == 1
        else tl.arange(0, BK)
    )
    if TRANSPOSED_OUT:
        a_row = am[:, None] + N_OFF if N_OFF > 0 else am[:, None]
        b_col = bn[None, :] + M_OFF if M_OFF > 0 else bn[None, :]
        pa = A + batch * (TOT_N * K) + a_row * K + rk[None, :]
        pb = B + batch * (TOT_M * K) + b_col * K + rk[:, None]
    else:
        a_row = am[:, None] + M_OFF if M_OFF > 0 else am[:, None]
        b_col = bn[None, :] + N_OFF if N_OFF > 0 else bn[None, :]
        pa = A + batch * (TOT_M * K) + a_row * K + rk[None, :]
        pb = B + batch * (TOT_N * K) + b_col * K + rk[:, None]
    if SPLIT_K > 1:
        pa += k_start
        pb += k_start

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
    elif STAGES == 1:
        # 1-stage SMEM + VGPR-overlap pipeline (32 KiB for 128x128x128 or
        # 64x64x256 -> 2 CTAs/SM; 16 KiB for 64x64x128 -> 4 CTAs/SM): sibling
        # CTAs on the same SM hide async_wait_group(0) and barrier_shared().
        sa0 = buf_a.slot(0)
        sb0 = buf_b.slot(0)
        if ALIGNED_K:
            tle.gpu.copy(pa, sa0, (BM, BK), is_async=True)
            tle.gpu.copy(pb, sb0, (BK, BN), is_async=True)
        else:
            km0 = k_start + rk < K
            tle.gpu.copy(pa, sa0, (BM, BK), mask=km0[None, :], is_async=True)
            tle.gpu.copy(pb, sb0, (BK, BN), mask=km0[:, None], is_async=True)
        tle.gpu.async_commit_group()
        pa += BK
        pb += BK
        for i in range(ITERS - 1):
            tle.gpu.async_wait_group(0)
            tle.gpu.metax.barrier()
            a_v = tle.gpu.set_layout(sa0.load(), DOT_A_ENC)
            b_v = tle.gpu.set_layout(sb0.load(), DOT_B_ENC)
            tle.gpu.metax.barrier_shared()
            if ALIGNED_K:
                tle.gpu.copy(pa, sa0, (BM, BK), is_async=True)
                tle.gpu.copy(pb, sb0, (BK, BN), is_async=True)
            else:
                km = k_start + (i + 1) * BK + rk < K
                tle.gpu.copy(pa, sa0, (BM, BK), mask=km[None, :], is_async=True)
                tle.gpu.copy(pb, sb0, (BK, BN), mask=km[:, None], is_async=True)
            tle.gpu.async_commit_group()
            acc = tl.dot(a_v, b_v, acc, out_dtype=tl.int32)
            pa += BK
            pb += BK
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
                        tle.gpu.copy(
                            pa, sa_s, (BM, BK), mask=km[None, :], is_async=True
                        )
                        tle.gpu.copy(
                            pb, sb_s, (BK, BN), mask=km[:, None], is_async=True
                        )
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
            # Unroll short three-stage loops so the compiler can fold the
            # rotating slot indices and any fully in-bounds K iterations.
            STEPS: tl.constexpr = ITERS - PREFETCH
            UNROLL: tl.constexpr = STEPS if STAGES == 3 and UNROLL_STAGES else 1
            for i in tl.range(STEPS, loop_unroll_factor=UNROLL):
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

    o_base = Out + batch * (TOT_M * TOT_N)
    if SPLIT_K == 1 and TRANSPOSED_OUT and BM == 128 and BN == 128:
        # 2-way split transposed store keeps layout-conversion SMEM within
        # 32 KiB (preserving 2 CTAs/SM) and issues coalesced row writes.
        sa = (
            tl.load(SA + batch * TOT_N + (rm + N_OFF))
            if ALIGNED_M
            else tl.load(SA + batch * TOT_N + (rm + N_OFF), rm < M, other=0.0)
        )
        a0, a1 = tl.split(tl.permute(tl.reshape(acc, (128, 2, 64)), (0, 2, 1)))
        rr0 = pn * 128 + tl.arange(0, 64)
        for ci in tl.static_range(2):
            ap = a0 if ci == 0 else a1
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
            ptr = (
                o_base
                + (rr[:, None] + M_OFF).to(tl.int64) * TOT_N
                + (rm[None, :] + N_OFF)
            )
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
        sa = tl.load(SA + batch * TOT_N + (rm + N_OFF), rm < M, other=0.0)
        sb = tl.load(SB + batch * TOT_M + (rn + M_OFF), rn < N, other=0.0)
        val = tl.trans(
            (acc.to(tl.float32) * sb[None, :] * sa[:, None]).to(Out.dtype.element_ty)
        )
        ptr = (
            o_base + (rn[:, None] + M_OFF).to(tl.int64) * TOT_N + (rm[None, :] + N_OFF)
        )
        if ALIGNED_OUT:
            tl.store(ptr, val)
        else:
            tl.store(ptr, val, (rn[:, None] < N) & (rm[None, :] < M))
    elif SPLIT_K == 1:
        sa = (
            tl.load(SA + batch * TOT_M + (rm + M_OFF))
            if ALIGNED_M
            else tl.load(SA + batch * TOT_M + (rm + M_OFF), rm < M, other=0.0)
        )
        sb = (
            tl.load(SB + batch * TOT_N + (rn + N_OFF))
            if ALIGNED_N
            else tl.load(SB + batch * TOT_N + (rn + N_OFF), rn < N, other=0.0)
        )
        val = (acc.to(tl.float32) * sa[:, None] * sb[None, :]).to(Out.dtype.element_ty)
        ptr = (
            o_base + (rm[:, None] + M_OFF).to(tl.int64) * TOT_N + (rn[None, :] + N_OFF)
        )
        if BM >= 128 and ALIGNED_OUT:
            tl.store(ptr, val, eviction_policy="evict_first")
        elif BM >= 128:
            tl.store(
                ptr,
                val,
                (rm[:, None] < M) & (rn[None, :] < N),
                eviction_policy="evict_first",
            )
        elif ALIGNED_OUT:
            tl.store(ptr, val)
        else:
            tl.store(ptr, val, (rm[:, None] < M) & (rn[None, :] < N))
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
            sb = tl.load(SB + batch * TOT_N + (rn + N_OFF), rn < N, other=0.0)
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
                out_v = (tot.to(tl.float32) * sa[:, None] * sb[None, :]).to(
                    Out.dtype.element_ty
                )
                tl.store(
                    o_base
                    + (rm_c[:, None] + M_OFF).to(tl.int64) * TOT_N
                    + (rn[None, :] + N_OFF),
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


@libentry(cache_binding=True)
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


@libentry(cache_binding=True)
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


def _select_tle_config(batch: int, rows: int, cols: int, k: int, low_prec_out: bool):
    # Returns (BM, BN, BK, stages, split_k, single_kernel, wm, wn, group_m,
    # reuse_after_load, unroll_stages, transposed_out, scen_id) or None when
    # the standard Triton or split-wave path wins.
    # scen_id: 0 -> pipeline="", scenario=""
    #          1 -> pipeline="basic", scenario=""
    #          2 -> pipeline="basic", scenario="mla"
    if not _HAS_METAX_TLE or k < 128 or cols < 64:
        return None
    if batch == 1 and cols == 1024 and k == 4096:
        if rows <= 16:
            return (16, 32, 256, 2, 6, True, 1, 2, 1, True, True, False, 2)
        if rows <= 32:
            return (32, 64, 256, 2, 4, True, 2, 2, 1, False, True, False, 0)
        if rows <= 48:
            return (16, 64, 128, 2, 4, True, 1, 4, 1, False, True, False, 0)
        if rows <= 64:
            return (32, 32, 128, 2, 3, True, 2, 2, 1, False, False, False, 0)
        if rows <= 96:
            return (32, 32, 128, 3, 2, True, 2, 2, 1, True, False, False, 2)
        if rows <= 128:
            # Three split-K partitions give 96 CTAs. Two tiles can be in
            # flight while the third shared-memory slot feeds the MMA.
            return (64, 64, 128, 3, 3, True, 2, 2, 1, False, True, False, 2)
        if rows <= 152:
            return (64, 64, 128, 2, 4, False, 2, 2, 1, False, True, False, 0)
        if rows <= 192:
            return (64, 64, 128, 3, 2, True, 2, 2, 1, False, False, False, 0)
        if rows <= 256:
            return (64, 64, 128, 2, 3, True, 2, 2, 1, False, False, False, 0)
        if rows <= 384:
            return (64, 64, 128, 4, 1, False, 2, 2, 1, False, False, False, 0)
        if rows <= 416:
            # 32x64x128 maps M=400..416 to exactly 208 CTAs (2.00 waves on 104 SMs).
            return (32, 64, 128, 2, 1, False, 2, 2, 4, False, True, False, 0)
        if rows <= 512:
            return None
        if rows <= 832:
            # 64x64x256 1-stage fits 32 KiB SMEM (2 CTAs/SM, 208 CTAs/wave).
            return (64, 64, 256, 1, 1, False, 2, 2, 4, True, False, False, 2)
        if rows <= 1536:
            # Use 2-stage Triton 128x128x128 w8 ig4 so cold-L2 eager launches
            # stay stable without 4-CTA/SM 1-stage L2 contention.
            return None
        if rows < 2560:
            # 128x128x128 1-stage fits 32 KiB SMEM (2 CTAs/SM, 208 CTAs/wave).
            return (128, 128, 128, 1, 1, False, 2, 2, 4, True, False, False, 2)
        if rows <= 3328:
            return (
                128,
                128,
                128,
                1,
                1,
                False,
                2,
                2,
                1 if low_prec_out else 8,
                True,
                False,
                low_prec_out,
                2,
            )
        if rows <= 4352:
            return None
        if rows >= 8192:
            return (
                128,
                128,
                128,
                1,
                1,
                False,
                2,
                2,
                1 if low_prec_out else 8,
                True,
                False,
                low_prec_out,
                2,
            )
        return None
    if batch == 1 and rows >= 8192 and cols >= 4096 and k == 1024 and low_prec_out:
        # 128x128x128 1-stage SWAP with pipeline=basic default scenario reaches
        # 2 CTAs/SM and avoids 256x256 cold-L2 epilogue stalls on 16384x7168x1024.
        return (128, 128, 128, 1, 1, False, 2, 2, 8, True, False, True, 1)
    if 128 <= k <= 512 and cols >= 2048 and rows >= 128:
        # Wide-N small-K shapes (e.g. 448x7168x256) need BK=64 so K has >=4
        # stages to hide global latency via TLE async copies.
        return (64, 128, 64, 2, 1, False, 2, 2, 4, False, True, False, 0)
    if batch > 1 and cols == 1024 and k == 4096 and rows <= 256:
        bm, bn, bk = (32, 64, 128) if rows <= 64 else (64, 64, 128)
        tiles = batch * triton.cdiv(rows, bm) * triton.cdiv(cols, bn)
        sk = 3 if tiles <= 32 else (2 if tiles <= 64 else 1)
        return (bm, bn, bk, 2, sk, sk > 1, 2, 2, 1, False, sk == 1, False, 0)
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
        return (bm, bn, bk, 2, sk, sk > 1, 2, 2, 1, False, False, False, 0)
    if (
        rows >= 256
        and cols >= 256
        and k >= 256
        and not (
            batch == 1
            and rows >= 15360
            and cols >= 2048
            and cols % 256 == 64
            and k >= 4096
            and low_prec_out
        )
    ):
        tiles_128 = batch * triton.cdiv(rows, 128) * triton.cdiv(cols, 128)
        if tiles_128 >= 64:
            # 128x128x128 1-stage TLE fits 32 KiB SMEM (2 CTAs/SM) and outperforms
            # standard Triton by 18-33% across general LLM prefill and multi-batch
            # workloads.
            trans = low_prec_out and (
                (batch == 1 and rows <= 512 and cols >= 4 * rows)
                or (batch > 1 and cols > rows)
            )
            gm = (
                1
                if batch > 1
                else (8 if (rows >= 2048 and cols >= 2048) or trans else 1)
            )
            return (128, 128, 128, 1, 1, False, 2, 2, gm, True, False, trans, 2)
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
    n_off: int = 0,
    out_n: int = 0,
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
        transposed_out,
        scen_id,
    ) = tle_cfg
    if transposed_out:
        a_in, b_in = B.transpose(1, 2), A.transpose(1, 2)
        sa_in, sb_in = B_scale, A_scale
        eff_m, eff_n = N, M
    else:
        a_in, b_in = A, B
        sa_in, sb_in = A_scale, B_scale
        eff_m, eff_n = M, N
    tiles = triton.cdiv(eff_m, bm) * triton.cdiv(eff_n, bn)
    total_tiles = batch * tiles
    partial_elems = (
        total_tiles * split_k * bm * bn
        if single_kernel
        else batch * split_k * eff_m * eff_n
    )
    if split_k > 1 and partial_elems * 4 > MAX_SPLITK_WORKSPACE_BYTES:
        return False
    if split_k > 1:
        partial, locks = _get_splitk_workspace(
            A.device, partial_elems, total_tiles if single_kernel else 1
        )
    else:
        partial = locks = None
    chunk_red = 1 if bm * bn <= 64 * 64 else 2
    pipe = "" if scen_id == 0 else "basic"
    scen = "mla" if scen_id == 2 else ""
    bmm_int8_tle_kernel[(tiles, split_k, batch)](
        a_in,
        b_in,
        sa_in,
        sb_in,
        out,
        partial,
        locks,
        eff_m,
        eff_n,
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
        transposed_out,
        m_off,
        out_m,
        n_off,
        out_n,
        use_int64,
        wm,
        wn,
        scen_id,
        num_warps=wm * wn,
        num_stages=1,
        pipeline=pipe,
        scenario=scen,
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
        if batch == 1 and pow2_direct and not use_int64:
            if K >= 1024 and A.data_ptr() % 4 == 0 and B.data_ptr() % 4 == 0:
                _bmm_int8_single_row_packed_kernel[(N,)](
                    A,
                    B,
                    A_scale,
                    B_scale,
                    out,
                    K // 4,
                    256,
                    num_warps=2,
                    num_stages=1,
                    pipeline="basic",
                    enable_fp_fusion=False,
                )
                return out
            _bmm_int8_single_row_kernel[(N,)](
                A,
                B,
                A_scale,
                B_scale,
                out,
                K,
                num_warps=2,
                num_stages=1,
                pipeline="basic",
                enable_fp_fusion=False,
            )
            return out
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

    low_prec_out = out.dtype in (torch.bfloat16, torch.float16)
    # FlagTree TLE async-copy path requires 16-byte alignment for vec=16 copies.
    tle_aligned = (
        K % 16 == 0
        and A.data_ptr() % 16 == 0
        and B.data_ptr() % 16 == 0
        and (batch == 1 or ((M * K) % 16 == 0 and (N * K) % 16 == 0))
    )
    batch_int64 = use_int64 or (
        batch * max((M + 256) * K, (N + 256) * K, (M + 256) * N) >= 2**31
    )
    if _HAS_METAX_TLE and tle_aligned and not batch_int64:
        if (
            batch == 1
            and M == 16
            and N % 16 == 0
            and 48 <= N // 16 <= 68
            and K >= 2304
            and K % 256 == 0
        ):
            ntiles_16 = N // 16
            partial, locks = _get_splitk_workspace(
                A.device, ntiles_16 * 3 * 256, ntiles_16
            )
            use_bk512 = K >= 3072 and K % 512 == 0
            _bmm_int8_tle_m16_lfw_sk3_kernel[(ntiles_16, 3)](
                A,
                B,
                A_scale,
                B_scale,
                out,
                partial,
                locks,
                N,
                K,
                512 if use_bk512 else 256,
                2 if use_bk512 else 3,
                use_bk512,
                num_warps=1,
                num_stages=1,
                pipeline="basic",
                scenario="mla",
                enable_fp_fusion=False,
            )
            return out
    if _HAS_METAX_TLE and tle_aligned and not batch_int64 and N % 64 == 0:
        nn_64 = N // 64
        if batch == 1 and M % 64 == 0 and K >= 1536 and K % 256 == 0:
            nm_64 = M // 64
            ntiles_64 = nm_64 * nn_64
            if 24 <= ntiles_64 <= 34:
                partial, locks = _get_splitk_workspace(
                    A.device, ntiles_64 * 2 * 64 * 64, ntiles_64
                )
                _bmm_int8_tle_des_sk3_kernel[(nm_64, nn_64, 3)](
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
                    64,
                    64,
                    256,
                    2,
                    2,
                    False,
                    False,
                    0,
                    num_warps=4,
                    num_stages=1,
                    pipeline="",
                    scenario="",
                    enable_fp_fusion=False,
                )
                return out
        if batch == 1 and M % 32 == 0 and K >= 1536 and K % 256 == 0:
            nm_32 = M // 32
            ntiles_32 = nm_32 * nn_64
            if 24 <= ntiles_32 <= 34:
                partial, locks = _get_splitk_workspace(
                    A.device, ntiles_32 * 2 * 32 * 64, ntiles_32
                )
                _bmm_int8_tle_des_sk3_kernel[(nm_32, nn_64, 3)](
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
                    32,
                    64,
                    256,
                    1,
                    4,
                    False,
                    False,
                    2,
                    num_warps=4,
                    num_stages=1,
                    pipeline="basic",
                    scenario="mla",
                    enable_fp_fusion=False,
                )
                return out
        if batch > 1 and M % 64 == 0 and K >= 1536 and K % 256 == 0:
            ntiles_64_b = batch * (M // 64) * nn_64
            if 48 <= ntiles_64_b <= 68:
                partial, locks = _get_splitk_workspace(
                    A.device, ntiles_64_b * 2 * 64 * 64, ntiles_64_b
                )
                _bmm_int8_tle_des_sk3_s1_64_kernel[(ntiles_64_b, 3)](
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
                    num_warps=4,
                    num_stages=1,
                    pipeline="basic",
                    scenario="mla",
                    enable_fp_fusion=False,
                )
                return out
        if batch > 1 and M % 128 == 0 and K >= 768 and K % 128 == 0:
            nm_128 = M // 128
            tiles_in_b = nm_128 * nn_64
            ntiles_b = batch * tiles_in_b
            if 24 <= ntiles_b <= 34:
                partial, locks = _get_splitk_workspace(
                    A.device, ntiles_b * 2 * 128 * 64, ntiles_b
                )
                _bmm_int8_tle_des_sk3_kernel[(tiles_in_b, batch, 3)](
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
                    128,
                    64,
                    128,
                    2,
                    2,
                    True,
                    True,
                    2,
                    num_warps=4,
                    num_stages=1,
                    pipeline="basic",
                    scenario="mla",
                    enable_fp_fusion=False,
                )
                return out
        if batch == 1 and M % 64 == 0 and K >= 512 and K % 256 == 0:
            ntiles_64 = (M // 64) * nn_64
            if 104 < ntiles_64 <= 130:
                _bmm_int8_tle_2x2_64x256_q_kernel[(104 + 4 * (ntiles_64 - 104),)](
                    A,
                    B,
                    A_scale,
                    B_scale,
                    out,
                    M,
                    N,
                    K,
                    104,
                    8,
                    2 if K >= 1024 else 1,
                    num_warps=4,
                    num_stages=1,
                    pipeline="",
                    scenario="",
                    enable_fp_fusion=False,
                )
                return out
        if (
            M % 128 == 0
            and N % 128 == 0
            and K >= 256
            and K % 128 == 0
            and not (batch == 1 and N == 1024 and K == 4096 and 3328 < M <= 4352)
        ):
            t_128 = batch * (M // 128) * (N // 128)
            if t_128 >= 64:
                uf_128 = 2 if K >= 512 else 1
                if 104 < t_128 <= 130:
                    split_mode = 1
                    sf = 104
                    grid_128 = 104 + 4 * (t_128 - 104)
                    trans = low_prec_out and (batch > 1 and M == N)
                    gm = 8 if (batch == 1 and M > N) else (2 if trans else 1)
                elif t_128 > 208 and 1 <= t_128 % 104 <= 52:
                    split_mode = 2
                    sf = (t_128 // 104) * 104
                    grid_128 = sf + 2 * (t_128 - sf)
                    trans = low_prec_out and (N > M)
                    gm = 2 if batch == 1 else 1
                else:
                    split_mode = 0
                    sf = t_128
                    grid_128 = t_128
                    trans = low_prec_out and (batch > 1 or M > N)
                    gm = 4 if batch > 1 else (1 if trans else 8)
                if trans:
                    a_in, b_in = B.transpose(1, 2), A.transpose(1, 2)
                    sa_in, sb_in = B_scale, A_scale
                    eff_m, eff_n = N, M
                else:
                    a_in, b_in = A, B
                    sa_in, sb_in = A_scale, B_scale
                    eff_m, eff_n = M, N
                _bmm_int8_tle_2x2_128_kernel[(grid_128,)](
                    a_in,
                    b_in,
                    sa_in,
                    sb_in,
                    out,
                    eff_m,
                    eff_n,
                    K,
                    sf,
                    gm,
                    split_mode,
                    batch > 1,
                    trans,
                    uf_128,
                    num_warps=4,
                    num_stages=1,
                    pipeline="basic",
                    scenario="mla",
                    enable_fp_fusion=False,
                )
                return out
    tle_cfg = _select_tle_config(batch, M, N, K, low_prec_out) if tle_aligned else None
    if tle_cfg is not None:
        launched = _launch_tle_slice(
            A, B, A_scale, B_scale, out, batch, M, N, K, tle_cfg, 0, 0, use_int64
        )
        if launched:
            return out

    if batch == 1 and N == 1024 and K == 4096 and 416 < M <= 512:
        bm, bn, bk, sk = 128, 128, 128, 3
        tiles = triton.cdiv(M, bm) * triton.cdiv(N, bn)
        partial, _ = _get_splitk_workspace(A.device, sk * M * N, 1)
        iglp = 4 if _HAS_METAX_IGLP else 0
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
            iglp,
            0,
            num_warps=8,
            num_stages=2,
            pipeline="basic",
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
    # 3328 < M <= 4352 splits into 3328 rows (208 CTAs = 1.00 wave of 2 CTAs/SM
    # 1-stage 128x128x128 SWAP TLE) plus a 1-stage 64x64x256 TLE tail (<= 208 CTAs).
    if (
        batch == 1
        and N == 1024
        and K == 4096
        and 3328 < M <= 4352
        and _HAS_METAX_TLE
        and tle_aligned
    ):
        m1 = 3328
        m2 = M - m1
        main_cfg = (
            128,
            128,
            128,
            1,
            1,
            False,
            2,
            2,
            1 if low_prec_out else 8,
            True,
            False,
            low_prec_out,
            2,
        )
        tail_cfg = (64, 64, 256, 1, 1, False, 2, 2, 4, True, False, False, 2)
        _launch_tle_slice(
            A, B, A_scale, B_scale, out, 1, m1, N, K, main_cfg, 0, M, use_int64, 0, N
        )
        _launch_tle_slice(
            A, B, A_scale, B_scale, out, 1, m2, N, K, tail_cfg, m1, M, use_int64, 0, N
        )
        return out

    # Non-TLE fallback wave-aligned Split-Wave when _HAS_METAX_TLE is disabled.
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
    # a 64-col remainder (e.g. 16384x2112x7168 = 2048 SWP256 + 64 1-stage TLE).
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
        if _HAS_METAX_TLE and tle_aligned and K % 128 == 0:
            tail_cfg = (128, 64, 128, 1, 1, False, 2, 2, 1, True, False, False, 2)
            _launch_tle_slice(
                A,
                B,
                A_scale,
                B_scale,
                out,
                1,
                M,
                n2,
                K,
                tail_cfg,
                0,
                M,
                use_int64,
                n1,
                N,
            )
            return out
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
    elif N >= 1024 and K >= 1024 and M >= 1536 and low_prec_out:
        bm, bn, bk, warps, iglp = 256, 128, 64, 8, 4
    elif M >= 128 and N >= 128 and K >= 128:
        bm, bn, bk, warps, iglp = 128, 128, 128, 8, 4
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
    logger.debug("GEMS_METAX BMM_W8A8")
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
