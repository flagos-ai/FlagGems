# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from functools import lru_cache

import torch
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.hopper import (
    fence_async_shared,
    mbarrier,
    tma,
    warpgroup_mma,
    warpgroup_mma_init,
    warpgroup_mma_wait,
)
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor

WIDE_TILE_TMA_FACTOR = 0.90
PIGGY_MAX_TAIL_ROWS = 16
PIGGY_UNDERFILL_NUMERATOR = 3
PIGGY_UNDERFILL_DENOMINATOR = 4


def cdiv_int(num: int, den: int) -> int:
    return (num + den - 1) // den


@lru_cache(maxsize=16)
def device_sm_count(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


@lru_cache(maxsize=32)
def cached_mma_shared_layout(
    block: tuple[int, ...], is_bf16: bool
) -> gl.NVMMASharedLayout:
    return gl.NVMMASharedLayout.get_default_for(
        block, gl.bfloat16 if is_bf16 else gl.float8e4nv
    )


def make_tma_desc(
    tensor: torch.Tensor,
    shape: tuple[int, ...],
    strides: tuple[int, ...],
    block: tuple[int, ...],
    is_bf16: bool = False,
) -> TensorDescriptor:
    return TensorDescriptor(
        tensor, shape, strides, block, cached_mma_shared_layout(block, is_bf16)
    )


@gluon.jit
def smem_2d(sm, slot, flat_2d: gl.constexpr):
    desc = sm.index(slot)
    return desc if flat_2d else desc.reshape((sm.shape[2], sm.shape[3]))


@gluon.jit
def issue_tma_ab(
    a_d,
    b_d,
    a_sm,
    b_sm,
    bar,
    r_off,
    c_off,
    k_off,
    slot,
    nbytes: gl.constexpr,
    flat_2d: gl.constexpr,
):
    mbarrier.expect(bar, nbytes)
    if flat_2d:
        tma.async_copy_global_to_shared(b_d, [c_off, k_off], bar, b_sm.index(slot))
        tma.async_copy_global_to_shared(a_d, [r_off, k_off], bar, a_sm.index(slot))
    else:
        b_id = gl.program_id(1)
        tma.async_copy_global_to_shared(
            b_d, [b_id, c_off, k_off], bar, b_sm.index(slot)
        )
        tma.async_copy_global_to_shared(
            a_d, [b_id, r_off, k_off], bar, a_sm.index(slot)
        )


@gluon.jit
def issue_piggy_tma(
    a_d,
    at_d,
    b_d,
    a_sm,
    at_sm,
    b_sm,
    bar,
    r_off,
    tail_r: gl.constexpr,
    c_off,
    k_off,
    slot,
    is_last,
    flat_2d: gl.constexpr,
):
    if is_last:
        issue_tma_ab(
            a_d,
            b_d,
            a_sm,
            b_sm,
            bar,
            r_off,
            c_off,
            k_off,
            slot,
            (64 + 16 + 128) * 128,
            flat_2d,
        )
        if flat_2d:
            tma.async_copy_global_to_shared(
                at_d, [tail_r, k_off], bar, at_sm.index(slot)
            )
        else:
            tma.async_copy_global_to_shared(
                at_d, [gl.program_id(1), tail_r, k_off], bar, at_sm.index(slot)
            )
    else:
        issue_tma_ab(
            a_d,
            b_d,
            a_sm,
            b_sm,
            bar,
            r_off,
            c_off,
            k_off,
            slot,
            (64 + 128) * 128,
            flat_2d,
        )


@gluon.jit
def tma_store_c(
    c_d,
    c_slot,
    r_off,
    c_off,
    tile_bf16,
    wait_before: gl.constexpr,
    flat_2d: gl.constexpr,
):
    if wait_before:
        tma.store_wait(0)
    if flat_2d:
        c_slot.store(tile_bf16)
        fence_async_shared()
        tma.async_copy_shared_to_global(c_d, [r_off, c_off], c_slot)
    else:
        c_slot.reshape((c_slot.shape[1], c_slot.shape[2])).store(tile_bf16)
        fence_async_shared()
        # Explicit partition barrier avoids Triton 3.6 dropping bar.sync after memdesc reshape.
        gl.thread_barrier()
        tma.async_copy_shared_to_global(c_d, [gl.program_id(1), r_off, c_off], c_slot)


@gluon.jit
def load_coop_tile(
    a_d,
    b_d,
    a_sm,
    b_sm,
    empty,
    full,
    m: gl.constexpr,
    n: gl.constexpr,
    k: gl.constexpr,
    bm: gl.constexpr,
    bn: gl.constexpr,
    stages: gl.constexpr,
    programs: gl.constexpr,
    persistent: gl.constexpr,
    flat_2d: gl.constexpr,
):
    nt: gl.constexpr = (n + bn - 1) // bn
    kt: gl.constexpr = k // 128
    nbytes: gl.constexpr = (bm + bn) * 128
    if persistent:
        total: gl.constexpr = ((m + bm - 1) // bm) * nt
        seq = 0
        for pid in range(gl.program_id(0), total, programs):
            tm, tn = pid // nt, pid % nt
            for kb in range(kt):
                slot = seq % stages
                phase = (seq // stages) % 2
                mbarrier.wait(empty.index(slot), phase ^ 1, pred=seq >= stages)
                issue_tma_ab(
                    a_d,
                    b_d,
                    a_sm,
                    b_sm,
                    full.index(slot),
                    tm * bm,
                    tn * bn,
                    kb * 128,
                    slot,
                    nbytes,
                    flat_2d,
                )
                seq += 1
    else:
        pid = gl.program_id(0)
        tm, tn = pid // nt, pid % nt
        for kb in gl.static_range(stages):
            issue_tma_ab(
                a_d,
                b_d,
                a_sm,
                b_sm,
                full.index(kb),
                tm * bm,
                tn * bn,
                kb * 128,
                kb,
                nbytes,
                flat_2d,
            )
        for kb in range(stages, kt):
            slot = kb % stages
            phase = (kb // stages) % 2
            mbarrier.wait(empty.index(slot), phase ^ 1)
            issue_tma_ab(
                a_d,
                b_d,
                a_sm,
                b_sm,
                full.index(slot),
                tm * bm,
                tn * bn,
                kb * 128,
                slot,
                nbytes,
                flat_2d,
            )


@gluon.jit
def compute_coop_128x128(
    c_d,
    sa_p,
    sb_p,
    s_sab,
    s_sbb,
    a_sm,
    b_sm,
    c_sm,
    empty,
    full,
    m: gl.constexpr,
    n: gl.constexpr,
    k: gl.constexpr,
    stages: gl.constexpr,
    programs: gl.constexpr,
    k_group: gl.constexpr,
    flat_2d: gl.constexpr,
    wg: gl.constexpr,
):
    mma_l: gl.constexpr = gl.NVMMADistributedLayout(
        version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, 128, 32]
    )
    b_off = gl.program_id(1).to(gl.int64)
    sa_base = sa_p if flat_2d else sa_p + b_off * s_sab
    sb_base = sb_p if flat_2d else sb_p + b_off * s_sbb
    nt: gl.constexpr = (n + 127) // 128
    total: gl.constexpr = ((m + 127) // 128) * nt
    seq = 0
    for pid in range(gl.program_id(0), total, programs):
        tm, tn = pid // nt, pid % nt
        rows = tm * 128 + wg * 64 + gl.arange(0, 64, layout=gl.SliceLayout(1, mma_l))
        cols = tn * 128 + gl.arange(0, 128, layout=gl.SliceLayout(0, mma_l))
        # Preload channel scales before the K loop to hide cold-L2 DRAM latency.
        sa = gl.load(sa_base + rows, rows < m, 0.0)
        sb = gl.load(sb_base + cols, cols < n, 0.0)
        acc = gl.full((64, 128), 0, gl.float32, layout=mma_l)
        for _ in range(k // (128 * k_group)):
            partial = warpgroup_mma_init(
                gl.full((64, 128), 0, gl.float32, layout=mma_l)
            )
            for j in gl.static_range(k_group):
                slot = (seq + j) % stages
                phase = ((seq + j) // stages) % 2
                mbarrier.wait(full.index(slot), phase)
                partial = warpgroup_mma(
                    smem_2d(a_sm, slot, flat_2d).slice(wg * 64, 64, 0),
                    smem_2d(b_sm, slot, flat_2d).permute((1, 0)),
                    partial,
                    use_acc=j != 0,
                    is_async=True,
                )
                if j > 0:
                    partial = warpgroup_mma_wait(1, deps=(partial,))
                    mbarrier.arrive(empty.index((seq + j - 1) % stages))
            partial = warpgroup_mma_wait(0, deps=(partial,))
            # Release the SMEM stage before FP32 promotion so TMA overlaps FADD.
            mbarrier.arrive(empty.index((seq + k_group - 1) % stages))
            acc += partial
            seq += k_group
        scaled = (acc * sa[:, None] * sb[None, :]).to(gl.bfloat16)
        tma_store_c(
            c_d, c_sm.index(wg), tm * 128 + wg * 64, tn * 128, scaled, True, flat_2d
        )
    tma.store_wait(0)


@gluon.jit
def coop_128x128_fp8_gemm(
    a_d,
    b_d,
    c_d,
    sa_p,
    sb_p,
    s_sab,
    s_sbb,
    m: gl.constexpr,
    n: gl.constexpr,
    k: gl.constexpr,
    stages: gl.constexpr,
    programs: gl.constexpr,
    k_group: gl.constexpr,
    persistent: gl.constexpr,
    flat_2d: gl.constexpr,
):
    ab_shape: gl.constexpr = [stages, 128, 128] if flat_2d else [stages, 1, 128, 128]
    c_shape: gl.constexpr = [2, 64, 128] if flat_2d else [2, 1, 64, 128]
    a_sm = gl.allocate_shared_memory(a_d.dtype, ab_shape, a_d.layout)
    b_sm = gl.allocate_shared_memory(b_d.dtype, ab_shape, b_d.layout)
    c_sm = gl.allocate_shared_memory(gl.bfloat16, c_shape, c_d.layout)
    full = gl.allocate_shared_memory(gl.int64, [stages, 1], mbarrier.MBarrierLayout())
    empty = gl.allocate_shared_memory(gl.int64, [stages, 1], mbarrier.MBarrierLayout())
    for i in gl.static_range(stages):
        mbarrier.init(full.index(i), count=1)
        mbarrier.init(empty.index(i), count=2)
    # 200 regs/consumer avoids spilling at 1 CTA/SM (SMEM already fills the SM).
    gl.warp_specialize(
        [
            (
                compute_coop_128x128,
                (
                    c_d,
                    sa_p,
                    sb_p,
                    s_sab,
                    s_sbb,
                    a_sm,
                    b_sm,
                    c_sm,
                    empty,
                    full,
                    m,
                    n,
                    k,
                    stages,
                    programs,
                    k_group,
                    flat_2d,
                    0,
                ),
            ),
            (
                compute_coop_128x128,
                (
                    c_d,
                    sa_p,
                    sb_p,
                    s_sab,
                    s_sbb,
                    a_sm,
                    b_sm,
                    c_sm,
                    empty,
                    full,
                    m,
                    n,
                    k,
                    stages,
                    programs,
                    k_group,
                    flat_2d,
                    1,
                ),
            ),
            (
                load_coop_tile,
                (
                    a_d,
                    b_d,
                    a_sm,
                    b_sm,
                    empty,
                    full,
                    m,
                    n,
                    k,
                    128,
                    128,
                    stages,
                    programs,
                    persistent,
                    flat_2d,
                ),
            ),
        ],
        [4, 1],
        [200, 32],
    )
    for i in gl.static_range(stages):
        mbarrier.invalidate(full.index(i))
        mbarrier.invalidate(empty.index(i))


@gluon.jit
def compute_coop_wide(
    c_d,
    sa_p,
    sb_p,
    s_sab,
    s_sbb,
    a_sm,
    b_sm,
    c_sm,
    empty,
    full,
    m: gl.constexpr,
    n: gl.constexpr,
    k: gl.constexpr,
    stages: gl.constexpr,
    programs: gl.constexpr,
    k_group: gl.constexpr,
    wide_m: gl.constexpr,
    flat_2d: gl.constexpr,
    wg: gl.constexpr,
):
    # Share one 64x128 partial across two 64x128 FP32 accumulators (0 register spills).
    mma_l: gl.constexpr = gl.NVMMADistributedLayout(
        version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, 128, 32]
    )
    b_off = gl.program_id(1).to(gl.int64)
    sa_base = sa_p if flat_2d else sa_p + b_off * s_sab
    sb_base = sb_p if flat_2d else sb_p + b_off * s_sbb
    bm: gl.constexpr = 256 if wide_m else 128
    bn: gl.constexpr = 128 if wide_m else 256
    nt: gl.constexpr = (n + bn - 1) // bn
    total: gl.constexpr = ((m + bm - 1) // bm) * nt
    seq = 0
    for pid in range(gl.program_id(0), total, programs):
        tm, tn = pid // nt, pid % nt
        acc0 = gl.full((64, 128), 0, gl.float32, layout=mma_l)
        acc1 = gl.full((64, 128), 0, gl.float32, layout=mma_l)
        for _ in range(k // (128 * k_group)):
            p0 = warpgroup_mma_init(gl.full((64, 128), 0, gl.float32, layout=mma_l))
            for j in gl.static_range(k_group):
                slot = (seq + j) % stages
                phase = ((seq + j) // stages) % 2
                mbarrier.wait(full.index(slot), phase)
                a_t = smem_2d(a_sm, slot, flat_2d)
                b_t = smem_2d(b_sm, slot, flat_2d)
                if wide_m:
                    a_op = a_t.slice(wg * 128, 64, 0)
                    b_op = b_t.permute((1, 0))
                else:
                    a_op = a_t.slice(wg * 64, 64, 0)
                    b_op = b_t.slice(0, 128, 0).permute((1, 0))
                p0 = warpgroup_mma(a_op, b_op, p0, use_acc=j != 0, is_async=True)
            p0 = warpgroup_mma_wait(0, deps=(p0,))
            acc0 += p0
            p1 = warpgroup_mma_init(gl.full((64, 128), 0, gl.float32, layout=mma_l))
            for j in gl.static_range(k_group):
                slot = (seq + j) % stages
                a_t = smem_2d(a_sm, slot, flat_2d)
                b_t = smem_2d(b_sm, slot, flat_2d)
                if wide_m:
                    a_op = a_t.slice(wg * 128 + 64, 64, 0)
                    b_op = b_t.permute((1, 0))
                else:
                    a_op = a_t.slice(wg * 64, 64, 0)
                    b_op = b_t.slice(128, 128, 0).permute((1, 0))
                p1 = warpgroup_mma(a_op, b_op, p1, use_acc=j != 0, is_async=True)
                if j > 0:
                    p1 = warpgroup_mma_wait(1, deps=(p1,))
                    mbarrier.arrive(empty.index((seq + j - 1) % stages))
            p1 = warpgroup_mma_wait(0, deps=(p1,))
            mbarrier.arrive(empty.index((seq + k_group - 1) % stages))
            acc1 += p1
            seq += k_group
        c_slot = c_sm.index(wg)
        if wide_m:
            cols = tn * 128 + gl.arange(0, 128, layout=gl.SliceLayout(0, mma_l))
            sb = gl.load(sb_base + cols, cols < n, 0.0)[None, :]
            r0 = tm * 256 + wg * 128 + gl.arange(0, 64, layout=gl.SliceLayout(1, mma_l))
            sa0 = gl.load(sa_base + r0, r0 < m, 0.0)[:, None]
            tma_store_c(
                c_d,
                c_slot,
                tm * 256 + wg * 128,
                tn * 128,
                (acc0 * sa0 * sb).to(gl.bfloat16),
                True,
                flat_2d,
            )
            r1 = r0 + 64
            sa1 = gl.load(sa_base + r1, r1 < m, 0.0)[:, None]
            tma_store_c(
                c_d,
                c_slot,
                tm * 256 + wg * 128 + 64,
                tn * 128,
                (acc1 * sa1 * sb).to(gl.bfloat16),
                True,
                flat_2d,
            )
        else:
            rows = (
                tm * 128 + wg * 64 + gl.arange(0, 64, layout=gl.SliceLayout(1, mma_l))
            )
            sa = gl.load(sa_base + rows, rows < m, 0.0)[:, None]
            c0 = tn * 256 + gl.arange(0, 128, layout=gl.SliceLayout(0, mma_l))
            sb0 = gl.load(sb_base + c0, c0 < n, 0.0)[None, :]
            tma_store_c(
                c_d,
                c_slot,
                tm * 128 + wg * 64,
                tn * 256,
                (acc0 * sa * sb0).to(gl.bfloat16),
                True,
                flat_2d,
            )
            c1 = c0 + 128
            sb1 = gl.load(sb_base + c1, c1 < n, 0.0)[None, :]
            tma_store_c(
                c_d,
                c_slot,
                tm * 128 + wg * 64,
                tn * 256 + 128,
                (acc1 * sa * sb1).to(gl.bfloat16),
                True,
                flat_2d,
            )
    tma.store_wait(0)


@gluon.jit
def coop_wide_fp8_gemm(
    a_d,
    b_d,
    c_d,
    sa_p,
    sb_p,
    s_sab,
    s_sbb,
    m: gl.constexpr,
    n: gl.constexpr,
    k: gl.constexpr,
    stages: gl.constexpr,
    programs: gl.constexpr,
    k_group: gl.constexpr,
    wide_m: gl.constexpr,
    flat_2d: gl.constexpr,
):
    bm: gl.constexpr = 256 if wide_m else 128
    bn: gl.constexpr = 128 if wide_m else 256
    a_shape: gl.constexpr = [stages, bm, 128] if flat_2d else [stages, 1, bm, 128]
    b_shape: gl.constexpr = [stages, bn, 128] if flat_2d else [stages, 1, bn, 128]
    c_shape: gl.constexpr = [2, 64, 128] if flat_2d else [2, 1, 64, 128]
    a_sm = gl.allocate_shared_memory(a_d.dtype, a_shape, a_d.layout)
    b_sm = gl.allocate_shared_memory(b_d.dtype, b_shape, b_d.layout)
    c_sm = gl.allocate_shared_memory(gl.bfloat16, c_shape, c_d.layout)
    full = gl.allocate_shared_memory(gl.int64, [stages, 1], mbarrier.MBarrierLayout())
    empty = gl.allocate_shared_memory(gl.int64, [stages, 1], mbarrier.MBarrierLayout())
    for i in gl.static_range(stages):
        mbarrier.init(full.index(i), count=1)
        mbarrier.init(empty.index(i), count=2)
    gl.warp_specialize(
        [
            (
                compute_coop_wide,
                (
                    c_d,
                    sa_p,
                    sb_p,
                    s_sab,
                    s_sbb,
                    a_sm,
                    b_sm,
                    c_sm,
                    empty,
                    full,
                    m,
                    n,
                    k,
                    stages,
                    programs,
                    k_group,
                    wide_m,
                    flat_2d,
                    0,
                ),
            ),
            (
                compute_coop_wide,
                (
                    c_d,
                    sa_p,
                    sb_p,
                    s_sab,
                    s_sbb,
                    a_sm,
                    b_sm,
                    c_sm,
                    empty,
                    full,
                    m,
                    n,
                    k,
                    stages,
                    programs,
                    k_group,
                    wide_m,
                    flat_2d,
                    1,
                ),
            ),
            (
                load_coop_tile,
                (
                    a_d,
                    b_d,
                    a_sm,
                    b_sm,
                    empty,
                    full,
                    m,
                    n,
                    k,
                    bm,
                    bn,
                    stages,
                    programs,
                    True,
                    flat_2d,
                ),
            ),
        ],
        [4, 1],
        [232, 40],
    )
    for i in gl.static_range(stages):
        mbarrier.invalidate(full.index(i))
        mbarrier.invalidate(empty.index(i))


@gluon.jit
def load_piggy_64x128(
    a_d,
    at_d,
    b_d,
    a_sm,
    at_sm,
    b_sm,
    empty,
    full,
    m: gl.constexpr,
    k: gl.constexpr,
    stages: gl.constexpr,
    has_tail: gl.constexpr,
    flat_2d: gl.constexpr,
):
    pid = gl.program_id(0)
    mt: gl.constexpr = m // 64
    tm, tn = pid % mt, pid // mt
    kt: gl.constexpr = k // 128
    is_last = has_tail and (tm == mt - 1)
    tail_r: gl.constexpr = mt * 64
    for kb in gl.static_range(stages):
        issue_piggy_tma(
            a_d,
            at_d,
            b_d,
            a_sm,
            at_sm,
            b_sm,
            full.index(kb),
            tm * 64,
            tail_r,
            tn * 128,
            kb * 128,
            kb,
            is_last,
            flat_2d,
        )
    for kb in range(stages, kt):
        slot = kb % stages
        phase = (kb // stages) % 2
        mbarrier.wait(empty.index(slot), phase ^ 1)
        issue_piggy_tma(
            a_d,
            at_d,
            b_d,
            a_sm,
            at_sm,
            b_sm,
            full.index(slot),
            tm * 64,
            tail_r,
            tn * 128,
            kb * 128,
            slot,
            is_last,
            flat_2d,
        )


@gluon.jit
def compute_piggy_64x128(
    c_d,
    c_p,
    sa_p,
    sb_p,
    s_cb,
    s_sab,
    s_sbb,
    a_sm,
    at_sm,
    b_sm,
    c_sm,
    empty,
    full,
    m: gl.constexpr,
    n: gl.constexpr,
    k: gl.constexpr,
    out_sm: gl.constexpr,
    stages: gl.constexpr,
    has_tail: gl.constexpr,
    flat_2d: gl.constexpr,
    wg: gl.constexpr,
):
    body_l: gl.constexpr = gl.NVMMADistributedLayout(
        version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, 64, 32]
    )
    tail_l: gl.constexpr = gl.NVMMADistributedLayout(
        version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, 16, 32]
    )
    b_off = gl.program_id(1).to(gl.int64)
    sa_base = sa_p if flat_2d else sa_p + b_off * s_sab
    sb_base = sb_p if flat_2d else sb_p + b_off * s_sbb
    pid = gl.program_id(0)
    mt: gl.constexpr = m // 64
    tm, tn = pid % mt, pid // mt
    rows = tm * 64 + gl.arange(0, 64, layout=gl.SliceLayout(1, body_l))
    cols = tn * 128 + wg * 64 + gl.arange(0, 64, layout=gl.SliceLayout(0, body_l))
    sa = gl.load(sa_base + rows, rows < m, 0.0)
    sb = gl.load(sb_base + cols, cols < n, 0.0)
    is_last = has_tail and (tm == mt - 1)
    if is_last:
        # Fold up to 16 trailing rows into the final M-tile CTAs to reuse b_sm in one wave.
        tail_r: gl.constexpr = mt * 64
        t_rows = tail_r + gl.arange(0, 16, layout=gl.SliceLayout(0, tail_l))
        t_cols = tn * 128 + wg * 64 + gl.arange(0, 64, layout=gl.SliceLayout(1, tail_l))
        t_sa = gl.load(sa_base + t_rows, t_rows < m, 0.0)[None, :]
        t_sb = gl.load(sb_base + t_cols, t_cols < n, 0.0)[:, None]
        acc_m = gl.full((64, 64), 0, gl.float32, layout=body_l)
        acc_t = gl.full((64, 16), 0, gl.float32, layout=tail_l)
        for kb in range(k // 128):
            slot = kb % stages
            phase = (kb // stages) % 2
            mbarrier.wait(full.index(slot), phase)
            b_half = smem_2d(b_sm, slot, flat_2d).slice(wg * 64, 64, 0)
            p_m = warpgroup_mma(
                smem_2d(a_sm, slot, flat_2d),
                b_half.permute((1, 0)),
                warpgroup_mma_init(gl.full((64, 64), 0, gl.float32, layout=body_l)),
                use_acc=False,
                is_async=True,
            )
            p_t = warpgroup_mma(
                b_half,
                smem_2d(at_sm, slot, flat_2d).permute((1, 0)),
                warpgroup_mma_init(gl.full((64, 16), 0, gl.float32, layout=tail_l)),
                use_acc=False,
                is_async=True,
            )
            p_m = warpgroup_mma_wait(1, deps=(p_m,))
            acc_m += p_m
            p_t = warpgroup_mma_wait(0, deps=(p_t,))
            mbarrier.arrive(empty.index(slot))
            acc_t += p_t
        tma_store_c(
            c_d,
            c_sm.index(wg),
            tm * 64,
            tn * 128 + wg * 64,
            (acc_m * sa[:, None] * sb[None, :]).to(gl.bfloat16),
            False,
            flat_2d,
        )
        c_base = c_p if flat_2d else c_p + b_off * s_cb
        t_off = t_rows[None, :].to(gl.int64) * out_sm + t_cols[:, None].to(gl.int64)
        gl.store(
            c_base + t_off,
            (acc_t * t_sa * t_sb).to(gl.bfloat16),
            (t_rows[None, :] < m) & (t_cols[:, None] < n),
        )
    else:
        acc_b = gl.full((64, 64), 0, gl.float32, layout=body_l)
        for kb in range(k // 128):
            slot = kb % stages
            phase = (kb // stages) % 2
            mbarrier.wait(full.index(slot), phase)
            p_b = warpgroup_mma(
                smem_2d(a_sm, slot, flat_2d),
                smem_2d(b_sm, slot, flat_2d).slice(wg * 64, 64, 0).permute((1, 0)),
                warpgroup_mma_init(gl.full((64, 64), 0, gl.float32, layout=body_l)),
                use_acc=False,
                is_async=True,
            )
            p_b = warpgroup_mma_wait(0, deps=(p_b,))
            mbarrier.arrive(empty.index(slot))
            acc_b += p_b
        tma_store_c(
            c_d,
            c_sm.index(wg),
            tm * 64,
            tn * 128 + wg * 64,
            (acc_b * sa[:, None] * sb[None, :]).to(gl.bfloat16),
            False,
            flat_2d,
        )
    tma.store_wait(0)


@gluon.jit
def piggy_64x128_fp8_gemm(
    a_d,
    at_d,
    b_d,
    c_d,
    c_p,
    sa_p,
    sb_p,
    s_cb,
    s_sab,
    s_sbb,
    m: gl.constexpr,
    n: gl.constexpr,
    k: gl.constexpr,
    out_sm: gl.constexpr,
    stages: gl.constexpr,
    has_tail: gl.constexpr,
    flat_2d: gl.constexpr,
):
    tail_stages: gl.constexpr = stages if has_tail else 1
    a_shape: gl.constexpr = [stages, 64, 128] if flat_2d else [stages, 1, 64, 128]
    at_shape: gl.constexpr = (
        [tail_stages, 16, 128] if flat_2d else [tail_stages, 1, 16, 128]
    )
    b_shape: gl.constexpr = [stages, 128, 128] if flat_2d else [stages, 1, 128, 128]
    c_shape: gl.constexpr = [2, 64, 64] if flat_2d else [2, 1, 64, 64]
    a_sm = gl.allocate_shared_memory(a_d.dtype, a_shape, a_d.layout)
    at_sm = gl.allocate_shared_memory(at_d.dtype, at_shape, at_d.layout)
    b_sm = gl.allocate_shared_memory(b_d.dtype, b_shape, b_d.layout)
    c_sm = gl.allocate_shared_memory(gl.bfloat16, c_shape, c_d.layout)
    full = gl.allocate_shared_memory(gl.int64, [stages, 1], mbarrier.MBarrierLayout())
    empty = gl.allocate_shared_memory(gl.int64, [stages, 1], mbarrier.MBarrierLayout())
    for i in gl.static_range(stages):
        mbarrier.init(full.index(i), count=1)
        mbarrier.init(empty.index(i), count=2)
    gl.warp_specialize(
        [
            (
                compute_piggy_64x128,
                (
                    c_d,
                    c_p,
                    sa_p,
                    sb_p,
                    s_cb,
                    s_sab,
                    s_sbb,
                    a_sm,
                    at_sm,
                    b_sm,
                    c_sm,
                    empty,
                    full,
                    m,
                    n,
                    k,
                    out_sm,
                    stages,
                    has_tail,
                    flat_2d,
                    0,
                ),
            ),
            (
                compute_piggy_64x128,
                (
                    c_d,
                    c_p,
                    sa_p,
                    sb_p,
                    s_cb,
                    s_sab,
                    s_sbb,
                    a_sm,
                    at_sm,
                    b_sm,
                    c_sm,
                    empty,
                    full,
                    m,
                    n,
                    k,
                    out_sm,
                    stages,
                    has_tail,
                    flat_2d,
                    1,
                ),
            ),
            (
                load_piggy_64x128,
                (
                    a_d,
                    at_d,
                    b_d,
                    a_sm,
                    at_sm,
                    b_sm,
                    empty,
                    full,
                    m,
                    k,
                    stages,
                    has_tail,
                    flat_2d,
                ),
            ),
        ],
        [4, 1],
        [192, 32],
    )
    for i in gl.static_range(stages):
        mbarrier.invalidate(full.index(i))
        mbarrier.invalidate(empty.index(i))


@lru_cache(maxsize=256)
def select_cooperative_spec(
    device_index: int, rows: int, cols: int, reduction: int
) -> tuple[str, int, int]:
    """Pick a cooperative tile geometry by minimizing effective wave area."""
    sm_count = device_sm_count(device_index)
    tiles_128 = cdiv_int(rows, 128) * cdiv_int(cols, 128)
    body_tiles = (rows // 64) * (cols // 128)
    if (
        rows >= 64
        and rows % 64 <= PIGGY_MAX_TAIL_ROWS
        and cols % 128 == 0
        and reduction >= 768
        and reduction % 128 == 0
        and tiles_128 * PIGGY_UNDERFILL_DENOMINATOR
        < sm_count * PIGGY_UNDERFILL_NUMERATOR
        and tiles_128 < body_tiles <= sm_count
    ):
        return "piggy", body_tiles, 6
    t_128x256 = cdiv_int(rows, 128) * cdiv_int(cols, 256)
    t_256x128 = cdiv_int(rows, 256) * cdiv_int(cols, 128)
    prefer_wide_m = 0 if cols > 1024 else 1
    # Wide tiles carry 0.75x the TMA traffic per FLOP compared to 128x128.
    c_128 = (cdiv_int(tiles_128, sm_count) * 128 * 128, tiles_128, 0)
    c_128x256 = (
        cdiv_int(t_128x256, sm_count) * 128 * 256 * WIDE_TILE_TMA_FACTOR,
        t_128x256,
        1 - prefer_wide_m,
    )
    c_256x128 = (
        cdiv_int(t_256x128, sm_count) * 256 * 128 * WIDE_TILE_TMA_FACTOR,
        t_256x128,
        prefer_wide_m,
    )
    best = min(
        (c_128, "128x128", min(tiles_128, sm_count), 6 if reduction >= 768 else 4),
        (c_128x256, "128x256", min(t_128x256, sm_count), 4),
        (c_256x128, "256x128", min(t_256x128, sm_count), 4),
    )
    return best[1], best[2], best[3]


def build_cooperative_launch(
    activation: torch.Tensor,
    weight: torch.Tensor,
    row_scale: torch.Tensor,
    col_scale: torch.Tensor,
    output: torch.Tensor,
    batch: int,
    rows: int,
    cols: int,
    reduction: int,
    a_strides: tuple[int, int, int],
    b_strides: tuple[int, int, int],
    c_strides: tuple[int, int, int],
):
    dev = activation.device.index
    variant, programs, stages = select_cooperative_spec(dev, rows, cols, reduction)
    if variant != "piggy" and reduction % 256 != 0:
        return None
    flat_2d = batch == 1
    s_sab = 0 if flat_2d else row_scale.stride(0)
    s_sbb = 0 if flat_2d else col_scale.stride(0)
    s_cb = 0 if flat_2d else c_strides[0]
    a_shape = (rows, reduction) if flat_2d else (batch, rows, reduction)
    b_shape = (cols, reduction) if flat_2d else (batch, cols, reduction)
    c_shape = (rows, cols) if flat_2d else (batch, rows, cols)
    a_st = (a_strides[1], 1) if flat_2d else (a_strides[0], a_strides[1], 1)
    b_st = (b_strides[2], 1) if flat_2d else (b_strides[0], b_strides[2], 1)
    c_st = (c_strides[1], 1) if flat_2d else (c_strides[0], c_strides[1], 1)
    align = (
        row_scale.data_ptr() % 16,
        col_scale.data_ptr() % 16,
        s_sab % 16,
        s_sbb % 16,
    )
    base_key = (dev, flat_2d, rows, cols, reduction, a_st, b_st, c_st, align)
    grid = (programs, batch, 1)
    if variant == "piggy":
        has_tail = rows % 64 != 0
        a_blk = (64, 128) if flat_2d else (1, 64, 128)
        at_blk = (16, 128) if flat_2d else (1, 16, 128)
        b_blk = (128, 128) if flat_2d else (1, 128, 128)
        c_blk = (64, 64) if flat_2d else (1, 64, 64)
        a_d = make_tma_desc(activation, a_shape, a_st, a_blk)
        at_d = make_tma_desc(activation, a_shape, a_st, at_blk)
        b_d = make_tma_desc(weight, b_shape, b_st, b_blk)
        c_d = make_tma_desc(output, c_shape, c_st, c_blk, True)
        args = (
            a_d,
            at_d,
            b_d,
            c_d,
            output,
            row_scale,
            col_scale,
            s_cb,
            s_sab,
            s_sbb,
            rows,
            cols,
            reduction,
            c_strides[1],
            stages,
            has_tail,
            flat_2d,
        )
        key = (piggy_64x128_fp8_gemm, *base_key, s_cb % 16)
        return piggy_64x128_fp8_gemm, grid, args, key
    elif variant == "128x128":
        persistent = cdiv_int(rows, 128) * cdiv_int(cols, 128) > programs
        ab_blk = (128, 128) if flat_2d else (1, 128, 128)
        c_blk = (64, 128) if flat_2d else (1, 64, 128)
        a_d = make_tma_desc(activation, a_shape, a_st, ab_blk)
        b_d = make_tma_desc(weight, b_shape, b_st, ab_blk)
        c_d = make_tma_desc(output, c_shape, c_st, c_blk, True)
        args = (
            a_d,
            b_d,
            c_d,
            row_scale,
            col_scale,
            s_sab,
            s_sbb,
            rows,
            cols,
            reduction,
            stages,
            programs,
            2,
            persistent,
            flat_2d,
        )
        return (
            coop_128x128_fp8_gemm,
            grid,
            args,
            (coop_128x128_fp8_gemm, *base_key, stages, persistent),
        )
    else:
        wide_m = variant == "256x128"
        bm, bn = (256, 128) if wide_m else (128, 256)
        a_blk = (bm, 128) if flat_2d else (1, bm, 128)
        b_blk = (bn, 128) if flat_2d else (1, bn, 128)
        c_blk = (64, 128) if flat_2d else (1, 64, 128)
        a_d = make_tma_desc(activation, a_shape, a_st, a_blk)
        b_d = make_tma_desc(weight, b_shape, b_st, b_blk)
        c_d = make_tma_desc(output, c_shape, c_st, c_blk, True)
        args = (
            a_d,
            b_d,
            c_d,
            row_scale,
            col_scale,
            s_sab,
            s_sbb,
            rows,
            cols,
            reduction,
            stages,
            programs,
            2,
            wide_m,
            flat_2d,
        )
        return coop_wide_fp8_gemm, grid, args, (coop_wide_fp8_gemm, *base_key, wide_m)
