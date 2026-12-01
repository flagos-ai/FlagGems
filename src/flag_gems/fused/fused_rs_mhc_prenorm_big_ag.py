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

"""DeepSeek-V4 mHC boundary on rings: bulk RS + mhc_post + pre-norm GEMM + mhc_pre (with
the layer RMSNorm) + bulk AG, for pure TP.

Replaces ``x = all_reduce(x); res = mhc_post(x, res, post, comb);
post, comb, y = mhc_pre(res, fn, ..., norm_weight=w)``. Rank r owns rows
[r * chunk, min(T, (r + 1) * chunk)), chunk = ceil(T / W): the four residual streams and
post / comb of those rows stay on it (updated in place), only BF16 y [T, H] is gathered.
DeepSeek-V4 attention indexer/compressors and the MoE router consume the original BF16 y.
W8A8 consumers quantize their inputs downstream.

Ring protocol, slots and flags are the ones of ``fused_rs_norm_ag``; only the row mapping
and the owner step differ. RS/AG use BM-row stripes. SPLITS neighboring pids exchange
local post and prenorm results in a cooperative grid. Each computes one K slice for
all BM*SPLITS rows, then each reduces and sends its own BM rows. Owner, per tile:
  A  d = bf16(slot + x); read the 4 old streams, new_j = post_j d + sum_i comb[i, j] res_i,
     write the 4 new streams back
  G  mix[BM, 24] = new[BM, 4H] @ fn^T (tf32 dot), sq = sum(new^2)
  B  pre / post / comb from mix (sigmoid + Sinkhorn), post / comb written back
  C  z = sum_i pre_i new_i (fp32), inv = rsqrt(mean(z^2) + eps),
     y = bf16(bf16(z) * inv * w) -> my out rows + successor's AG slot
mode "d" stops after d (owner writes d instead of y): the ring alone, for tests / bench.
"""

import logging
from typing import List, Optional, Sequence, Tuple

import torch
import torch.distributed as dist
import triton
import triton.language as tl

from flag_gems.fused.fused_rs_norm_ag import (
    _bulk_st,
    _ld_hi,
    _ld_lo,
    _ldv_hi,
    _ldv_lo,
    _rbulk_st,
    _RingComm,
    _signal,
    _wait,
    build_bulk_lib,
    install_bulk_ir_fix,
)

logger = logging.getLogger(__name__)

HC = 4
MIX = HC * (2 + HC)  # 24
MIX_PAD = 32
SPLIT_WARPS = 4  # warps of a split-K owner program, see launch_shape
# fn rows in the padded GEMM: comb (16) first, then pre (4) and post (4), then 8 zeros, so
# the [BM, 32] result splits into two [BM, 4, 4] halves
_FN_ORDER = list(range(2 * HC, MIX)) + list(range(2 * HC))


@triton.jit
def _bf16_round_f32(x):
    return x.to(tl.bfloat16).to(tl.float32)


@triton.jit
def _unpack_u32(w):
    # int32 holding 2 bf16 -> (f0, f1) fp32 without tl.join (avoids smem convert_layout)
    return (w << 16).to(tl.float32, bitcast=True), (w & -65536).to(tl.float32, bitcast=True)


@triton.jit
def _pack_u32(f0, f1):
    lo = f0.to(tl.bfloat16).to(tl.int16, bitcast=True).to(tl.int32) & 0xFFFF
    hi = f1.to(tl.bfloat16).to(tl.int16, bitcast=True).to(tl.int32) << 16
    return lo | hi


@triton.jit
def _pack_u64(w0, w1):
    return (w0.to(tl.int64) & 0xFFFFFFFF) | (w1.to(tl.int64) << 32)


@triton.jit
def _add_bf16_u32(a_u32, b_u32):
    a0, a1 = _unpack_u32(a_u32)
    b0, b1 = _unpack_u32(b_u32)
    return _pack_u32(a0 + b0, a1 + b1)


@triton.jit
def _add_bulk_pair(a_lo, a_hi, b_lo, b_hi):
    c0 = _add_bf16_u32(a_lo.to(tl.int32), b_lo.to(tl.int32))
    c1 = _add_bf16_u32((a_lo >> 32).to(tl.int32), (b_lo >> 32).to(tl.int32))
    c2 = _add_bf16_u32(a_hi.to(tl.int32), b_hi.to(tl.int32))
    c3 = _add_bf16_u32((a_hi >> 32).to(tl.int32), (b_hi >> 32).to(tl.int32))
    return _pack_u64(c0, c1), _pack_u64(c2, c3)


@triton.jit
def _post_word(dw, w0, w1, w2, w3, pj, c0, c1, c2, c3):
    d0, d1 = _unpack_u32(dw)
    r00, r01 = _unpack_u32(w0)
    r10, r11 = _unpack_u32(w1)
    r20, r21 = _unpack_u32(w2)
    r30, r31 = _unpack_u32(w3)
    n0 = pj * d0 + c0 * r00 + c1 * r10 + c2 * r20 + c3 * r30
    n1 = pj * d1 + c0 * r01 + c1 * r11 + c2 * r21 + c3 * r31
    return _pack_u32(n0, n1)


@triton.jit
def _post_row(
    slot, xp, rp, post_ptr, comb_ptr, lr, rb, lane, V: tl.constexpr, NT: tl.constexpr
):
    """Step A for one row: returns nothing, writes the 4 new streams over the old ones."""
    pb = post_ptr + lr * 4
    cb = comb_ptr + lr * 16
    step: tl.constexpr = V * 16
    for t in tl.static_range(NT):
        o = t * step + lane
        d_lo, d_hi = _add_bulk_pair(_ldv_lo(slot + o), _ldv_hi(slot + o), _ld_lo(xp + o), _ld_hi(xp + o))
        r0_lo, r0_hi = _ld_lo(rp + o), _ld_hi(rp + o)
        r1_lo, r1_hi = _ld_lo(rp + rb + o), _ld_hi(rp + rb + o)
        r2_lo, r2_hi = _ld_lo(rp + 2 * rb + o), _ld_hi(rp + 2 * rb + o)
        r3_lo, r3_hi = _ld_lo(rp + 3 * rb + o), _ld_hi(rp + 3 * rb + o)
        d0, d1 = d_lo.to(tl.int32), (d_lo >> 32).to(tl.int32)
        d2, d3 = d_hi.to(tl.int32), (d_hi >> 32).to(tl.int32)
        u00, u01 = r0_lo.to(tl.int32), (r0_lo >> 32).to(tl.int32)
        u02, u03 = r0_hi.to(tl.int32), (r0_hi >> 32).to(tl.int32)
        u10, u11 = r1_lo.to(tl.int32), (r1_lo >> 32).to(tl.int32)
        u12, u13 = r1_hi.to(tl.int32), (r1_hi >> 32).to(tl.int32)
        u20, u21 = r2_lo.to(tl.int32), (r2_lo >> 32).to(tl.int32)
        u22, u23 = r2_hi.to(tl.int32), (r2_hi >> 32).to(tl.int32)
        u30, u31 = r3_lo.to(tl.int32), (r3_lo >> 32).to(tl.int32)
        u32, u33 = r3_hi.to(tl.int32), (r3_hi >> 32).to(tl.int32)
        for j in tl.static_range(4):
            pj = tl.load(pb + j)
            c0 = tl.load(cb + j)
            c1 = tl.load(cb + 4 + j)
            c2 = tl.load(cb + 8 + j)
            c3 = tl.load(cb + 12 + j)
            w0 = _post_word(d0, u00, u10, u20, u30, pj, c0, c1, c2, c3)
            w1 = _post_word(d1, u01, u11, u21, u31, pj, c0, c1, c2, c3)
            w2 = _post_word(d2, u02, u12, u22, u32, pj, c0, c1, c2, c3)
            w3 = _post_word(d3, u03, u13, u23, u33, pj, c0, c1, c2, c3)
            _bulk_st(rp + j * rb + o, _pack_u64(w0, w1), _pack_u64(w2, w3))


@triton.jit
def _y_word(w0, w1, w2, w3, p0, p1, p2, p3):
    a0, a1 = _unpack_u32(w0)
    b0, b1 = _unpack_u32(w1)
    c0, c1 = _unpack_u32(w2)
    d0, d1 = _unpack_u32(w3)
    z0 = p0 * a0 + p1 * b0 + p2 * c0 + p3 * d0
    z1 = p0 * a1 + p1 * b1 + p2 * c1 + p3 * d1
    return z0 * z0 + z1 * z1, _pack_u32(z0, z1)


@triton.jit
def _y_seg(rp, rb, o, p0, p1, p2, p3):
    r0_lo, r0_hi = _ld_lo(rp + o), _ld_hi(rp + o)
    r1_lo, r1_hi = _ld_lo(rp + rb + o), _ld_hi(rp + rb + o)
    r2_lo, r2_hi = _ld_lo(rp + 2 * rb + o), _ld_hi(rp + 2 * rb + o)
    r3_lo, r3_hi = _ld_lo(rp + 3 * rb + o), _ld_hi(rp + 3 * rb + o)
    s0, z0 = _y_word(r0_lo.to(tl.int32), r1_lo.to(tl.int32), r2_lo.to(tl.int32), r3_lo.to(tl.int32), p0, p1, p2, p3)
    s1, z1 = _y_word((r0_lo >> 32).to(tl.int32), (r1_lo >> 32).to(tl.int32),
                     (r2_lo >> 32).to(tl.int32), (r3_lo >> 32).to(tl.int32), p0, p1, p2, p3)
    s2, z2 = _y_word(r0_hi.to(tl.int32), r1_hi.to(tl.int32), r2_hi.to(tl.int32), r3_hi.to(tl.int32), p0, p1, p2, p3)
    s3, z3 = _y_word((r0_hi >> 32).to(tl.int32), (r1_hi >> 32).to(tl.int32),
                     (r2_hi >> 32).to(tl.int32), (r3_hi >> 32).to(tl.int32), p0, p1, p2, p3)
    return (s0 + s1) + (s2 + s3), _pack_u64(z0, z1), _pack_u64(z2, z3)


@triton.jit
def _y_scale_word(zw, ww, inv):
    z0, z1 = _unpack_u32(zw)
    w0, w1 = _unpack_u32(ww)
    return _pack_u32(z0 * inv * w0, z1 * inv * w1)


@triton.jit
def _y_emit(z_lo, z_hi, inv, w_addr, out_row, ag_row, o):
    w_lo, w_hi = _ld_lo(w_addr + o), _ld_hi(w_addr + o)
    y0 = _y_scale_word(z_lo.to(tl.int32), w_lo.to(tl.int32), inv)
    y1 = _y_scale_word((z_lo >> 32).to(tl.int32), (w_lo >> 32).to(tl.int32), inv)
    y2 = _y_scale_word(z_hi.to(tl.int32), w_hi.to(tl.int32), inv)
    y3 = _y_scale_word((z_hi >> 32).to(tl.int32), (w_hi >> 32).to(tl.int32), inv)
    lo, hi = _pack_u64(y0, y1), _pack_u64(y2, y3)
    _bulk_st(out_row + o, lo, hi)
    _rbulk_st(ag_row + o, lo, hi)


@triton.jit
def _y_row(
    rp,
    w_addr,
    out_row,
    ag_row,
    rb,
    lane,
    p0,
    p1,
    p2,
    p3,
    H: tl.constexpr,
    V: tl.constexpr,
    NT: tl.constexpr,
    norm_eps,
):
    """Step C for one row: weighted sum + RMSNorm, written to local out and succ AG slot."""
    step: tl.constexpr = V * 16
    if NT == 1:
        sq_v, lo0, hi0 = _y_seg(rp, rb, lane, p0, p1, p2, p3)
        inv = tl.rsqrt(tl.sum(sq_v) / H + norm_eps)
        _y_emit(lo0, hi0, inv, w_addr, out_row, ag_row, lane)
    elif NT == 2:
        sq_v, lo0, hi0 = _y_seg(rp, rb, lane, p0, p1, p2, p3)
        sq1, lo1, hi1 = _y_seg(rp, rb, step + lane, p0, p1, p2, p3)
        sq_v += sq1
        inv = tl.rsqrt(tl.sum(sq_v) / H + norm_eps)
        _y_emit(lo0, hi0, inv, w_addr, out_row, ag_row, lane)
        _y_emit(lo1, hi1, inv, w_addr, out_row, ag_row, step + lane)
    elif NT == 4:
        sq_v, lo0, hi0 = _y_seg(rp, rb, lane, p0, p1, p2, p3)
        sq1, lo1, hi1 = _y_seg(rp, rb, step + lane, p0, p1, p2, p3)
        sq_v += sq1
        sq2, lo2, hi2 = _y_seg(rp, rb, 2 * step + lane, p0, p1, p2, p3)
        sq_v += sq2
        sq3, lo3, hi3 = _y_seg(rp, rb, 3 * step + lane, p0, p1, p2, p3)
        sq_v += sq3
        inv = tl.rsqrt(tl.sum(sq_v) / H + norm_eps)
        _y_emit(lo0, hi0, inv, w_addr, out_row, ag_row, lane)
        _y_emit(lo1, hi1, inv, w_addr, out_row, ag_row, step + lane)
        _y_emit(lo2, hi2, inv, w_addr, out_row, ag_row, 2 * step + lane)
        _y_emit(lo3, hi3, inv, w_addr, out_row, ag_row, 3 * step + lane)
    else:
        sq_v = tl.zeros((V,), dtype=tl.float32)
        for t in tl.static_range(NT):
            o = t * step + lane
            sq_t, _, _ = _y_seg(rp, rb, o, p0, p1, p2, p3)
            sq_v += sq_t
        inv = tl.rsqrt(tl.sum(sq_v) / H + norm_eps)
        for t in tl.static_range(NT):
            o = t * step + lane
            _, z_lo, z_hi = _y_seg(rp, rb, o, p0, p1, p2, p3)
            _y_emit(z_lo, z_hi, inv, w_addr, out_row, ag_row, o)


@triton.jit
def _sinkhorn(cm, eps, REPEAT: tl.constexpr):
    # cm [BM, 4, 4]: softmax over k, + eps, column norm, then REPEAT - 1 row / column rounds
    cm = tl.exp(cm - tl.max(cm, 2)[:, :, None])
    cm = cm / tl.sum(cm, 2)[:, :, None] + eps
    cm = cm / (tl.sum(cm, 1)[:, None, :] + eps)
    for _ in tl.static_range(REPEAT - 1):
        cm = cm / (tl.sum(cm, 2)[:, :, None] + eps)
        cm = cm / (tl.sum(cm, 1)[:, None, :] + eps)
    return cm


@triton.jit
def _group_ready(flags, tile, SPLITS: tl.constexpr):
    # Single arrival counter per tile (monotonic, wraps cleanly for power-of-2 SPLITS).
    # Release all threads' writes before counting arrival; spin on one counter instead of
    # polling SPLITS separate slots (which triggers SPLITS full L1 wbinv on 810E).
    f = flags + tile
    tl.debug_barrier()
    old = tl.atomic_add(f, 1, sem="acq_rel", scope="gpu")
    goal = (old & (-SPLITS)) + SPLITS
    seen = old + 1
    while (seen - goal) < 0:
        seen = tl.atomic_cas(f, -1, -1, sem="acquire", scope="gpu")
    tl.debug_barrier()


@triton.jit(
    do_not_specialize=[
        "x_addr", "res_addr", "w_addr", "out_addr", "num_tokens", "chunk", "slot_bytes",
        "par_off", "rank", "nchan", "rms_eps", "pre_eps", "sk_eps", "post_mult",
        "norm_eps", "fbase", "max_spin",
    ]
)
def rs_mhc_ag_ring_bulk_kernel(
    x_addr,  # int64 byte addresses, all 512B aligned: [T, H] partial sums
    res_addr,  # [Tl, 4, H] my rows, updated in place
    w_addr,  # [H] norm weight
    out_addr,  # [T, H] y (mode d: d)
    res_ptr,  # the residual again as a tensor, for the GEMM loads
    post_ptr,  # [Tl, 4] fp32, in / out
    comb_ptr,  # [Tl, 4, 4] fp32, in / out
    fn_ptr,  # [32, 4H] fp32, rows in _FN_ORDER then zeros
    scale_ptr,  # [3] fp32
    base_ptr,  # [24] fp32
    dump_ptr,  # [Tl, 25] fp32: raw mix (24) and sq, when DUMP
    pre_ptr,  # [max_chunk, 4] fp32 scratch for Step B -> Step C scalar loads
    partial, post_ready, mix_ready,
    data_addrs,  # int64 [W], every rank's IPC data buffer
    flag_ptrs,  # int64 [W], every rank's IPC flag buffer (one int32 per program)
    order_ptr,  # int32 [C, W], ring of every channel
    pos_ptr,  # int32 [C], my position in every ring
    err_ptr,  # int32 [1], wait timeouts
    num_tokens,
    chunk,
    slot_bytes,
    par_off,  # parity * (2W - 2) * slot_bytes
    rank,
    nchan,
    rms_eps,
    pre_eps,
    sk_eps,
    post_mult,
    norm_eps,
    fbase,  # flag value at the start of this call (int32, wraps)
    max_spin,
    WORLD: tl.constexpr,
    H: tl.constexpr,
    V: tl.constexpr,  # threads per program (one 16B per thread); a row of H bf16 is NT tiles of V * 16B
    NT: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
    REPEAT: tl.constexpr,
    D_ONLY: tl.constexpr,
    DUMP: tl.constexpr,
    SPLITS: tl.constexpr,
    GEMM_STAGES: tl.constexpr,
):
    pid = tl.program_id(0)
    G = tl.num_programs(0)
    lane = ((tl.arange(0, V) // 32) * 512).to(tl.int64)
    rb: tl.constexpr = H * 2  # bytes of one stream row
    step: tl.constexpr = V * 16  # bytes of one bulk tile across all warps
    sb = slot_bytes.to(tl.int64)

    c = pid % nchan
    p = tl.load(pos_ptr + c)
    ring = order_ptr + c * WORLD
    next = tl.load(ring + (p + 1) % WORLD)
    my_flag = tl.load(flag_ptrs + rank).to(tl.pointer_type(tl.int32)) + pid
    succ_flag = tl.load(flag_ptrs + next).to(tl.pointer_type(tl.int32)) + pid
    mine = tl.load(data_addrs + rank) + par_off.to(tl.int64)
    nxt = tl.load(data_addrs + next) + par_off.to(tl.int64)

    # RS step 0: my partial sums of chunk order[p - 1] -> succ slot 0
    k = tl.load(ring + (p + WORLD - 1) % WORLD)
    b = tl.minimum(k * chunk, num_tokens)
    n = tl.minimum((k + 1) * chunk, num_tokens) - b
    for t in range(pid, tl.cdiv(n, BM), G):
        for lr in range(t * BM, tl.minimum(t * BM + BM, n)):
            g = (b + lr).to(tl.int64) * rb
            row = lr.to(tl.int64) * rb
            for j in tl.static_range(NT):
                o = j * step + lane
                xp = x_addr + g + o
                _rbulk_st(nxt + row + o, _ld_lo(xp), _ld_hi(xp))
    _signal(succ_flag, fbase + 1)

    # RS steps 1 .. W-2: add my partial sums to the received chunk, pass it on
    for s in range(1, WORLD - 1):
        _wait(my_flag, fbase + s, err_ptr, max_spin)
        k = tl.load(ring + (p + 2 * WORLD - s - 1) % WORLD)
        b = tl.minimum(k * chunk, num_tokens)
        n = tl.minimum((k + 1) * chunk, num_tokens) - b
        for t in range(pid, tl.cdiv(n, BM), G):
            for lr in range(t * BM, tl.minimum(t * BM + BM, n)):
                g = (b + lr).to(tl.int64) * rb
                row = lr.to(tl.int64) * rb
                for j in tl.static_range(NT):
                    seg = j * step + lane
                    o = row + seg
                    src = mine + (s - 1) * sb + o
                    xp = x_addr + g + seg
                    lo, hi = _add_bulk_pair(_ldv_lo(src), _ldv_hi(src), _ld_lo(xp), _ld_hi(xp))
                    _rbulk_st(nxt + s * sb + o, lo, hi)
        _signal(succ_flag, fbase + s + 1)

    # owner: the last hop brings the sum of the other W - 1 ranks of my rows
    _wait(my_flag, fbase + WORLD - 1, err_ptr, max_spin)
    mb = tl.minimum(rank * chunk, num_tokens)
    mn = tl.minimum((rank + 1) * chunk, num_tokens) - mb
    last = mine + (WORLD - 2) * sb
    ag = nxt + (WORLD - 1) * sb
    rr = tl.arange(0, BM)
    i4 = tl.arange(0, 4)
    col = tl.arange(0, 32)
    orig = tl.where(col < 16, col + 8, tl.where(col < 24, col - 16, 0))  # mix column of col
    GM: tl.constexpr = BM * SPLITS
    split = pid % SPLITS
    for tile in range(pid // SPLITS, tl.cdiv(mn, GM), G // SPLITS):
        r0 = tile * GM + split * BM
        r1 = tl.minimum(r0 + BM, mn)
        if D_ONLY:
            for lr in range(r0, r1):
                g = (mb + lr).to(tl.int64) * rb
                row = lr.to(tl.int64) * rb
                for j in tl.static_range(NT):
                    seg = j * step + lane
                    o = row + seg
                    xp = x_addr + g + seg
                    lo, hi = _add_bulk_pair(_ldv_lo(last + o), _ldv_hi(last + o), _ld_lo(xp), _ld_hi(xp))
                    _bulk_st(out_addr + g + seg, lo, hi)
                    _rbulk_st(ag + o, lo, hi)
        else:
            # A: mhc_post, the 4 new streams replace the old ones row by row
            for lr in range(r0, r1):
                rp = res_addr + lr.to(tl.int64) * 4 * rb
                xp = x_addr + (mb + lr).to(tl.int64) * rb
                _post_row(last + lr.to(tl.int64) * rb, xp, rp, post_ptr, comb_ptr, lr, rb, lane, V, NT)
            if SPLITS > 1:
                _group_ready(post_ready, tile, SPLITS)
            else:
                tl.debug_barrier()

            # G: pre-norm GEMM of the tile, rows r0 + rr
            rows = r0 + rr
            rmask = rows < r1
            grows = tile * GM + tl.arange(0, GM)
            part_mix = tl.full((GM, 32), 0, tl.float32)
            part_sq = tl.full((GM,), 0, tl.float32)
            for k0 in tl.range(0, 4 * H // SPLITS, BK, num_stages=GEMM_STAGES):
                ks = split * (4 * H // SPLITS) + k0 + tl.arange(0, BK)
                a = tl.load(
                    res_ptr + grows[:, None].to(tl.int64) * (4 * H) + ks[None, :],
                    mask=grows[:, None] < mn, other=0.0, cache_modifier=".cg",
                ).to(tl.float32)
                w = tl.load(fn_ptr + col[None, :] * (4 * H) + ks[:, None])
                part_mix += tl.dot(a, w, input_precision="tf32")
                part_sq += tl.sum(a * a, 1)
            if SPLITS > 1:
                storage = partial + tile.to(tl.int64) * SPLITS * GM * 32
                dst = storage + split * GM * 32 + tl.arange(0, GM) * 32
                packed = tl.where(col[None, :] == 24, part_sq[:, None], part_mix)
                tl.store(dst[:, None] + col[None, :], packed)
                _group_ready(mix_ready, tile, SPLITS)
                acc = tl.full((BM, 32), 0, tl.float32)
                for j in range(SPLITS):
                    src = storage + j * GM * 32 + (split * BM + rr) * 32
                    acc += tl.load(src[:, None] + col[None, :], cache_modifier=".cg")
                sq = tl.sum(tl.where(col[None, :] == 24, acc, 0.0), 1)
            else:
                acc = part_mix
                sq = part_sq
            if DUMP:
                tl.store(dump_ptr + rows[:, None] * 25 + orig[None, :], acc,
                         mask=rmask[:, None] & (col[None, :] < 24))
                tl.store(dump_ptr + rows * 25 + 24, sq, mask=rmask)

            # B: coefficients
            s0 = tl.load(scale_ptr)
            s1 = tl.load(scale_ptr + 1)
            s2 = tl.load(scale_ptr + 2)
            scl = tl.where(orig < 4, s0, tl.where(orig < 8, s1, s2))
            bse = tl.load(base_ptr + orig, mask=col < 24, other=0.0)
            rms = tl.rsqrt(sq / (4 * H) + rms_eps)
            m = (acc * rms[:, None]) * scl[None, :] + bse[None, :]
            cm, pp = tl.split(tl.permute(tl.reshape(m, (BM, 2, 16)), (0, 2, 1)))
            cm = _sinkhorn(tl.reshape(cm, (BM, 4, 4)), sk_eps, REPEAT)
            pp = tl.reshape(pp, (BM, 4, 4))  # [:, 0, :] pre, [:, 1, :] post
            pre = tl.sigmoid(tl.sum(tl.where(i4[None, :, None] == 0, pp, 0.0), 1)) + pre_eps
            post = tl.sigmoid(tl.sum(tl.where(i4[None, :, None] == 1, pp, 0.0), 1)) * post_mult
            tl.store(post_ptr + rows[:, None] * 4 + i4[None, :], post, mask=rmask[:, None])
            cidx = rows[:, None, None] * 16 + i4[None, :, None] * 4 + i4[None, None, :]
            tl.store(comb_ptr + cidx, cm, mask=rmask[:, None, None])
            tl.store(pre_ptr + rows[:, None] * 4 + i4[None, :], pre, mask=rmask[:, None])
            tl.debug_barrier()

            # C: weighted sum + RMSNorm, y -> my out rows and the successor's AG slot
            for lr in range(r0, r1):
                pb = pre_ptr + lr * 4
                p0 = tl.load(pb)
                p1 = tl.load(pb + 1)
                p2 = tl.load(pb + 2)
                p3 = tl.load(pb + 3)
                row = lr.to(tl.int64) * rb
                rp = res_addr + row * 4
                out_row = out_addr + (mb + lr).to(tl.int64) * rb
                _y_row(rp, w_addr, out_row, ag + row, rb, lane, p0, p1, p2, p3, H, V, NT, norm_eps)
    _signal(succ_flag, fbase + WORLD)

    # AG steps: chunk order[p - t] arrives in slot W - 2 + t; keep it, pass it on
    for t in range(1, WORLD):
        _wait(my_flag, fbase + WORLD - 1 + t, err_ptr, max_spin)
        k = tl.load(ring + (p + WORLD - t) % WORLD)
        b = tl.minimum(k * chunk, num_tokens)
        n = tl.minimum((k + 1) * chunk, num_tokens) - b
        for tt in range(pid, tl.cdiv(n, BM), G):
            for lr in range(tt * BM, tl.minimum(tt * BM + BM, n)):
                g = (b + lr).to(tl.int64) * rb
                row = lr.to(tl.int64) * rb
                for j in tl.static_range(NT):
                    seg = j * step + lane
                    o = row + seg
                    dst = out_addr + g + seg
                    src = mine + (WORLD - 2 + t) * sb + o
                    lo = _ldv_lo(src)
                    hi = _ldv_hi(src)
                    _bulk_st(dst, lo, hi)
                    if t < WORLD - 1:
                        _rbulk_st(nxt + (WORLD - 1 + t) * sb + o, lo, hi)
        if t < WORLD - 1:
            _signal(succ_flag, fbase + WORLD + t)


# Front 8 PPUs (0..7) on 810E decompose into two edge-disjoint Hamiltonian rings:
#   fast (106 GB/s bidirectional): 0-1-2-6-5-4-7-3-0  (F+, F-)
#   slow ( 53 GB/s bidirectional): 0-2-3-1-5-7-6-4-0  (S+, S-)
# Interleaving [F+, F-, S+, F+, F-, S-] matches the 2:2:1:1 bandwidth ratio and keeps
# remainder channels balanced when grid is not a multiple of 6 (e.g. grid=32/64).
PPU810E_8GPU_RINGS = [
    [0, 1, 2, 6, 5, 4, 7, 3],  # F+ (106 GB/s)
    [0, 3, 7, 4, 5, 6, 2, 1],  # F- (106 GB/s)
    [0, 2, 3, 1, 5, 7, 6, 4],  # S+ ( 53 GB/s)
    [0, 1, 2, 6, 5, 4, 7, 3],  # F+ (106 GB/s)
    [0, 3, 7, 4, 5, 6, 2, 1],  # F- (106 GB/s)
    [0, 4, 6, 7, 5, 1, 3, 2],  # S- ( 53 GB/s)
]


def ppu810e_8gpu_rings(phys_ids: Sequence[int]) -> List[List[int]]:
    """Interleaved 6-ring schedule for the front 8 PPUs (0..7), mapped to rank space."""
    phys = list(phys_ids)
    if set(phys) != set(range(8)):
        raise ValueError(f"ppu810e_8gpu_rings expects physical PPUs 0..7, got {phys}")
    where = {d: i for i, d in enumerate(phys)}
    return [[where[d] for d in r] for r in PPU810E_8GPU_RINGS]


def pad_fn(fn: torch.Tensor) -> torch.Tensor:
    """[24, 4H] fp32 -> [32, 4H] in the kernel's row order (comb, pre, post, zeros)."""
    out = torch.zeros(MIX_PAD, fn.shape[1], dtype=torch.float32, device=fn.device)
    out[:MIX] = fn[_FN_ORDER]
    return out


class fused_rs_mhc_prenorm_big_ag(_RingComm):
    """IPC buffers + launcher of ``rs_mhc_ag_ring_bulk_kernel`` for one TP group.

    max_tokens: largest T of a call, sizes the data buffer: 2 parities x (2W - 2) slots of
    ceil(max_tokens / W) rows of H bf16. Ring arguments: see ``_RingComm``.
    """

    def __init__(
        self,
        group: dist.ProcessGroup,
        device: torch.device,
        max_tokens: int,
        hidden_size: int = 4096,
        hc_mult: int = 4,
        cpu_group: Optional[dist.ProcessGroup] = None,
        rings: Optional[Sequence[Sequence[int]]] = None,
        nchannels: Optional[int] = None,
        max_spin: int = 1 << 22,
        block_m: Optional[int] = None,
        block_k: int = 32,
        gemm_stages: int = 4,
        max_groups: Optional[int] = None,
        num_warps: Optional[int] = None,
        splits: Optional[int] = None,
    ):
        H, W = hidden_size, dist.get_world_size(group)
        nv = H // 8
        if hc_mult != HC or H % 256:
            raise ValueError(f"needs hc_mult 4 and H % 256 == 0 (bulk rows), got {hc_mult} {H}")
        self.hidden_size = H
        self.max_tokens = max_tokens
        self.block_k = block_k
        self.gemm_stages = gemm_stages
        if self.gemm_stages < 1:
            raise ValueError("gemm_stages must be positive")
        # Auto mode selects a per-chunk (splits, block_m, num_warps) tier when no explicit
        # tile override is given and H == 4096. Explicit args pin one fixed config for A/B tests.
        self._auto_tile = (
            H == 4096 and block_m is None and splits is None
            and num_warps is None and max_groups is None
        )
        if splits is None:
            self.splits = 16 if block_m is None and H == 4096 else 1
        else:
            self.splits = splits
        self.block_m = block_m or (8 if self.splits > 1 else 16)
        default_warps = SPLIT_WARPS if self.splits > 1 else min(1024, nv & -nv) // 32
        self.num_warps = default_warps if num_warps is None else num_warps
        self.max_groups = 4 if max_groups is None else max_groups
        if self.max_groups < 1:
            raise ValueError("max_groups must be positive")
        self._validate_tile(self.splits, self.block_m, self.num_warps)
        self.nt = nv // (self.num_warps * 32)
        cpu = cpu_group or group
        rank = dist.get_rank(group)
        for turn in (0, 1):  # rank 0 compiles the wrappers, the others read the cache
            if (rank == 0) == (turn == 0):
                self.bulk_lib = build_bulk_lib()
            dist.barrier(group=cpu)
        install_bulk_ir_fix()
        self.slot_elems = (max_tokens + W - 1) // W * H
        data_bytes = 2 * (2 * W - 2) * self.slot_elems * 2
        if nchannels is None:
            nr = len(rings) if rings else 1
            nchannels = max(nr, (28 // nr) * nr)
        self._setup(group, device, data_bytes, cpu_group, rings, nchannels, max_spin)
        max_chunk = self.slot_elems // H
        self.pre_buf = torch.empty((max_chunk, HC), dtype=torch.float32, device=self.device)
        # Allocate scratch and per-tier barrier counters sized for all active tile configs.
        if self._auto_tile:
            # Auto tiers: (splits, bm, warps) in {(16,2,8), (16,4,8), (16,8,8), (16,8,4), (8,16,4)}.
            # Worst-case partial footprint: cdiv(max_chunk, GM) * splits * GM * MIX_PAD.
            max_part = max(
                triton.cdiv(max_chunk, sp * bm) * sp * (sp * bm) * MIX_PAD
                for sp, bm in ((16, 2), (16, 4), (16, 8), (8, 16))
            )
            self.partial = torch.empty(max_part, dtype=torch.float32, device=self.device)
            self._ready_by_splits = {}
            for sp, min_gm in ((16, 32), (8, 128)):
                ntiles = max(1, triton.cdiv(max_chunk, min_gm))
                self._ready_by_splits[sp] = (
                    torch.zeros(ntiles, dtype=torch.int32, device=self.device),
                    torch.zeros(ntiles, dtype=torch.int32, device=self.device),
                )
            self.post_ready, self.mix_ready = self._ready_by_splits[16]
        else:
            tiles = triton.cdiv(max_chunk, self.block_m * self.splits)
            slots = tiles * self.splits if self.splits > 1 else 1
            self.partial = torch.empty(
                slots * self.block_m * self.splits * MIX_PAD if self.splits > 1 else 1,
                dtype=torch.float32, device=self.device,
            )
            self.post_ready = torch.zeros(max(1, tiles), dtype=torch.int32, device=self.device)
            self.mix_ready = torch.zeros_like(self.post_ready)
            self._ready_by_splits = {self.splits: (self.post_ready, self.mix_ready)}
        self._fn_cache = {}

    def _validate_tile(self, splits: int, block_m: int, num_warps: int):
        H = self.hidden_size
        nv = H // 8
        v = num_warps * 32
        if num_warps < 1 or num_warps & (num_warps - 1) or v > 1024 or nv % v:
            raise ValueError(f"num_warps={num_warps} does not tile H={H} into whole bulk warps")
        if (splits < 1 or splits & (splits - 1) or block_m < 1 or block_m & (block_m - 1)
                or self.block_k < 16 or self.block_k & (self.block_k - 1)
                or 4 * H % (splits * self.block_k) or splits * block_m < 16):
            raise ValueError(f"invalid owner tile splits={splits} bm={block_m} bk={self.block_k}")

    def tile_config(self, num_tokens: int) -> Tuple[int, int, int, int]:
        """(splits, block_m, num_warps, max_groups) selected for ``num_tokens``.

        In auto mode (H=4096, no explicit tile overrides), chooses among 5 measured tiers:
          chunk <=  64 : (16,  2, 8, 2)  GM= 32, grid<=32 (8-warp low-latency small-T)
          chunk <= 128 : (16,  4, 8, 2)  GM= 64, grid<=32
          chunk <= 256 : (16,  8, 8, 2)  GM=128, grid<=32
          chunk <= 896 : (16,  8, 4, 4)  GM=128, grid<=64 (4-warp full-SM mid/large-T)
          chunk >  896 : ( 8, 16, 4, 8)  GM=128, grid<=64 (half split-K barriers & partial traffic)
        """
        if not self._auto_tile or self.max_programs < 16:
            return self.splits, self.block_m, self.num_warps, self.max_groups
        chunk = (num_tokens + self.world_size - 1) // self.world_size
        if chunk <= 64:
            return 16, 2, 8, 2
        if chunk <= 128:
            return 16, 4, 8, 2
        if chunk <= 256:
            return 16, 8, 8, 2
        if chunk <= 896:
            return 16, 8, 4, 4
        return 8, 16, 4, 8

    def launch_shape(self, num_tokens: int) -> Tuple[int, int]:
        """(channels, programs) of a call; the same on every rank."""
        chunk = (num_tokens + self.world_size - 1) // self.world_size
        splits, block_m, _, max_groups = self.tile_config(num_tokens)
        if splits > 1:
            # The cooperative launch limit on 810E is far below the occupancy API once the
            # kernel uses MMA: measured 80 CTAs at 4 warps, 40 at 8, 20 at 16 (256 vregs).
            # 4 warps allows up to 64 CTAs (one per SM); 8 warps allows up to 32 CTAs.
            groups = min(
                max_groups, self.max_programs // splits,
                max(1, triton.cdiv(chunk, block_m * splits)),
            )
            if not groups:
                raise RuntimeError(f"split-K needs at least {splits} resident blocks")
            grid = groups * splits
            return min(grid, self.nchannels), grid
        tiles = triton.cdiv(chunk, block_m)
        nchan = max(1, min(self.nchannels, tiles))
        per_chan = max(1, min(self.max_programs // nchan, triton.cdiv(tiles, nchan)))
        return nchan, nchan * per_chan

    def _fn(self, fn: torch.Tensor) -> torch.Tensor:
        key = (fn.data_ptr(), fn._version)
        if key not in self._fn_cache:
            self._fn_cache = {key: pad_fn(fn)}
        return self._fn_cache[key]

    def _launch(self, x, out, res, post, comb, fn, scale, base, w, dump, eps, repeat, d_only):
        T, H = x.shape
        W = self.world_size
        parity, fbase = self._next_call(2 * W - 2)
        splits, block_m, num_warps, _ = self.tile_config(T)
        nchan, grid = self.launch_shape(T)
        for t in (x, out, res, w):
            if t.numel() and t.data_ptr() % 512:
                raise ValueError("bulk tensors must be 512B aligned")
        slot_bytes = self.slot_elems * 2
        V = num_warps * 32
        nt = (H // 8) // V
        post_ready, mix_ready = self._ready_by_splits[splits]
        with torch.cuda.device(x.device):
            self.last_kernel = rs_mhc_ag_ring_bulk_kernel[(grid,)](
                x.data_ptr(), res.data_ptr(), w.data_ptr(), out.data_ptr(),
                res, post, comb, fn, scale, base, dump, self.pre_buf,
                self.partial, post_ready, mix_ready,
                self.data_addrs, self.flag_ptrs, self.order, self.pos, self.err,
                T, (T + W - 1) // W, slot_bytes, parity * (2 * W - 2) * slot_bytes,
                self.rank, nchan, *eps, fbase, self.max_spin,
                WORLD=W, H=H, V=V, NT=nt, BM=block_m, BK=self.block_k, REPEAT=repeat,
                D_ONLY=d_only, DUMP=dump.numel() > 1,
                SPLITS=splits, GEMM_STAGES=self.gemm_stages,
                num_warps=num_warps,
                launch_cooperative_grid=splits > 1, extern_libs={"ppubulk": self.bulk_lib},
            )
        return out

    def _check(self, x, out):
        assert not self.closed
        T, H = x.shape
        if H != self.hidden_size or x.dtype != torch.bfloat16 or not x.is_contiguous():
            raise ValueError(f"x must be contiguous [T, {self.hidden_size}] bf16")
        if T > self.max_tokens:
            raise ValueError(f"{T} tokens > max_tokens {self.max_tokens}")
        if out is None:
            out = torch.empty_like(x)
        elif out.shape != x.shape or out.dtype != torch.bfloat16 or out.device != x.device or not out.is_contiguous():
            raise ValueError(f"bad out {tuple(out.shape)}")
        return out

    def ring_d(self, x: torch.Tensor, out: Optional[torch.Tensor] = None) -> torch.Tensor:
        """d = bf16 sum of x over the ranks, through the same ring (RS + AG of d)."""
        out = self._check(x, out)
        if x.shape[0] == 0:
            return out
        z = torch.zeros(1, device=x.device, dtype=torch.float32)
        return self._launch(x, out, x, z, z, z, z, z, x, z, (0.0,) * 5, 1, True)

    def __call__(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        post: torch.Tensor,
        comb: torch.Tensor,
        fn: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
        norm_weight: torch.Tensor,
        rms_eps: float,
        hc_pre_eps: float,
        hc_sinkhorn_eps: float,
        hc_post_mult_value: float,
        sinkhorn_repeat: int,
        norm_eps: float,
        out: Optional[torch.Tensor] = None,
        dump: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """x: [T, H] partial sums. residual [Tl, 4, H] bf16, post [Tl, 4] / comb [Tl, 4, 4]
        fp32 are this rank's rows and get the new values in place. Returns BF16 y [T, H].
        dump: optional [Tl, 25] fp32 receiving the raw GEMM mix (24) and sq."""
        out = self._check(x, out)
        T, H = x.shape
        b, e = self.row_range(T)
        Tl = e - b
        if tuple(residual.shape) != (Tl, HC, H) or residual.dtype != torch.bfloat16:
            raise ValueError(f"residual must be [{Tl}, 4, {H}] bf16, got {tuple(residual.shape)}")
        if tuple(post.shape) != (Tl, HC) or tuple(comb.shape) != (Tl, HC, HC):
            raise ValueError(f"post must be [{Tl}, 4], comb [{Tl}, 4, 4]")
        for t in (residual, post, comb, norm_weight):
            if not t.is_contiguous():
                raise ValueError("tensors must be contiguous")
        if post.dtype != torch.float32 or comb.dtype != torch.float32:
            raise ValueError("post / comb must be fp32")
        if T == 0:
            return out
        if dump is None:
            dump = torch.zeros(1, device=x.device, dtype=torch.float32)
        if Tl == 0:  # zero-row owner: any valid addresses, never touched
            residual, post, comb = x, dump, dump
        eps = (rms_eps, hc_pre_eps, hc_sinkhorn_eps, hc_post_mult_value, norm_eps)
        return self._launch(
            x, out, residual, post, comb, self._fn(fn), hc_scale.float(), hc_base.float(),
            norm_weight.bfloat16(), dump, eps, sinkhorn_repeat, False,
        )
