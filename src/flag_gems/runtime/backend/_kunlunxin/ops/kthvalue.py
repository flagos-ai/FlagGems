# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

import logging

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils import triton_lang_extension as ext

logger = logging.getLogger(__name__)

BIG = tl.constexpr(1073741824)
INF = tl.constexpr(float("inf"))


@libentry()
@triton.jit
def _kthvalue_packed_kernel(
    input_ptr,
    value_ptr,
    index_ptr,
    N,
    K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    MAXC: tl.constexpr,
):
    """K-th smallest selection, one row per program (grid = M).

    Fast path: the fp32 value is turned into an IEEE-order-preserving 32-bit
    key and packed together with the column index into a single int64 lane,
    so one int64 tl.reduce(min) returns both the min value and its index at
    once.  Ranks are peeled sequentially inside the kernel (exclude the
    previous winner with a saturated key, see below), so k rounds reuse the
    same loaded tile.

    Elimination must not use ``tl.where(cond, big, keys)``: a second int64
    ``tl.min`` after an int64 ``tl.where`` is mis-compiled by this backend
    (returns a value identical for every program, see harness records).  The
    winner is instead raised to the saturated maximum arithmetically::

        keys + (col == idx) * (MAXKEY - keys)

    which is exact for every input (no int64 overflow: the result is at most
    MAXKEY) and compiles to compare/subtract/multiply/add, not a select.

    Loading: the reduction dim is padded to a power of two with ``+inf`` on
    the host, so the whole tile is always a contiguous, affine load
    (``base + col_offs``).  A wrapped ``col_offs % N`` index would scalarize
    the load and is ~1000x slower on this backend (measured: 96.9s vs 0.087s
    for a (200, 40999, 3) dim=0 reduction); masked tail loads are silently
    dropped / unreliable on this backend.  The padding lanes carry ``+inf``
    and are excluded from every rank by the logical ``col_offs < N`` masks
    below, so the peeled order statistics are exactly those of the logical
    row.

    Ties: the final index torch reports for a repeated k-th value is
    algorithm-dependent (quick_select_template in
    aten/src/ATen/native/Sorting.cpp) and NOT the smallest index of a tied
    value.  ``cnt`` (occurrences of the k-th value in the logical row) is
    therefore computed; rows with ``cnt > 1`` additionally run an exact
    register-resident port of quick_select (below), which reproduces torch's
    index.  The simulation is data-dependent: ``sim_bound`` is 0 for rows
    whose k-th value is unique, so the fast path above is all an untied row
    does.  The exact sim must live at kernel top level (wrapping the
    tt.reduce ops in an ``if`` is illegal on this backend), hence the
    dynamic-bound ``tl.range`` with ``isCloseUnrollControl``.
    """
    pid = ext.program_id(0)
    col_offs = tl.arange(0, BLOCK_N)
    base = input_ptr + pid * BLOCK_N
    pos = col_offs
    v = tl.load(base + col_offs)
    # IEEE fp32 -> total-order int32 key (bitcast + sign flip trick)
    b = v.to(tl.int32, bitcast=True)
    neg = b >> 31  # -1 if negative else 0
    u = b ^ (neg | -2147483648)
    # pack (key, index) into int64: shift key into signed range so the
    # int64 comparison keeps value ordering and breaks ties by index
    keys = (((u.to(tl.int64) & 0xFFFFFFFF) - 2147483648) << 32) | pos.to(tl.int64)
    MAXKEY = (1 << 63) - 1  # saturated int64 maximum (elimination target)
    for ki in tl.static_range(K):
        m = tl.min(keys, axis=0)
        if ki != K - 1:
            idx = m.to(tl.int32)  # low 32 bits carry the index
            sel = ((pos.to(tl.int64) & 0xFFFFFFFF) == idx.to(tl.int64)).to(tl.int64)
            # arithmetic select: raise the winner to the saturated maximum
            keys = keys + sel * (MAXKEY - keys)
    idx = m.to(tl.int32)
    # unpack value: high 32 bits -> key -> IEEE bits -> fp32
    key = ((m >> 32) + 2147483648).to(tl.int32)
    neg = ~(key >> 31)
    bits = key ^ (neg | -2147483648)
    kth_val = bits.to(tl.float32, bitcast=True)
    cnt = tl.sum(((v == kth_val) & (col_offs < N)).to(tl.int32), axis=0)
    kth = K - 1
    idxv = col_offs
    sim_bound = tl.where(cnt > 1, MAXC, 0)
    # ---------- exact quick_select_port (register-resident) ----------
    L = tl.full((), 0, dtype=tl.int32)
    R = tl.full((), N - 1, dtype=tl.int32)
    i = tl.full((), 0, dtype=tl.int32)
    j = tl.full((), 0, dtype=tl.int32)
    stage = tl.full((), 0, dtype=tl.int32)
    done = tl.full((), 0, dtype=tl.int32)
    piv = tl.full((), 0.0, dtype=tl.float32)
    i_at_L = tl.full((), 0, dtype=tl.int32)
    for _ in tl.range(0, sim_bound):
        s0 = ((stage == 0) & (done == 0)).to(tl.int32)
        s1 = ((stage == 1) & (done == 0)).to(tl.int32)
        P = L + (R - L) // 2
        mskL = (col_offs == L) & (col_offs < N)
        mskR = (col_offs == R) & (col_offs < N)
        mskL1 = (col_offs == L + 1) & (col_offs < N)
        mskP = (col_offs == P) & (col_offs < N)
        vL = tl.min(tl.where(mskL, v, INF), axis=0)
        vR = tl.min(tl.where(mskR, v, INF), axis=0)
        vL1 = tl.min(tl.where(mskL1, v, INF), axis=0)
        vP = tl.min(tl.where(mskP, v, INF), axis=0)
        iL = tl.min(tl.where(mskL, idxv, BIG), axis=0)
        iR = tl.min(tl.where(mskR, idxv, BIG), axis=0)
        iL1 = tl.min(tl.where(mskL1, idxv, BIG), axis=0)
        iP = tl.min(tl.where(mskP, idxv, BIG), axis=0)
        c1 = vP > vR
        vL1s = tl.where(c1, vR, vP)
        iL1s = tl.where(c1, iR, iP)
        vRs = tl.where(c1, vP, vR)
        iRs = tl.where(c1, iP, iR)
        c2 = vL > vRs
        vLs = tl.where(c2, vRs, vL)
        iLs = tl.where(c2, iRs, iL)
        vRs2 = tl.where(c2, vL, vRs)
        iRs2 = tl.where(c2, iL, iRs)
        c3 = vL1s > vLs
        vL1s2 = tl.where(c3, vLs, vL1s)
        iL1s2 = tl.where(c3, iLs, iL1s)
        vLs2 = tl.where(c3, vL1s, vLs)
        iLs2 = tl.where(c3, iL1s, iLs)
        p0c = s0 & (R >= L + 2)
        v = tl.where(mskP & (p0c != 0), vL1, v)
        v = tl.where(mskL1 & (p0c != 0), vL1s2, v)
        v = tl.where(mskL & (p0c != 0), vLs2, v)
        v = tl.where(mskR & (p0c != 0), vRs2, v)
        idxv = tl.where(mskP & (p0c != 0), iL1, idxv)
        idxv = tl.where(mskL1 & (p0c != 0), iL1s2, idxv)
        idxv = tl.where(mskL & (p0c != 0), iLs2, idxv)
        idxv = tl.where(mskR & (p0c != 0), iRs2, idxv)
        i = tl.where(p0c != 0, L + 1, i)
        j = tl.where(p0c != 0, R, j)
        piv = tl.where(p0c != 0, vLs2, piv)
        i_at_L = tl.where(p0c != 0, iLs2, i_at_L)
        stage = tl.where(p0c != 0, 1, stage)
        # R == L + 1: swap the pair if out of order, then done
        p0b = s0 & (R == L + 1)
        sw = (p0b != 0) & (vL > vR)
        v = tl.where(mskL & sw, vR, v)
        v = tl.where(mskR & sw, vL, v)
        idxv = tl.where(mskL & sw, iR, idxv)
        idxv = tl.where(mskR & sw, iL, idxv)
        done = tl.where(p0b != 0, 1, done)
        done = tl.where(s0 & (R <= L), 1, done)
        # phase 1: Hoare scans (min/max over masked positions)
        mskI = (col_offs > i) & (col_offs <= R) & (col_offs < N) & (v >= piv)
        mskJ = (col_offs < j) & (col_offs >= L) & (col_offs < N) & (v <= piv)
        i_s = tl.min(tl.where(mskI, col_offs, BIG), axis=0)
        j_s = tl.max(tl.where(mskJ, col_offs, -1), axis=0)
        mskj = (col_offs == j_s) & (col_offs < N)
        vJ = tl.min(tl.where(mskj, v, INF), axis=0)
        iJ = tl.min(tl.where(mskj, idxv, BIG), axis=0)
        less = s1 & (j_s < i_s)
        # partition done: drop pivot (L <-> j_s), shrink [L, R]
        v = tl.where(mskL & (less != 0), vJ, v)
        v = tl.where(mskj & (less != 0), piv, v)
        idxv = tl.where(mskL & (less != 0), iJ, idxv)
        idxv = tl.where(mskj & (less != 0), i_at_L, idxv)
        L = tl.where((less != 0) & (j_s <= kth), i_s, L)
        R = tl.where((less != 0) & (j_s >= kth), j_s - 1, R)
        stage = tl.where(less != 0, 0, stage)
        # partition continues: swap (i_s, j_s) and advance
        cont = s1 & (j_s >= i_s)
        mski = (col_offs == i_s) & (col_offs < N)
        vI = tl.min(tl.where(mski, v, INF), axis=0)
        iI = tl.min(tl.where(mski, idxv, BIG), axis=0)
        v = tl.where(mski & (cont != 0), vJ, v)
        v = tl.where(mskj & (cont != 0), vI, v)
        idxv = tl.where(mski & (cont != 0), iJ, idxv)
        idxv = tl.where(mskj & (cont != 0), iI, idxv)
        i = tl.where(cont != 0, i_s, i)
        j = tl.where(cont != 0, j_s, j)
    fin_i = tl.min(tl.where((col_offs == kth) & (col_offs < N), idxv, BIG), axis=0)
    tl.store(value_ptr + pid, kth_val)
    tl.store(index_ptr + pid, tl.where(cnt > 1, fin_i, idx).to(tl.int64))


# Order-preserving key codes for the sharded radix selection below.
# Codes 0-2 map the IEEE 16/32-bit floats bit-exactly; int64 (8) selects
# through a float32 key like the generic FlagGems path, and 4-7/9 map the
# remaining integer and byte types without float conversion.
_RADIX_DTYPE_CFG = {
    torch.float32: (0, 8, 28, float("nan")),
    torch.float16: (1, 4, 12, float("nan")),
    torch.bfloat16: (2, 4, 12, float("nan")),
    torch.int32: (4, 8, 28, 0x7FFFFFFF),
    torch.int16: (5, 4, 12, 32767),
    torch.int8: (6, 2, 4, 127),
    torch.uint8: (7, 2, 4, 255),
    torch.int64: (8, 8, 28, 0x7FFFFFFFFFFFFFFF),
    torch.bool: (9, 2, 4, True),
}

_RADIX_TILE = 2048
_RADIX_TARGET_PROGRAMS = 16
_RADIX_MAX_TILES_PER_PROGRAM = 15
_RADIX_XPU_FLAGS = dict(
    isCloseUnrollControl=True,
    isCloseVectorization=True,
)


@triton.jit
def _load_order_key(base, offs, KEY: tl.constexpr):
    """Map raw element bits to an order-preserving unsigned key.

    NaN maps to the largest key, -0.0 and +0.0 share the key of +0.0.
    ``raw`` is already cast to the matching fixed-width integer pointer so
    the mapping runs on exact bit patterns and never through a float load.
    """
    if KEY == 0 or KEY == 8:
        if KEY == 0:
            b = tl.load(base + offs)
        else:
            # int64 selects through a float32 key like the generic path.
            b = tl.load(base + offs).to(tl.float32).to(tl.int32, bitcast=True)
        mag = b & 0x7FFFFFFF
        neg = b >> 31
        key = (b ^ (neg | -2147483648)).to(tl.uint32, bitcast=True)
        key = tl.where(mag == 0, 0x80000000, key)
        key = tl.where(mag > 0x7F800000, 0xFFFFFFFF, key)
        return key
    if KEY == 1 or KEY == 2:
        b = tl.load(base + offs).to(tl.int32) & 0xFFFF
        mag = b & 0x7FFF
        inf: tl.constexpr = 0x7F80 if KEY == 2 else 0x7C00
        key = b ^ tl.where((b & 0x8000) != 0, 0xFFFF, 0x8000)
        key = tl.where(mag == 0, 0x8000, key)
        key = tl.where(mag > inf, 0xFFFF, key)
        return key.to(tl.uint32)
    if KEY == 4:
        b = tl.load(base + offs)
        return (b ^ -2147483648).to(tl.uint32, bitcast=True)
    if KEY == 5:
        b = tl.load(base + offs).to(tl.int32) & 0xFFFF
        return (b ^ 0x8000).to(tl.uint32)
    if KEY == 6:
        b = tl.load(base + offs).to(tl.int32) & 0xFF
        return (b ^ 0x80).to(tl.uint32)
    # unsigned byte (uint8 / bool)
    return (tl.load(base + offs).to(tl.int32) & 0xFF).to(tl.uint32)


@triton.jit
def _radix_add_bin(acc, pair, weight, IDX: tl.constexpr):
    return acc + tl.where(pair == IDX, weight, 0)


@triton.jit(do_not_specialize=["P", "shards", "tiles", "shift"])
def _kthvalue_radix_count_kernel(
    X,
    State,
    CountsOut,
    P,
    shards,
    tiles,
    shift,
    FIRST: tl.constexpr,
    TILE: tl.constexpr,
    KEY: tl.constexpr,
):
    """Histogram the 4-bit digit at ``shift`` for every shard of a row.

    Each program accumulates the 16 digit bins as 8 int32 lanes packed two
    16-bit counters per accumulator.  The per-program element bound keeps
    both fields below 32768 so the packed sums stay in signed int32 range.
    """
    pid = ext.program_id(0)
    shard = pid % shards
    row = (pid // shards).to(tl.int64)
    if KEY == 0 or KEY == 4:
        raw = X.to(tl.pointer_type(tl.int32))
    elif KEY == 1 or KEY == 2 or KEY == 5:
        raw = X.to(tl.pointer_type(tl.int16))
    elif KEY == 8:
        raw = X.to(tl.pointer_type(tl.int64))
    else:
        raw = X.to(tl.pointer_type(tl.int8))
    if FIRST:
        prefix = tl.full((), 0, tl.uint32)
    else:
        prefix = tl.load(State + row * 2).to(tl.uint32, bitcast=True)
    a0 = tl.zeros((TILE,), tl.int32)
    a1 = tl.zeros((TILE,), tl.int32)
    a2 = tl.zeros((TILE,), tl.int32)
    a3 = tl.zeros((TILE,), tl.int32)
    a4 = tl.zeros((TILE,), tl.int32)
    a5 = tl.zeros((TILE,), tl.int32)
    a6 = tl.zeros((TILE,), tl.int32)
    a7 = tl.zeros((TILE,), tl.int32)
    base = raw + row * P
    for tile_idx in range(shard, tiles, shards):
        offs = tile_idx * TILE + tl.arange(0, TILE)
        q = _load_order_key(base, offs, KEY) >> shift
        d = (q & 15).to(tl.int32)
        if FIRST:
            match = tl.full((TILE,), True, tl.int1)
        else:
            match = (q >> 4) == prefix
        weight = tl.where(match, tl.where((d & 1) == 0, 1, 65536), 0)
        pair = d >> 1
        a0 = _radix_add_bin(a0, pair, weight, 0)
        a1 = _radix_add_bin(a1, pair, weight, 1)
        a2 = _radix_add_bin(a2, pair, weight, 2)
        a3 = _radix_add_bin(a3, pair, weight, 3)
        a4 = _radix_add_bin(a4, pair, weight, 4)
        a5 = _radix_add_bin(a5, pair, weight, 5)
        a6 = _radix_add_bin(a6, pair, weight, 6)
        a7 = _radix_add_bin(a7, pair, weight, 7)
    bo = CountsOut + row * (shards * 16) + shard * 16
    s0 = tl.sum(a0, 0)
    tl.store(bo + 0, s0 & 0xFFFF)
    tl.store(bo + 1, s0 >> 16)
    s1 = tl.sum(a1, 0)
    tl.store(bo + 2, s1 & 0xFFFF)
    tl.store(bo + 3, s1 >> 16)
    s2 = tl.sum(a2, 0)
    tl.store(bo + 4, s2 & 0xFFFF)
    tl.store(bo + 5, s2 >> 16)
    s3 = tl.sum(a3, 0)
    tl.store(bo + 6, s3 & 0xFFFF)
    tl.store(bo + 7, s3 >> 16)
    s4 = tl.sum(a4, 0)
    tl.store(bo + 8, s4 & 0xFFFF)
    tl.store(bo + 9, s4 >> 16)
    s5 = tl.sum(a5, 0)
    tl.store(bo + 10, s5 & 0xFFFF)
    tl.store(bo + 11, s5 >> 16)
    s6 = tl.sum(a6, 0)
    tl.store(bo + 12, s6 & 0xFFFF)
    tl.store(bo + 13, s6 >> 16)
    s7 = tl.sum(a7, 0)
    tl.store(bo + 14, s7 & 0xFFFF)
    tl.store(bo + 15, s7 >> 16)


@triton.jit(do_not_specialize=["k", "shards"])
def _kthvalue_radix_choose_kernel(
    StateIn,
    StateOut,
    Counts,
    k,
    shards,
    INIT: tl.constexpr,
):
    row = ext.program_id(0).to(tl.int64)
    if INIT:
        prefix = tl.full((), 0, tl.uint32)
        remaining = tl.zeros((), tl.int32) + k
    else:
        prefix = tl.load(StateIn + row * 2).to(tl.uint32, bitcast=True)
        remaining = tl.load(StateIn + row * 2 + 1)
    offs16 = tl.arange(0, 16)
    hist = tl.zeros((16,), tl.int32)
    base_c = Counts + row * (shards * 16)
    for s in range(0, shards):
        hist += tl.load(base_c + s * 16 + offs16)
    end = tl.cumsum(hist, 0)
    begin = end - hist
    contains = (begin < remaining) & (remaining <= end)
    sel = tl.max(tl.where(contains, offs16, 0), 0)
    skipped = tl.max(tl.where(contains, begin, 0), 0)
    prefix = (prefix << 4) | sel.to(tl.uint32)
    remaining = remaining - skipped
    tl.store(StateOut + row * 2, prefix.to(tl.int32, bitcast=True))
    tl.store(StateOut + row * 2 + 1, remaining)


@triton.jit(do_not_specialize=["P", "shards", "tiles"])
def _kthvalue_radix_find_kernel(
    X,
    State,
    Partial,
    P,
    shards,
    tiles,
    STATE_STRIDE: tl.constexpr,
    STATE_OFFSET: tl.constexpr,
    TILE: tl.constexpr,
    KEY: tl.constexpr,
):
    pid = ext.program_id(0)
    shard = pid % shards
    row = (pid // shards).to(tl.int64)
    full_key = tl.load(State + row * STATE_STRIDE + STATE_OFFSET).to(
        tl.uint32, bitcast=True
    )
    if KEY == 0 or KEY == 4:
        raw = X.to(tl.pointer_type(tl.int32))
    elif KEY == 1 or KEY == 2 or KEY == 5:
        raw = X.to(tl.pointer_type(tl.int16))
    elif KEY == 8:
        raw = X.to(tl.pointer_type(tl.int64))
    else:
        raw = X.to(tl.pointer_type(tl.int8))
    base = raw + row * P
    acc = tl.full((TILE,), 2147483647, tl.int32)
    for tile_idx in range(shard, tiles, shards):
        offs = tile_idx * TILE + tl.arange(0, TILE)
        key = _load_order_key(base, offs, KEY)
        acc = tl.minimum(acc, tl.where(key == full_key, offs, 2147483647).to(tl.int32))
    tl.store(Partial + row * shards + shard, tl.min(acc, 0))


@triton.jit(do_not_specialize=["P", "shards", "tiles"])
def _kthvalue_peel_min_kernel(
    X,
    State,
    PMin,
    PCnt,
    P,
    shards,
    tiles,
    FIRST: tl.constexpr,
    TILE: tl.constexpr,
    KEY: tl.constexpr,
):
    """Streaming minimum above the previous distinct value, per shard.

    State columns are (prev_key, remaining_rank, done, answer_key).  All
    updates use vector ops with one reduction after the tile loop; scalar
    loop-carried reductions are unreliable on this backend with grid > 1.
    """
    pid = ext.program_id(0)
    shard = pid % shards
    row = (pid // shards).to(tl.int64)
    if KEY == 0 or KEY == 4:
        raw = X.to(tl.pointer_type(tl.int32))
    elif KEY == 1 or KEY == 2 or KEY == 5:
        raw = X.to(tl.pointer_type(tl.int16))
    elif KEY == 8:
        raw = X.to(tl.pointer_type(tl.int64))
    else:
        raw = X.to(tl.pointer_type(tl.int8))
    if FIRST:
        prev_eff = tl.zeros((), tl.uint32)
    else:
        done = tl.load(State + row * 4 + 2)
        prev = tl.load(State + row * 4).to(tl.uint32, bitcast=True)
        prev_eff = tl.where(done == 0, prev, 0xFFFFFFFF)
    tmin = tl.full((TILE,), 0xFFFFFFFF, tl.uint32)
    tcnt = tl.zeros((TILE,), tl.int32)
    base = raw + row * P
    for tile_idx in range(shard, tiles, shards):
        offs = tile_idx * TILE + tl.arange(0, TILE)
        key = _load_order_key(base, offs, KEY)
        # First pass has no lower bound: key 0 is a valid minimum for unsigned
        # and signed-byte keys, so it must not be filtered by ``key > 0``.
        if FIRST:
            active = tl.full((TILE,), True, tl.int1)
        else:
            active = key > prev_eff
        lt = active & (key < tmin)
        eq = active & (key == tmin)
        tmin = tl.where(lt, key, tmin)
        tcnt = tl.where(lt, 1, tcnt + eq.to(tl.int32))
    gmin = tl.min(tmin, 0)
    gcnt = tl.sum(tl.where(tmin == gmin, tcnt, 0), 0)
    bp = row * shards + shard
    tl.store(PMin + bp, gmin.to(tl.int32, bitcast=True))
    tl.store(PCnt + bp, gcnt)


@triton.jit(do_not_specialize=["k"])
def _kthvalue_peel_combine_kernel(
    State,
    PMin,
    PCnt,
    k,
    SHARDS: tl.constexpr,
    FIRST: tl.constexpr,
):
    row = ext.program_id(0).to(tl.int64)
    offs = tl.arange(0, SHARDS)
    keys = tl.load(PMin + row * SHARDS + offs).to(tl.uint32, bitcast=True)
    counts = tl.load(PCnt + row * SHARDS + offs)
    gmin = tl.min(keys, 0)
    gcnt = tl.sum(tl.where(keys == gmin, counts, 0), 0)
    if FIRST:
        rem = tl.zeros((), tl.int32) + k
        take = rem <= gcnt
        tl.store(State + row * 4 + 3, gmin.to(tl.int32, bitcast=True))
        tl.store(State + row * 4, gmin.to(tl.int32, bitcast=True))
        tl.store(State + row * 4 + 1, tl.where(take, rem, rem - gcnt))
        tl.store(State + row * 4 + 2, tl.where(take, 1, 0))
    else:
        done = tl.load(State + row * 4 + 2)
        if done == 0:
            rem = tl.load(State + row * 4 + 1)
            take = rem <= gcnt
            tl.store(State + row * 4 + 3, gmin.to(tl.int32, bitcast=True))
            tl.store(State + row * 4, gmin.to(tl.int32, bitcast=True))
            tl.store(State + row * 4 + 1, tl.where(take, rem, rem - gcnt))
            tl.store(State + row * 4 + 2, tl.where(take, 1, 0))


@triton.jit
def _kthvalue_radix_reduce_kernel(
    Partial,
    Best,
    SHARDS: tl.constexpr,
):
    row = ext.program_id(0).to(tl.int64)
    offs = tl.arange(0, SHARDS)
    best = tl.min(tl.load(Partial + row * SHARDS + offs), 0)
    tl.store(Best + row, best)


@triton.jit(do_not_specialize=["P"])
def _kthvalue_radix_emit_kernel(
    X,
    Best,
    Vals,
    Indices,
    P,
    KEY: tl.constexpr,
):
    row = ext.program_id(0).to(tl.int64)
    # A scalar load keeps the gather offset a plain kernel argument; using a
    # reduce result directly as a pointer offset is miscompiled on XPU.
    best = tl.load(Best + row)
    if KEY == 0 or KEY == 4:
        raw_x = X.to(tl.pointer_type(tl.int32))
        raw_v = Vals.to(tl.pointer_type(tl.int32))
        xbase = raw_x + row * P
        tl.store(raw_v + row, tl.load(xbase + best))
    elif KEY == 1 or KEY == 2 or KEY == 5:
        raw_x = X.to(tl.pointer_type(tl.int16))
        raw_v = Vals.to(tl.pointer_type(tl.int16))
        xbase = raw_x + row * P
        tl.store(raw_v + row, tl.load(xbase + best))
    elif KEY == 8:
        raw_x = X.to(tl.pointer_type(tl.int64))
        raw_v = Vals.to(tl.pointer_type(tl.int64))
        xbase = raw_x + row * P
        tl.store(raw_v + row, tl.load(xbase + best))
    else:
        raw_x = X.to(tl.pointer_type(tl.int8))
        raw_v = Vals.to(tl.pointer_type(tl.int8))
        xbase = raw_x + row * P
        tl.store(raw_v + row, tl.load(xbase + best))
    tl.store(Indices + row, best.to(tl.int64))


def _prepare_padded_input(inp, dim, device):
    dim_size = inp.shape[dim]
    _, _, _, pad_value = _RADIX_DTYPE_CFG[inp.dtype]
    ndim = inp.ndim
    perm = [axis for axis in range(ndim) if axis != dim] + [dim]
    tile = _RADIX_TILE
    padded = triton.cdiv(dim_size, tile) * tile
    tiles = padded // tile
    src = inp.permute(perm).contiguous()
    rows = src.numel() // dim_size
    if padded == dim_size:
        buf = src.reshape(rows, dim_size)
    else:
        buf = torch.empty((rows, padded), dtype=inp.dtype, device=device)
        buf[:, :dim_size].copy_(src.reshape(rows, dim_size))
        buf[:, dim_size:].fill_(pad_value)
    return buf, rows, padded, tiles


def _peel_kthvalue(inp, k, dim, keepdim):
    device = inp.device
    key_code = _RADIX_DTYPE_CFG[inp.dtype][0]
    tile = _RADIX_TILE
    with torch_device_fn.device(device):
        buf, rows, padded, tiles = _prepare_padded_input(inp, dim, device)
        values = torch.empty((rows,), dtype=inp.dtype, device=device)
        indices = torch.empty((rows,), dtype=torch.int64, device=device)
        shards = triton.next_power_of_2(
            max(1, min(tiles, max(1, _RADIX_TARGET_PROGRAMS // rows)))
        )
        state = torch.empty((rows, 4), dtype=torch.int32, device=device)
        pmin = torch.empty((rows, shards), dtype=torch.int32, device=device)
        pcnt = torch.empty((rows, shards), dtype=torch.int32, device=device)
        partial = torch.empty((rows, shards), dtype=torch.int32, device=device)
        best_idx = torch.empty((rows,), dtype=torch.int32, device=device)
        for r in range(k):
            _kthvalue_peel_min_kernel[(rows * shards,)](
                buf,
                state,
                pmin,
                pcnt,
                padded,
                shards,
                tiles,
                FIRST=(r == 0),
                TILE=tile,
                KEY=key_code,
                **_RADIX_XPU_FLAGS,
            )
            _kthvalue_peel_combine_kernel[(rows,)](
                state,
                pmin,
                pcnt,
                k,
                SHARDS=shards,
                FIRST=(r == 0),
                **_RADIX_XPU_FLAGS,
            )
        _kthvalue_radix_find_kernel[(rows * shards,)](
            buf,
            state,
            partial,
            padded,
            shards,
            tiles,
            STATE_STRIDE=4,
            STATE_OFFSET=3,
            TILE=tile,
            KEY=key_code,
            **_RADIX_XPU_FLAGS,
        )
        _kthvalue_radix_reduce_kernel[(rows,)](
            partial,
            best_idx,
            SHARDS=shards,
            **_RADIX_XPU_FLAGS,
        )
        _kthvalue_radix_emit_kernel[(rows,)](
            buf,
            best_idx,
            values,
            indices,
            padded,
            KEY=key_code,
            **_RADIX_XPU_FLAGS,
        )
    out_shape = list(inp.shape)
    if keepdim:
        out_shape[dim] = 1
    else:
        del out_shape[dim]
    return values.reshape(out_shape), indices.reshape(out_shape)


def _radix_kthvalue(inp, k, dim, keepdim):
    device = inp.device
    key_code, rounds, start_shift, _ = _RADIX_DTYPE_CFG[inp.dtype]
    tile = _RADIX_TILE
    with torch_device_fn.device(device):
        buf, rows, padded, tiles = _prepare_padded_input(inp, dim, device)
        values = torch.empty((rows,), dtype=inp.dtype, device=device)
        indices = torch.empty((rows,), dtype=torch.int64, device=device)
        # Packed 16-bit bin accumulators require at most 15 tiles per program;
        # round the shard count up to a power of two for the vector emit step.
        min_shards = max(
            1,
            (tiles + _RADIX_MAX_TILES_PER_PROGRAM - 1) // _RADIX_MAX_TILES_PER_PROGRAM,
        )
        shards = triton.next_power_of_2(
            max(min_shards, min(tiles, max(1, _RADIX_TARGET_PROGRAMS // rows)))
        )
        state_a = torch.empty((rows, 2), dtype=torch.int32, device=device)
        state_b = torch.empty((rows, 2), dtype=torch.int32, device=device)
        counts = torch.empty((rows, shards, 16), dtype=torch.int32, device=device)
        partial = torch.empty((rows, shards), dtype=torch.int32, device=device)
        best_idx = torch.empty((rows,), dtype=torch.int32, device=device)
        state_cur, state_next = state_a, state_b
        for j in range(rounds):
            _kthvalue_radix_count_kernel[(rows * shards,)](
                buf,
                state_cur,
                counts,
                padded,
                shards,
                tiles,
                start_shift - 4 * j,
                FIRST=(j == 0),
                TILE=tile,
                KEY=key_code,
                **_RADIX_XPU_FLAGS,
            )
            _kthvalue_radix_choose_kernel[(rows,)](
                state_cur,
                state_next,
                counts,
                k,
                shards,
                INIT=(j == 0),
                **_RADIX_XPU_FLAGS,
            )
            state_cur, state_next = state_next, state_cur
        _kthvalue_radix_find_kernel[(rows * shards,)](
            buf,
            state_cur,
            partial,
            padded,
            shards,
            tiles,
            STATE_STRIDE=2,
            STATE_OFFSET=0,
            TILE=tile,
            KEY=key_code,
            **_RADIX_XPU_FLAGS,
        )
        _kthvalue_radix_reduce_kernel[(rows,)](
            partial,
            best_idx,
            SHARDS=shards,
            **_RADIX_XPU_FLAGS,
        )
        _kthvalue_radix_emit_kernel[(rows,)](
            buf,
            best_idx,
            values,
            indices,
            padded,
            KEY=key_code,
            **_RADIX_XPU_FLAGS,
        )
    out_shape = list(inp.shape)
    if keepdim:
        out_shape[dim] = 1
    else:
        del out_shape[dim]
    return values.reshape(out_shape), indices.reshape(out_shape)


class _Kthvalue(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inp, k, dim, keepdim):
        values, indices = _kthvalue_forward(inp, k, dim, keepdim)
        ctx.save_for_backward(indices)
        ctx.shape, ctx.dim, ctx.keepdim = tuple(inp.shape), dim, keepdim
        ctx.mark_non_differentiable(indices)
        return values, indices

    @staticmethod
    def backward(ctx, grad_values, grad_indices):
        from flag_gems.ops.kthvalue import kthvalue_backward

        (indices,) = ctx.saved_tensors
        grad_input = kthvalue_backward(
            grad_values, indices, ctx.shape, ctx.dim, ctx.keepdim
        )
        return grad_input, None, None, None


def kthvalue(inp, k, dim=-1, keepdim=False):
    if torch.is_grad_enabled() and inp.requires_grad:
        return _Kthvalue.apply(inp, k, dim, keepdim)
    return _kthvalue_forward(inp, k, dim, keepdim)


def _kthvalue_forward(inp, k, dim=-1, keepdim=False):
    logger.debug("GEMS_KUNLUNXIN KTHVALUE")

    ndim = inp.ndim
    if dim < -ndim or dim >= ndim:
        raise IndexError(
            f"Dimension out of range (expected to be in range of [{-ndim}, {ndim - 1}], but got {dim})"
        )
    dim %= ndim
    dim_size = inp.shape[dim]
    if dim_size == 0:
        raise IndexError(
            f"kthvalue(): Expected reduction dim {dim} to have non-zero size."
        )
    if k < 1 or k > dim_size:
        raise RuntimeError(
            f"kthvalue(): selected number k out of range for dimension {dim}"
        )

    if inp.numel() == 0:
        out_shape = list(inp.shape)
        if keepdim:
            out_shape[dim] = 1
        else:
            del out_shape[dim]
        return (
            torch.empty(out_shape, dtype=inp.dtype, device=inp.device),
            torch.empty(out_shape, dtype=torch.int64, device=inp.device),
        )

    if inp.dtype not in _RADIX_DTYPE_CFG:
        raise RuntimeError(f"kthvalue: unsupported dtype {inp.dtype}")

    if dim_size <= 512 and k <= 4 and inp.dtype == torch.float32:
        perm = [axis for axis in range(ndim) if axis != dim] + [dim]
        src = inp.permute(perm)
        M = src.numel() // dim_size
        values = torch.empty((M,), dtype=inp.dtype, device=inp.device)
        indices = torch.empty((M,), dtype=torch.int64, device=inp.device)
        with torch_device_fn.device(inp.device):
            block_n = triton.next_power_of_2(dim_size)
            if block_n == dim_size:
                transposed = src.contiguous()
            else:
                transposed = torch.full(
                    (M, block_n),
                    float("inf"),
                    dtype=inp.dtype,
                    device=inp.device,
                )
                transposed[:, :dim_size].copy_(src.reshape(M, dim_size))
            _kthvalue_packed_kernel[(M,)](
                transposed,
                values,
                indices,
                dim_size,
                K=k,
                BLOCK_N=block_n,
                MAXC=6 * dim_size + 128,
                num_warps=4,
                isCloseUnrollControl=True,
                isCloseVectorization=True,
            )
        out_shape = list(inp.shape)
        if keepdim:
            out_shape[dim] = 1
        else:
            del out_shape[dim]
        return values.reshape(out_shape), indices.reshape(out_shape)

    if k <= 4:
        return _peel_kthvalue(inp, k, dim, keepdim)
    return _radix_kthvalue(inp, k, dim, keepdim)
