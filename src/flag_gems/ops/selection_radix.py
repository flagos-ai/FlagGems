# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

try:
    import triton.experimental.tle.language as tle
except ImportError:
    tle = None

_HAS_TLE_SHARED = tle is not None and hasattr(tle, "gpu")


@triton.jit
def _rank_value(x, DESC: tl.constexpr):
    if x.dtype == tl.bfloat16:
        raw = x.to(tl.uint16, bitcast=True).to(tl.uint32)
        mag = raw & 0x7FFF
        rk = tl.where(raw >= 0x8000, raw ^ 0xFFFF, raw ^ 0x8000)
        rk = tl.where(mag == 0, 0x8000, rk)
        rk = tl.where(mag > 0x7F80, 0xFFFF, rk)
        return tl.where(DESC, rk, rk ^ 0xFFFF).to(tl.uint32)
    if x.dtype.is_floating():
        u = x.to(tl.float32).to(tl.uint32, bitcast=True)
        mag = u & 0x7FFFFFFF
        rk = tl.where((u >> 31) != 0, ~u, u ^ 0x80000000)
        rk = tl.where(mag == 0, 0x80000000, rk)
        rk = tl.where(mag > 0x7F800000, 0xFFFFFFFF, rk).to(tl.uint32)
    elif x.dtype.is_int_signed():
        rk = x.to(tl.int32).to(tl.uint32, bitcast=True) ^ 0x80000000
    else:
        rk = x.to(tl.uint32)
    if not DESC:
        rk = ~rk
    return rk


@triton.jit
def _write(X, V, Ids, rank, r, n, k, slot, mask, ONLY: tl.constexpr):
    ix = (~rank.to(tl.uint32)).to(tl.int64)
    if ONLY:
        selected = tl.max(tl.where(mask & (slot == k - 1), ix, 0), 0)
        tl.store(V + r, tl.load(X + r * n + selected))
        tl.store(Ids + r, selected)
    else:
        x = tl.load(X + r * n + ix, mask, other=0)
        tl.store(V + r * k + slot, x, mask)
        tl.store(Ids + r * k + slot, ix, mask)


@libentry(cache_binding=True)
@triton.jit(do_not_specialize=["n"])
def _hist(
    X,
    M,
    H,
    n,
    G: tl.constexpr,
    B: tl.constexpr,
    DESC: tl.constexpr,
    SHIFT: tl.constexpr,
    FIRST: tl.constexpr,
    COPIES: tl.constexpr,
):
    shard = tl.program_id(0)
    row = tl.program_id(1).to(tl.int64)
    if FIRST:
        active = 1
        prefix = 0
    else:
        active = tl.load(M + row * 7) == 0
        prefix = tl.load(M + row * 7 + 1).to(tl.uint32, bitcast=True)
    if active:
        lane = tl.arange(0, B)
        if COPIES:
            STORAGE: tl.constexpr = 512 * COPIES
            # Pad each private 256-bin histogram so hot digits in adjacent
            # copies land in different shared-memory banks.
            scratch = tle.gpu.alloc(
                (STORAGE,),
                tl.int32,
                init_value=tl.full((STORAGE,), 0, tl.int32),
                nv_mma_shared_layout=False,
            )
        else:
            hist = tl.full((256,), 0, tl.int32)
        for base in range(shard * B, n, G * B):
            col = base + lane
            rk = _rank_value(tl.load(X + row * n + col, col < n, other=0), DESC)
            valid = col < n
            if not FIRST:
                valid &= (rk >> (SHIFT + 8)) == prefix
            digit = ((rk >> SHIFT) & 255).to(tl.int32)
            if COPIES:
                private_slot = digit + ((lane & (COPIES - 1)) * 257)
                local = tle.gpu.local_ptr(scratch, (private_slot,))
                tl.atomic_add(local, 1, valid, sem="relaxed", scope="cta")
            else:
                hist += tl.histogram(tl.where(valid, digit, 256), 256)
        if COPIES:
            i = tl.arange(0, 256 * COPIES)
            padded_slot = i + i // 256
            partial = tl.load(tle.gpu.local_ptr(scratch, (padded_slot,)))
            hist = tl.sum(tl.reshape(partial, (COPIES, 256)), axis=0)
        lane = tl.arange(0, 256)
        tl.store(H + (row * G + shard) * 256 + lane, hist)


@libentry(cache_binding=True)
@triton.jit(do_not_specialize=["k"])
def _reduce(
    H,
    M,
    k,
    G: tl.constexpr,
    CAP: tl.constexpr,
    SHIFT: tl.constexpr,
    FIRST: tl.constexpr,
    NVIDIA_LAYOUT: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if FIRST:
        active = 1
        prefix = tl.full((), 0, tl.uint32)
        above = 0
    else:
        active = tl.load(M + row * 7) == 0
        prefix = tl.load(M + row * 7 + 1).to(tl.uint32, bitcast=True)
        above = tl.load(M + row * 7 + 2)
    if active:
        g = tl.arange(0, G)
        b = tl.arange(0, 256)
        shards = tl.load(H + row * G * 256 + g[:, None] * 256 + b[None, :])
        if NVIDIA_LAYOUT:
            # Give the reverse scan a fresh 1D layout after the shard reduction.
            hist = tl.sum(shards.reshape(1, G, 256), 1).reshape(256)
        else:
            hist = tl.sum(shards, 0)
        prefix_counts = tl.cumsum(hist, 0, reverse=True) + above
        selected = (prefix_counts >= k) & (prefix_counts - hist < k)
        digit = tl.max(tl.where(selected, b, 0), 0)
        total = tl.max(tl.where(selected, prefix_counts, 0), 0)
        greater = tl.max(tl.where(selected, prefix_counts - hist, 0), 0)
        pref = (prefix << 8) | digit.to(tl.uint32)
        mode = tl.where(total <= CAP, 1, 2 if SHIFT == 0 else 0)
        tl.store(M + row * 7, mode)
        tl.store(M + row * 7 + 1, pref.to(tl.int32, bitcast=True))
        tl.store(M + row * 7 + 2, greater)
        tl.store(M + row * 7 + 3, (pref << SHIFT).to(tl.int32, bitcast=True))
        tl.store(M + row * 7 + 4, 0)
        tl.store(M + row * 7 + 5, 0)


@libentry(cache_binding=True)
@triton.jit(do_not_specialize=["n", "k"])
def _collect(X, M, S, n, k, CAP: tl.constexpr, B: tl.constexpr, DESC: tl.constexpr):
    r = tl.program_id(1).to(tl.int64)
    col = tl.program_id(0) * B + tl.arange(0, B)
    rk = _rank_value(tl.load(X + r * n + col, col < n, other=0), DESC)
    cut = tl.load(M + r * 7 + 3).to(tl.uint32, bitcast=True)
    mask = (col < n) & (rk >= cut)
    if tl.load(M + r * 7) == 2:
        eq = (col < n) & (rk == cut)
        ec = tl.sum(eq.to(tl.int32), 0)
        if ec > 0:
            before = tl.atomic_add(M + r * 7 + 4, ec, sem="relaxed")
            pos = before + tl.cumsum(eq.to(tl.int32), 0)
            mask = mask & ((~eq) | (pos <= k - tl.load(M + r * 7 + 2)))
    count = tl.sum(mask.to(tl.int32), 0)
    if count > 0:
        before = tl.atomic_add(M + r * 7 + 5, count, sem="relaxed")
        pos = before + tl.cumsum(mask.to(tl.int32), 0) - 1
        key = (rk.to(tl.uint64) << 32) | (~col.to(tl.uint32)).to(tl.uint64)
        tl.store(S + r * CAP + pos, key.to(tl.int64, bitcast=True), mask)


@libentry(cache_binding=True)
@triton.jit(do_not_specialize=["n", "k"])
def _emit(
    X, M, S, V, Ids, n, k, CAP: tl.constexpr, KP: tl.constexpr, ONLY: tl.constexpr
):
    r = tl.program_id(0).to(tl.int64)
    lane = tl.arange(0, CAP)
    count = tl.load(M + r * 7 + 5)
    keys = tl.load(S + r * CAP + lane, lane < count, other=0).to(
        tl.uint64, bitcast=True
    )
    winners = tl.topk(keys, KP)
    slot = tl.arange(0, KP)
    _write(X, V, Ids, winners, r, n, k, slot, slot < k, ONLY)


@libentry(cache_binding=True)
@triton.jit(do_not_specialize=["n", "k"])
def _emit_compact_bf16(
    X,
    M,
    S,
    V,
    Ids,
    n,
    k,
    CAP: tl.constexpr,
    KP: tl.constexpr,
    SLOT_BITS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    lane = tl.arange(0, CAP)
    count = tl.load(M + row * 7 + 5)
    valid = lane < count
    source = S + row * CAP
    keys = tl.load(source + lane, valid, other=0).to(tl.uint64, bitcast=True)
    # A candidate's temporary slot fits below the BF16 score key. Ordinary
    # torch.topk leaves the relative ordering of tied indices unspecified.
    rank = (keys >> 32).to(tl.uint32)
    compact = tl.where(valid, (rank << SLOT_BITS) | (CAP - 1 - lane), 0)
    winners = tl.topk(compact.to(tl.uint32), KP)
    slot = (CAP - 1 - (winners & (CAP - 1))).to(tl.int32)
    out = tl.arange(0, KP)
    indices = tle.gpu.alloc(
        (CAP,), tl.uint32, init_value=~keys.to(tl.uint32), nv_mma_shared_layout=False
    )
    index = tl.load(tle.gpu.local_ptr(indices, (slot,))).to(tl.int64)
    value = tl.load(X + row * n + index, out < k, other=0)
    tl.store(V + row * k + out, value, out < k)
    tl.store(Ids + row * k + out, index, out < k)


def radix(x, k, largest=True, gs=64, b=512, only=False):
    n = x.shape[-1]
    rows = x.numel() // n
    kp = triton.next_power_of_2(k)
    use_tle = _HAS_TLE_SHARED and x.dtype == torch.bfloat16 and not only
    large_emit = use_tle and kp >= 1024
    # A second digit resolves an oversized cutoff bin before collection.
    # Keeping only one power-of-two run halves the large final sort.
    cap = max(256, kp if large_emit else kp * 2)
    g = min(gs, triton.next_power_of_2(triton.cdiv(n, b)))
    nvidia_layout = x.device.type == "cuda" and torch.version.hip is None
    h = torch.empty((rows, g, 256), device=x.device, dtype=torch.int32)
    m = torch.empty((rows, 7), device=x.device, dtype=torch.int32)
    s = torch.empty((rows, cap), device=x.device, dtype=torch.int64)
    shape = (*x.shape[:-1], 1 if only else k)
    v = torch.empty(shape, device=x.device, dtype=x.dtype)
    ids = torch.empty(shape, device=x.device, dtype=torch.int64)
    with torch_device_fn.device(x.device):
        shifts = (8, 0) if x.dtype == torch.bfloat16 else (24, 16, 8, 0)
        for shift in shifts:
            first = shift == shifts[0]
            _hist[(g, rows)](
                x,
                m,
                h,
                n,
                g,
                b,
                largest,
                shift,
                first,
                4 if use_tle else 0,
                num_warps=4,
            )
            _reduce[(rows,)](
                h, m, k, g, cap, shift, first, nvidia_layout, num_warps=8
            )
        _collect[(triton.cdiv(n, b), rows)](x, m, s, n, k, cap, b, largest, num_warps=4)
        if use_tle:
            _emit_compact_bf16[(rows,)](
                x,
                m,
                s,
                v,
                ids,
                n,
                k,
                cap,
                kp,
                cap.bit_length() - 1,
                num_warps=16 if large_emit else 8,
            )
        else:
            _emit[(rows,)](x, m, s, v, ids, n, k, cap, kp, only, num_warps=8)
    return v, ids
