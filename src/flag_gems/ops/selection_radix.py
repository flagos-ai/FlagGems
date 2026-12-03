# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry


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
        hist = tl.full((256,), 0, tl.int32)
        for base in range(shard * B, n, G * B):
            col = base + tl.arange(0, B)
            rk = _rank_value(tl.load(X + row * n + col, col < n, other=0), DESC)
            valid = col < n
            if not FIRST:
                valid = valid & ((rk >> (SHIFT + 8)) == prefix)
            digit = ((rk >> SHIFT) & 255).to(tl.int32)
            hist += tl.histogram(tl.where(valid, digit, 256), 256)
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
        hist = tl.sum(tl.load(H + row * G * 256 + g[:, None] * 256 + b[None, :]), 0)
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


def radix(x, k, largest=True, gs=64, b=512, only=False):
    n = x.shape[-1]
    rows = x.numel() // n
    kp = triton.next_power_of_2(k)
    cap = max(256, kp * 2)
    g = min(gs, triton.next_power_of_2(triton.cdiv(n, b)))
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
            _hist[(g, rows)](x, m, h, n, g, b, largest, shift, first, num_warps=4)
            _reduce[(rows,)](h, m, k, g, cap, shift, first, num_warps=8)
        _collect[(triton.cdiv(n, b), rows)](x, m, s, n, k, cap, b, largest, num_warps=4)
        _emit[(rows,)](x, m, s, v, ids, n, k, cap, kp, only, num_warps=8)
    return v, ids
