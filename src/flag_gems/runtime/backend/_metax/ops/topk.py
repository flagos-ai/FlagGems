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

import torch
import triton
import triton.language as tl

from flag_gems.ops.row_topk import _packed_topk
from flag_gems.ops.topk import topk as portable_topk
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

from .sort import _sort_impl

logger = logging.getLogger(__name__)

_MAX_GRID_ROWS = 65535
_SUPPORTED_DTYPES = (
    torch.float16,
    torch.bfloat16,
    torch.float32,
    torch.int8,
    torch.int16,
    torch.int32,
    torch.uint8,
)


@triton.jit
def _rank_value(x, DESC: tl.constexpr):
    if x.dtype == tl.bfloat16:
        raw = x.to(tl.uint16, bitcast=True).to(tl.uint32)
        mag = raw & 0x7FFF
        rk = tl.where(raw >= 0x8000, raw ^ 0xFFFF, raw ^ 0x8000)
        rk = tl.where(mag == 0, 0x8000, rk)
        rk = tl.where(mag > 0x7F80, 0xFFFF, rk)
        return tl.where(DESC, rk, rk ^ 0xFFFF).to(tl.uint32)
    if x.dtype == tl.float16:
        raw = x.to(tl.uint16, bitcast=True).to(tl.uint32)
        mag = raw & 0x7FFF
        rk = tl.where(raw >= 0x8000, raw ^ 0xFFFF, raw ^ 0x8000)
        rk = tl.where(mag == 0, 0x8000, rk)
        rk = tl.where(mag > 0x7C00, 0xFFFF, rk)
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


@libentry(cache_binding=True)
@triton.jit(do_not_specialize=["n"])
def _metax_topk_hist_kernel(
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
        lane = tl.arange(0, B)
        hist = tl.full((256,), 0, tl.int32)
        n_i64 = n.to(tl.int64)
        for base in range(shard * B, n, G * B):
            col = base + lane
            rk = _rank_value(tl.load(X + row * n_i64 + col, col < n, other=0), DESC)
            valid = col < n
            if not FIRST:
                valid &= (rk >> (SHIFT + 8)) == prefix
            digit = ((rk >> SHIFT) & 255).to(tl.int32)
            hist += tl.histogram(tl.where(valid, digit, 256), 256)
        lane = tl.arange(0, 256)
        tl.store(H + (row * G + shard) * 256 + lane, hist)


@libentry(cache_binding=True)
@triton.jit(do_not_specialize=["k", "cap"])
def _metax_topk_reduce_kernel(
    H,
    M,
    k,
    cap,
    G: tl.constexpr,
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
        shards = tl.load(H + row * G * 256 + g[:, None] * 256 + b[None, :])
        hist = tl.sum(shards, 0)
        prefix_counts = tl.cumsum(hist, 0, reverse=True) + above
        selected = (prefix_counts >= k) & (prefix_counts - hist < k)
        digit = tl.max(tl.where(selected, b, 0), 0)
        total = tl.max(tl.where(selected, prefix_counts, 0), 0)
        greater = tl.max(tl.where(selected, prefix_counts - hist, 0), 0)
        pref = (prefix << 8) | digit.to(tl.uint32)
        mode = tl.where(total <= cap, 1, 2 if SHIFT == 0 else 0)
        tl.store(M + row * 7, mode)
        tl.store(M + row * 7 + 1, pref.to(tl.int32, bitcast=True))
        tl.store(M + row * 7 + 2, greater)
        tl.store(M + row * 7 + 3, (pref << SHIFT).to(tl.int32, bitcast=True))
        tl.store(M + row * 7 + 4, 0)
        tl.store(M + row * 7 + 5, 0)


@libentry(cache_binding=True)
@triton.jit(do_not_specialize=["n", "k", "cap"])
def _metax_topk_collect_kernel(X, M, S, n, k, cap, B: tl.constexpr, DESC: tl.constexpr):
    r = tl.program_id(1).to(tl.int64)
    n_i64 = n.to(tl.int64)
    cap_i64 = cap.to(tl.int64)
    col = tl.program_id(0) * B + tl.arange(0, B)
    rk = _rank_value(tl.load(X + r * n_i64 + col, col < n, other=0), DESC)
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
        tl.store(S + r * cap_i64 + pos, key.to(tl.int64, bitcast=True), mask)


@libentry(cache_binding=True)
@triton.jit(do_not_specialize=["n", "k"])
def _metax_topk_emit_kernel(X, M, S, V, Ids, n, k, CAP: tl.constexpr, KP: tl.constexpr):
    r = tl.program_id(0).to(tl.int64)
    n_i64 = n.to(tl.int64)
    k_i64 = k.to(tl.int64)
    lane = tl.arange(0, CAP)
    count = tl.load(M + r * 7 + 5)
    keys = tl.load(S + r * CAP + lane, lane < count, other=0).to(
        tl.uint64, bitcast=True
    )
    winners = tl.topk(keys, KP)
    slot = tl.arange(0, KP)
    keep = slot < k
    ix = (~winners.to(tl.uint32)).to(tl.int64)
    val = tl.load(X + r * n_i64 + ix, keep, other=0)
    tl.store(V + r * k_i64 + slot, val, keep)
    tl.store(Ids + r * k_i64 + slot, ix, keep)


@libentry(cache_binding=True)
@triton.jit(do_not_specialize=["cap"])
def _metax_sort_cap_tiles_kernel(M, S, Dst, cap, BLOCK: tl.constexpr):
    tile = tl.program_id(0)
    row = tl.program_id(1).to(tl.int64)
    cap_i64 = cap.to(tl.int64)
    pos = tile * BLOCK + tl.arange(0, BLOCK)
    count = tl.load(M + row * 7 + 5)
    valid = pos < count
    raw = tl.load(S + row * cap_i64 + pos, valid, other=0).to(tl.uint64, bitcast=True)
    # Valid keys store ~col >= 0x80000000 in the low 32 bits (for n <= 2^30).
    # Distinct padding keys in [0, cap) sort strictly after all valid keys.
    key = tl.where(valid, raw, (cap - 1 - pos).to(tl.uint64))
    sorted_key = tl.sort(key, dim=0, descending=True)
    tl.store(
        Dst + row * cap_i64 + pos, sorted_key.to(tl.int64, bitcast=True), pos < cap
    )


@libentry(cache_binding=True)
@triton.jit(do_not_specialize=["n", "k", "cap", "run", "log_run"])
def _metax_merge_u64_runs_kernel(
    X,
    Src,
    Dst,
    V,
    Ids,
    n,
    k,
    cap,
    run,
    log_run,
    BLOCK: tl.constexpr,
    FINAL: tl.constexpr,
):
    row = tl.program_id(1).to(tl.int64)
    n_i64 = n.to(tl.int64)
    k_i64 = k.to(tl.int64)
    cap_i64 = cap.to(tl.int64)
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    in_bounds = idx < cap
    span = 2 * run
    pair_base = (idx // span) * span
    offset = idx - pair_base
    in_right = offset >= run
    local_i = offset - tl.where(in_right, run, 0)
    my_key = tl.load(Src + row * cap_i64 + idx, in_bounds, other=0).to(
        tl.uint64, bitcast=True
    )
    other_base = row * cap_i64 + pair_base + tl.where(in_right, 0, run)

    lo = tl.zeros([BLOCK], dtype=tl.int32)
    hi = tl.where(in_bounds, run, 0).to(tl.int32)
    for _ in range(log_run):
        mid = (lo + hi) >> 1
        active = lo < hi
        other_key = tl.load(Src + other_base + mid, active, other=0).to(
            tl.uint64, bitcast=True
        )
        go_right = active & (other_key > my_key)
        lo = tl.where(go_right, mid + 1, lo)
        hi = tl.where(go_right, hi, mid)

    dst_pos = pair_base + local_i + lo
    if FINAL:
        keep = in_bounds & (dst_pos < k)
        ix = (~my_key.to(tl.uint32)).to(tl.int64)
        val = tl.load(X + row * n_i64 + ix, keep, other=0)
        tl.store(V + row * k_i64 + dst_pos, val, keep)
        tl.store(Ids + row * k_i64 + dst_pos, ix, keep)
    else:
        tl.store(
            Dst + row * cap_i64 + dst_pos, my_key.to(tl.int64, bitcast=True), in_bounds
        )


def _metax_radix_topk_2d(x_2d, k, largest):
    rows, n = x_2d.shape
    b = 1024
    gs = 128 if n >= 262144 else 64
    kp = triton.next_power_of_2(k)
    cap = max(256, kp if kp >= 1024 else kp * 2)
    g = min(gs, triton.next_power_of_2(triton.cdiv(n, b)))
    h = torch.empty((rows, g, 256), device=x_2d.device, dtype=torch.int32)
    m = torch.empty((rows, 7), device=x_2d.device, dtype=torch.int32)
    s = torch.empty((rows, cap), device=x_2d.device, dtype=torch.int64)
    v = torch.empty((rows, k), device=x_2d.device, dtype=x_2d.dtype)
    ids = torch.empty((rows, k), device=x_2d.device, dtype=torch.int64)

    shifts = (8, 0) if x_2d.dtype in (torch.bfloat16, torch.float16) else (24, 16, 8, 0)
    with torch_device_fn.device(x_2d.device):
        for shift in shifts:
            first = shift == shifts[0]
            _metax_topk_hist_kernel[(g, rows)](
                x_2d, m, h, n, g, b, largest, shift, first, num_warps=4
            )
            _metax_topk_reduce_kernel[(rows,)](
                h, m, k, cap, g, shift, first, num_warps=8
            )
        _metax_topk_collect_kernel[(triton.cdiv(n, b), rows)](
            x_2d, m, s, n, k, cap, b, largest, num_warps=4
        )
        if cap <= 2048:
            _metax_topk_emit_kernel[(rows,)](
                x_2d, m, s, v, ids, n, k, cap, kp, num_warps=8
            )
        else:
            # Bound every CTA block size <= 1024 to stay within MetaX MACA
            # per-thread private memory and 64 KiB shared-memory limits.
            tile_block = 1024
            buf = torch.empty_like(s)
            _metax_sort_cap_tiles_kernel[(cap // tile_block, rows)](
                m, s, buf, cap, BLOCK=tile_block, num_warps=4
            )
            src, dst = buf, s
            run = tile_block
            while run < cap:
                final = (2 * run) >= cap
                log_run = run.bit_length()
                _metax_merge_u64_runs_kernel[(triton.cdiv(cap, 256), rows)](
                    x_2d,
                    src,
                    dst,
                    v,
                    ids,
                    n,
                    k,
                    cap,
                    run,
                    log_run,
                    BLOCK=256,
                    FINAL=final,
                    num_warps=4,
                )
                src, dst = dst, src
                run *= 2
    return v, ids


def _select_metax_2d(x_2d, k, largest):
    n = x_2d.shape[-1]
    if k < 32:
        return _packed_topk(x_2d, k, largest)
    if x_2d.dtype in (torch.float16, torch.bfloat16) and k > n // 4:
        # For very large k (such as vLLM's k = V - 1 warmup sentinel), MetaX's
        # tuned 16-bit row sort avoids large candidate buffers and is >3x faster.
        vals, idx = _sort_impl(x_2d, dim=-1, descending=largest, stable=True)
        return vals[:, :k].contiguous(), idx[:, :k].contiguous()
    return _metax_radix_topk_2d(x_2d, k, largest)


def topk(x, k, dim=-1, largest=True, sorted=True):
    logger.debug("GEMS_METAX TOPK")
    orig_dim = dim
    if dim < 0:
        dim = dim + x.ndim

    if x.ndim == 0 or dim != x.ndim - 1:
        return portable_topk(x, k, orig_dim, largest, sorted)

    topk_elem_cnt = x.shape[dim]
    if k < 0 or k > topk_elem_cnt:
        raise RuntimeError("selected index k out of range")

    if k == 0 or x.numel() == 0:
        out_shape = list(x.shape[:-1]) + [k]
        return (
            torch.empty(out_shape, device=x.device, dtype=x.dtype),
            torch.empty(out_shape, device=x.device, dtype=torch.int64),
        )

    if (
        topk_elem_cnt < 4096
        or x.dtype not in _SUPPORTED_DTYPES
        or topk_elem_cnt > (1 << 30)
    ):
        return portable_topk(x, k, orig_dim, largest, sorted)

    x_contig = x.contiguous()
    batch_size = x_contig.numel() // topk_elem_cnt
    x_2d = x_contig.reshape(batch_size, topk_elem_cnt)

    if batch_size <= _MAX_GRID_ROWS:
        y_vals_2d, y_idx_2d = _select_metax_2d(x_2d, k, largest)
    else:
        chunks = [
            _select_metax_2d(x_2d[start : start + _MAX_GRID_ROWS], k, largest)
            for start in range(0, batch_size, _MAX_GRID_ROWS)
        ]
        y_vals_2d = torch.cat([c[0] for c in chunks], dim=0)
        y_idx_2d = torch.cat([c[1] for c in chunks], dim=0)

    out_shape = x.shape[:-1] + (k,)
    return y_vals_2d.reshape(out_shape), y_idx_2d.reshape(out_shape)
