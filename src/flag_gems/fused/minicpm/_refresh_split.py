"""E092: row-parallel anchor refresh for few refreshing rows, and threshold page selection.

1. full_collect_split: same frozen inline-asm dense collector as full_collect_refresh.
   It counts refreshing rows R on device. If R <= THRESH every refreshing row gets SR
   programs writing scratch partials (merged afterwards); otherwise it behaves exactly
   like the original S-split launch into the original buffers.
2. merge_refresh: folds the SR scratch partials into slot 0 and empties slots 1..S-1
   (only when R <= THRESH), so window/reduce/prepare_norm read the usual layout.
3. select_commit (production, after the parallel normalize): top-k by binary threshold
   search over order-preserving int32 keys instead of a full 2048 argsort. Selected set
   equals the original top-k up to ties; pages are written in ascending page order (the
   consumer map_cached reads the whole kept list, order only changes accumulation order),
   so page 0 comes first and the final cold page npg-1 lands at position k-1 as before.
   norm_select (fused rank+select in one program per row) is kept as a measured
   alternative: its serial rank loop is slower at 16k.
Changes are summation/accumulation order only; budgets, epochs and pages kept are unchanged.
"""

import os

import triton
import triton.language as tl

from flag_gems.fused.minicpm._epoch_collect import (
    ASM2,
    ASM4,
    CONS,
    FALLBACK2,
    FALLBACK4,
)
from flag_gems.fused.minicpm.int4_kv import _DEC14_CONS, _hi32, _lo32, _wstart
from flag_gems.fused.minicpm.int4_kv_v2 import _DEC15_CONS

_CAP = tl.constexpr(2048)
_THROUGHPUT_PROFILE = (
    os.environ.get("FLAGOS_CARD_A_PROFILE", "balanced").strip().lower() == "throughput"
)
_DEC_MIN_K = tl.constexpr(2 if _THROUGHPUT_PROFILE else 64)
_DEC_MAX_K = tl.constexpr(2048 if _THROUGHPUT_PROFILE else 96)
_SLOTS = tl.constexpr(64)


@triton.jit
def _refresh_count(REFRESH, N):
    r = tl.arange(0, 256)
    return tl.sum(tl.load(REFRESH + r, mask=r < N, other=0), 0)


@triton.jit(do_not_specialize=["S", "N"])
def full_collect_split(
    Q,
    PG,
    TABLE,
    SEQ_LENS,
    CU_Q,
    ROWSLOT,
    TAGS,
    PO,
    PM,
    PL,
    RPO,
    RPM,
    RPL,
    MASS,
    REFRESH,
    qk_scale,
    s_q0,
    s_q1,
    s_tab,
    S,
    N,
    SR: tl.constexpr,
    THRESH: tl.constexpr,
    W: tl.constexpr,
    NP: tl.constexpr,
    V2: tl.constexpr,
):
    seq = tl.program_id(1)
    sp = tl.program_id(2)
    qrow = tl.load(CU_Q + seq)
    if tl.load(REFRESH + seq) == 0:
        return
    if tl.load(CU_Q + seq + 1) - qrow != 1:
        return
    small = _refresh_count(REFRESH, N) <= THRESH
    splits = tl.where(small, SR, S)
    if sp >= splits:
        return
    L4, _ = _wstart(TAGS, ROWSLOT, seq, tl.load(SEQ_LENS + seq), W)
    npg = tl.cdiv(L4, 16)
    per = tl.cdiv(npg, splits)
    lo = sp * per
    hi = tl.maximum(tl.minimum(lo + per, npg), lo)
    lane = tl.arange(0, 64)
    z = lane * 0
    col = lane & 15
    pbase = tl.where(small, (seq * (SR + 1) + sp) * 16, (seq * (S + 1) + sp) * 16)
    pg = (PG + z).to(tl.int64, bitcast=True)
    tab = (TABLE + seq.to(tl.int64) * s_tab + z).to(tl.int64, bitcast=True)
    po = tl.where(
        small,
        (RPO + pbase * 128 + z).to(tl.int64, bitcast=True),
        (PO + pbase * 128 + z).to(tl.int64, bitcast=True),
    )
    pm = tl.where(
        small,
        (RPM + pbase + z).to(tl.int64, bitcast=True),
        (PM + pbase + z).to(tl.int64, bitcast=True),
    )
    pl = tl.where(
        small,
        (RPL + pbase + z).to(tl.int64, bitcast=True),
        (PL + pbase + z).to(tl.int64, bitcast=True),
    )
    qp = (Q + qrow.to(tl.int64) * s_q0 + z).to(tl.int64, bitcast=True)
    mass = (MASS + seq.to(tl.int64) * NP * 128 + z).to(tl.int64, bitcast=True)
    qk = (z.to(tl.float32) + qk_scale * 16777216.0).to(tl.int32, bitcast=True)
    rem = z + (L4 - (npg - 1) * 16)
    if npg > NP or npg < 128:
        if V2:
            x0, x1 = tl.inline_asm_elementwise(
                FALLBACK2,
                _DEC15_CONS,
                [
                    _lo32(pg),
                    _hi32(pg),
                    _lo32(tab),
                    _hi32(tab),
                    z + lo,
                    z + hi,
                    rem,
                    z + npg,
                    _lo32(po),
                    _hi32(po),
                    _lo32(pm),
                    _hi32(pm),
                    _lo32(pl),
                    _hi32(pl),
                    qk,
                    lane,
                    _lo32(qp),
                    _hi32(qp),
                    col * s_q1 * 2,
                ],
                dtype=(tl.int32, tl.int32),
                is_pure=False,
                pack=1,
            )
        else:
            x0, x1 = tl.inline_asm_elementwise(
                FALLBACK4,
                _DEC14_CONS,
                [
                    _lo32(pg),
                    _hi32(pg),
                    _lo32(tab),
                    _hi32(tab),
                    z + lo,
                    z + hi,
                    rem,
                    z + npg,
                    _lo32(po),
                    _hi32(po),
                    _lo32(pm),
                    _hi32(pm),
                    _lo32(pl),
                    _hi32(pl),
                    qk,
                    lane,
                    _lo32(qp),
                    _hi32(qp),
                    col * s_q1 * 2,
                ],
                dtype=(tl.int32, tl.int32),
                is_pure=False,
                pack=1,
            )
    elif V2:
        x0, x1 = tl.inline_asm_elementwise(
            ASM2,
            CONS,
            [
                _lo32(pg),
                _hi32(pg),
                _lo32(tab),
                _hi32(tab),
                z + lo,
                z + hi,
                rem,
                z + npg,
                _lo32(po),
                _hi32(po),
                _lo32(pm),
                _hi32(pm),
                _lo32(pl),
                _hi32(pl),
                qk,
                lane,
                _lo32(qp),
                _hi32(qp),
                col * s_q1 * 2,
                _lo32(mass),
                _hi32(mass),
            ],
            dtype=(tl.int32, tl.int32),
            is_pure=False,
            pack=1,
        )
    else:
        x0, x1 = tl.inline_asm_elementwise(
            ASM4,
            CONS,
            [
                _lo32(pg),
                _hi32(pg),
                _lo32(tab),
                _hi32(tab),
                z + lo,
                z + hi,
                rem,
                z + npg,
                _lo32(po),
                _hi32(po),
                _lo32(pm),
                _hi32(pm),
                _lo32(pl),
                _hi32(pl),
                qk,
                lane,
                _lo32(qp),
                _hi32(qp),
                col * s_q1 * 2,
                _lo32(mass),
                _hi32(mass),
            ],
            dtype=(tl.int32, tl.int32),
            is_pure=False,
            pack=1,
        )


@triton.jit(do_not_specialize=["S", "N"])
def merge_refresh(
    RPO,
    RPM,
    RPL,
    PO,
    PM,
    PL,
    REFRESH,
    CU,
    TAGS,
    ROWS,
    SEQ,
    S,
    N,
    SR: tl.constexpr,
    THRESH: tl.constexpr,
    W: tl.constexpr,
):
    row = tl.program_id(0)
    if tl.load(REFRESH + row) == 0:
        return
    qrow = tl.load(CU + row)
    if tl.load(CU + row + 1) - qrow != 1:
        return
    if _refresh_count(REFRESH, N) > THRESH:
        return
    L4, _ = _wstart(TAGS, ROWS, row, tl.load(SEQ + row), W)
    npg = tl.cdiv(L4, 16)
    per = tl.cdiv(npg, SR)
    s = tl.arange(0, SR)
    h = tl.program_id(1) * 4 + tl.arange(0, 4)
    d = tl.arange(0, 128)
    valid = (s * per) < npg
    rb = row * (SR + 1)
    m = tl.load(
        RPM + (rb + s[:, None]) * 16 + h[None, :],
        mask=valid[:, None],
        other=float("-inf"),
    )
    l = tl.load(  # noqa: E741
        RPL + (rb + s[:, None]) * 16 + h[None, :], mask=valid[:, None], other=0.0
    )
    m = tl.where(valid[:, None], m, float("-inf"))
    l = tl.where(valid[:, None], l, 0.0)  # noqa: E741
    mx = tl.max(m, 0)
    mx = tl.where(mx > float("-inf"), mx, 0.0)
    lsum = tl.sum(tl.exp2(m - mx[None, :]) * l, 0)
    acc = tl.zeros((4, 128), tl.float32)
    for i in range(SR):
        ok = i * per < npg
        wi = tl.where(ok, tl.exp2(tl.load(RPM + (rb + i) * 16 + h) - mx), 0.0)
        po = tl.load(RPO + ((rb + i) * 16 + h)[:, None] * 128 + d[None, :])
        acc += tl.where(ok, po, 0.0) * wi[:, None]
    base = row * (S + 1)
    tl.store(PM + base * 16 + h, mx)
    tl.store(PL + base * 16 + h, lsum)
    tl.store(PO + (base * 16 + h)[:, None] * 128 + d[None, :], acc)
    for sp in range(1, S):
        tl.store(PM + (base + sp) * 16 + h, tl.full((4,), float("-inf"), tl.float32))
        tl.store(PL + (base + sp) * 16 + h, tl.zeros((4,), tl.float32))
        tl.store(
            PO + ((base + sp) * 16 + h)[:, None] * 128 + d[None, :],
            tl.zeros((4, 128), tl.float32),
        )


@triton.jit
def _topk_commit(
    SCORES,
    ROWS,
    SEQ,
    IDS,
    EPOCH,
    NPG,
    KEEP,
    STATS,
    row,
    npg,
    BANK: tl.constexpr,
    DENOM: tl.constexpr,
    ARY: tl.constexpr,
    prompt=0,
):
    """Top-k of SCORES[row] by threshold search over the int32 key space (binary: 33 passes, ARY=16: 8 passes)."""
    i = tl.arange(0, _CAP)
    score = tl.load(SCORES + row * _CAP + i)
    k = tl.minimum(
        npg, tl.minimum(_DEC_MAX_K, tl.maximum(_DEC_MIN_K, tl.cdiv(npg, DENOM)))
    )
    bits = score.to(tl.int32, bitcast=True)
    key = bits ^ ((bits >> 31) & 0x7FFFFFFF)  # order-preserving float -> int32
    lo = tl.full((), -2147483648, tl.int64)
    if ARY == 16:
        j = tl.arange(0, 16).to(tl.int64)
        step = tl.full((), 268435456, tl.int64)  # 2^32 / 16
        for _ in tl.static_range(8):  # invariant: count(key >= lo) >= k
            t = (lo + j * step).to(tl.int32)
            c = tl.sum((key[None, :] >= t[:, None]).to(tl.int32), 1)
            lo = lo + (tl.sum((c >= k).to(tl.int64), 0) - 1) * step
            step = step // 16
    else:
        hi = tl.full((), 2147483647, tl.int64)
        for _ in tl.static_range(33):  # largest T with count(key >= T) >= k
            mid = lo + (hi - lo + 1) // 2
            c = tl.sum((key >= mid.to(tl.int32)).to(tl.int32), 0)
            lo = tl.where(c >= k, mid, lo)
            hi = tl.where(c >= k, hi, mid - 1)
    t0 = lo.to(tl.int32)
    gt = key > t0
    eq = key == t0
    need = k - tl.sum(gt.to(tl.int32), 0)
    sel = gt | (eq & (tl.cumsum(eq.to(tl.int32), 0) <= need))
    pos = tl.cumsum(sel.to(tl.int32), 0) - 1
    slot = tl.load(ROWS + row)
    p = BANK * _SLOTS + slot
    if DENOM == 1:
        tl.store(IDS + p.to(tl.int64) * _CAP + i, i, i < k)
    else:
        tl.store(IDS + p.to(tl.int64) * _CAP + pos, i, sel)
    tl.store(EPOCH + p, tl.load(SEQ + row) // 16)
    tl.store(NPG + p, npg)
    tl.store(KEEP + p, k)
    tl.atomic_add(STATS + BANK * 5, 1)


@triton.jit
def select_commit(
    SCORES,
    REFRESH,
    ROWS,
    SEQ,
    COLD,
    IDS,
    EPOCH,
    NPG,
    KEEP,
    STATS,
    BANK: tl.constexpr,
    DENOM: tl.constexpr,
    ARY: tl.constexpr,
    PROMPT=None,
):
    """Drop-in for sort_commit after the parallel normalize: same kept set, ascending page order."""
    row = tl.program_id(0)
    if tl.load(REFRESH + row) == 0:
        return
    prompt = 0
    if PROMPT is not None:
        prompt = tl.load(PROMPT + row)
    _topk_commit(
        SCORES,
        ROWS,
        SEQ,
        IDS,
        EPOCH,
        NPG,
        KEEP,
        STATS,
        row,
        tl.load(COLD + row),
        BANK,
        DENOM,
        ARY,
        prompt,
    )


@triton.jit
def norm_select(
    MASS,
    COLD,
    NORM,
    SCORES,
    REFRESH,
    ROWS,
    SEQ,
    IDS,
    EPOCH,
    NPG,
    KEEP,
    STATS,
    BANK: tl.constexpr,
    DENOM: tl.constexpr,
    PB: tl.constexpr,
    ARY: tl.constexpr,
):
    row = tl.program_id(0)
    if tl.load(REFRESH + row) == 0:
        return
    npg = tl.load(COLD + row)
    h = tl.arange(0, 16)
    g = tl.arange(0, 4)
    mx = tl.load(NORM + row * 32 + h)
    inv = tl.load(NORM + row * 32 + 16 + h)
    # Same per-page rank formula as _epoch_normalize.normalize.
    for b in range(0, _CAP // PB):
        page = b * PB + tl.arange(0, PB)
        rank = tl.full((PB,), float("-inf"), tl.float32)
        if (npg > 0) & (b * PB < npg):
            offset = (
                (row * _CAP + page[:, None, None]) * 64
                + g[None, :, None] * 16
                + h[None, None, :]
            ) * 2
            p = tl.load(MASS + offset, page[:, None, None] < npg, 0.0)
            pm = tl.load(
                MASS + ((row * _CAP + page[:, None]) * 64 + h[None, :]) * 2 + 1,
                page[:, None] < npg,
                0.0,
            )
            mass = tl.sum(p, 1) * tl.exp2(pm - mx[None, :]) * inv[None, :]
            rank = tl.max(mass, 1)
            rank = tl.where(page < npg, rank, float("-inf"))
            rank = tl.where((page == 0) | (page == npg - 1), float("inf"), rank)
        tl.store(SCORES + row * _CAP + page, rank)
    tl.debug_barrier()
    _topk_commit(
        SCORES, ROWS, SEQ, IDS, EPOCH, NPG, KEEP, STATS, row, npg, BANK, DENOM, ARY
    )
