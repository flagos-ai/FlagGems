"""BI-V150 4x-dense _cp_score_4x + cross-layer picks reuse + adaptive dense tail (E489)."""

from __future__ import annotations

import os

import torch

_THROUGHPUT_PROFILE = (
    os.environ.get("FLAGOS_CARD_A_PROFILE", "balanced").strip().lower() == "throughput"
)
import triton  # noqa: E402
import triton.language as tl  # noqa: E402

from .attention import _once, _pf_tile  # noqa: E402

PROTECTED_LAYERS = (
    (0, 28, 41)
    if _THROUGHPUT_PROFILE
    else (
        0,
        11,
        12,
        13,
        14,
        15,
        16,
        17,
        18,
        19,
        20,
        21,
        22,
        23,
        24,
        25,
        26,
        27,
        28,
        29,
        30,
        31,
        32,
        33,
        34,
        35,
        36,
        37,
        38,
        39,
        40,
        41,
    )
)
S0_DENOM = 8 if _THROUGHPUT_PROFILE else 4
S0_MIN_K = 4 if _THROUGHPUT_PROFILE else 8
S0_LOC_B = 2 if _THROUGHPUT_PROFILE else 4
S1_DENOM = 5
S1_MIN_K = 7
S1_LOC_B = 3
ANCHOR_LAYERS = (
    frozenset((1, 4, 8, 11, 15, 17, 20, 25, 29))
    if _THROUGHPUT_PROFILE
    else frozenset(range(42))
)
BLK = 128
BT = 32
OBS_WIN = 256


@triton.jit
def _cp_score_4x(
    Q,
    KW,
    SCORES,
    QSTARTS,
    QLENS,
    WSOS,
    max_qblks,
    max_kblks,
    sq_t,
    sq_h,
    sk_h,
    scale_log2,
    QPK: tl.constexpr,
    D: tl.constexpr,
    MIN_K: tl.constexpr,
):
    """Samples 32 tokens per 128-token K-block (stride 4: +2, +6, ... +126 -> 4x denser than +8)."""
    q_blk = tl.program_id(0)
    k_pair = tl.program_id(1)
    sh = tl.program_id(2)
    seq = sh // 2
    hkv = sh % 2
    s0 = tl.load(QSTARTS + seq)
    qlen = tl.load(QLENS + seq)
    if (q_blk * 128 >= qlen) | (q_blk <= MIN_K) | (k_pair * 2 >= q_blk):
        return
    off = tl.load(WSOS + seq)
    rows = tl.arange(0, 32)
    cols = tl.arange(0, 64)
    rd = tl.arange(0, D)
    qpos = tl.minimum(q_blk * 128 + (rows // 8) * 32 + 16, qlen - 1)
    qh = hkv * QPK + (rows % 8)
    q = tl.load(
        Q + (s0 + qpos[:, None]).to(tl.int64) * sq_t + qh[:, None] * sq_h + rd[None, :]
    )

    kblk = k_pair * 2 + (cols // 32)
    kpos = kblk * 128 + (cols % 32) * 4 + 2
    k_valid = (kblk < q_blk) & (kpos < q_blk * 128)
    k_base = KW + hkv.to(tl.int64) * sk_h + off.to(tl.int64) * D
    k = tl.load(
        k_base + kpos[None, :].to(tl.int64) * D + rd[:, None],
        mask=k_valid[None, :],
        other=0.0,
    )
    dot = tl.dot(q, k) * scale_log2
    dot = tl.where(k_valid[None, :], dot, -float("inf"))
    grouped = dot.reshape((32, 2, 32))
    peak = tl.max(grouped, 2)
    shift = tl.where(peak > -float("inf"), peak, 0.0)
    w = tl.sum(tl.exp2(grouped - shift[:, :, None]), 2)
    lse = tl.where(w > 0.0, shift + tl.log2(w), -float("inf"))
    out_blks = k_pair * 2 + tl.arange(0, 2)
    out_off = (
        (sh.to(tl.int64) * max_qblks + q_blk) * 32 + rows[:, None]
    ) * max_kblks + out_blks[None, :]
    tl.store(SCORES + out_off, lse, mask=out_blks[None, :] < q_blk)


@triton.jit
def _cp_rank_mk(
    SCORES,
    PICKS,
    QLENS,
    max_qblks,
    max_kblks,
    DENOM: tl.constexpr,
    MIN_K: tl.constexpr,
    LOC_B: tl.constexpr,
    MAX_KBLKS_PAD: tl.constexpr,
):
    q_blk = tl.program_id(0)
    sh = tl.program_id(1)
    seq = sh // 2
    qlen = tl.load(QLENS + seq)
    if (q_blk * 128 >= qlen) | (q_blk <= MIN_K):
        return
    rows = tl.arange(0, 32)
    pages = tl.arange(0, MAX_KBLKS_PAD)
    valid = pages < q_blk
    lse = tl.load(
        SCORES
        + ((sh.to(tl.int64) * max_qblks + q_blk) * 32 + rows[:, None]) * max_kblks
        + pages[None, :],
        mask=valid[None, :],
        other=-float("inf"),
    )
    row_max = tl.max(lse, 1)
    w = tl.where(valid[None, :], tl.exp2(lse - row_max[:, None]), 0.0)
    mass = tl.sum(w / tl.maximum(tl.sum(w, 1)[:, None], 1e-12), 0)
    mass = tl.where(
        (pages == 0) | ((pages >= q_blk - LOC_B) & valid), float("inf"), mass
    )
    mass = tl.where(valid, mass, -1.0)
    keep = tl.minimum(q_blk, tl.maximum(MIN_K, tl.cdiv(q_blk, DENOM)))
    packed = (mass.to(tl.uint32, bitcast=True).to(tl.uint64) << 32) | pages.to(
        tl.uint64
    )
    ranked = tl.sort(tl.where(valid, packed, 0), descending=True).to(tl.int32)
    picks = tl.sort(tl.where(pages < keep, ranked, 0x7FFFFFFF), descending=False)
    tl.store(
        PICKS + (sh.to(tl.int64) * max_qblks + q_blk) * max_kblks + pages,
        picks,
        mask=pages < keep,
    )


@triton.jit
def _cp_attend_mk(
    Q,
    KW,
    VW,
    PICKS,
    OUT,
    QSTARTS,
    QLENS,
    WSOS,
    max_qblks,
    max_kblks,
    sq_t,
    sq_h,
    sk_h,
    so_t,
    so_h,
    scale_log2,
    QPK: tl.constexpr,
    DENOM: tl.constexpr,
    MIN_K: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    D: tl.constexpr,
    SKIP_TAIL_TILES: tl.constexpr,
):
    qt = tl.program_id(0)
    hkv = tl.program_id(1)
    seq = tl.program_id(2)
    s0 = tl.load(QSTARTS + seq)
    qlen = tl.load(QLENS + seq)
    n_qt = tl.cdiv(qlen, BT)
    q_idx = n_qt - 1 - SKIP_TAIL_TILES - qt
    if q_idx < 0:
        return
    off = tl.load(WSOS + seq)
    q_start = q_idx * BT
    rows = tl.arange(0, BT * QPK)
    rm = q_start + (rows // QPK)
    qh = hkv * QPK + (rows % QPK)
    rd = tl.arange(0, D)
    rk = tl.arange(0, BK)

    q = tl.load(
        Q + (s0 + rm[:, None]).to(tl.int64) * sq_t + qh[:, None] * sq_h + rd[None, :],
        mask=rm[:, None] < qlen,
        other=0,
    )
    acc = tl.zeros((BT * QPK, D), dtype=tl.float32)
    m_i = tl.full((BT * QPK,), -float("inf"), dtype=tl.float32)
    l_i = tl.zeros((BT * QPK,), dtype=tl.float32)

    k_base = KW + hkv.to(tl.int64) * sk_h + off.to(tl.int64) * D
    v_base = VW + hkv.to(tl.int64) * sk_h + off.to(tl.int64) * D

    q_blk = q_start // 128
    sh = seq * 2 + hkv
    keep = (
        tl.minimum(q_blk, tl.maximum(MIN_K, tl.cdiv(q_blk, DENOM)))
        if q_blk > MIN_K
        else q_blk
    )

    for pi in range(0, keep):
        blk = (
            pi
            if q_blk <= MIN_K
            else tl.load(PICKS + (sh.to(tl.int64) * max_qblks + q_blk) * max_kblks + pi)
        )
        k_pos = blk * 128 + rk
        k = tl.load(k_base + k_pos[None, :].to(tl.int64) * D + rd[:, None])
        vp = v_base + k_pos[:, None].to(tl.int64) * D + rd[None, :]
        acc, m_i, l_i = _pf_tile(
            acc, m_i, l_i, q, k, vp, blk * 128, rk, rm, qlen, scale_log2, False
        )

    k_pos = q_blk * 128 + rk
    k = tl.load(
        k_base + k_pos[None, :].to(tl.int64) * D + rd[:, None],
        mask=k_pos[None, :] < qlen,
        other=0,
    )
    vp = v_base + k_pos[:, None].to(tl.int64) * D + rd[None, :]
    acc, m_i, l_i = _pf_tile(
        acc, m_i, l_i, q, k, vp, q_blk * 128, rk, rm, qlen, scale_log2, True
    )

    out = (acc / l_i[:, None]).to(OUT.dtype.element_ty)
    tl.store(
        OUT + (s0 + rm[:, None]).to(tl.int64) * so_t + qh[:, None] * so_h + rd[None, :],
        out,
        mask=rm[:, None] < qlen,
    )


@triton.jit
def _dense_tail_lse_kernel(
    Q,
    KW,
    VW,
    OUT,
    LSE,
    QSTARTS,
    QLENS,
    WSOS,
    sq_t,
    sq_h,
    sk_h,
    so_t,
    so_h,
    scale_log2,
    QPK: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    D: tl.constexpr,
    OBS_WIN: tl.constexpr,
    SAVE_LSE: tl.constexpr,
):
    pb = tl.program_id(0)
    hkv = tl.program_id(1)
    seq = tl.program_id(2)
    s0 = tl.load(QSTARTS + seq)
    qlen = tl.load(QLENS + seq)
    n_qt = tl.cdiv(qlen, BT)
    q_idx = n_qt - 1 - pb
    if q_idx < 0:
        return
    off = tl.load(WSOS + seq)
    q_start = q_idx * BT
    rows = tl.arange(0, BT * QPK)
    rm = q_start + (rows // QPK)
    qh = hkv * QPK + (rows % QPK)
    m_mask = rm < qlen
    rd = tl.arange(0, D)
    rk = tl.arange(0, BK)

    q = tl.load(
        Q + (s0 + rm[:, None]).to(tl.int64) * sq_t + qh[:, None] * sq_h + rd[None, :],
        mask=m_mask[:, None],
        other=0,
    )
    acc = tl.zeros((BT * QPK, D), dtype=tl.float32)
    m_i = tl.full((BT * QPK,), -float("inf"), dtype=tl.float32)
    l_i = tl.zeros((BT * QPK,), dtype=tl.float32)

    k_base = KW + hkv.to(tl.int64) * sk_h + off.to(tl.int64) * D
    v_base = VW + hkv.to(tl.int64) * sk_h + off.to(tl.int64) * D

    full = q_start // BK
    for tile in range(0, full):
        k_pos = tile * BK + rk
        k = tl.load(k_base + k_pos[None, :].to(tl.int64) * D + rd[:, None])
        vp = v_base + k_pos[:, None].to(tl.int64) * D + rd[None, :]
        acc, m_i, l_i = _pf_tile(
            acc, m_i, l_i, q, k, vp, tile * BK, rk, rm, qlen, scale_log2, False
        )

    n_k = tl.cdiv(qlen, BK)
    for tile in range(full, n_k):
        k_pos = tile * BK + rk
        k = tl.load(
            k_base + k_pos[None, :].to(tl.int64) * D + rd[:, None],
            mask=k_pos[None, :] < qlen,
            other=0,
        )
        vp = v_base + k_pos[:, None].to(tl.int64) * D + rd[None, :]
        acc, m_i, l_i = _pf_tile(
            acc, m_i, l_i, q, k, vp, tile * BK, rk, rm, qlen, scale_log2, True
        )

    out = (acc / l_i[:, None]).to(OUT.dtype.element_ty)
    tl.store(
        OUT + (s0 + rm[:, None]).to(tl.int64) * so_t + qh[:, None] * so_h + rd[None, :],
        out,
        mask=m_mask[:, None],
    )

    if SAVE_LSE:
        obs_off = rm - (qlen - OBS_WIN)
        lse_ok = m_mask & (obs_off >= 0) & (obs_off < OBS_WIN)
        lse_val = m_i + tl.log2(tl.maximum(l_i, 1e-12))
        tl.store(LSE + (seq * 16 + qh) * OBS_WIN + obs_off, lse_val, mask=lse_ok)


def launch(q, out, plan, layer, scale, *, save_lse: bool = False):
    if layer in PROTECTED_LAYERS or not plan.causal_shapes:
        return 0
    if plan.causal_state is None:
        fresh = [
            (i, s)
            for i, s in plan.causal_shapes
            if s[2] == 0 and (1024 if _THROUGHPUT_PROFILE else 4096) <= s[1] <= 32768
        ]
        if not fresh:
            plan.causal_state = False
            return 0
        n_seq = len(fresh)
        max_qlen = max(s[1] for _, s in fresh)
        max_blks = triton.cdiv(max_qlen, BLK)
        max_pad = triton.next_power_of_2(max(16, max_blks))
        pairs = n_seq * 2
        if pairs * max_blks * 32 * max_blks * 4 > 64 * 1024 * 1024:
            plan.causal_state = False
            return 0
        aligned = all((s[1] % BT) == 0 for _, s in fresh)
        n_tail_plain = (
            (1 if aligned else 2) if _THROUGHPUT_PROFILE else (8 if aligned else 9)
        )
        n_tail_vote = 8 if aligned else 9
        qstarts = torch.tensor(
            [s[0] for _, s in fresh], dtype=torch.int32, device=q.device
        )
        qlens = torch.tensor(
            [s[1] for _, s in fresh], dtype=torch.int32, device=q.device
        )
        wsos = torch.tensor(
            [s[3] for _, s in fresh], dtype=torch.int32, device=q.device
        )
        scores = torch.empty(
            (pairs, max_blks, 32, max_blks), dtype=torch.float32, device=q.device
        )
        picks = torch.empty(
            (pairs, max_blks, max_blks), dtype=torch.int32, device=q.device
        )
        lse_buf = torch.empty(
            (n_seq, 16, OBS_WIN), dtype=torch.float32, device=q.device
        )
        mask = sum(1 << i for i, _ in fresh)
        seq_map = {i: idx for idx, (i, _) in enumerate(fresh)}
        wso_map = {i: (s[0], s[1], s[3]) for i, s in fresh}
        plan.causal_state = (
            qstarts,
            qlens,
            wsos,
            scores,
            picks,
            lse_buf,
            n_seq,
            max_qlen,
            max_blks,
            max_pad,
            pairs,
            n_tail_plain,
            n_tail_vote,
            mask,
            seq_map,
            wso_map,
            False,
        )
    if plan.causal_state is False:
        return 0

    (
        qstarts,
        qlens,
        wsos,
        scores,
        picks,
        lse_buf,
        n_seq,
        max_qlen,
        max_blks,
        max_pad,
        pairs,
        n_tail_plain,
        n_tail_vote,
        mask,
        seq_map,
        wso_map,
        picks_ready,
    ) = plan.causal_state
    kw, vw = plan.kw, plan.vw

    is_s0 = layer <= 10
    denom = S0_DENOM if is_s0 else S1_DENOM
    min_k = S0_MIN_K if is_s0 else S1_MIN_K
    loc_b = S0_LOC_B if is_s0 else S1_LOC_B
    n_tail = n_tail_vote if save_lse else n_tail_plain
    n_main_max = max(0, triton.cdiv(max_qlen, BT) - n_tail)

    if n_main_max > 0:
        if (not picks_ready) or (layer in ANCHOR_LAYERS):
            _cp_score_4x[(max_blks, triton.cdiv(max_blks, 2), pairs)](
                q,
                kw,
                scores,
                qstarts,
                qlens,
                wsos,
                max_blks,
                max_blks,
                q.stride(0),
                q.stride(1),
                kw.stride(0),
                scale,
                QPK=8,
                D=128,
                MIN_K=min_k,
                num_warps=4,
                num_stages=1,
            )
            _cp_rank_mk[(max_blks, pairs)](
                scores,
                picks,
                qlens,
                max_blks,
                max_blks,
                DENOM=denom,
                MIN_K=min_k,
                LOC_B=loc_b,
                MAX_KBLKS_PAD=max_pad,
                num_warps=4,
            )
            if not picks_ready:
                plan.causal_state = (
                    qstarts,
                    qlens,
                    wsos,
                    scores,
                    picks,
                    lse_buf,
                    n_seq,
                    max_qlen,
                    max_blks,
                    max_pad,
                    pairs,
                    n_tail_plain,
                    n_tail_vote,
                    mask,
                    seq_map,
                    wso_map,
                    True,
                )
        _cp_attend_mk[(n_main_max, 2, n_seq)](
            q,
            kw,
            vw,
            picks,
            out,
            qstarts,
            qlens,
            wsos,
            max_blks,
            max_blks,
            q.stride(0),
            q.stride(1),
            kw.stride(0),
            out.stride(0),
            out.stride(1),
            scale,
            QPK=8,
            DENOM=denom,
            MIN_K=min_k,
            BT=BT,
            BK=128,
            D=128,
            SKIP_TAIL_TILES=n_tail,
            num_warps=16,
            num_stages=1,
        )

    _dense_tail_lse_kernel[(n_tail, 2, n_seq)](
        q,
        kw,
        vw,
        out,
        lse_buf,
        qstarts,
        qlens,
        wsos,
        q.stride(0),
        q.stride(1),
        kw.stride(0),
        out.stride(0),
        out.stride(1),
        scale,
        QPK=8,
        BT=BT,
        BK=128,
        D=128,
        OBS_WIN=OBS_WIN,
        SAVE_LSE=save_lse,
        num_warps=16,
        num_stages=1,
    )
    if save_lse:
        plan.cp_lse = (layer, lse_buf, seq_map, wso_map)
        _once(
            "e489_lse_export",
            "E489 1-pass LSE export active (s0=%d, s1=%d, nt_v=%d, nt_p=%d)",
            S0_DENOM,
            S1_DENOM,
            n_tail_vote,
            n_tail_plain,
        )
    else:
        plan.cp_lse = None

    _once(
        "e489_cp",
        "E489 4x-dense + picks-reuse + adaptive-tail prefill active (s0=1/%d, s1=1/%d)",
        S0_DENOM,
        S1_DENOM,
    )
    return mask
