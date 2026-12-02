# flake8: noqa
"""
K4V2 compressed KV cache for Iluvatar BI-V150.

Page layout (16 tokens, 2 KV heads, 4224 B = 132 B per token-head):
  Page bytes are the MMA operand registers of the decode loop (E040 v14, `_hw_k`, `_hw_v`):
  [0, 2048)    K codes, halfword 512 h + 256 g + 128 r + 2 l + x for token t, halfword e = 16 g + c of head h:
               r = t >> 3, l = c + 16 ((t >> 1) & 3), x = t & 1. Nibble p of halfword e = rotated dim 4e + p (unsigned, zero point
               per 64-dim group)
  [2048, 4096) V codes, same nibbles, offset-binary (code - 8), halfword 1024 + 512 h + 256 g + 128 r + 2 l + x with r = c >> 3,
               x = c & 1, l = k + 16 ((c >> 1) & 3), k = t2 | t0 << 1 | t1 << 2 | t3 << 3 (t bits)
  [4096, 4224) record dword [head, token]: K scale group 0, K scale group 1 (e5m3 bytes, fp16 bits = byte << 7), zero points (group 0
               low nibble, group 1 high nibble), V scale (e5m3 byte)
Quantisation is token-local (prefix-shared pages are never rewritten): K and V are rotated by a sign-randomised Hadamard (q and
the output are rotated the same way, exact), scales are rounded up to 3 mantissa bits, and each scale is picked by an MSE search
over 7 clip ratios. The newest WIN tokens of each running request also go to a per-request int8 side buffer (SLOTS request
slots, allocated before memory profiling, so they come out of the KV pool); decode reads them instead of the pages whenever the
slot's tag says the entry holds that position, and falls back to the pages otherwise (no slot, prefix-cache hits, resumes).
Prefill rows attend to the pages (dequantised into the workspace) and to the fresh rotated bf16 K / V of their own chunk.
"""

from __future__ import annotations

import logging
import math
import re
from typing import Optional

import torch
import triton
import triton.language as tl

from ._inverse_fp32 import _reduce_inverse_fp32
from .logging_utils import get_logger

logger = get_logger(__name__)

D, PAGE, HKV_EXP, QPK = 128, 16, 2, 8
PAGE_BYTES = 4224
OFF_V, OFF_REC = 2048, 4096
WIN, SLOTS = 128, 64
WIN_ON = True  # P0 ablation only: False times the page kernel alone
WIN_WARPS = 2  # E040 P0: 33.7 us vs 51.1 (4 warps) at 64 rows
LAST_DIM = PAGE_BYTES // (
    2 * PAGE * HKV_EXP
)  # 66: kv_cache shape (blocks, 2, 16, 2, 66) has exactly one page per block
_LOG2E = 1.4426950408889634
_INV_SQRT_D = 1.0 / math.sqrt(D)

# shared state: tags [SLOTS, WIN] (position held by each window entry, -1 = empty), per-row slot of the current batch
_TAGS: Optional[torch.Tensor] = None
_STAGE_TAGS: Optional[list[torch.Tensor]] = None
_ROW_SLOT: Optional[torch.Tensor] = None
_ROW_PROMPT: Optional[torch.Tensor] = None
_HAD: dict = {}


def _had_pm(device):
    """(+-1 Sylvester Hadamard [D, D] bf16, sign vector [D] fp32): H = diag(sign) @ Had / sqrt(D) (E039 proxy, seed 7)."""
    key = str(device)
    if key not in _HAD:
        h = torch.ones(1, 1)
        while h.shape[0] < D:
            h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
        g = torch.Generator().manual_seed(7)
        sign = (torch.randint(0, 2, (D,), generator=g) * 2 - 1).float()
        _HAD[key] = (h.to(torch.bfloat16).to(device), sign.to(device))
    return _HAD[key]


def rot_matrix(device):
    """fp32 orthonormal H (reference / tests): x_rot = x @ H."""
    h, sign = _had_pm(device)
    return sign[:, None] * h.float() * _INV_SQRT_D


# --------------------------------------------------------------------------- kernels


@triton.jit
def _rot_kernel(
    X,
    Y,
    HAD,
    SIGN,
    R,
    H,
    sx0,
    sx1,
    sy0,
    sy1,
    inv_sqrt_d,
    INV: tl.constexpr,
    SPLIT: tl.constexpr,
    BR: tl.constexpr,
    D: tl.constexpr,
):
    """Y[r] = X[r] @ H (INV: @ H^T), rows r = (token, head) with token = r // H; H = diag(sign) Had / sqrt(D).
    The +-1 Hadamard and the sign flip are exact in bf16, so only the fp32 accumulation rounds.
    """
    r = tl.program_id(0) * BR + tl.arange(0, BR)
    rm = r < R
    t = (r // H).to(tl.int64)
    hh = r % H
    d = tl.arange(0, D)
    x = tl.load(
        X + t[:, None] * sx0 + hh[:, None] * sx1 + d[None, :],
        mask=rm[:, None],
        other=0.0,
    ).to(tl.float32)
    sg = tl.load(SIGN + d)
    if not INV:
        x = x * sg[None, :]
    had = tl.load(HAD + d[:, None] * D + d[None, :])
    xh = x.to(tl.bfloat16)
    y = tl.dot(xh, had)
    if SPLIT:  # fp32 input: the bf16 residual keeps ~16 mantissa bits
        y += tl.dot((x - xh.to(tl.float32)).to(tl.bfloat16), had)
    y = y * inv_sqrt_d
    if INV:
        y = y * sg[None, :]
    tl.store(
        Y + t[:, None] * sy0 + hh[:, None] * sy1 + d[None, :],
        y.to(Y.dtype.element_ty),
        mask=rm[:, None],
    )


@triton.jit
def _e374_shfl_xor(x, lane, mask):
    return tl.inline_asm_elementwise(
        "ml_slb_shuffle_rtn_b32 $0, $1, $2;\nsl_wait lmcnt(0);",
        "=r,r,r",
        [x, lane ^ mask],
        dtype=x.dtype,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _e374_fwht128_2(a, b, lane):
    s = a + b
    d = a - b
    a, b = s, d
    for stride in tl.static_range(6):
        mask = 1 << (5 - stride)
        pa = _e374_shfl_xor(a, lane, mask)
        pb = _e374_shfl_xor(b, lane, mask)
        bit = (lane & mask) != 0
        a = tl.where(bit, pa - a, a + pa)
        b = tl.where(bit, pb - b, b + pb)
    return a, b


@triton.jit
def _rot_bfly_kernel(X, Y, SIGN, sx0, sx1, sy0, sy1, inv_sqrt_d, INV: tl.constexpr):
    t = tl.program_id(0).to(tl.int64)
    tid = tl.arange(0, 256)
    wid = tid // 64
    lane = tid % 64
    sg0 = tl.load(SIGN + lane)
    sg1 = tl.load(SIGN + lane + 64)
    for iter_h in tl.static_range(4):
        hh = wid * 4 + iter_h
        xp = X + t * sx0 + hh * sx1
        yp = Y + t * sy0 + hh * sy1
        x0 = tl.load(xp + lane).to(tl.float32)
        x1 = tl.load(xp + lane + 64).to(tl.float32)
        if not INV:
            x0 = x0 * sg0
            x1 = x1 * sg1
        y0, y1 = _e374_fwht128_2(x0, x1, lane)
        y0 = y0 * inv_sqrt_d
        y1 = y1 * inv_sqrt_d
        if INV:
            y0 = y0 * sg0
            y1 = y1 * sg1
        tl.store(yp + lane, y0.to(Y.dtype.element_ty))
        tl.store(yp + lane + 64, y1.to(Y.dtype.element_ty))


def rotate(x, y, inv=False):
    """x, y: [tokens, heads, D] (any strides with unit last stride)."""
    n, h, d = x.shape
    R = n * h
    if R == 0:
        return y
    if h == 16 and d == D:
        from . import attention as A

        A._once("e374_rot_bfly", "E374 butterfly H128 rotate active")
        _, sign = _had_pm(x.device)
        _rot_bfly_kernel[(n,)](
            x,
            y,
            sign,
            x.stride(0),
            x.stride(1),
            y.stride(0),
            y.stride(1),
            _INV_SQRT_D,
            INV=inv,
            num_warps=4,
            num_stages=1,
        )
        return y
    had, sign = _had_pm(x.device)
    _rot_kernel[(triton.cdiv(R, 16),)](
        x,
        y,
        had,
        sign,
        R,
        h,
        x.stride(0),
        x.stride(1),
        y.stride(0),
        y.stride(1),
        _INV_SQRT_D,
        INV=inv,
        SPLIT=x.dtype == torch.float32,
        BR=16,
        D=D,
        num_warps=4,
    )
    return y


@triton.jit
def _rot2_kernel(
    XK,
    XV,
    YK,
    YV,
    HAD,
    SIGN,
    R,
    H,
    kx0,
    kx1,
    vx0,
    vx1,
    y0,
    y1,
    inv_sqrt_d,
    BR: tl.constexpr,
    D: tl.constexpr,
):
    """E043: K and V rotation in one launch (programs [0, nb) rotate K, [nb, 2nb) rotate V); bf16 input, same math as _rot_kernel."""
    nb = tl.cdiv(R, BR)
    pid = tl.program_id(0)
    isv = pid >= nb
    r = (pid - tl.where(isv, nb, 0)) * BR + tl.arange(0, BR)
    rm = r < R
    t = (r // H).to(tl.int64)
    hh = r % H
    d = tl.arange(0, D)
    px = tl.where(isv, XV, XK)
    s0 = tl.where(isv, vx0, kx0)
    s1 = tl.where(isv, vx1, kx1)
    x = tl.load(
        px + t[:, None] * s0 + hh[:, None] * s1 + d[None, :],
        mask=rm[:, None],
        other=0.0,
    ).to(tl.float32)
    sg = tl.load(SIGN + d)
    x = x * sg[None, :]
    had = tl.load(HAD + d[:, None] * D + d[None, :])
    y = tl.dot(x.to(tl.bfloat16), had) * inv_sqrt_d
    py = tl.where(isv, YV, YK)
    tl.store(py + t[:, None] * y0 + hh[:, None] * y1 + d[None, :], y, mask=rm[:, None])


def rotate2(key, value, kr, vr):
    """E043: rotate(key, kr); rotate(value, vr) as one launch (bf16 inputs, fp32 outputs of equal strides)."""
    n, h, _ = key.shape
    R = n * h
    if R == 0:
        return
    had, sign = _had_pm(key.device)
    _rot2_kernel[(2 * triton.cdiv(R, 16),)](
        key,
        value,
        kr,
        vr,
        had,
        sign,
        R,
        h,
        key.stride(0),
        key.stride(1),
        value.stride(0),
        value.stride(1),
        kr.stride(0),
        kr.stride(1),
        _INV_SQRT_D,
        BR=16,
        D=D,
        num_warps=4,
    )


@triton.jit(do_not_specialize=["S"])
def _reduce_inv_kernel(
    PO,
    PM,
    PL,
    O,
    CU_Q,
    HAD,
    SIGN,
    s_o0,
    s_o1,
    S,
    inv_sqrt_d,
    SP: tl.constexpr,
    HQ: tl.constexpr,
    D: tl.constexpr,
):
    """E043: _reduce_kernel followed by the inverse rotation (fp32 split dot) and the bf16 store: one launch, one HBM round trip less."""
    seq = tl.program_id(0)
    qrow = tl.load(CU_Q + seq)
    if tl.load(CU_Q + seq + 1) - qrow != 1:
        return
    rows = tl.arange(0, HQ)
    sidx = tl.arange(0, SP)
    smask = sidx < S
    d = tl.arange(0, D)
    base = seq * S * HQ
    m = tl.load(
        PM + base + sidx[:, None] * HQ + rows[None, :],
        mask=smask[:, None],
        other=float("-inf"),
    )
    lsum = tl.load(
        PL + base + sidx[:, None] * HQ + rows[None, :], mask=smask[:, None], other=0.0
    )
    mx = tl.max(m, 0)
    mx = tl.where(mx > float("-inf"), mx, 0.0)
    denom = tl.sum(tl.exp2(m - mx[None, :]) * lsum, 0)
    denom = tl.where(denom > 0.0, denom, 1.0)
    acc = tl.zeros([HQ, D], tl.float32)
    for s in range(S):
        w = tl.exp2(tl.load(PM + base + s * HQ + rows) - mx)
        acc += (
            tl.load(PO + (base + s * HQ + rows)[:, None] * D + d[None, :]) * w[:, None]
        )
    x = acc / denom[:, None]
    sg = tl.load(SIGN + d)
    had = tl.load(HAD + d[:, None] * D + d[None, :])
    xh = x.to(tl.bfloat16)
    y = tl.dot(xh, had)
    y += tl.dot((x - xh.to(tl.float32)).to(tl.bfloat16), had)
    y = y * inv_sqrt_d * sg[None, :]
    tl.store(
        O + qrow.to(tl.int64) * s_o0 + rows[:, None] * s_o1 + d[None, :],
        y.to(O.dtype.element_ty),
    )


_FP32_INV_MARKED = False


def reduce_inverse(po, pm, pl, final, cu, had, sign, s1, nseq, hq):
    """E082 (via E090/E092): reduce + direct FP32 H128 butterfly inverse + bf16 store.

    Replaces the BF16 hi/residual MMA emulation of _reduce_inv_kernel; same
    Hadamard, signs and scale, FP32 throughout. Four heads per program, one warp.
    """
    global _FP32_INV_MARKED
    assert hq == 16 and hq % 4 == 0, hq
    if not _FP32_INV_MARKED:
        _FP32_INV_MARKED = True
        logger.warning("E082 FP32 inverse butterfly active heads/program=4")
    _reduce_inverse_fp32[(nseq, hq // 4)](
        po,
        pm,
        pl,
        final,
        cu,
        sign,
        final.stride(0),
        final.stride(1),
        S=s1,
        inv_sqrt_d=_INV_SQRT_D,
        SP=triton.next_power_of_2(s1),
        HEADS=4,
        num_warps=1,
        num_stages=1,
    )


@triton.jit
def _e5m3_up(s):
    """positive fp32 -> e5m3 byte (fp16 bits >> 7, mantissa rounded up) as int32; decode with _e5m3_dec."""
    b = s.to(tl.float16).to(tl.int16, bitcast=True).to(tl.int32)
    return tl.minimum(
        tl.maximum((b + 127) >> 7, 1), 247
    )  # 247: largest finite e5m3 (exp 30, mant 7)


@triton.jit
def _e5m3_dec(b):
    return (
        (b.to(tl.int32) << 7).to(tl.int16).to(tl.float16, bitcast=True).to(tl.float32)
    )


@triton.jit
def _hw_k(h, e, t):
    """int16 index in a page of K halfword e, token t, head h"""
    return (
        512 * h
        + 256 * (e >> 4)
        + 128 * (t >> 3)
        + 2 * ((e & 15) + 16 * ((t >> 1) & 3))
        + (t & 1)
    )


@triton.jit
def _hw_v(h, e, t):
    """int16 index in a page of V halfword e, token t, head h"""
    c = e & 15
    k = ((t >> 2) & 1) | ((t & 1) << 1) | (((t >> 1) & 1) << 2) | (((t >> 3) & 1) << 3)
    return (
        1024
        + 512 * h
        + 256 * (e >> 4)
        + 128 * (c >> 3)
        + 2 * (k + 16 * ((c >> 1) & 3))
        + (c & 1)
    )


@triton.jit
def _hw_v2(h, c, t):
    """int16 index in a page of the V2 halfword of dim-pair column c (0..15; the two 64-dim groups share it), token t, head h:
    8 two-bit codes, field p8 = 4 g + p is dim 64 g + 4 c + p."""
    k = ((t >> 2) & 1) | ((t & 1) << 1) | (((t >> 1) & 1) << 2) | (((t >> 3) & 1) << 3)
    return 1024 + 256 * h + 128 * (c >> 3) + 2 * (k + 16 * ((c >> 1) & 3)) + (c & 1)


import os as _os_v2

_V2_DEFAULT = (
    "0-9,11,12,14,18,23,24,27-38,40,41"
    if _os_v2.environ.get("FLAGOS_CARD_A_PROFILE", "balanced").strip().lower()
    == "throughput"
    else "0,1,2,3,4,5,6,7,9,18,23,26,30,33,34,36,37,39,40,41"
)


def v2_layer_set():
    import os

    spec = _V2_DEFAULT
    out = set()
    for part in spec.split(","):
        part = part.strip()
        if not part or part == "none":
            continue
        a, _, b = part.partition("-")
        out.update(range(int(a), int(b or a) + 1))
    return frozenset(out)


_V2_SET = v2_layer_set()


def is_v2_layer(layer):
    import re

    m = re.search(r"layers\.(\d+)\.", getattr(layer, "layer_name", "") or "")
    return bool(m) and int(m.group(1)) in _V2_SET


@triton.jit
def _write_kernel(
    KR,
    VR,
    SLOTMAP,
    CU,
    SEQ,
    ROWSLOT,
    n_rows,
    C16,
    C8,
    WK,
    WV,
    WKS,
    WVS,
    TAGS,
    s_r0,
    s_r1,
    page16,
    page8,
    HAS_WIN: tl.constexpr,
    W: tl.constexpr,
    V2: tl.constexpr,
    NATIVE_WIN: tl.constexpr = False,
    TOKEN_WIN: tl.constexpr = False,
    SPLIT_META_WIN: tl.constexpr = False,
):
    """One (token, KV head): rotated fp32 K / V -> int4 page entry (+ int8 window entry). Tiles are [32 halfwords, 4 nibbles]:
    element [e, p] is rotated dim 4e + p, so halfwords 0-15 are K group 0 (dims 0-63) and 16-31 group 1.
    """
    i = tl.program_id(0)
    h = tl.program_id(1)
    sl = tl.load(SLOTMAP + i)
    if sl < 0:
        return
    blk = sl // 16
    tt = (sl % 16).to(tl.int32)
    e16 = tl.arange(0, 32)
    pl = tl.arange(0, 4)
    dim = 4 * e16[:, None] + pl[None, :]
    g0 = (e16 < 16)[:, None]
    xk = tl.load(KR + i.to(tl.int64) * s_r0 + h * s_r1 + dim)
    xv = tl.load(VR + i.to(tl.int64) * s_r0 + h * s_r1 + dim)
    # ---- K: asym, integer zero point, e5m3 scale, per 64-dim group, MSE clip search
    lo00 = tl.minimum(tl.min(tl.min(tl.where(g0, xk, float("inf")), 1)), 0.0)
    hi00 = tl.maximum(tl.max(tl.max(tl.where(g0, xk, float("-inf")), 1)), 0.0)
    lo01 = tl.minimum(tl.min(tl.min(tl.where(g0, float("inf"), xk), 1)), 0.0)
    hi01 = tl.maximum(tl.max(tl.max(tl.where(g0, float("-inf"), xk), 1)), 0.0)
    be0 = float("inf")
    be1 = float("inf")
    sb0 = 0
    sb1 = 0
    z0 = 0.0
    z1 = 0.0
    qk = tl.zeros([32, 4], tl.float32)
    for k in tl.static_range(7):
        r = 1.0 - 0.05 * k
        hf0 = (hi00 - lo00) * 0.5 * r
        hf1 = (hi01 - lo01) * 0.5 * r
        lo0 = tl.minimum((hi00 + lo00) * 0.5 - hf0, 0.0)
        lo1 = tl.minimum((hi01 + lo01) * 0.5 - hf1, 0.0)
        cb0 = _e5m3_up(tl.maximum(2.0 * hf0 / 15.0, 1.220703125e-4))
        cb1 = _e5m3_up(tl.maximum(2.0 * hf1 / 15.0, 1.220703125e-4))
        s0 = _e5m3_dec(cb0)
        s1 = _e5m3_dec(cb1)
        cz0 = tl.minimum(tl.maximum(tl.floor(-lo0 / s0 + 0.5), 0.0), 15.0)
        cz1 = tl.minimum(tl.maximum(tl.floor(-lo1 / s1 + 0.5), 0.0), 15.0)
        sr = tl.where(g0, s0, s1)
        zr = tl.where(g0, cz0, cz1)
        q = tl.minimum(tl.maximum(tl.floor(xk / sr + 0.5) + zr, 0.0), 15.0)
        er = ((q - zr) * sr - xk) * ((q - zr) * sr - xk)
        e0 = tl.sum(tl.sum(tl.where(g0, er, 0.0), 1))
        e1 = tl.sum(tl.sum(tl.where(g0, 0.0, er), 1))
        u0 = e0 < be0
        u1 = e1 < be1
        be0 = tl.where(u0, e0, be0)
        be1 = tl.where(u1, e1, be1)
        sb0 = tl.where(u0, cb0, sb0)
        sb1 = tl.where(u1, cb1, sb1)
        z0 = tl.where(u0, cz0, z0)
        z1 = tl.where(u1, cz1, z1)
        ur = tl.where(g0, u0, u1)
        qk = tl.where(ur, q, qk)
    # ---- V: symmetric, e5m3 scale, MSE clip search (V2: 2 bit mid-rise {-1.5,-.5,.5,1.5} x s, 9 clip ratios)
    av = tl.max(tl.max(tl.abs(xv), 1))
    bev = float("inf")
    sbv = 0
    qv = tl.zeros([32, 4], tl.float32)
    if V2:
        for k in tl.static_range(9):
            r = 1.0 - 0.05 * k
            cbv = _e5m3_up(tl.maximum(av * r / 1.5, 1.220703125e-4))
            sv = _e5m3_dec(cbv)
            f = tl.minimum(tl.maximum(tl.floor(xv / sv), -2.0), 1.0)
            y = (f + 0.5) * sv
            ev = tl.sum(tl.sum((y - xv) * (y - xv), 1))
            uv = ev < bev
            bev = tl.where(uv, ev, bev)
            sbv = tl.where(uv, cbv, sbv)
            qv = tl.where(uv, f + 2.0, qv)
    else:
        for k in tl.static_range(7):
            r = 1.0 - 0.05 * k
            cbv = _e5m3_up(tl.maximum(av * r / 7.0, 1.220703125e-4))
            sv = _e5m3_dec(cbv)
            q = tl.minimum(tl.maximum(tl.floor(xv / sv + 0.5), -8.0), 7.0)
            ev = tl.sum(tl.sum((q * sv - xv) * (q * sv - xv), 1))
            uv = ev < bev
            bev = tl.where(uv, ev, bev)
            sbv = tl.where(uv, cbv, sbv)
            qv = tl.where(uv, q, qv)
    sh = 4 * pl[None, :]
    hk = tl.sum(qk.to(tl.int32) << sh, 1)
    ht = h * 16 + tt
    p16 = C16 + blk * page16
    tl.store(p16 + _hw_k(h, e16, tt), hk.to(tl.int16))
    if V2:  # one byte per (e): g 0 -> low byte, g 1 -> high byte of the V2 halfword
        hb = tl.sum(qv.to(tl.int32) << (2 * pl[None, :]), 1)
        tl.store(
            C8 + blk * page8 + 2 * _hw_v2(h, e16 & 15, tt) + (e16 >> 4), hb.to(tl.uint8)
        )
    else:
        hv = tl.sum((qv + 8.0).to(tl.int32) << sh, 1)
        tl.store(p16 + _hw_v(h, e16, tt), hv.to(tl.int16))
    p8 = C8 + blk * page8 + 4096 + ht * 4
    tl.store(p8, sb0.to(tl.uint8))
    tl.store(p8 + 1, sb1.to(tl.uint8))
    tl.store(p8 + 2, (z0.to(tl.int32) | (z1.to(tl.int32) << 4)).to(tl.uint8))
    tl.store(p8 + 3, sbv.to(tl.uint8))
    if HAS_WIN:
        lo = 0
        hi = n_rows
        while lo < hi:  # row of token i: largest row with CU[row] <= i
            mid = (lo + hi) // 2
            cnd = tl.load(CU + mid) <= i
            lo = tl.where(cnd, mid + 1, lo)
            hi = tl.where(cnd, hi, mid)
        row = lo - 1
        c0 = tl.load(CU + row)
        end = tl.load(SEQ + row)
        pos = end - (tl.load(CU + row + 1) - c0) + (i - c0)
        slot = tl.load(ROWSLOT + row)
        if (slot >= 0) & (pos >= end - W):
            e = slot * W + pos % W
            ks = tl.maximum(tl.max(tl.max(tl.abs(xk), 1)) / 127.0, 1e-8)
            vs = tl.maximum(av / 127.0, 1e-8)
            kq = tl.floor(xk / ks + 0.5)
            vq = tl.floor(xv / vs + 0.5)
            if NATIVE_WIN:
                base = WK.to(tl.pointer_type(tl.int32)) + (
                    slot * 8 + (pos % W) // 16
                ) * (2048 if SPLIT_META_WIN else 2112)
                ku = (
                    tl.minimum(tl.maximum(kq, -127.0), 127.0).to(tl.int32) & 255
                ) ^ 128
                vu = (
                    tl.minimum(tl.maximum(vq, -127.0), 127.0).to(tl.int32) & 255
                ) ^ 128
                kw = tl.sum(ku << (8 * pl[None, :]), axis=1)
                vw = tl.sum(vu << (8 * pl[None, :]), axis=1)
                if TOKEN_WIN:
                    tl.store(base + (pos % 16) * 64 + h * 32 + e16, kw)
                    tl.store(base + 1024 + (pos % 16) * 64 + h * 32 + e16, vw)
                else:
                    tl.store(base + _hw_k(h, e16, pos % 16), kw)
                    tl.store(base + _hw_v(h, e16, pos % 16), vw)
                if SPLIT_META_WIN:
                    meta = WKS + (slot * 8 + (pos % W) // 16) * 64
                    tl.store(meta + h * 16 + pos % 16, ks)
                    tl.store(meta + 32 + h * 16 + pos % 16, vs)
                else:
                    tl.store(
                        base + 2048 + h * 16 + pos % 16, ks.to(tl.int32, bitcast=True)
                    )
                    tl.store(
                        base + 2080 + h * 16 + pos % 16, vs.to(tl.int32, bitcast=True)
                    )
            else:
                wb = (e * 2 + h).to(tl.int64) * 128
                tl.store(
                    WK + wb + dim, tl.minimum(tl.maximum(kq, -127.0), 127.0).to(tl.int8)
                )
                tl.store(
                    WV + wb + dim, tl.minimum(tl.maximum(vq, -127.0), 127.0).to(tl.int8)
                )
                tl.store(WKS + e * 2 + h, ks)
                tl.store(WVS + e * 2 + h, vs)
            if h == 0:
                tl.store(TAGS + e, pos)


@triton.jit
def _meta(C8, blk, ht, ok):
    """per token: K scales / zero points of groups 0 and 1, V scale"""
    p8 = C8 + blk * 4224 + 4096 + ht * 4
    s0 = _e5m3_dec(tl.load(p8, mask=ok, other=0))
    s1 = _e5m3_dec(tl.load(p8 + 1, mask=ok, other=0))
    zb = tl.load(p8 + 2, mask=ok, other=0).to(tl.int32)
    vs = _e5m3_dec(tl.load(p8 + 3, mask=ok, other=0))
    return s0, s1, (zb & 15).to(tl.float32), (zb >> 4).to(tl.float32), vs


@triton.jit
def _wstart(TAGS, ROWSLOT, seq, L, W: tl.constexpr):
    """First position of the window suffix this row's slot holds (L if none). Entries are written for every computed
    position that ends within W of its step's end, so the held positions of [L - W, L) are always a suffix: binary search.
    """
    slot = tl.load(ROWSLOT + seq)
    lo = tl.maximum(L - W, 0)
    hi = L
    if slot < 0:
        lo = L
    else:
        for _ in tl.static_range(8):  # W = 128: 8 halvings cover it
            go = lo < hi
            mid = (lo + hi) // 2
            held = tl.load(TAGS + slot * W + mid % W, mask=go, other=-1) == mid
            lo = tl.where(go & (held == 0), mid + 1, lo)
            hi = tl.where(go & held, mid, hi)
    return lo, slot


@triton.jit
def _unp8(w, i: tl.constexpr):
    """byte i of an int32 word of four int8 codes as the exact fp16 value (xor 0x80 -> offset binary, magic 1024 + u - 1152)"""
    return ((((w >> (8 * i)) & 0xFF) ^ 0x80) | 0x6400).to(tl.int16).to(
        tl.float16, bitcast=True
    ) - 1152.0


@triton.jit(do_not_specialize=["S"])
def _win4_kernel(
    Q,
    SEQ_LENS,
    CU_Q,
    ROWSLOT,
    TAGS,
    WK,
    WV,
    WKS,
    WVS,
    PO,
    PM,
    PL,
    qk_scale,
    s_q0,
    s_q1,
    S,
    HQ: tl.constexpr,
    D: tl.constexpr,
    QPK: tl.constexpr,
    W: tl.constexpr,
    NATIVE_WIN: tl.constexpr = False,
    TOKEN_WIN: tl.constexpr = False,
    SPLIT_META_WIN: tl.constexpr = False,
):
    """Window suffix [v0, L) of one decode row from the int8 side buffer (natural dim order, read as int32 words like the
    shipped int8 kernel: word c holds dims 4c..4c+3), one scale per token-head factored out of the dots.
    Writes partial slot S of S + 1; the page kernel covers [0, v0)."""
    h = tl.program_id(0)
    seq = tl.program_id(1)
    qrow = tl.load(CU_Q + seq)
    if tl.load(CU_Q + seq + 1) - qrow != 1:
        return
    L = tl.load(SEQ_LENS + seq)
    v0, slot = _wstart(TAGS, ROWSLOT, seq, L, W)
    t = tl.arange(0, W)
    p = v0 + t
    ok = p < L
    rows = tl.arange(0, 16)
    rmask = rows < QPK
    c = tl.arange(0, 32)
    eb = ((slot * W + p % W) * 2 + h).to(tl.int64)
    off = eb[:, None] * 32 + c[None, :]
    if NATIVE_WIN:
        base = (slot * 8 + (p % W) // 16) * (2048 if SPLIT_META_WIN else 2112)
        if TOKEN_WIN:
            offset = (p % 16)[:, None] * 64 + h * 32 + c[None, :]
            kw = (
                tl.load(WK + base[:, None] + offset, mask=ok[:, None], other=0).to(
                    tl.uint32
                )
                ^ 0x80808080
            )
            vw = (
                tl.load(
                    WK + base[:, None] + 1024 + offset, mask=ok[:, None], other=0
                ).to(tl.uint32)
                ^ 0x80808080
            )
        else:
            kw = (
                tl.load(
                    WK + base[:, None] + _hw_k(h, c[None, :], (p % 16)[:, None]),
                    mask=ok[:, None],
                    other=0,
                ).to(tl.uint32)
                ^ 0x80808080
            )
            vw = (
                tl.load(
                    WK + base[:, None] + _hw_v(h, c[None, :], (p % 16)[:, None]),
                    mask=ok[:, None],
                    other=0,
                ).to(tl.uint32)
                ^ 0x80808080
            )
        if SPLIT_META_WIN:
            meta = (slot * 8 + (p % W) // 16) * 64
            ks8 = tl.load(WKS + meta + h * 16 + p % 16, mask=ok, other=0.0)
            vs8 = tl.load(WKS + meta + 32 + h * 16 + p % 16, mask=ok, other=0.0)
        else:
            ks8 = tl.load(WK + base + 2048 + h * 16 + p % 16, mask=ok, other=0).to(
                tl.float32, bitcast=True
            )
            vs8 = tl.load(WK + base + 2080 + h * 16 + p % 16, mask=ok, other=0).to(
                tl.float32, bitcast=True
            )
    else:
        kw = tl.load(WK + off, mask=ok[:, None], other=0)
        vw = tl.load(WV + off, mask=ok[:, None], other=0)
        ks8 = tl.load(WKS + eb, mask=ok, other=0.0)
        vs8 = tl.load(WVS + eb, mask=ok, other=0.0)
    qb = (
        Q
        + qrow.to(tl.int64) * s_q0
        + (h * QPK + rows)[:, None] * s_q1
        + (4 * c)[None, :]
    )
    sc = tl.dot(
        tl.load(qb, mask=rmask[:, None], other=0.0).to(tl.float16),
        tl.trans(_unp8(kw, 0)),
    )
    sc += tl.dot(
        tl.load(qb + 1, mask=rmask[:, None], other=0.0).to(tl.float16),
        tl.trans(_unp8(kw, 1)),
    )
    sc += tl.dot(
        tl.load(qb + 2, mask=rmask[:, None], other=0.0).to(tl.float16),
        tl.trans(_unp8(kw, 2)),
    )
    sc += tl.dot(
        tl.load(qb + 3, mask=rmask[:, None], other=0.0).to(tl.float16),
        tl.trans(_unp8(kw, 3)),
    )
    sc = tl.where(ok[None, :], sc * (ks8 * qk_scale)[None, :], float("-inf"))
    m = tl.max(sc, 1)
    m = tl.where(m > float("-inf"), m, 0.0)
    pr = tl.exp2(sc - m[:, None])
    l_i = tl.sum(pr, 1)
    ps = (pr * (vs8 * 64.0)[None, :]).to(tl.float16)
    pbase = (seq * (S + 1) + S) * HQ + h * QPK
    po = PO + (pbase + rows)[:, None] * D + (4 * c)[None, :]
    r = 1.0 / 64.0
    tl.store(po, tl.dot(ps, _unp8(vw, 0)) * r, mask=rmask[:, None])
    tl.store(po + 1, tl.dot(ps, _unp8(vw, 1)) * r, mask=rmask[:, None])
    tl.store(po + 2, tl.dot(ps, _unp8(vw, 2)) * r, mask=rmask[:, None])
    tl.store(po + 3, tl.dot(ps, _unp8(vw, 3)) * r, mask=rmask[:, None])
    tl.store(PM + pbase + rows, tl.where(l_i > 0.0, m, float("-inf")), mask=rmask)
    tl.store(PL + pbase + rows, l_i, mask=rmask)


@triton.jit
def _ws4_kernel(
    C16,
    C8,
    TABLE,
    SEQ_LENS,
    PIDX,
    WSO,
    KW,
    VW,
    s_tab,
    s_wg,
    HKV: tl.constexpr,
    D: tl.constexpr,
    V2: tl.constexpr,
):
    """One page of prefill sequence PIDX[p] -> bf16 workspace [HKV, token, D] (rotated space); tokens past the length are 0."""
    p = tl.program_id(0)
    pg = tl.program_id(1)
    s = tl.load(PIDX + p)
    L = tl.load(SEQ_LENS + s)
    if pg * 16 >= L:
        return
    blk = tl.load(TABLE + s.to(tl.int64) * s_tab + pg).to(tl.int64)
    off = tl.load(WSO + p).to(tl.int64) + pg * 16
    tt = tl.arange(0, 16)
    e = tl.arange(0, 32)
    ok = (pg * 16 + tt) < L
    blkv = tl.zeros([16], tl.int64) + blk
    p16 = C16 + blk * 2112
    g0 = (e < 16)[None, :]
    for g in range(HKV):
        ht = g * 16 + tt
        kx = tl.load(p16 + _hw_k(g, e[None, :], tt[:, None])).to(tl.int32)
        if V2:
            vx = tl.load(p16 + _hw_v2(g, e[None, :] & 15, tt[:, None])).to(tl.int32)
        else:
            vx = tl.load(p16 + _hw_v(g, e[None, :], tt[:, None])).to(tl.int32)
        s0, s1, z0, z1, sv = _meta(C8, blkv, ht, ok)
        sk = tl.where(g0, s0[:, None], s1[:, None])
        zk = tl.where(g0, z0[:, None], z1[:, None])
        dst = g * s_wg + (off + tt)[:, None] * D + (4 * e)[None, :]
        for j in tl.static_range(4):
            kv_ = tl.where(
                ok[:, None], (((kx >> (4 * j)) & 15).to(tl.float32) - zk) * sk, 0.0
            )
            if V2:
                vv_ = tl.where(
                    ok[:, None],
                    (
                        (
                            ((vx >> (8 * (e >> 4)[None, :] + 2 * j)) & 3).to(tl.float32)
                            - 1.5
                        )
                        * sv[:, None]
                    ),
                    0.0,
                )
            else:
                vv_ = tl.where(
                    ok[:, None],
                    (((vx >> (4 * j)) & 15).to(tl.float32) - 8.0) * sv[:, None],
                    0.0,
                )
            tl.store(KW + dst + j, kv_.to(KW.dtype.element_ty))
            tl.store(VW + dst + j, vv_.to(VW.dtype.element_ty))


@triton.jit
def _bits16(x, ty):
    """fp32 -> workspace dtype, its 16 bits zero-extended into int64"""
    return (x.to(ty).to(tl.int16, bitcast=True).to(tl.int32) & 0xFFFF).to(tl.int64)


@triton.jit
def _ws4p_kernel(
    C16,
    C8,
    TABLE,
    SEQ_LENS,
    PIDX,
    WSO,
    KW,
    VW,
    s_tab,
    s_wg4,
    max_pages,
    HKV: tl.constexpr,
    D: tl.constexpr,
    V2: tl.constexpr,
    PPP: tl.constexpr,
):
    """E097: _ws4_kernel with the same per-element arithmetic, but each halfword e is loaded once and its four dims
    4e..4e+3 are packed into one int64 word, so a [16 tokens, 128 dims] tile is 32 contiguous 8-byte words per token
    (coalesced, no partial-sector stores). PPP consecutive pages per program."""
    p = tl.program_id(0)
    s = tl.load(PIDX + p)
    L = tl.load(SEQ_LENS + s)
    tt = tl.arange(0, 16)
    e = tl.arange(0, 32)[None, :]
    g0 = e < 16
    ty = KW.dtype.element_ty
    KW64 = KW.to(tl.pointer_type(tl.int64))
    VW64 = VW.to(tl.pointer_type(tl.int64))
    for i in tl.static_range(PPP):
        pg = tl.program_id(1) * PPP + i
        if (pg * 16 < L) & (pg < max_pages):
            blk = tl.load(TABLE + s.to(tl.int64) * s_tab + pg).to(tl.int64)
            off = tl.load(WSO + p).to(tl.int64) + pg * 16
            ok = (pg * 16 + tt) < L
            blkv = tl.zeros([16], tl.int64) + blk
            p16 = C16 + blk * 2112
            for g in tl.static_range(HKV):
                ht = g * 16 + tt
                kx = tl.load(p16 + _hw_k(g, e, tt[:, None])).to(tl.int32)
                if V2:
                    vx = tl.load(p16 + _hw_v2(g, e & 15, tt[:, None])).to(tl.int32)
                else:
                    vx = tl.load(p16 + _hw_v(g, e, tt[:, None])).to(tl.int32)
                s0, s1, z0, z1, sv = _meta(C8, blkv, ht, ok)
                sk = tl.where(g0, s0[:, None], s1[:, None])
                zk = tl.where(g0, z0[:, None], z1[:, None])
                kword = tl.zeros([16, 32], tl.int64)
                vword = tl.zeros([16, 32], tl.int64)
                for j in tl.static_range(4):
                    kv_ = tl.where(
                        ok[:, None],
                        (((kx >> (4 * j)) & 15).to(tl.float32) - zk) * sk,
                        0.0,
                    )
                    if V2:
                        vv_ = tl.where(
                            ok[:, None],
                            (
                                (
                                    ((vx >> (8 * (e >> 4) + 2 * j)) & 3).to(tl.float32)
                                    - 1.5
                                )
                                * sv[:, None]
                            ),
                            0.0,
                        )
                    else:
                        vv_ = tl.where(
                            ok[:, None],
                            (((vx >> (4 * j)) & 15).to(tl.float32) - 8.0) * sv[:, None],
                            0.0,
                        )
                    kword = kword | (_bits16(kv_, ty) << (16 * j))
                    vword = vword | (_bits16(vv_, ty) << (16 * j))
                dst = g * s_wg4 + (off + tt)[:, None] * (D // 4) + e
                tl.store(KW64 + dst, kword)
                tl.store(VW64 + dst, vword)


WS4_PACKED = True  # E097 (False = E092 strided _ws4_kernel)
WS4_PPP = 1
WS4_WARPS = 2  # E097 P0 attempt 2: 2 warps fastest of {1,2,4} x PPP {1,2,4}
_WS4_MARKED = False


def run_ws4(c16, c8, table, seq, plan, kw, vw, v2):
    history_pages = getattr(plan, "history_pages", None)
    if history_pages is None:
        history_pages = plan.max_pages
    if history_pages == 0:
        return
    global _WS4_MARKED
    if not WS4_PACKED:
        _ws4_kernel[(plan.n_p, history_pages)](
            c16,
            c8,
            table,
            seq,
            plan.pidx,
            plan.wso,
            kw,
            vw,
            table.stride(0),
            kw.stride(0),
            HKV=HKV_EXP,
            D=D,
            V2=v2,
            num_warps=4,
        )
        return
    if not _WS4_MARKED:
        _WS4_MARKED = True
        logger.warning(
            "E097 packed int64 ws4 stores active ppp=%d warps=%d", WS4_PPP, WS4_WARPS
        )
    _ws4p_kernel[(plan.n_p, triton.cdiv(history_pages, WS4_PPP))](
        c16,
        c8,
        table,
        seq,
        plan.pidx,
        plan.wso,
        kw,
        vw,
        table.stride(0),
        kw.stride(0) // 4,
        history_pages,
        HKV=HKV_EXP,
        D=D,
        V2=v2,
        PPP=WS4_PPP,
        num_warps=WS4_WARPS,
    )


@triton.jit
def _clear_partial_page(KW, VW, SEQ, PIDX, WSO, head_stride, D: tl.constexpr):
    request = tl.program_id(0)
    head = tl.program_id(1)
    seq = tl.load(PIDX + request)
    length = tl.load(SEQ + seq)
    partial = length % 16
    if partial != 0:
        lane = tl.arange(0, 16)
        row = tl.load(WSO + request).to(tl.int64) + length - partial + lane
        offset = head * head_stride + row[:, None] * D + tl.arange(0, D)[None, :]
        tl.store(KW + offset, 0, mask=lane[:, None] >= partial)
        tl.store(VW + offset, 0, mask=lane[:, None] >= partial)


@triton.jit
def _ws_fresh_kernel(
    KR,
    VR,
    CU_Q,
    SEQ_LENS,
    PIDX,
    WSO,
    KW,
    VW,
    s_r0,
    s_r1,
    s_wg,
    HKV: tl.constexpr,
    D: tl.constexpr,
):
    """The prefill chunk's own rotated K / V (bf16) over its workspace rows: a chunk attends to itself unquantised."""
    p = tl.program_id(0)
    b = tl.program_id(1)
    s = tl.load(PIDX + p)
    c0 = tl.load(CU_Q + s)
    qlen = tl.load(CU_Q + s + 1) - c0
    if b * 16 >= qlen:
        return
    ctx = tl.load(SEQ_LENS + s) - qlen
    t = b * 16 + tl.arange(0, 16)
    ok = t < qlen
    d = tl.arange(0, D)
    off = tl.load(WSO + p).to(tl.int64) + ctx + t
    src = (c0 + t).to(tl.int64)[:, None] * s_r0 + d[None, :]
    for g in range(HKV):
        k = tl.load(KR + src + g * s_r1, mask=ok[:, None], other=0.0)
        v = tl.load(VR + src + g * s_r1, mask=ok[:, None], other=0.0)
        tl.store(
            KW + g * s_wg + off[:, None] * D + d[None, :],
            k.to(KW.dtype.element_ty),
            mask=ok[:, None],
        )
        tl.store(
            VW + g * s_wg + off[:, None] * D + d[None, :],
            v.to(VW.dtype.element_ty),
            mask=ok[:, None],
        )


# --------------------------------------------------------------------------- v14 decode: page bytes as MMA operand registers


# fmt: off
def _dec14_asm(slack=6.0):
    """Text of the page loop of one decode row (one lane block of 64 x 16 x 16). The page image above is the operand layout of
    ml_matrix_mad_f32_f16_m16n16k16 (D = A x B + C; A[m, k]: lane k + 16 ((m >> 1) & 3), half m & 1, reg m >> 3; B[k, n]: lane
    n + 16 ((k >> 1) & 3), half k & 1, reg k >> 3; D[m, n]: lane n + 16 (m & 3), reg m >> 2), so the loop has no layout conversion,
    no shared memory, no shuffle and no barrier. A raw nibble is a valid fp16 denormal (n * 2^-24). Softmax is lazy: the running
    max moves only when a score passes it by `slack` (log2 units), in the cold path. E040 attempt 24."""
    import struct
    L = []
    e = L.append
    names = ["pg_lo", "pg_hi", "tab_lo", "tab_hi", "lo", "hi", "rem", "npg", "po_lo", "po_hi", "pm_lo", "pm_hi", "pl_lo", "pl_hi",
             "qk", "lane", "q_lo", "q_hi", "q_off"]
    IN = {n: "$%d" % (i + 2) for i, n in enumerate(names)}

    def A(g, p):                                     # output accumulator tuple
        return 4 * (g * 4 + p)
    R, DA, EA, Z4, REC, KR, VR, AT = 32, (36, 44), (40, 48), 52, 56, 60, 68, 76
    PA, PB, PF, LL, MM, TH, QS0, QS1, T0, T1, T2, T3, ON = 78, 80, 82, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93
    OFF, ROFF, X1, X2, QR, LANE, LG, NINF, POFF, PMF = 95, 96, 98, 99, 100, 116, 117, 118, 119, 120

    def t2(b):
        return "v[%d:%d]" % (b, b + 1)

    def t4(b):
        return "v[%d:%d]" % (b, b + 3)

    def mad(d, a, b, c):
        e("ml_matrix_mad_f32_f16_m16n16k16 %s, %s, %s, %s" % (t4(d), t2(a), t2(b), t4(c)))

    def planes(src, use):                            # nibble planes of a 2-register tile; the byte swap serves planes 1 and 2
        e("ml_byte_permute_b32 v%d, v%d, v%d, s2" % (T0, src, src))
        e("ml_byte_permute_b32 v%d, v%d, v%d, s2" % (T1, src + 1, src + 1))
        for p, (op, x, y, k) in enumerate((("ml_and_b32", src, src + 1, "0xf000f"), ("ml_pk_srl_b16", T0, T1, "0xc000c"),
                                           ("ml_and_b32", T0, T1, "0xf000f"), ("ml_pk_srl_b16", src, src + 1, "0xc000c"))):
            e("%s v%d, v%d, %s" % (op, AT, x, k))
            e("%s v%d, v%d, %s" % (op, AT + 1, y, k))
            use(p)
    for i, n in enumerate(names[:15]):
        e("ml_mov_v2s_b32 s%d, %s, 0x0" % (16 + i, IN[n]))
    e("ml_mov_v2s_b32 s40, %s, 0x0" % IN["q_lo"])
    e("ml_mov_v2s_b32 s41, %s, 0x0" % IN["q_hi"])
    e("ml_mov_b32 v%d, %s" % (T3, IN["q_off"]))
    e("ml_mov_b32 v%d, %s" % (LANE, IN["lane"]))
    e("sl_add_i32 s23, s23, 0xffffffff")
    e("sl_mov_b64 s[36:37], s[18:19]")
    for r, v in ((42, 0x40000000), (43, 0xffffffff), (44, 0xff00ff), (45, 0xff00ff), (46, 0x1000), (47, 0x400), (3, 0x1000504),
                 (2, 0x2030001), (13, 0x800), (12, 0xc00)):
        e("sl_mov_b32 s%d, 0x%x" % (r, v))
    e("ml_srl_b32 v%d, v%d, 0x4" % (LG, LANE))
    e("ml_shl_b32 v%d, v%d, 0x2" % (OFF, LANE))
    e("ml_and_b32 v%d, v%d, 0x8" % (T0, LANE))
    e("ml_shl_b32 v%d, v%d, 0x3" % (T0, T0))
    e("ml_shl_b32 v%d, v%d, 0x2" % (T1, LG))
    e("ml_add_i32 v%d, v%d, v%d" % (ROFF, T0, T1))
    e("ml_xor_b32 v%d, v%d, 0x10" % (X1, LANE))
    e("ml_xor_b32 v%d, v%d, 0x20" % (X2, LANE))
    # q[col][64 g + p + 4 k], k = x | lg << 1 | r << 3: one dword holds planes 2P and 2P + 1 at half x; bf16 -> fp16 once per program
    e("ml_shl_b32 v%d, v%d, 0x4" % (T0, LG))
    e("ml_add_i32 v%d, v%d, v%d" % (T3, T3, T0))
    for g in range(2):
        for P in range(2):
            for r in range(2):
                for x in range(2):
                    e("ml_lsa_load_dword v%d, s[40:43], unsigned v%d, noreg, #%d, ca"
                      % (QR + 2 * (g * 4 + 2 * P + x) + r, T3, 2 * (64 * g + 2 * P + 4 * (8 * r + x))))
    e("sl_wait vmcnt(0)")
    for g in range(2):
        for P in range(2):
            for r in range(2):
                d0, d1 = QR + 2 * (g * 4 + 2 * P) + r, QR + 2 * (g * 4 + 2 * P + 1) + r
                e("ml_shl_b32 v%d, v%d, 0x10" % (T0, d0))
                e("ml_shl_b32 v%d, v%d, 0x10" % (T2, d1))
                e("ml_and_b32 v%d, v%d, 0xffff0000" % (d0, d0))
                e("ml_and_b32 v%d, v%d, 0xffff0000" % (d1, d1))
                for x in (T0, T2, d0, d1):
                    e("ml_cvt_f16_f32 v%d, v%d" % (x, x))
                e("ml_byte_permute_b32 v%d, v%d, v%d, s3" % (T3, d1, d0))
                e("ml_byte_permute_b32 v%d, v%d, v%d, s3" % (d0, T2, T0))
                e("ml_mov_b32 v%d, v%d" % (d1, T3))
    e("ml_mov_b32 v%d, 0xff800000" % NINF)
    for i in list(range(36)) + list(range(Z4, Z4 + 4)) + [LL]:
        e("ml_mov_b32 v%d, 0x0" % i)
    e("ml_mov_b32 v%d, 0xff800000" % MM)
    e("ml_mov_b32 v%d, 0xff800000" % TH)
    e("ml_mov_b32 v%d, 0x10001" % ON)
    e("ml_mov_b32 v%d, 0x10001" % (ON + 1))
    for g, d in ((0, 36), (1, 40)):                  # plane sums of q by MMA, A = denormal ones (same unit as the nibbles)
        for p in range(4):
            mad(d, ON, QR + 2 * (g * 4 + p), d if p else Z4)
    e("ml_xor_b32 v%d, v36, 0x80000000" % QS0)
    e("ml_xor_b32 v%d, v40, 0x80000000" % QS1)
    e("ml_mov_b32 v%d, 0x80008" % ON)
    e("ml_mov_b32 v%d, 0x80008" % (ON + 1))
    e("sl_cmp_lt_i32 wcr, s20, s21")
    e("sl_cbr_wcrz .Lk14_done")
    e(".Lk14_loop:")
    e("sl_mull_u32 s9, s20, 0x4")
    e("sl_lsa_load_b32x1 s8, s[36:37], s9, #0, ca")
    e("sl_wait smcnt(0)")
    e("sl_mul_i64_i32 s[10:11], s8, 0x1080")
    e("sl_add_i64 s[40:41], s[16:17], s[10:11]")
    SO = ("noreg", "s47", "s13", "s12")
    for i in range(8):
        e("ml_lsa_load_dword v%d, s[40:43], unsigned v%d, %s, #%d, ca" % (KR + i, OFF, SO[i // 4], 256 * (i % 4)))
    for i in range(8):
        e("ml_lsa_load_dword v%d, s[40:43], unsigned v%d, %s, #%d, ca" % (VR + i, OFF, SO[2 + i // 4], 256 * (i % 4)))
    for i in range(4):
        e("ml_lsa_load_dword v%d, s[40:43], unsigned v%d, s46, #%d, ca" % (REC + i, ROFF, 16 * i))
    e("sl_wait vmcnt(0)")
    for h in range(2):
        for g in range(2):
            d = (DA if g == 0 else EA)[h]
            planes(KR + 4 * h + 2 * g, lambda p: mad(d, AT, QR + 2 * (g * 4 + p), d if p else Z4))
    e("sl_mov_b64 tcr, s[44:45]")
    for i in range(4):
        e("ml_csel_b32 v%d, v%d, v%d, tcr" % (36 + i, 36 + i, 44 + i))
        e("ml_csel_b32 v%d, v%d, v%d, tcr" % (40 + i, 40 + i, 48 + i))
    for i in range(4):                               # score [t = lg + 4 i, col] and V scale per record dword
        r, x0, x1 = REC + i, 36 + i, 40 + i
        e("ml_bfe2_b32 v%d, v%d, 0x90" % (T0, r))
        e("ml_cvt_f32_u32 v%d, v%d" % (T0, T0))
        e("ml_fma_f32 v%d, v%d, v%d, v%d" % (x0, QS0, T0, x0))
        e("ml_bfe2_b32 v%d, v%d, 0x94" % (T0, r))
        e("ml_cvt_f32_u32 v%d, v%d" % (T0, T0))
        e("ml_fma_f32 v%d, v%d, v%d, v%d" % (x1, QS1, T0, x1))
        e("ml_shl_b32 v%d, v%d, 0x7" % (T0, r))
        e("ml_and_b32 v%d, v%d, 0x7f80" % (T0, T0))
        e("ml_cvt_f32_f16 v%d, v%d" % (T0, T0))
        e("ml_srl_b32 v%d, v%d, 0x1" % (T1, r))
        e("ml_and_b32 v%d, v%d, 0x7f80" % (T1, T1))
        e("ml_cvt_f32_f16 v%d, v%d" % (T1, T1))
        e("ml_mul_f32 v%d, v%d, v%d" % (x1, x1, T1))
        e("ml_fma_f32 v%d, v%d, v%d, v%d" % (x0, T0, x0, x1))
        e("ml_mul_f32 v%d, s30, v%d" % (x0, x0))
        e("ml_srl_b32 v%d, v%d, 0x11" % (x1, r))
        e("ml_and_b32 v%d, v%d, 0x7f80" % (x1, x1))
        e("ml_cvt_f32_f16 v%d, v%d" % (x1, x1))
    e("sl_cmp_eq_u32 wcr, s20, s23")
    e("sl_cbr_wcrz .Lk14_nt")
    for i in range(4):                               # last page: tokens at or past rem are masked (score and V scale)
        e("ml_add_i32 v%d, v%d, 0x%x" % (T0, LG, 4 * i))
        e("ml_cmp_gt_i32 tcr, s22, v%d" % T0)
        e("ml_csel_b32 v%d, v%d, v%d, tcr" % (36 + i, 36 + i, NINF))
        e("ml_csel_b32 v%d, v%d, v%d, tcr" % (40 + i, 40 + i, Z4))
    e(".Lk14_nt:")
    e("ml_max_f32 v%d, v36, v37" % T0)
    e("ml_max_f32 v%d, v%d, v38" % (T0, T0))
    e("ml_max_f32 v%d, v%d, v39" % (T0, T0))
    e("ml_cmp_gt_f32 tcr, v%d, v%d" % (T0, TH))
    e("sl_cbr_tcrnz .Lk14_slow, tcr")
    e(".Lk14_back:")
    for i in range(4):
        s, v = 36 + i, 40 + i
        e("ml_sub_f32 v%d, v%d, v%d" % (s, s, MM))
        e("ml_exp_f32 v%d, v%d" % (s, s))
        e("ml_add_f32 v%d, v%d, v%d" % (LL, LL, s))
        e("ml_mul_f32 v%d, v%d, v%d" % (v, v, s))
        e("ml_mul_f32 v%d, v%d, 0x42800000" % (v, v))
        e("ml_cvt_f16_f32 v%d, v%d" % (v, v))
    e("ml_byte_permute_b32 v%d, v41, v40, s3" % PF)
    e("ml_byte_permute_b32 v%d, v43, v42, s3" % (PF + 1))
    mad(R, ON, PF, R)                                # offset of the V codes: R = 8 sum P
    e("sl_mov_b64 tcr, s[44:45]")
    e("ml_csel_b32 v%d, v%d, v%d, tcr" % (PA, PF, Z4))
    e("ml_csel_b32 v%d, v%d, v%d, tcr" % (PA + 1, PF + 1, Z4))
    e("ml_csel_b32 v%d, v%d, v%d, tcr" % (PB, Z4, PF))
    e("ml_csel_b32 v%d, v%d, v%d, tcr" % (PB + 1, Z4, PF + 1))
    for h in range(2):
        for g in range(2):
            planes(VR + 4 * h + 2 * g, lambda p: mad(A(g, p), AT, PA if h == 0 else PB, A(g, p)))
    e("sl_add_i32 s20, s20, 0x1")
    e("sl_cmp_lt_i32 wcr, s20, s21")
    e("sl_cbr_wcrnz .Lk14_loop")
    e("sl_jump .Lk14_done")
    e(".Lk14_slow:")                                 # exact max over the 4 lanes of a column, rescale everything accumulated
    e("ml_slb_shuffle_rtn_b32 v%d, v%d, v%d" % (T1, T0, X1))
    e("sl_wait lmcnt(0)")
    e("ml_max_f32 v%d, v%d, v%d" % (T0, T0, T1))
    e("ml_slb_shuffle_rtn_b32 v%d, v%d, v%d" % (T1, T0, X2))
    e("sl_wait lmcnt(0)")
    e("ml_max_f32 v%d, v%d, v%d" % (T0, T0, T1))
    e("ml_max_f32 v%d, v%d, v%d" % (T1, MM, T0))
    e("ml_sub_f32 v%d, v%d, v%d" % (T2, MM, T1))
    e("ml_exp_f32 v%d, v%d" % (T2, T2))
    e("ml_mov_b32 v%d, v%d" % (MM, T1))
    e("ml_mov_b32 v%d, 0x%x" % (T3, struct.unpack("<I", struct.pack("<f", slack))[0]))
    e("ml_add_f32 v%d, v%d, v%d" % (TH, MM, T3))
    for i in list(range(36)) + [LL]:
        e("ml_mul_f32 v%d, v%d, v%d" % (i, i, T2))
    e("sl_jump .Lk14_back")
    e(".Lk14_done:")
    e("ml_slb_shuffle_rtn_b32 v%d, v%d, v%d" % (T1, LL, X1))
    e("sl_wait lmcnt(0)")
    e("ml_add_f32 v%d, v%d, v%d" % (LL, LL, T1))
    e("ml_slb_shuffle_rtn_b32 v%d, v%d, v%d" % (T1, LL, X2))
    e("sl_wait lmcnt(0)")
    e("ml_add_f32 v%d, v%d, v%d" % (LL, LL, T1))
    e("ml_and_b32 v%d, v%d, 0xf" % (T0, LANE))       # PO[col][4 c + p + 64 g], c = i << 2 | lg
    e("ml_shl_b32 v%d, v%d, 0x9" % (POFF, T0))
    e("ml_shl_b32 v%d, v%d, 0x4" % (T1, LG))
    e("ml_add_i32 v%d, v%d, v%d" % (POFF, POFF, T1))
    e("ml_shl_b32 v%d, v%d, 0x2" % (PMF, T0))
    e("sl_mov_b64 s[40:41], s[24:25]")
    e("ml_mov_b32 v%d, 0x48800000" % T3)             # 2^18: the nibble unit 2^-24 times the 64 carried by P
    for g in range(2):
        for p in range(4):
            for i in range(4):
                e("ml_sub_f32 v%d, v%d, v%d" % (T1, A(g, p) + i, R + i))
                e("ml_mul_f32 v%d, v%d, v%d" % (T1, T1, T3))
                e("ml_lsa_store_dword v%d, s[40:43], unsigned v%d, noreg, #%d, wb" % (T1, POFF, 256 * g + 64 * i + 4 * p))
    e("sl_mov_b64 s[40:41], s[26:27]")
    e("ml_lsa_store_dword v%d, s[40:43], unsigned v%d, noreg, #0, wb" % (MM, PMF))
    e("sl_mov_b64 s[40:41], s[28:29]")
    e("ml_lsa_store_dword v%d, s[40:43], unsigned v%d, noreg, #0, wb" % (LL, PMF))
    return ";\n".join(L) + ";\n"


_DEC14_ASM = tl.constexpr(_dec14_asm())
_DEC14_CONS = tl.constexpr("={v120},={s47}," + ",".join(["r"] * 19))


# fmt: on


@triton.jit
def _hi32(x):
    return (x >> 32).to(tl.int32)


@triton.jit
def _lo32(x):
    return (x & 0xFFFFFFFF).to(tl.int32)


@triton.jit(do_not_specialize=["S"])
def _dec14_kernel(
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
    qk_scale,
    s_q0,
    s_q1,
    s_tab,
    S,
    W: tl.constexpr,
):
    """One decode row, split S: Triton sets up pointers and the window start, the page loop is one inline asm block (see above)."""
    seq = tl.program_id(1)
    sp = tl.program_id(2)
    qrow = tl.load(CU_Q + seq)
    if tl.load(CU_Q + seq + 1) - qrow != 1:
        return
    L4, _ = _wstart(TAGS, ROWSLOT, seq, tl.load(SEQ_LENS + seq), W)
    npg = tl.cdiv(L4, 16)
    per = tl.cdiv(npg, S)
    lo = sp * per
    hi = tl.maximum(tl.minimum(lo + per, npg), lo)
    lane = tl.arange(0, 64)
    z = lane * 0
    col = lane & 15
    pbase = (seq * (S + 1) + sp) * 16
    pg = (PG + z).to(tl.int64, bitcast=True)
    tab = (TABLE + seq.to(tl.int64) * s_tab + z).to(tl.int64, bitcast=True)
    po = (PO + pbase * 128 + z).to(tl.int64, bitcast=True)
    pm = (PM + pbase + z).to(tl.int64, bitcast=True)
    pl = (PL + pbase + z).to(tl.int64, bitcast=True)
    qp = (Q + qrow.to(tl.int64) * s_q0 + z).to(tl.int64, bitcast=True)
    qk = (z.to(tl.float32) + qk_scale * 16777216.0).to(tl.int32, bitcast=True)
    rem = z + (L4 - (npg - 1) * 16)
    x0, x1 = tl.inline_asm_elementwise(
        _DEC14_ASM,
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


# --------------------------------------------------------------------------- launchers


def cache_views(kv_cache):
    """kv_cache [blocks, 2, 16, 2, 66] int8 (one 4224 B page per block) -> (uint8 byte view, int16 view) at its address."""
    assert kv_cache.dtype == torch.int8 and kv_cache.shape[1:] == (
        2,
        PAGE,
        HKV_EXP,
        LAST_DIM,
    ), kv_cache.shape
    assert kv_cache.stride(0) == PAGE_BYTES and kv_cache.storage_offset() % 2 == 0
    nb = kv_cache.shape[0]
    c8 = torch.as_strided(
        kv_cache, (nb * PAGE_BYTES,), (1,), kv_cache.storage_offset()
    ).view(torch.uint8)
    base = torch.tensor([], dtype=torch.int16, device=kv_cache.device).set_(
        kv_cache.untyped_storage()
    )
    c16 = torch.as_strided(
        base, (nb * PAGE_BYTES // 2,), (1,), kv_cache.storage_offset() // 2
    )
    return c8, c16


class Window:
    """Per-layer int8 side buffer of the newest WIN tokens of SLOTS requests (rotated K / V, one fp32 scale per token-head)."""

    def __init__(self, device, native=False, split_meta=False):
        self.native = native
        self.native_split_meta = native and split_meta
        if native:
            self.pool = torch.zeros(
                (SLOTS * 8 * (8192 if split_meta else 8448),),
                dtype=torch.uint8,
                device=device,
            )
            self.k = self.pool.view(torch.int8)
            self.v = self.k
            self.k32 = self.pool.view(torch.int32)
            self.v32 = self.k32
            self.ks = (
                torch.zeros((SLOTS * 8 * 64,), dtype=torch.float32, device=device)
                if split_meta
                else self.pool.view(torch.float32)
            )
            self.vs = self.ks
            self.payload_bytes = self.pool.numel() + (
                self.ks.numel() * 4 if split_meta else 0
            )
        else:
            self.k = torch.zeros(
                (SLOTS * WIN * HKV_EXP * D,), dtype=torch.int8, device=device
            )
            self.v = torch.zeros_like(self.k)
            self.k32, self.v32 = self.k.view(torch.int32), self.v.view(torch.int32)
            self.ks = torch.zeros(
                (SLOTS * WIN * HKV_EXP,), dtype=torch.float32, device=device
            )
            self.vs = torch.zeros_like(self.ks)
            self.payload_bytes = (
                self.k.numel()
                + self.v.numel()
                + 4 * (self.ks.numel() + self.vs.numel())
            )


_NATIVE_WINDOW_LOGGED = False


def native_window(device):
    """E111 production factory; explicit Window(False) remains the control."""
    global _NATIVE_WINDOW_LOGGED
    win = Window(device, native=True, split_meta=True)
    win.native_layout = "token"
    win.native_write_style = "inline"
    win.native_fast_window = True
    win.native_cta_fusion = True
    win.native_skip_empty = True
    if not _NATIVE_WINDOW_LOGGED:
        _NATIVE_WINDOW_LOGGED = True
        logger.warning(
            "E111 token-contiguous native window active: same4325376B in4MiB+128KiB, inline writer, swizzled CTA cold/hot merge+inverse, quarter-CTA fallback"
        )
    return win


_ROW_SLOT_CPU: Optional[torch.Tensor] = None
_ROW_SLOT_NP = None
_LAST_ROW_N: int = 0


def shared_state(device):
    global _TAGS, _STAGE_TAGS, _ROW_SLOT, _ROW_PROMPT, _ROW_SLOT_CPU, _ROW_SLOT_NP, _LAST_ROW_N
    if _TAGS is None:
        _TAGS = torch.full((SLOTS * WIN,), -1, dtype=torch.int32, device=device)
        _STAGE_TAGS = [_TAGS] + [
            torch.full((SLOTS * WIN,), -1, dtype=torch.int32, device=device)
            for _ in range(3)
        ]
        _ROW_SLOT = torch.full((4096,), -1, dtype=torch.int32, device=device)
        _ROW_PROMPT = torch.zeros_like(_ROW_SLOT)
        _ROW_SLOT_CPU = torch.full((4096,), -1, dtype=torch.int32, pin_memory=True)
        _ROW_SLOT_NP = _ROW_SLOT_CPU.numpy()
        _LAST_ROW_N = 0
    return _TAGS, _ROW_SLOT


def layer_state(device, layer_idx: Optional[int] = None):
    shared_state(device)
    if layer_idx is None:
        return _TAGS, _ROW_SLOT
    from .pyramid_prefill import stage_of_layer

    return _STAGE_TAGS[stage_of_layer(layer_idx)], _ROW_SLOT


def set_rows(slots_cpu, reset: list, prompt_tokens_cpu=None) -> None:
    """Model runner, once per step after the batch order is final: slot of each batch row (-1 = none); tags of newly
    assigned slots are cleared (a slot's old entries belong to another request)."""
    global _LAST_ROW_N
    if _TAGS is None:
        return
    if reset:
        from . import crosslayer

        crosslayer.reset_slots(_TAGS.device, reset)
        for s in reset:
            for st in _STAGE_TAGS:
                st[s * WIN : (s + 1) * WIN].fill_(-1)
    if isinstance(slots_cpu, torch.Tensor):
        n = int(slots_cpu.shape[0])
        _ROW_SLOT_CPU[:n].copy_(slots_cpu)
    else:
        n = len(slots_cpu)
        if n:
            _ROW_SLOT_NP[:n] = slots_cpu
    copy_n = n if n >= _LAST_ROW_N else _LAST_ROW_N
    if n < _LAST_ROW_N:
        _ROW_SLOT_NP[n:_LAST_ROW_N] = -1
    if copy_n > 0:
        _ROW_SLOT[:copy_n].copy_(_ROW_SLOT_CPU[:copy_n], non_blocking=True)
    _LAST_ROW_N = n


def write(kr, vr, slot_mapping, c8, c16, win, cu, seq, v2=False):
    n = slot_mapping.shape[0]
    if n == 0:
        return
    tags, rows = layer_state(kr.device, getattr(win, "_crosslayer_index", None))
    has = cu is not None
    style = getattr(win, "native_write_style", "inline")
    token = getattr(win, "native_layout", "mma") == "token"
    split_meta = getattr(win, "native_split_meta", False)
    if split_meta and style != "inline":
        raise ValueError("E111 split-metadata window requires the inline writer")
    if getattr(win, "native", False) and style in ("separate", "joined"):
        from ._window_native import hot_writer, joined_writer

        if style == "joined" and has:
            joined_writer[(n, HKV_EXP, 2)](
                kr,
                vr,
                slot_mapping,
                cu,
                seq,
                rows,
                cu.shape[0] - 1,
                c16,
                c8,
                win.k32,
                tags,
                kr.stride(0),
                kr.stride(1),
                V2=v2,
                HAS_WIN=True,
                TOKEN=token,
                num_warps=1,
            )
        else:
            _write_kernel[(n, HKV_EXP)](
                kr,
                vr,
                slot_mapping,
                slot_mapping,
                slot_mapping,
                rows,
                0,
                c16,
                c8,
                win.k,
                win.v,
                win.ks,
                win.vs,
                tags,
                kr.stride(0),
                kr.stride(1),
                PAGE_BYTES // 2,
                PAGE_BYTES,
                HAS_WIN=False,
                W=WIN,
                V2=v2,
                num_warps=1,
            )
            if has:
                hot_writer[(n, HKV_EXP)](
                    kr,
                    vr,
                    slot_mapping,
                    cu,
                    seq,
                    rows,
                    cu.shape[0] - 1,
                    win.k32,
                    tags,
                    kr.stride(0),
                    kr.stride(1),
                    HAS_WIN=True,
                    TOKEN=token,
                    num_warps=1,
                )
        return
    _write_kernel[(n, HKV_EXP)](
        kr,
        vr,
        slot_mapping,
        cu if has else slot_mapping,
        seq if has else slot_mapping,
        rows,
        (cu.shape[0] - 1) if has else 0,
        c16,
        c8,
        win.k,
        win.v,
        win.ks,
        win.vs,
        tags,
        kr.stride(0),
        kr.stride(1),
        PAGE_BYTES // 2,
        PAGE_BYTES,
        HAS_WIN=has,
        W=WIN,
        V2=v2,
        NATIVE_WIN=getattr(win, "native", False),
        TOKEN_WIN=token,
        SPLIT_META_WIN=split_meta,
        num_warps=1,
    )


def int4_splits(n_decode: int) -> int:
    """KV splits per decode row (a function of the row count only: graph capture). One program per row and split, and 512 is the
    residency of the card at <= 128 registers: S 8 at 64 rows 456 us, S 9 719 us (E040 attempt 24), so rows * S stays <= 512.
    """
    for lim, s in ((32, 16), (64, 8), (128, 4), (256, 2)):
        if n_decode <= lim:
            return s
    return 1


def run_decode4(
    qr, c8, c16, win, outr, cu, seq, table, scale, n_decode, final=None, v2=False
):
    from . import attention as A

    li = getattr(win, "_crosslayer_index", None)
    if final is not None and li is not None and li not in (6, 28):
        A._once(
            "e377_mild_sparse", "E377 mild sparse decode (denom=4, full_layers=(6, 28))"
        )
        from .crosslayer import run_if_active

        if run_if_active(
            qr, c8, c16, win, outr, cu, seq, table, scale, n_decode, final, v2
        ):
            return
    A._once("e335_full_history_decode", "E335 full-history INT4 KV decode active")
    nseq = seq.shape[0]
    S = int4_splits(n_decode)
    hq = qr.shape[1]
    po = torch.empty((nseq * (S + 1) * hq, D), dtype=torch.float32, device=qr.device)
    pm = torch.empty((nseq * (S + 1) * hq,), dtype=torch.float32, device=qr.device)
    pl = torch.empty_like(pm)
    tags, rows = layer_state(qr.device, li)
    if v2:
        from .int4_kv_v2 import _dec15_kernel

        dk = _dec15_kernel
    else:
        dk = _dec14_kernel
    dk[(1, nseq, S)](
        qr,
        c8,
        table,
        seq,
        cu,
        rows,
        tags,
        po,
        pm,
        pl,
        scale * _LOG2E,
        qr.stride(0),
        qr.stride(1),
        table.stride(0),
        S,
        W=WIN,
        num_warps=1,
        num_stages=1,
    )
    if not WIN_ON:  # P0 ablation switch only
        pm.view(nseq, S + 1, hq)[:, S].fill_(float("-inf"))
        pl.view(nseq, S + 1, hq)[:, S].zero_()
        po.view(nseq, S + 1, hq, D)[:, S].zero_()
        A._reduce_kernel[(nseq,)](
            po,
            pm,
            pl,
            outr,
            cu,
            outr.stride(0),
            outr.stride(1),
            S + 1,
            SP=triton.next_power_of_2(S + 1),
            HQ=hq,
            D=D,
            num_warps=4,
        )
        return
    if (
        getattr(win, "native", False)
        and getattr(win, "native_fast_window", True)
        and hq == 16
    ):
        from ._window_native import native_window_partial

        native_window_partial[(nseq,)](
            qr,
            win.k32,
            seq,
            cu,
            rows,
            tags,
            po,
            pm,
            pl,
            scale * _LOG2E,
            qr.stride(0),
            qr.stride(1),
            S=S,
            TOKEN=getattr(win, "native_layout", "mma") == "token",
            SPLIT_META=getattr(win, "native_split_meta", False),
            WMETA=win.ks,
            SKIP_EMPTY=getattr(win, "native_skip_empty", False),
            num_warps=4,
            num_stages=1,
        )
    else:
        _win4_kernel[(HKV_EXP, nseq)](
            qr,
            seq,
            cu,
            rows,
            tags,
            win.k32,
            win.v32,
            win.ks,
            win.vs,
            po,
            pm,
            pl,
            scale * _LOG2E,
            qr.stride(0),
            qr.stride(1),
            S,
            HQ=hq,
            D=D,
            QPK=QPK,
            W=WIN,
            NATIVE_WIN=getattr(win, "native", False),
            TOKEN_WIN=getattr(win, "native_layout", "mma") == "token",
            SPLIT_META_WIN=getattr(win, "native_split_meta", False),
            num_warps=WIN_WARPS,
            num_stages=1,
        )
    if final is not None:  # E043: reduce + inverse rotation + bf16 store in one launch
        had, sign = _had_pm(qr.device)
        reduce_inverse(po, pm, pl, final, cu, had, sign, S + 1, nseq, hq)
        return
    A._reduce_kernel[(nseq,)](
        po,
        pm,
        pl,
        outr,
        cu,
        outr.stride(0),
        outr.stride(1),
        S + 1,
        SP=triton.next_power_of_2(S + 1),
        HQ=hq,
        D=D,
        num_warps=4,
    )


def run_prefill4(
    qr,
    kr,
    vr,
    c8,
    c16,
    outr,
    cu,
    seq,
    table,
    scale,
    plan,
    max_q,
    v2=False,
    layer=None,
    save_lse=False,
):
    from . import attention as A

    tail_only = layer == 41 and plan.last_logit_only
    if tail_only:
        outr.zero_()
        A._once("e414_final_attention", "E414 last-layer prefill attention tail active")
    kw, vw = plan.kw, plan.vw
    if not getattr(plan, "cleared_partial_pages", False):
        _clear_partial_page[(plan.n_p, HKV_EXP)](
            kw, vw, seq, plan.pidx, plan.wso, kw.stride(0), D=D, num_warps=4
        )
        plan.cleared_partial_pages = True
        A._once("e458_padding", "E458 partial workspace pages initialized")
    run_ws4(c16, c8, table, seq, plan, kw, vw, v2)
    sources = getattr(plan, "fresh_sources", None)
    if (
        sources is not None
        and sources[0].data_ptr() == kr.data_ptr()
        and sources[1].data_ptr() == vr.data_ptr()
    ):
        A._once("e458_direct", "E458 direct fresh BF16 KV consumed")
    else:
        _ws_fresh_kernel[(plan.n_p, triton.cdiv(max_q, 16))](
            kr,
            vr,
            cu,
            seq,
            plan.pidx,
            plan.wso,
            kw,
            vw,
            kr.stride(0),
            kr.stride(1),
            kw.stride(0),
            HKV=HKV_EXP,
            D=D,
            num_warps=4,
        )
    plan.fresh_sources = None
    pidx, cb, wso, n_p, total = (
        plan.pidx,
        plan.cb,
        plan.wso,
        plan.n_p,
        plan.total_blocks,
    )
    if (plan.pair_shapes or plan.causal_shapes) and layer is not None:
        from .pair_prefill import dense_subset, launch

        mask = launch(
            qr,
            outr,
            plan,
            layer,
            scale * _LOG2E,
            tail_only=tail_only,
            save_lse=save_lse,
        )
        if mask:
            subset = dense_subset(plan, mask)
            if subset is None:
                return
            pidx, cb, wso, n_p, total = subset
    hq = qr.shape[1]
    A._prefill_kernel[(n_p if tail_only else total, HKV_EXP)](
        qr,
        outr,
        cu,
        seq,
        pidx,
        cb,
        wso,
        kw,
        vw,
        scale * _LOG2E,
        qr.stride(0),
        qr.stride(1),
        outr.stride(0),
        outr.stride(1),
        kw.stride(0),
        n_p,
        total,
        QPK=hq // HKV_EXP,
        BLOCK_Q=A._PF_BLOCK_Q,
        T=plan.prefill_t,
        D=D,
        TAIL_ONLY=tail_only,
        num_warps=A._PF_WARPS,
        num_stages=1,
    )
    A._once(f"e380_t{plan.prefill_t}", f"E380 prefill T={plan.prefill_t} active")


def attend(
    qr, kr, vr, c8, c16, win, outr, cu, seq, table, scale, max_q, final=None, v2=False
):
    """rotated q [n, HQ, D] -> rotated output [n, HQ, D] (fp32)"""
    from . import attention as A

    if max_q <= 1:
        A._once(
            "e040dec",
            "E040 int4 KV: decode path active (rows=%d, window slots in use=%d)",
            seq.shape[0],
            (
                int((_ROW_SLOT[: seq.shape[0]] >= 0).sum())
                if not torch.cuda.is_current_stream_capturing()
                else -1
            ),
        )
        run_decode4(
            qr, c8, c16, win, outr, cu, seq, table, scale, seq.shape[0], final, v2
        )
        return
    A._once("e040pf", "E040 int4 KV: prefill path active")
    plan = A._current_plan
    if plan is None or plan.cu is not cu:
        raise RuntimeError("BI-V150 int4 KV: no step plan for a prefill batch")
    if plan.n_decode:
        run_decode4(
            qr, c8, c16, win, outr, cu, seq, table, scale, plan.n_decode, None, v2
        )
    if plan.n_p:
        li = getattr(win, "_crosslayer_index", None)
        from . import pyramid_prefill as PP

        cap = PP.get_active_capture()
        need_score = cap is not None and (
            li == cap.target_layer or li in cap.vote_layers
        )
        run_prefill4(
            qr,
            kr,
            vr,
            c8,
            c16,
            outr,
            cu,
            seq,
            table,
            scale,
            plan,
            max_q,
            v2,
            layer=li,
            save_lse=need_score,
        )
        if need_score:
            PP.capture_and_select(
                cap, qr, kr, scale, plan=plan, commit=(li == cap.target_layer), layer=li
            )


# --------------------------------------------------------------------------- vLLM wiring


# --------------------------------------------------------------------------- reference (torch) and self-check


def _e5m3_up_ref(s):
    b = s.to(torch.float16).view(torch.int16).to(torch.int32)
    return ((b + 127) >> 7).clamp(1, 247)


def _e5m3_dec_ref(b):
    return (b.to(torch.int32) << 7).to(torch.int16).view(torch.float16).float()


def quant_k_ref(x):
    """rotated fp32 K [..., D] -> dequantised values as the write kernel stores them (asym g64, integer zero point)."""
    xg = x.reshape(*x.shape[:-1], 2, 64)
    lo00 = xg.amin(-1, keepdim=True).clamp(max=0.0)
    hi00 = xg.amax(-1, keepdim=True).clamp(min=0.0)
    best, berr = None, None
    for k in range(7):
        r = 1.0 - 0.05 * k
        hf = (hi00 - lo00) * 0.5 * r
        lo = ((hi00 + lo00) * 0.5 - hf).clamp(max=0.0)
        s = _e5m3_dec_ref(_e5m3_up_ref((2.0 * hf / 15.0).clamp_min(1.220703125e-4)))
        z = torch.floor(-lo / s + 0.5).clamp(0, 15)
        y = (torch.floor(xg / s + 0.5).add(z).clamp(0, 15) - z) * s
        e = (y - xg).pow(2).sum(-1, keepdim=True)
        if best is None:
            best, berr = y, e
        else:
            m = e < berr
            best, berr = torch.where(m, y, best), torch.where(m, e, berr)
    return best.reshape(x.shape)


def quant_v_ref(x):
    a = x.abs().amax(-1, keepdim=True)
    best, berr = None, None
    for k in range(7):
        r = 1.0 - 0.05 * k
        s = _e5m3_dec_ref(_e5m3_up_ref((a * r / 7.0).clamp_min(1.220703125e-4)))
        y = torch.floor(x / s + 0.5).clamp(-8, 7) * s
        e = (y - x).pow(2).sum(-1, keepdim=True)
        if best is None:
            best, berr = y, e
        else:
            m = e < berr
            best, berr = torch.where(m, y, best), torch.where(m, e, berr)
    return best


def dequant_pages(c8):
    """uint8 page bytes [nb * 4224] -> K, V [nb, 16, HKV, D] fp32 in rotated space (natural dim order)."""
    pg = c8.view(-1, PAGE_BYTES).to(torch.int32)
    nb = pg.shape[0]
    w = pg[:, 0:4096:2] | (pg[:, 1:4096:2] << 8)
    hh, tt, ee = torch.meshgrid(
        torch.arange(HKV_EXP), torch.arange(PAGE), torch.arange(32), indexing="ij"
    )
    c = ee & 15
    gg = ee >> 4
    ik = (
        512 * hh
        + 256 * gg
        + 128 * (tt >> 3)
        + 2 * (c + 16 * ((tt >> 1) & 3))
        + (tt & 1)
    )
    kk = (
        ((tt >> 2) & 1)
        | ((tt & 1) << 1)
        | (((tt >> 1) & 1) << 2)
        | (((tt >> 3) & 1) << 3)
    )
    iv = (
        1024
        + 512 * hh
        + 256 * gg
        + 128 * (c >> 3)
        + 2 * (kk + 16 * ((c >> 1) & 3))
        + (c & 1)
    )
    sh = 4 * torch.arange(4)

    def nib(x):  # [..., 32] halfwords -> [..., 128] codes, dim 4e + p
        return ((x[..., None] >> sh) & 15).flatten(-2).float()

    kc, vc = nib(w[:, ik.flatten()].view(nb, HKV_EXP, PAGE, 32)), nib(
        w[:, iv.flatten()].view(nb, HKV_EXP, PAGE, 32)
    )
    rec = pg[:, 4096:].view(nb, HKV_EXP, PAGE, 4)
    ks = _e5m3_dec_ref(rec[..., :2])
    kz = rec[..., 2]
    vs = _e5m3_dec_ref(rec[..., 3])
    zz = torch.stack([kz & 15, kz >> 4], -1).float()
    k = ((kc.view(nb, HKV_EXP, PAGE, 2, 64) - zz[..., None]) * ks[..., None]).view(
        nb, HKV_EXP, PAGE, D
    )
    v = (vc - 8.0) * vs[..., None]
    return k.transpose(1, 2), v.transpose(1, 2)


def _fill_seqs(lens, slots, device, gen, kv_cache, c8, c16, win):
    """Write every token of each sequence through the write kernel as one chunk per sequence (the newest WIN tokens of rows
    with a slot land in the window). Returns rotated fp32 K / V per sequence and the block table.
    """
    pages = [-(-n // PAGE) for n in lens]
    nb = kv_cache.shape[0]
    perm = torch.randperm(nb - 1, generator=gen)[: sum(pages)] + 1
    table = torch.zeros((len(lens), max(max(pages), 1)), dtype=torch.int32)
    ks, vs, sm = [], [], []
    o = 0
    for i, n in enumerate(lens):
        table[i, : pages[i]] = perm[o : o + pages[i]]
        o += pages[i]
        k = torch.randn((n, HKV_EXP, D), generator=gen) * 2
        k[:, :, 5] += 9.0  # one large one-signed channel (pre-rotation habit of K)
        ks.append(k)
        vs.append(torch.randn((n, HKV_EXP, D), generator=gen))
        pos = torch.arange(n)
        sm.append(table[i, pos // PAGE].long() * PAGE + pos % PAGE)
    kr = torch.cat(ks).to(device)
    vr = torch.cat(vs).to(device)
    cu = torch.tensor([0] + lens).cumsum(0).to(torch.int32).to(device)
    seq = torch.tensor(lens, dtype=torch.int32, device=device)
    set_rows(torch.tensor(slots, dtype=torch.int32), [s for s in slots if s >= 0])
    write(kr, vr, torch.cat(sm).to(device), c8, c16, win, cu, seq)
    return ks, vs, table.to(device)


def _ref_attn(q, k, v, scale):
    """q [HQ, D], k / v [n, HKV, D] fp32 -> [HQ, D]"""
    kk = k.repeat_interleave(QPK, 1)
    vv = v.repeat_interleave(QPK, 1)
    sc = torch.einsum("hd,nhd->hn", q, kk) * scale
    return torch.einsum("hn,nhd->hd", sc.softmax(-1), vv)


def _win_ref(x):
    s = (x.abs().amax(-1, keepdim=True) / 127.0).clamp_min(1e-8)
    return torch.floor(x / s + 0.5).clamp(-127, 127) * s


def self_check(device) -> dict:
    """Errors of the int4 path vs torch references (write codes, rotation, decode with / without window, prefill)."""
    from types import SimpleNamespace

    from . import attention as A

    res = {}
    gen = torch.Generator().manual_seed(0)
    x = torch.randn((5, 3, D), generator=gen).to(device=device, dtype=torch.bfloat16)
    y = rotate(x, torch.empty((5, 3, D), dtype=torch.float32, device=device))
    # references run on the CPU: under flag_gems.enable() aten matmuls with K < 16 do not compile on this card
    y, yi = y.cpu(), rotate(y, torch.empty_like(y), inv=True).cpu()
    res["rot"] = (
        (y - x.float().cpu() @ rot_matrix("cpu")).abs().max() / y.abs().max()
    ).item()
    res["rot_inv"] = (
        (yi - x.float().cpu()).abs().max() / x.float().abs().max().cpu()
    ).item()
    kv = torch.zeros((700, 2, PAGE, HKV_EXP, LAST_DIM), dtype=torch.int8, device=device)
    c8, c16 = cache_views(kv)
    win = Window(device)
    tags, _ = shared_state(device)
    lens, slots = [1, 17, 130, 300, 2100, 40], [0, -1, 1, 2, 3, 4]
    ks, vs, table = _fill_seqs(lens, slots, device, gen, kv, c8, c16, win)
    kd, vd = dequant_pages(c8.cpu())
    tab = table.cpu()
    bad = tot = 0
    for i, n in enumerate(lens):
        pos = torch.arange(n)
        b = tab[i, pos // PAGE].long()
        for got, want in (
            (kd[b, pos % PAGE], quant_k_ref(ks[i])),
            (vd[b, pos % PAGE], quant_v_ref(vs[i])),
        ):
            bad += (
                ((got - want).abs() > 1e-3 * want.abs().amax().clamp_min(1e-6))
                .sum()
                .item()
            )
            tot += got.numel()
    res["write_mismatch"] = bad / tot
    tc = tags.cpu()
    t_ok = all(
        int(tc[s * WIN + p % WIN]) == p
        for i, s in enumerate(slots)
        if s >= 0
        for p in range(max(0, lens[i] - WIN), lens[i])
    )
    res["window_tags"] = 0.0 if t_ok else 1.0
    set_rows(
        torch.tensor(slots, dtype=torch.int32), [3]
    )  # row 4: window cleared (a prefix-hit-like row)
    qr = (torch.randn((len(lens), QPK * HKV_EXP, D), generator=gen) * 0.3).to(
        device=device, dtype=torch.bfloat16
    )
    cu = torch.arange(len(lens) + 1, dtype=torch.int32, device=device)
    seq = torch.tensor(lens, dtype=torch.int32, device=device)
    out = torch.zeros((len(lens), QPK * HKV_EXP, D), dtype=torch.float32, device=device)
    scale = D**-0.5
    run_decode4(qr, c8, c16, win, out, cu, seq, table, scale, len(lens))
    torch.cuda.synchronize(device)
    out, qc = out.cpu(), qr.float().cpu()
    err = err_nowin = 0.0
    for i, n in enumerate(lens):
        pos = torch.arange(n)
        b = tab[i, pos // PAGE].long()
        k4, v4 = kd[b, pos % PAGE], vd[b, pos % PAGE]
        k, v = k4.clone(), v4.clone()
        if slots[i] >= 0 and i != 4:
            w0 = max(0, n - WIN)
            k[w0:] = _win_ref(ks[i][w0:])
            v[w0:] = _win_ref(vs[i][w0:])
        ref = _ref_attn(qc[i], k, v, scale)
        e = ((out[i] - ref).abs().max() / ref.abs().max()).item()
        err = max(err, e)
        if slots[i] >= 0 and i != 4:
            err_nowin = max(
                err_nowin,
                (
                    (out[i] - _ref_attn(qc[i], k4, v4, scale)).abs().max()
                    / ref.abs().max()
                ).item(),
            )
    res["decode"] = err
    res["decode_vs_no_window_ref"] = (
        err_nowin  # positive control: must be clearly larger
    )
    res["prefill"] = _check_prefill(device, gen, A, SimpleNamespace)
    return res


def _check_prefill(device, gen, A, NS):
    """A mixed step: two prefill chunks over earlier context (one with context 0) plus one decode row."""
    kv = torch.zeros((400, 2, PAGE, HKV_EXP, LAST_DIM), dtype=torch.int8, device=device)
    c8, c16 = cache_views(kv)
    win = Window(device)
    ctx, qlen = [300, 0, 500], [77, 40, 1]
    lens = [c + q for c, q in zip(ctx, qlen)]
    slots = [0, -1, 1]
    ks, vs, table = _fill_seqs(
        lens, slots, device, gen, kv, c8, c16, win
    )  # every token in the pages (the chunk too)
    hq = QPK * HKV_EXP
    kr = torch.cat([k[c:] for k, c in zip(ks, ctx)]).to(device)
    vr = torch.cat([v[c:] for v, c in zip(vs, ctx)]).to(device)
    qr = (torch.randn((sum(qlen), hq, D), generator=gen) * 0.3).to(
        device=device, dtype=torch.bfloat16
    )
    cu_cpu = torch.tensor([0] + qlen).cumsum(0).to(torch.int32)
    cu = cu_cpu.to(device)
    seq = torch.tensor(lens, dtype=torch.int32, device=device)
    A.plan_step(
        NS(
            max_query_len=max(qlen),
            seq_lens_cpu_upper_bound=seq.cpu(),
            query_start_loc_cpu=cu_cpu,
            num_reqs=len(lens),
            query_start_loc=cu,
        ),
        HKV_EXP,
        D,
        torch.bfloat16,
        device,
        False,
    )
    out = torch.zeros((sum(qlen), hq, D), dtype=torch.float32, device=device)
    scale = D**-0.5
    try:
        attend(qr, kr, vr, c8, c16, win, out, cu, seq, table, scale, max(qlen))
    finally:
        A._current_plan = None
    torch.cuda.synchronize(device)
    kd, vd = dequant_pages(c8.cpu())
    tab, out, qc = table.cpu(), out.cpu(), qr.float().cpu()
    err = 0.0
    for i, n in enumerate(lens):
        pos = torch.arange(n)
        b = tab[i, pos // PAGE].long()
        k, v = kd[b, pos % PAGE].clone(), vd[b, pos % PAGE].clone()
        if qlen[i] > 1:  # the chunk attends to itself in bf16
            k[ctx[i] :] = ks[i][ctx[i] :].to(torch.bfloat16).float()
            v[ctx[i] :] = vs[i][ctx[i] :].to(torch.bfloat16).float()
        elif slots[i] >= 0:
            w0 = max(0, n - WIN)
            k[w0:] = _win_ref(ks[i][w0:])
            v[w0:] = _win_ref(vs[i][w0:])
        for r in range(qlen[i]):
            qp = ctx[i] + r
            ref = _ref_attn(qc[cu_cpu[i] + r], k[: qp + 1], v[: qp + 1], scale)
            err = max(
                err, ((out[cu_cpu[i] + r] - ref).abs().max() / ref.abs().max()).item()
            )
    return err


def bind_sparse_layer(win, layer):
    from .crosslayer import bind_layer

    bind_layer(win, layer)
