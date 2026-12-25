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
import triton.experimental.tle as tle
import triton.language as tl

logger = logging.getLogger(__name__)
_DEVICE_PROPS_CACHE = {}
_P_DNS = "N,G,CI_G,C1,H,W,HP,WP,PT,PL,OC_G,OC_PAD,TAPS,in_ns,in_cs,in_hs".split(",")
_A_DNS = "N,G,CI_G,C1,OC_G,OC_PAD,HP,WP,OH,OW,KH,KW,DH,DW,tot_p,S0,S1".split(",")
_U_DNS = "N,G,OC_G,OC_PAD,HP,WP,OH,OW,DH,Y_FS,Y_RS".split(",")


def _get_core_counts(device):
    idx = device.index if device.index is not None else torch.npu.current_device()
    cached = _DEVICE_PROPS_CACHE.get(idx)
    if cached is None:
        props = triton.runtime.driver.active.utils.get_device_properties(idx)
        cached = (int(props["num_aicore"]), int(props["num_vectorcore"]))
        _DEVICE_PROPS_CACHE[idx] = cached
    return cached


def _norm_tuple(val, ndim):
    return (val,) * ndim if isinstance(val, int) else tuple(int(v) for v in val)


# Kernel 1: Unified Dynamic TLE Pack (NC1HWC0 X+W & W@X weight-only).
# PACK_MODE: 0=NHWC no-pad, 1=NHWC small-W (WP<=32), 2=NHWC TLE pad, 3=W@X W-only.
@triton.jit(do_not_specialize=_P_DNS)
def _conv_mode_pack_tle(
    X_ptr,
    XP_ptr,
    W_ptr,
    WT_ptr,
    WT2_ptr,
    N,
    G,
    CI_G,
    C1,
    H,
    W,
    HP,
    WP,
    PT,
    PL,
    OC_G,
    OC_PAD,
    TAPS,
    in_ns,
    in_cs,
    in_hs,
    PACK_MODE: tl.constexpr,
    HORZ_K5: tl.constexpr,
    C0: tl.constexpr,
    PACK_BP: tl.constexpr,
    R_STEP: tl.constexpr,
    W_BT: tl.constexpr,
    W_BOC: tl.constexpr,
    W_CI_CHUNK: tl.constexpr,
    BOC_TAIL: tl.constexpr,
):
    pid, nprog = tl.program_id(0), tl.num_programs(0)
    o: tl.constexpr = (1, 0)
    b01: tl.constexpr = (0, 1)
    z0: tl.constexpr = (0, 0)
    w_dt = WT_ptr.dtype.element_ty

    if PACK_MODE == 3:
        if HORZ_K5:
            b8: tl.constexpr = (C0, 8)
            d8: tl.constexpr = (8, C0)
            s5 = (5, C0)
            for oc in range(pid, 16, nprog):
                w_oc = W_ptr + oc.to(tl.int64) * (CI_G * 25)
                for kh in range(0, 5):
                    if oc < OC_G:
                        bp = tl.make_block_ptr(
                            w_oc + kh * 5, (CI_G, 5), (25, 1), z0, b8, o
                        )
                        v = tl.load(bp, boundary_check=b01, padding_option="zero")
                        wv = tl.trans(v)
                    else:
                        wv = tl.full([8, C0], 0, dtype=w_dt)
                    if kh < 4:
                        dp = WT_ptr + (kh * 16 + oc).to(tl.int64) * C0
                        db = tl.make_block_ptr(dp, s5, (64 * C0, 1), z0, d8, o)
                        tl.store(db, wv, boundary_check=(0,))
                    else:
                        dp = WT2_ptr + oc.to(tl.int64) * C0
                        db = tl.make_block_ptr(dp, s5, (BOC_TAIL * C0, 1), z0, d8, o)
                        tl.store(db, wv, boundary_check=(0,))
        else:
            bt: tl.constexpr = (C0, W_BT)
            dt: tl.constexpr = (W_BT, C0)
            for oc in range(pid, OC_PAD, nprog):
                if oc < OC_G:
                    p = W_ptr + oc.to(tl.int64) * (CI_G * TAPS)
                    bp = tl.make_block_ptr(p, (CI_G, TAPS), (TAPS, 1), z0, bt, o)
                    v = tl.load(bp, boundary_check=b01, padding_option="zero")
                    wv = tl.trans(v)
                else:
                    wv = tl.full([W_BT, C0], 0, dtype=w_dt)
                dp = WT_ptr + oc.to(tl.int64) * C0
                db = tl.make_block_ptr(dp, (TAPS, C0), (OC_PAD * C0, 1), z0, dt, o)
                tl.store(db, wv, boundary_check=(0,))
    else:
        n_wci = tl.cdiv(C0, W_CI_CHUNK)
        if HORZ_K5:
            w_tasks = n_wci
        else:
            n_wt, n_woc = tl.cdiv(TAPS, W_BT), tl.cdiv(OC_PAD, W_BOC)
            w_tasks = G * C1 * n_wci * n_woc * n_wt

        x_dt = XP_ptr.dtype.element_ty
        flat_ar = tl.arange(0, PACK_BP * C0)
        c0_ar, bp_ar = tl.arange(0, C0), tl.arange(0, PACK_BP)
        if PACK_MODE == 0:
            plane = H * W
            n_pb = tl.cdiv(plane, PACK_BP)
            x_tasks = N * G * C1 * n_pb
        elif PACK_MODE == 1:
            n_hb = tl.cdiv(H, R_STEP)
            x_tasks = N * G * C1 * n_hb
        else:
            n_wb, n_hb = tl.cdiv(W, PACK_BP), tl.cdiv(H, R_STEP)
            x_tasks = N * G * C1 * n_hb * n_wb

        total = x_tasks + w_tasks
        if PACK_MODE == 2:
            z32 = tl.full([32 * C0], 0, dtype=x_dt)
            ub = tle.dsa.alloc([32 * C0], dtype=x_dt, mem_addr_space=tle.dsa.ascend.UB)
            zero_buf = tle.dsa.to_buffer(z32, bind_buffer=ub)
            ar32 = tl.arange(0, 32 * C0)
            z_e, ar_e = tl.full([4 * C0], 0, dtype=x_dt), tl.arange(0, 4 * C0)
            PR = WP - W - PL
        elif PACK_MODE == 1:
            z1d = tl.full([PACK_BP * C0], 0, dtype=x_dt)
            iw_r = bp_ar - PL
            w_ok = (iw_r >= 0) & (iw_r < W)
            row_e = WP * C0

        b_xp: tl.constexpr = (C0, PACK_BP)
        b_dx: tl.constexpr = (PACK_BP, C0)
        for task in range(pid, total, nprog):
            if task < x_tasks:
                if PACK_MODE == 0:
                    pb, rem = task % n_pb, task // n_pb
                    c1, rem = rem % C1, rem // C1
                    g, n = rem % G, rem // G
                    p0 = pb * PACK_BP
                    x_ng = X_ptr + n.to(tl.int64) * in_ns + (g * CI_G) * in_cs
                    bp = tl.make_block_ptr(
                        x_ng, (CI_G, plane), (in_cs, 1), (c1 * C0, p0), b_xp, o
                    )
                    v = tl.load(bp, boundary_check=b01, padding_option="zero")
                    vt = tl.reshape(tl.trans(v), (PACK_BP * C0,))
                    ngc = (n.to(tl.int64) * G + g) * C1 + c1
                    xp = XP_ptr + (ngc * plane + p0) * C0
                    if p0 + PACK_BP <= plane:
                        tl.store(xp + flat_ar, vt)
                    else:
                        tl.store(xp + flat_ar, vt, mask=flat_ar < (plane - p0) * C0)
                elif PACK_MODE == 1:
                    hb, rem = task % n_hb, task // n_hb
                    c1, rem = rem % C1, rem // C1
                    g, n = rem % G, rem // G
                    ih0, ih1 = hb * R_STEP, tl.minimum((hb + 1) * R_STEP, H)
                    x_ng = X_ptr + n.to(tl.int64) * in_ns + (g * CI_G) * in_cs
                    ngc = (n.to(tl.int64) * G + g) * C1 + c1
                    xp_ngc = XP_ptr + ngc * HP * WP * C0
                    ci_l = c1 * C0 + c0_ar
                    msk = (ci_l < CI_G)[:, None] & w_ok[None, :]
                    c_off = ci_l[:, None].to(tl.int64) * in_cs + iw_r[None, :]
                    for ih in range(ih0, ih1):
                        val = tl.load(
                            x_ng + ih.to(tl.int64) * in_hs + c_off, mask=msk, other=0.0
                        )
                        xr = xp_ngc + (ih + PT).to(tl.int64) * WP * C0
                        vt = tl.reshape(tl.trans(val), (PACK_BP * C0,))
                        tl.store(xr + flat_ar, vt, mask=flat_ar < row_e)
                    if hb == 0:
                        for side in tl.static_range(2):
                            r0, r1 = (0, PT) if side == 0 else (PT + H, HP)
                            for hp in range(r0, r1):
                                xr = xp_ngc + hp.to(tl.int64) * WP * C0
                                tl.store(xr + flat_ar, z1d, mask=flat_ar < row_e)
                else:
                    wb, rem = task % n_wb, task // n_wb
                    hb, rem = rem % n_hb, rem // n_hb
                    c1, rem = rem % C1, rem // C1
                    g, n = rem % G, rem // G
                    w0, ih0 = wb * PACK_BP, hb * R_STEP
                    ih1 = tl.minimum(ih0 + R_STEP, H)
                    x_ng = X_ptr + n.to(tl.int64) * in_ns + (g * CI_G) * in_cs
                    ngc = (n.to(tl.int64) * G + g) * C1 + c1
                    xp_ngc = XP_ptr + ngc * HP * WP * C0
                    for ih in range(ih0, ih1):
                        xh = x_ng + ih.to(tl.int64) * in_hs
                        bp = tl.make_block_ptr(
                            xh, (CI_G, W), (in_cs, 1), (c1 * C0, w0), b_xp, o
                        )
                        v = tl.load(bp, boundary_check=b01, padding_option="zero")
                        xr = xp_ngc + (ih + PT).to(tl.int64) * WP * C0
                        db = tl.make_block_ptr(
                            xr + PL * C0, (W, C0), (C0, 1), (w0, 0), b_dx, o
                        )
                        tl.store(db, tl.trans(v), boundary_check=(0,))
                        if (wb == 0) & (PL > 0):
                            po = 0
                            while po < PL:
                                m = ar_e < (PL - po) * C0
                                tl.store(xr + po * C0 + ar_e, z_e, mask=m)
                                po += 4
                        if (wb == n_wb - 1) & (PR > 0):
                            po = 0
                            while po < PR:
                                m = ar_e < (PR - po) * C0
                                tl.store(xr + (PL + W + po) * C0 + ar_e, z_e, mask=m)
                                po += 4
                    if (hb == 0) & (wb == 0):
                        for side in tl.static_range(2):
                            r0, r1 = (0, PT) if side == 0 else (PT + H, HP)
                            for hp in range(r0, r1):
                                xr, zp = xp_ngc + hp.to(tl.int64) * WP * C0, 0
                                while zp < WP:
                                    dst = xr + zp * C0 + ar32
                                    if zp + 32 <= WP:
                                        tle.dsa.copy(zero_buf, dst, [32 * C0])
                                    else:
                                        tl.store(dst, z32, mask=ar32 < (WP - zp) * C0)
                                    zp += 32
            else:
                if HORZ_K5:
                    b16: tl.constexpr = (16, 8)
                    d64: tl.constexpr = (8, 64)
                    d16: tl.constexpr = (8, 16)
                    d32: tl.constexpr = (8, 32)
                    ci0 = (task - x_tasks) * W_CI_CHUNK
                    for ci in range(ci0, ci0 + W_CI_CHUNK):
                        if ci < CI_G:
                            bw = W_ptr + ci.to(tl.int64) * 25
                            ws, wst = (OC_G, 5), (CI_G * 25, 1)
                            b = tl.make_block_ptr(bw, ws, wst, z0, b16, o)
                            v = tl.load(b, boundary_check=b01, padding_option="zero")
                            w0 = tl.trans(v)
                            b = tl.make_block_ptr(bw + 5, ws, wst, z0, b16, o)
                            v = tl.load(b, boundary_check=b01, padding_option="zero")
                            w1 = tl.trans(v)
                            b = tl.make_block_ptr(bw + 10, ws, wst, z0, b16, o)
                            v = tl.load(b, boundary_check=b01, padding_option="zero")
                            w2 = tl.trans(v)
                            b = tl.make_block_ptr(bw + 15, ws, wst, z0, b16, o)
                            v = tl.load(b, boundary_check=b01, padding_option="zero")
                            w3 = tl.trans(v)
                            b = tl.make_block_ptr(bw + 20, ws, wst, z0, b16, o)
                            v = tl.load(b, boundary_check=b01, padding_option="zero")
                            w4 = tl.trans(v)
                            j = tl.join(tl.join(w0, w2), tl.join(w1, w3))
                            wm64 = tl.reshape(j, (8, 64))
                        else:
                            wm64 = tl.full([8, 64], 0, dtype=w_dt)
                            w4 = tl.full([8, 16], 0, dtype=w_dt)
                        dp = WT_ptr + ci.to(tl.int64) * 64
                        db = tl.make_block_ptr(dp, (5, 64), (C0 * 64, 1), z0, d64, o)
                        tl.store(db, wm64, boundary_check=(0,))
                        if BOC_TAIL == 16:
                            p2 = WT2_ptr + ci.to(tl.int64) * 16
                            db2 = tl.make_block_ptr(
                                p2, (5, 16), (C0 * 16, 1), z0, d16, o
                            )
                            tl.store(db2, w4, boundary_check=(0,))
                        else:
                            z16 = tl.full([8, 16], 0, dtype=w_dt)
                            w4z = tl.reshape(tl.join(w4, z16), (8, 32))
                            p2 = WT2_ptr + ci.to(tl.int64) * 32
                            db2 = tl.make_block_ptr(
                                p2, (5, 32), (C0 * 32, 1), z0, d32, o
                            )
                            tl.store(db2, w4z, boundary_check=(0,))
                else:
                    rem = task - x_tasks
                    tb, rem = rem % n_wt, rem // n_wt
                    ocb, rem = rem % n_woc, rem // n_woc
                    cib, rem = rem % n_wci, rem // n_wci
                    c1, g = rem % C1, rem // C1
                    t0, oc0, ci0 = tb * W_BT, ocb * W_BOC, cib * W_CI_CHUNK
                    bw_s: tl.constexpr = (W_BOC, W_BT)
                    dw_s: tl.constexpr = (W_BT, W_BOC)
                    for ci_b in range(ci0, ci0 + W_CI_CHUNK):
                        ci = c1 * C0 + ci_b
                        if ci < CI_G:
                            p = W_ptr + (g.to(tl.int64) * OC_G * CI_G + ci) * TAPS
                            bp = tl.make_block_ptr(
                                p, (OC_G, TAPS), (CI_G * TAPS, 1), (oc0, t0), bw_s, o
                            )
                            v = tl.load(bp, boundary_check=b01, padding_option="zero")
                            wv = tl.trans(v)
                        else:
                            wv = tl.full([W_BT, W_BOC], 0, dtype=w_dt)
                        gc1 = (g.to(tl.int64) * C1 + c1) * TAPS * C0 + ci_b
                        dp = WT_ptr + gc1 * OC_PAD
                        db = tl.make_block_ptr(
                            dp, (TAPS, OC_PAD), (C0 * OC_PAD, 1), (t0, oc0), dw_s, o
                        )
                        tl.store(db, wv, boundary_check=b01)


# Kernel 2: Unified Pure AI_CORE Conv2D.
# S0/S1 carry (in_ns, in_cs) for FAST_MODE 5/6 or (SH, SW) for strided FAST_MODE 0.
@triton.jit(do_not_specialize=_A_DNS)
def _conv_mode_aic(
    XP_ptr,
    WT_ptr,
    WT2_ptr,
    Y_nhwc_ptr,
    Y2_ptr,
    N,
    G,
    CI_G,
    C1,
    OC_G,
    OC_PAD,
    HP,
    WP,
    OH,
    OW,
    KH,
    KW,
    DH,
    DW,
    tot_p,
    S0,
    S1,
    BLOCK_OC: tl.constexpr,
    BLOCK_M: tl.constexpr,
    C0: tl.constexpr,
    FAST_MODE: tl.constexpr,
    BOC_TAIL: tl.constexpr,
    IS_STRIDED: tl.constexpr,
):
    pid, nprog = tl.program_id(0), tl.num_programs(0)
    m_ar, c0_ar = tl.arange(0, BLOCK_M), tl.arange(0, C0)
    o: tl.constexpr = (1, 0)
    b01: tl.constexpr = (0, 1)

    if FAST_MODE == 5:
        oc_ar = tl.arange(0, BLOCK_OC)
        plane, n_p = HP * WP, tl.cdiv(OH * WP, BLOCK_M)
        ws, dh_w = BLOCK_OC * C0, DH * WP
        wb = WT_ptr + oc_ar[:, None] * C0 + c0_ar[None, :]
        w00, w01, w02 = tl.load(wb), tl.load(wb + ws), tl.load(wb + 2 * ws)
        w10, w11, w12 = tl.load(wb + 3 * ws), tl.load(wb + 4 * ws), tl.load(wb + 5 * ws)
        w20, w21, w22 = tl.load(wb + 6 * ws), tl.load(wb + 7 * ws), tl.load(wb + 8 * ws)
        y_cs = n_p * BLOCK_M
        y_ns = BLOCK_OC * y_cs
        sh, st = (CI_G, plane), (S1, 1)
        bs: tl.constexpr = (C0, BLOCK_M)
        for task in range(pid, N * n_p, nprog):
            pb, n = task % n_p, task // n_p
            p0, xn = pb * BLOCK_M, XP_ptr + n.to(tl.int64) * S0
            b = tl.make_block_ptr(xn, sh, st, (0, p0), bs, o)
            xa = tl.load(b, boundary_check=b01, padding_option="zero")
            b = tl.make_block_ptr(xn, sh, st, (0, p0 + DW), bs, o)
            xb = tl.load(b, boundary_check=b01, padding_option="zero")
            acc = tl.dot(w00, xa, allow_tf32=False)
            b = tl.make_block_ptr(xn, sh, st, (0, p0 + 2 * DW), bs, o)
            xa = tl.load(b, boundary_check=b01, padding_option="zero")
            acc = tl.dot(w01, xb, acc, allow_tf32=False)
            b = tl.make_block_ptr(xn, sh, st, (0, p0 + dh_w), bs, o)
            xb = tl.load(b, boundary_check=b01, padding_option="zero")
            acc = tl.dot(w02, xa, acc, allow_tf32=False)
            b = tl.make_block_ptr(xn, sh, st, (0, p0 + dh_w + DW), bs, o)
            xa = tl.load(b, boundary_check=b01, padding_option="zero")
            acc = tl.dot(w10, xb, acc, allow_tf32=False)
            b = tl.make_block_ptr(xn, sh, st, (0, p0 + dh_w + 2 * DW), bs, o)
            xb = tl.load(b, boundary_check=b01, padding_option="zero")
            acc = tl.dot(w11, xa, acc, allow_tf32=False)
            b = tl.make_block_ptr(xn, sh, st, (0, p0 + 2 * dh_w), bs, o)
            xa = tl.load(b, boundary_check=b01, padding_option="zero")
            acc = tl.dot(w12, xb, acc, allow_tf32=False)
            b = tl.make_block_ptr(xn, sh, st, (0, p0 + 2 * dh_w + DW), bs, o)
            xb = tl.load(b, boundary_check=b01, padding_option="zero")
            acc = tl.dot(w20, xa, acc, allow_tf32=False)
            b = tl.make_block_ptr(xn, sh, st, (0, p0 + 2 * dh_w + 2 * DW), bs, o)
            xa = tl.load(b, boundary_check=b01, padding_option="zero")
            acc = tl.dot(w21, xb, acc, allow_tf32=False)
            acc = tl.dot(w22, xa, acc, allow_tf32=False)
            yp = Y_nhwc_ptr + n.to(tl.int64) * y_ns + oc_ar[:, None].to(tl.int64) * y_cs
            tl.store(yp + (p0 + m_ar)[None, :], acc)
    elif FAST_MODE == 6:
        om_ar, ot_ar = tl.arange(0, 64), tl.arange(0, BOC_TAIL)
        plane = HP * WP
        n_p = tl.cdiv(plane, BLOCK_M)
        y_cs = n_p * BLOCK_M
        wmb = WT_ptr + om_ar[:, None] * C0 + c0_ar[None, :]
        wtb = WT2_ptr + ot_ar[:, None] * C0 + c0_ar[None, :]
        wm0, wt0 = tl.load(wmb), tl.load(wtb)
        wm1, wt1 = tl.load(wmb + 64 * C0), tl.load(wtb + BOC_TAIL * C0)
        wm2, wt2 = tl.load(wmb + 2 * 64 * C0), tl.load(wtb + 2 * BOC_TAIL * C0)
        wm3, wt3 = tl.load(wmb + 3 * 64 * C0), tl.load(wtb + 3 * BOC_TAIL * C0)
        wm4, wt4 = tl.load(wmb + 4 * 64 * C0), tl.load(wtb + 4 * BOC_TAIL * C0)
        sh, st = (CI_G, plane), (S1, 1)
        bs: tl.constexpr = (C0, BLOCK_M)
        for task in range(pid, N * n_p, nprog):
            pb, n = task % n_p, task // n_p
            p0, xn = pb * BLOCK_M, XP_ptr + n.to(tl.int64) * S0
            b = tl.make_block_ptr(xn, sh, st, (0, p0), bs, o)
            x0 = tl.load(b, boundary_check=b01, padding_option="zero")
            b = tl.make_block_ptr(xn, sh, st, (0, p0 + DW), bs, o)
            x1 = tl.load(b, boundary_check=b01, padding_option="zero")
            am = tl.dot(wm0, x0, allow_tf32=False)
            at = tl.dot(wt0, x0, allow_tf32=False)
            b = tl.make_block_ptr(xn, sh, st, (0, p0 + 2 * DW), bs, o)
            x0 = tl.load(b, boundary_check=b01, padding_option="zero")
            am = tl.dot(wm1, x1, am, allow_tf32=False)
            at = tl.dot(wt1, x1, at, allow_tf32=False)
            b = tl.make_block_ptr(xn, sh, st, (0, p0 + 3 * DW), bs, o)
            x1 = tl.load(b, boundary_check=b01, padding_option="zero")
            am = tl.dot(wm2, x0, am, allow_tf32=False)
            at = tl.dot(wt2, x0, at, allow_tf32=False)
            b = tl.make_block_ptr(xn, sh, st, (0, p0 + 4 * DW), bs, o)
            x0 = tl.load(b, boundary_check=b01, padding_option="zero")
            am = tl.dot(wm3, x1, am, allow_tf32=False)
            at = tl.dot(wt3, x1, at, allow_tf32=False)
            am = tl.dot(wm4, x0, am, allow_tf32=False)
            at = tl.dot(wt4, x0, at, allow_tf32=False)
            n64 = n.to(tl.int64) * y_cs
            pm = Y_nhwc_ptr + n64 * 64 + om_ar[:, None].to(tl.int64) * y_cs
            pt = Y2_ptr + n64 * BOC_TAIL + ot_ar[:, None].to(tl.int64) * y_cs
            tl.store(pm + (p0 + m_ar)[None, :], am)
            tl.store(pt + (p0 + m_ar)[None, :], at)
    elif FAST_MODE == 4:
        n_p, o_ar, ws = tl.cdiv(tot_p, BLOCK_M), tl.arange(0, BLOCK_OC), C0 * BLOCK_OC
        wb = WT_ptr + c0_ar[:, None] * BLOCK_OC + o_ar[None, :]
        w0, w1, w2 = tl.load(wb), tl.load(wb + ws), tl.load(wb + 2 * ws)
        w3, w4 = tl.load(wb + 3 * ws), tl.load(wb + 4 * ws)
        for task in range(pid, n_p, nprog):
            p0 = task.to(tl.int64) * BLOCK_M
            xb = XP_ptr + p0 * C0 + m_ar[:, None] * C0 + c0_ar[None, :]
            x0, x1 = tl.load(xb), tl.load(xb + DW * C0)
            acc = tl.dot(x0, w0, allow_tf32=False)
            x0 = tl.load(xb + 2 * DW * C0)
            acc = tl.dot(x1, w1, acc, allow_tf32=False)
            x1 = tl.load(xb + 3 * DW * C0)
            acc = tl.dot(x0, w2, acc, allow_tf32=False)
            x0 = tl.load(xb + 4 * DW * C0)
            acc = tl.dot(x1, w3, acc, allow_tf32=False)
            acc = tl.dot(x0, w4, acc, allow_tf32=False)
            yp = Y_nhwc_ptr + p0 * BLOCK_OC + m_ar[:, None] * BLOCK_OC + o_ar[None, :]
            tl.store(yp, acc)
    elif FAST_MODE == 3:
        n_p = tl.cdiv(tot_p, BLOCK_M)
        om_ar, ot_ar = tl.arange(0, 64), tl.arange(0, BOC_TAIL)
        wms, wts = C0 * 64, C0 * BOC_TAIL
        wmb = WT_ptr + c0_ar[:, None] * 64 + om_ar[None, :]
        wtb = WT2_ptr + c0_ar[:, None] * BOC_TAIL + ot_ar[None, :]
        wm0, wt0 = tl.load(wmb), tl.load(wtb)
        wm1, wt1 = tl.load(wmb + wms), tl.load(wtb + wts)
        wm2, wt2 = tl.load(wmb + 2 * wms), tl.load(wtb + 2 * wts)
        wm3, wt3 = tl.load(wmb + 3 * wms), tl.load(wtb + 3 * wts)
        wm4, wt4 = tl.load(wmb + 4 * wms), tl.load(wtb + 4 * wts)
        for task in range(pid, n_p, nprog):
            p0 = task.to(tl.int64) * BLOCK_M
            xb = XP_ptr + p0 * C0 + m_ar[:, None] * C0 + c0_ar[None, :]
            x0, x1 = tl.load(xb), tl.load(xb + DW * C0)
            am = tl.dot(x0, wm0, allow_tf32=False)
            at = tl.dot(x0, wt0, allow_tf32=False)
            x0 = tl.load(xb + 2 * DW * C0)
            am = tl.dot(x1, wm1, am, allow_tf32=False)
            at = tl.dot(x1, wt1, at, allow_tf32=False)
            x1 = tl.load(xb + 3 * DW * C0)
            am = tl.dot(x0, wm2, am, allow_tf32=False)
            at = tl.dot(x0, wt2, at, allow_tf32=False)
            x0 = tl.load(xb + 4 * DW * C0)
            am = tl.dot(x1, wm3, am, allow_tf32=False)
            at = tl.dot(x1, wt3, at, allow_tf32=False)
            am = tl.dot(x0, wm4, am, allow_tf32=False)
            at = tl.dot(x0, wt4, at, allow_tf32=False)
            tl.store(Y_nhwc_ptr + p0 * 64 + m_ar[:, None] * 64 + om_ar[None, :], am)
            pt = Y2_ptr + p0 * BOC_TAIL + m_ar[:, None] * BOC_TAIL + ot_ar[None, :]
            tl.store(pt, at)
    elif FAST_MODE == 1:
        oc_ar, ws, dh_wp = tl.arange(0, BLOCK_OC), C0 * OC_PAD, DH * WP
        n_p = tl.cdiv(tot_p, BLOCK_M)
        wb = WT_ptr + c0_ar[:, None] * OC_PAD + oc_ar[None, :]
        w00, w01, w02 = tl.load(wb), tl.load(wb + ws), tl.load(wb + 2 * ws)
        w10, w11, w12 = tl.load(wb + 3 * ws), tl.load(wb + 4 * ws), tl.load(wb + 5 * ws)
        w20, w21, w22 = tl.load(wb + 6 * ws), tl.load(wb + 7 * ws), tl.load(wb + 8 * ws)
        for task in range(pid, n_p, nprog):
            p0 = task.to(tl.int64) * BLOCK_M
            x0b = XP_ptr + p0 * C0 + m_ar[:, None] * C0 + c0_ar[None, :]
            x1b, x2b = x0b + dh_wp * C0, x0b + 2 * dh_wp * C0
            xa, xb = tl.load(x0b), tl.load(x0b + DW * C0)
            acc = tl.dot(xa, w00, allow_tf32=False)
            xa = tl.load(x0b + 2 * DW * C0)
            acc = tl.dot(xb, w01, acc, allow_tf32=False)
            xb = tl.load(x1b)
            acc = tl.dot(xa, w02, acc, allow_tf32=False)
            xa = tl.load(x1b + DW * C0)
            acc = tl.dot(xb, w10, acc, allow_tf32=False)
            xb = tl.load(x1b + 2 * DW * C0)
            acc = tl.dot(xa, w11, acc, allow_tf32=False)
            xa = tl.load(x2b)
            acc = tl.dot(xb, w12, acc, allow_tf32=False)
            xb = tl.load(x2b + DW * C0)
            acc = tl.dot(xa, w20, acc, allow_tf32=False)
            xa = tl.load(x2b + 2 * DW * C0)
            acc = tl.dot(xb, w21, acc, allow_tf32=False)
            acc = tl.dot(xa, w22, acc, allow_tf32=False)
            yp = Y_nhwc_ptr + p0 * OC_PAD + m_ar[:, None] * OC_PAD + oc_ar[None, :]
            tl.store(yp, acc)
    else:
        oc_ar, ws, dh_wp = tl.arange(0, BLOCK_OC), C0 * OC_PAD, DH * WP
        n_p, n_oc = tl.cdiv(tot_p, BLOCK_M), tl.cdiv(OC_G, BLOCK_OC)
        c1_s, taps = HP * WP * C0, KH * KW
        w_c1_s = taps * ws
        for task in range(pid, N * G * n_oc * n_p, nprog):
            p_b, rem = task % n_p, task // n_p
            oc_b, rem = rem % n_oc, rem // n_oc
            g, n = rem % G, rem // G
            p0, oc0 = p_b * BLOCK_M, oc_b * BLOCK_OC
            x_ng = XP_ptr + (n.to(tl.int64) * G + g) * C1 * c1_s
            wg0 = WT_ptr + g.to(tl.int64) * C1 * w_c1_s
            wt_g = wg0 + c0_ar[:, None] * OC_PAD + (oc0 + oc_ar)[None, :]
            if IS_STRIDED:
                pv = p0 + m_ar
                oh_c = tl.minimum(pv // OW, OH - 1)
                ow_c = tl.minimum(pv % OW, OW - 1)
                xb = oh_c * S0 * WP + ow_c * S1
            else:
                xb = p0 + m_ar
            x0 = tl.load(x_ng + xb[:, None].to(tl.int64) * C0 + c0_ar[None, :])
            acc = tl.dot(x0, tl.load(wt_g), allow_tf32=False)
            for tap in range(1, C1 * taps):
                c1, t = tap // taps, tap % taps
                kh, kw = t // KW, t % KW
                poff = (xb + kh * dh_wp + kw * DW)[:, None].to(tl.int64) * C0
                xt = tl.load(x_ng + c1.to(tl.int64) * c1_s + poff + c0_ar[None, :])
                wt = tl.load(wt_g + tap.to(tl.int64) * ws)
                acc = tl.dot(xt, wt, acc, allow_tf32=False)
            yp = Y_nhwc_ptr + (n.to(tl.int64) * G + g) * (n_p * BLOCK_M) * OC_PAD
            tl.store(yp + (p0 + m_ar)[:, None] * OC_PAD + (oc0 + oc_ar)[None, :], acc)


# Kernel 3: Unified Output Unpack / Zero-Permute VReduce / NCHW Crop.
# OUT_MODE: 0=NHWC unpack, 1=NHWC HORZ_K5 VReduce, 2=NCHW crop, 3=NCHW HORZ_K5 VReduce.
@triton.jit(do_not_specialize=_U_DNS)
def _conv_mode_unpack_tle(
    Y_nhwc_ptr,
    Y2_ptr,
    BIAS_ptr,
    Y_out_ptr,
    N,
    G,
    OC_G,
    OC_PAD,
    HP,
    WP,
    OH,
    OW,
    DH,
    Y_FS,
    Y_RS,
    HAS_BIAS: tl.constexpr,
    SINGLE_OC_TILE: tl.constexpr,
    OUT_MODE: tl.constexpr,
    BLOCK_W: tl.constexpr,
    BLOCK_OC: tl.constexpr,
    BOC_TAIL: tl.constexpr,
    R_STEP: tl.constexpr,
):
    pid, nprog = tl.program_id(0), tl.num_programs(0)
    n_wb, n_hb, plane = tl.cdiv(OW, BLOCK_W), tl.cdiv(OH, R_STEP), OH * OW
    o: tl.constexpr = (1, 0)
    b01: tl.constexpr = (0, 1)
    y_dt = Y_out_ptr.dtype.element_ty

    if OUT_MODE == 2:
        bs: tl.constexpr = (R_STEP, BLOCK_W)
        for task in range(pid, N * OC_G * n_hb * n_wb, nprog):
            wb, rem = task % n_wb, task // n_wb
            hb, rem = rem % n_hb, rem // n_hb
            oc, n = rem % OC_G, rem // OC_G
            r0, w0 = hb * R_STEP, wb * BLOCK_W
            sp = Y_nhwc_ptr + (n.to(tl.int64) * OC_PAD + oc) * Y_FS
            bp = tl.make_block_ptr(sp, (OH, WP), (WP, 1), (r0, w0), bs, o)
            val = tl.load(bp, boundary_check=b01)
            if HAS_BIAS:
                val = val.to(tl.float32) + tl.load(BIAS_ptr + oc).to(tl.float32)
            dp = Y_out_ptr + (n.to(tl.int64) * OC_G + oc) * plane
            db = tl.make_block_ptr(dp, (OH, OW), (OW, 1), (r0, w0), bs, o)
            tl.store(db, val.to(y_dt), boundary_check=b01)
    elif OUT_MODE == 3:
        sh, st = (HP, WP), (WP, 1)
        bs: tl.constexpr = (R_STEP, BLOCK_W)
        for task in range(pid, N * OC_G * n_hb * n_wb, nprog):
            wb, rem = task % n_wb, task // n_wb
            hb, rem = rem % n_hb, rem // n_hb
            oc, n = rem % OC_G, rem // OC_G
            r0, w0 = hb * R_STEP, wb * BLOCK_W
            pm = Y_nhwc_ptr + n.to(tl.int64) * 64 * Y_FS
            out = tl.full([R_STEP, BLOCK_W], 0.0, dtype=tl.float32)
            for kh in tl.static_range(4):
                p = pm + (kh * 16 + oc).to(tl.int64) * Y_FS
                b = tl.make_block_ptr(p, sh, st, (r0 + kh * DH, w0), bs, o)
                out += tl.load(b, boundary_check=b01).to(tl.float32)
            p4 = Y2_ptr + (n.to(tl.int64) * BOC_TAIL + oc) * Y_FS
            b4 = tl.make_block_ptr(p4, sh, st, (r0 + 4 * DH, w0), bs, o)
            out += tl.load(b4, boundary_check=b01).to(tl.float32)
            if HAS_BIAS:
                out = out + tl.load(BIAS_ptr + oc).to(tl.float32)
            dp = Y_out_ptr + (n.to(tl.int64) * OC_G + oc) * plane
            db = tl.make_block_ptr(dp, (OH, OW), (OW, 1), (r0, w0), bs, o)
            tl.store(db, out.to(y_dt), boundary_check=b01)
    elif OUT_MODE == 1:
        hp_wp = HP * WP
        fm, ft = tl.arange(0, BLOCK_W * 64), tl.arange(0, BLOCK_W * BOC_TAIL)
        oc_ar = tl.arange(0, 16)
        s4: tl.constexpr = (BLOCK_W, 16, 2, 2)
        db_s: tl.constexpr = (16, BLOCK_W)
        if HAS_BIAS:
            bv = tl.load(BIAS_ptr + oc_ar, mask=oc_ar < OC_G, other=0.0).to(tl.float32)
        for task in range(pid, N * n_hb * n_wb, nprog):
            wb, rem = task % n_wb, task // n_wb
            hb, n = rem % n_hb, rem // n_hb
            w0, h0, h1 = wb * BLOCK_W, hb * R_STEP, tl.minimum((hb + 1) * R_STEP, OH)
            pm = Y_nhwc_ptr + n.to(tl.int64) * hp_wp * 64
            pt = Y2_ptr + n.to(tl.int64) * hp_wp * BOC_TAIL
            dn = Y_out_ptr + n.to(tl.int64) * OC_G * plane

            r = (h0 * WP + w0).to(tl.int64) * 64
            ve, _ = tl.split(tl.reshape(tl.load(pm + r + fm), s4))
            a0, _ = tl.split(ve)
            r = ((h0 + DH) * WP + w0).to(tl.int64) * 64
            ve, vo = tl.split(tl.reshape(tl.load(pm + r + fm), s4))
            b0, _ = tl.split(ve)
            b1, _ = tl.split(vo)
            r = ((h0 + 2 * DH) * WP + w0).to(tl.int64) * 64
            ve, vo = tl.split(tl.reshape(tl.load(pm + r + fm), s4))
            c0, c2 = tl.split(ve)
            c1, _ = tl.split(vo)
            r = ((h0 + 3 * DH) * WP + w0).to(tl.int64) * 64
            ve, vo = tl.split(tl.reshape(tl.load(pm + r + fm), s4))
            d0, d2 = tl.split(ve)
            d1, d3 = tl.split(vo)

            f32 = tl.float32
            s0 = a0.to(f32) + b1.to(f32) + c2.to(f32) + d3.to(f32)
            s1 = b0.to(f32) + c1.to(f32) + d2.to(f32)
            s2, s3 = c0.to(f32) + d1.to(f32), d0.to(f32)

            for oh in range(h0, h1):
                rt = ((oh + 4 * DH) * WP + w0).to(tl.int64) * BOC_TAIL
                vt = tl.load(pt + rt + ft)
                if BOC_TAIL == 16:
                    t4 = tl.reshape(vt, (BLOCK_W, 16)).to(f32)
                else:
                    t4, _ = tl.split(tl.reshape(vt, (BLOCK_W, 16, 2)))
                    t4 = t4.to(f32)
                out_f = s0 + t4 + bv[None, :] if HAS_BIAS else s0 + t4
                dp = dn + oh.to(tl.int64) * OW
                db = tl.make_block_ptr(dp, (OC_G, OW), (plane, 1), (0, w0), db_s, o)
                tl.store(db, tl.trans(out_f.to(y_dt)), boundary_check=b01)
                if oh + 1 < h1:
                    r4 = ((oh + 4 * DH) * WP + w0).to(tl.int64) * 64
                    ve, vo = tl.split(tl.reshape(tl.load(pm + r4 + fm), s4))
                    e0, e2 = tl.split(ve)
                    e1, e3 = tl.split(vo)
                    s0, s1 = s1 + e3.to(f32), s2 + e2.to(f32)
                    s2, s3 = s3 + e1.to(f32), e0.to(f32)
    else:
        n_ocb = tl.cdiv(OC_G, BLOCK_OC)
        oc_ar, flat_ar = tl.arange(0, BLOCK_OC), tl.arange(0, BLOCK_W * BLOCK_OC)
        sb_s: tl.constexpr = (BLOCK_W, BLOCK_OC)
        db_s: tl.constexpr = (BLOCK_OC, BLOCK_W)
        for task in range(pid, N * G * n_ocb * n_hb * n_wb, nprog):
            wb, rem = task % n_wb, task // n_wb
            hb, rem = rem % n_hb, rem // n_hb
            ocb, rem = rem % n_ocb, rem // n_ocb
            g, n = rem % G, rem // G
            w0, oc0, h0 = wb * BLOCK_W, ocb * BLOCK_OC, hb * R_STEP
            h1 = tl.minimum(h0 + R_STEP, OH)
            src = Y_nhwc_ptr + (n.to(tl.int64) * G + g) * Y_FS * OC_PAD
            dst = Y_out_ptr + ((n.to(tl.int64) * G + g) * OC_G).to(tl.int64) * plane
            if HAS_BIAS:
                bp_b = BIAS_ptr + g * OC_G + oc0 + oc_ar
                bv = tl.load(bp_b, mask=(oc0 + oc_ar) < OC_G, other=0.0).to(tl.float32)
            for oh in range(h0, h1):
                if SINGLE_OC_TILE:
                    sp = src + (oh * Y_RS + w0).to(tl.int64) * BLOCK_OC
                    val = tl.trans(tl.reshape(tl.load(sp + flat_ar), sb_s))
                else:
                    sp = src + (oh * Y_RS).to(tl.int64) * OC_PAD
                    bp = tl.make_block_ptr(
                        sp, (OW, OC_PAD), (OC_PAD, 1), (w0, oc0), sb_s, o
                    )
                    v = tl.load(bp, boundary_check=b01, padding_option="zero")
                    val = tl.trans(v)
                if HAS_BIAS:
                    val = val.to(tl.float32) + bv[:, None]
                dp = dst + oh.to(tl.int64) * OW
                db = tl.make_block_ptr(dp, (OC_G, OW), (plane, 1), (oc0, w0), db_s, o)
                tl.store(db, val.to(y_dt), boundary_check=b01)


def _conv2d_core(x, w, bias, stride, pad_tblr, dilation, groups, out_dtype=None):
    N, _, H, W = x.shape
    OC, CI_G, KH, KW = w.shape
    SH, SW = stride
    pt, pb, pl, pr = pad_tblr
    DH, DW = dilation

    HP, WP = H + pt + pb, W + pl + pr
    eff_kh, eff_kw = DH * (KH - 1) + 1, DW * (KW - 1) + 1
    if HP < eff_kh or WP < eff_kw:
        raise RuntimeError(
            f"Calculated padded input size per channel: ({HP} x {WP}). "
            f"Kernel size: ({eff_kh} x {eff_kw}). "
            "Kernel size can't be greater than actual input size"
        )
    OH, OW = (HP - eff_kh) // SH + 1, (WP - eff_kw) // SW + 1
    out_dtype = x.dtype if out_dtype is None else out_dtype
    if N == 0 or OC == 0 or OH == 0 or OW == 0:
        return x.new_empty((N, OC, OH, OW), dtype=out_dtype)

    num_aic, num_aiv = _get_core_counts(x.device)
    OC_G, elem = OC // groups, x.element_size()
    has_b = bias is not None
    y_dt = torch.float32 if (has_b or out_dtype == torch.float32) else x.dtype
    y_elem = 4 if y_dt == torch.float32 else elem
    c0 = 64 if (CI_G > 32 if elem == 2 else CI_G >= 64) else (32 if CI_G > 16 else 16)
    C1 = triton.cdiv(CI_G, c0)
    boc = 32 if (elem == 2 or OC_G > 16) else 16
    oc_pad, taps = triton.cdiv(OC_G, boc) * boc, KH * KW
    no_pad = pt == 0 and pb == 0 and pl == 0 and pr == 0
    is_str = SH > 1 or SW > 1
    can_nf = not is_str and C1 == 1 and groups == 1 and OC_G <= boc
    use_hk5 = can_nf and OC_G <= 16 and KH == 5 and KW == 5 and DH == 1 and OH >= 4
    use_wx3 = (
        no_pad and can_nf and KH == 3 and KW == 3 and H * W >= 4096 and y_dt == x.dtype
    )
    use_wx5 = no_pad and use_hk5 and elem == 4 and y_dt == x.dtype
    s0, s1, s2 = x.stride(0), x.stride(1), x.stride(2)
    p_dims = (H, W, HP, WP)
    a_dims = (HP, WP, OH, OW, KH, KW, DH, DW)
    u_dims = (HP, WP, OH, OW, DH)

    def _buf(shape, dt=x.dtype):
        return torch.empty(shape, dtype=dt, device=x.device)

    def _pack(grid, ptrs, cfg, gc=(1, 1), p_tl=(0, 0)):
        t0 = (x, ptrs[0], w, ptrs[1], ptrs[2], N, gc[0], CI_G, gc[1], *p_dims, *p_tl)
        t1 = (OC_G, oc_pad, taps, s0, s1, s2, cfg[0], cfg[1], c0, *cfg[2:5], boc)
        _conv_mode_pack_tle[(min(num_aiv, grid),)](*t0, *t1, cfg[5], cfg[6])

    def _aic(grid, ptrs, cfg, tp=0, sv=(1, 1), gc=(1, 1), bt=16, st=False):
        fm, bm, bo, ocp = cfg
        t0 = (*ptrs, N, gc[0], CI_G, gc[1], OC_G, ocp, *a_dims, tp, sv[0], sv[1])
        _conv_mode_aic[(min(num_aic, grid),)](
            *t0, bo, bm, c0, fm, bt, st, multibuffer=(fm == 0)
        )

    def _unpack(grid, o1, o2, fs, rs_y, om, bw, rs_u, bt=16, g=1, ocp=oc_pad, sng=True):
        y_out = _buf((N, OC, OH, OW), out_dtype)
        t0 = (o1, o2, bias if has_b else y_out, y_out, N, g, OC_G, ocp, *u_dims)
        _conv_mode_unpack_tle[(min(num_aiv, grid),)](
            *t0, fs, rs_y, has_b, sng, om, bw, boc, bt, rs_u
        )
        return y_out

    if use_wx3 or use_wx5:
        if use_wx3:
            bm = 1024 if elem == 2 else 512
            boc_t, pk_g, fm, om, boc_a = 16, oc_pad, 5, 2, boc
            n_p = triton.cdiv(OH * WP, bm)
            wt_b = _buf((taps, oc_pad, c0), w.dtype)
            wt2_b = wt_b
            y1 = _buf((N, oc_pad, n_p * bm), y_dt)
            y2 = y1
            u_bw = 256 if OW > 128 else (128 if OW > 64 else (64 if OW > 32 else 32))
            u_rs = 128 if OH > 64 else (64 if OH > 32 else 32)
        else:
            bm, boc_t, pk_g, fm, om, boc_a = 256, 16, 16, 6, 3, 64
            n_p = triton.cdiv(HP * WP, bm)
            wt_b, wt2_b = _buf((5, 64, c0), w.dtype), _buf((5, boc_t, c0), w.dtype)
            y1, y2 = _buf((N, 64, n_p * bm), y_dt), _buf((N, boc_t, n_p * bm), y_dt)
            u_bw, u_rs = (256 if OW > 128 else (128 if OW > 64 else 64)), 16
        _pack(pk_g, (wt_b, wt_b, wt2_b), (3, use_wx5, 32, 1, 16, 4, boc_t))
        tp = (OH if use_wx3 else HP) * WP
        ptrs = (x, wt_b, wt2_b, y1, y2)
        _aic(N * n_p, ptrs, (fm, bm, boc_a, boc_a), tp, (s0, s1), bt=boc_t)
        tot_u = N * OC_G * triton.cdiv(OH, u_rs) * triton.cdiv(OW, u_bw)
        return _unpack(tot_u, y1, y2, n_p * bm, WP, om, u_bw, u_rs, boc_t, ocp=boc_a)

    if use_hk5:
        boc_t, tot_p = (32 if y_elem == 2 else 16), N * HP * WP
        bm, y_fs, y_rs = (512 if y_elem == 2 else 256), HP * WP, WP
        n_p, u_bw = triton.cdiv(tot_p, bm), (128 if y_elem == 2 else 64)
        xp_b = _buf(N * HP * WP * c0 + (KH * DH * WP + KW * DW + bm + 64) * c0)
        wt_b, wt2_b = _buf((5, c0, 64), w.dtype), _buf((5, c0, boc_t), w.dtype)
        y1 = _buf((n_p * bm + u_bw + 64, 64), y_dt)
        y2 = _buf((n_p * bm + u_bw + 64, boc_t), y_dt)
    else:
        boc_t, fm = 16, (1 if (can_nf and KH == 3 and KW == 3) else 0)
        if fm == 1:
            tot_p, y_fs, y_rs = N * HP * WP, HP * WP, WP
            bm = 1024 if (y_elem == 2 and HP * WP <= 1024) else 512
            n_p = triton.cdiv(tot_p, bm)
            y_elems, tot_c = n_p * bm * oc_pad, n_p
        else:
            tot_p = (OH * OW) if is_str else (OH * WP)
            bm = 512 if (y_elem == 2 and not is_str) else 256
            n_p = triton.cdiv(tot_p, bm)
            y_fs, y_rs = n_p * bm, (OW if is_str else WP)
            y_elems = N * groups * y_fs * oc_pad
            tot_c = N * groups * triton.cdiv(OC_G, boc) * n_p
        u_bw = 256 if OW > 128 else (128 if OW > 64 else (64 if OW > 32 else 32))
        xp_pad = (KH * DH * WP + KW * DW + bm + 64) * c0
        xp_b = _buf(N * groups * C1 * HP * WP * c0 + xp_pad)
        wt_b = _buf((groups, C1, taps, c0, oc_pad), w.dtype)
        wt2_b = wt_b
        y1 = _buf(y_elems + u_bw * oc_pad, y_dt)
        y2 = y1

    if no_pad:
        pack_m, plane, r_step = 0, H * W, 1
        cap = 512 if (elem == 2 or c0 <= 32) else 256
        pb0 = 256 if plane >= 256 else (128 if plane >= 128 else 32)
        pack_bp = cap if plane >= cap else pb0
        x_tasks = N * groups * C1 * triton.cdiv(plane, pack_bp)
    elif WP <= 32:
        pack_m, pack_bp, r_step = 1, 32, (12 if H <= 24 else 8)
        x_tasks = N * groups * C1 * triton.cdiv(H, r_step)
    else:
        pack_m, r_step = 2, 8
        pack_bp = 256 if W > 128 else (128 if W > 64 else 64)
        x_tasks = N * groups * C1 * triton.cdiv(H, r_step) * triton.cdiv(W, pack_bp)

    w_bt = 32 if taps > 16 else 16
    w_ci = 8 if (pack_m == 1 and c0 >= 32) else (4 if c0 >= 32 else 2)
    n_wci = triton.cdiv(c0, w_ci)
    w_all = groups * C1 * n_wci * triton.cdiv(oc_pad, boc) * triton.cdiv(taps, w_bt)
    w_tasks = n_wci if use_hk5 else w_all
    p_cfg = (pack_m, use_hk5, pack_bp, r_step, w_bt, w_ci, boc_t)
    _pack(x_tasks + w_tasks, (xp_b, wt_b, wt2_b), p_cfg, (groups, C1), (pt, pl))

    if use_hk5 and y_elem == 2:
        for w_p, y_p, bk in ((wt_b, y1, 64), (wt2_b, y2, boc_t)):
            _aic(n_p, (xp_b, w_p, wt2_b, y_p, y2), (4, 512, bk, bk), tot_p, bt=boc_t)
    elif use_hk5:
        _aic(n_p, (xp_b, wt_b, wt2_b, y1, y2), (3, 256, boc, oc_pad), tot_p, bt=boc_t)
    else:
        ptrs = (xp_b, wt_b, wt2_b, y1, y2)
        cfg = (fm, bm, boc, oc_pad)
        _aic(tot_c, ptrs, cfg, tot_p, (SH, SW), (groups, C1), boc_t, is_str)

    u_rs = 32 if use_hk5 else (12 if OH <= 32 else 8)
    tot_u = N * triton.cdiv(OH, u_rs) * triton.cdiv(OW, u_bw)
    if not use_hk5:
        tot_u *= groups * triton.cdiv(OC_G, boc)
    om = 1 if use_hk5 else 0
    return _unpack(
        tot_u, y1, y2, y_fs, y_rs, om, u_bw, u_rs, boc_t, groups, oc_pad, oc_pad == boc
    )


def _convolution_mode(input, weight, bias, stride, padding, dilation, groups):
    logger.debug("GEMS_ASCEND _CONVOLUTION_MODE")
    if padding not in ("same", "valid"):
        raise ValueError(f"Invalid padding string: {padding!r}")
    ndim = weight.ndim - 2
    if ndim not in (1, 2, 3):
        raise ValueError(f"Unsupported convolution with {ndim} spatial dimensions")

    stride, dilation = _norm_tuple(stride, ndim), _norm_tuple(dilation, ndim)
    if padding == "same" and any(s != 1 for s in stride):
        raise ValueError("padding='same' is not supported for strided convolutions")

    unbatched = input.ndim == ndim + 1
    if unbatched:
        x = input.unsqueeze(0)
    elif input.ndim == ndim + 2:
        x = input
    else:
        raise RuntimeError(
            f"Expected {ndim + 1}D or {ndim + 2}D input, got {list(input.shape)}"
        )

    if groups <= 0:
        raise ValueError(f"groups must be positive, got {groups}")
    if x.shape[1] % groups != 0 or weight.shape[0] % groups != 0:
        raise RuntimeError(
            f"in_channels ({x.shape[1]}) and out_channels ({weight.shape[0]}) "
            f"must be divisible by groups ({groups})"
        )
    if x.shape[1] // groups != weight.shape[1]:
        raise RuntimeError(
            f"Given groups={groups}, weight {list(weight.shape)}, "
            f"expected {weight.shape[1] * groups} channels, got {x.shape[1]}"
        )

    x = x if x.is_contiguous() else x.contiguous()
    w = weight if weight.is_contiguous() else weight.contiguous()
    b = None if bias is None else (bias if bias.is_contiguous() else bias.contiguous())
    is_same = padding == "same"

    if ndim == 2:
        pt_t = dilation[0] * (w.shape[2] - 1) if is_same else 0
        pl_t = dilation[1] * (w.shape[3] - 1) if is_same else 0
        pad_tblr = (pt_t // 2, pt_t - pt_t // 2, pl_t // 2, pl_t - pl_t // 2)
        out = _conv2d_core(x, w, b, stride, pad_tblr, dilation, groups)
    elif ndim == 1:
        pl_t = dilation[0] * (w.shape[2] - 1) if is_same else 0
        pad_tblr = (0, 0, pl_t // 2, pl_t - pl_t // 2)
        st1, dl1 = (1, stride[0]), (1, dilation[0])
        out = _conv2d_core(
            x.unsqueeze(2), w.unsqueeze(2), b, st1, pad_tblr, dl1, groups
        )
        out = out.squeeze(2)
    else:
        N, C, D, H, W = x.shape
        OC, _, KD, KH, KW = w.shape
        SD, SH, SW = stride
        DD, DH, DW = dilation
        pd_t = DD * (KD - 1) if is_same else 0
        pt_t = DH * (KH - 1) if is_same else 0
        pl_t = DW * (KW - 1) if is_same else 0
        p_front = pd_t // 2
        pad_tblr = (pt_t // 2, pt_t - pt_t // 2, pl_t // 2, pl_t - pl_t // 2)

        DP, HP, WP = D + pd_t, H + pt_t, W + pl_t
        ekd, ekh, ekw = DD * (KD - 1) + 1, DH * (KH - 1) + 1, DW * (KW - 1) + 1
        if DP < ekd or HP < ekh or WP < ekw:
            raise RuntimeError(
                f"Calculated padded input size ({DP} x {HP} x {WP}) "
                f"< kernel size ({ekd} x {ekh} x {ekw})"
            )
        OD, OH, OW = (DP - ekd) // SD + 1, (HP - ekh) // SH + 1, (WP - ekw) // SW + 1
        if N == 0 or OC == 0 or OD == 0 or OH == 0 or OW == 0:
            out = x.new_empty((N, OC, OD, OH, OW))
        else:
            out_acc = torch.zeros(
                (N, OD, OC, OH, OW), dtype=torch.float32, device=x.device
            )
            for kd in range(KD):
                id_off = kd * DD - p_front
                od0 = max(0, (-id_off + SD - 1) // SD)
                od1 = min(OD, (D - 1 - id_off) // SD + 1)
                if od0 >= od1:
                    continue
                id0, id1 = od0 * SD + id_off, (od1 - 1) * SD + id_off + 1
                x_d = x[:, :, id0:id1:SD, :, :].permute(0, 2, 1, 3, 4).contiguous()
                l_d, w_d = od1 - od0, w[:, :, kd, :, :].contiguous()
                x2d = x_d.reshape(N * l_d, C, H, W)
                y_d = _conv2d_core(
                    x2d, w_d, None, (SH, SW), pad_tblr, (DH, DW), groups, torch.float32
                )
                out_acc[:, od0:od1] += y_d.reshape(N, l_d, OC, OH, OW)
            if b is not None:
                out_acc += b.to(torch.float32).view(1, 1, OC, 1, 1)
            out = out_acc.permute(0, 2, 1, 3, 4).to(x.dtype).contiguous()

    return out.squeeze(0) if unbatched else out
