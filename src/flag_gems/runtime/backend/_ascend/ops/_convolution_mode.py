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

"""Ascend convolutions with string padding.

The 1D and 3D entry points reshape their inputs for the same 2D dispatch.
Load3D handles supported Cube tiles. Other shapes use the packed Triton
kernels or the FP32 vector kernel when the Cube cannot guarantee precision.
"""

import functools
import logging
import math
import shutil

import torch
import triton
import triton.language as tl
from packaging.version import InvalidVersion, Version

from flag_gems.runtime import torch_device_fn
from flag_gems.utils.cann_version import get_cann_version

from .copy import copy_

logger = logging.getLogger(__name__)

# Keep the host layout choices and the corresponding Triton branches in sync.
_PACK_FLAT = tl.constexpr(0)
_PACK_NARROW = tl.constexpr(1)
_PACK_PADDED = tl.constexpr(2)
_PACK_WEIGHTS_ONLY = tl.constexpr(3)

_CONV_GENERAL = tl.constexpr(0)
_CONV_FLAT_3X3 = tl.constexpr(1)
_CONV_NCHW_3X3 = tl.constexpr(2)

_STRIDE_GENERAL = tl.constexpr(1)
_STRIDE_TWO_1D = tl.constexpr(2)
_PACK_TILE_BYTES = 32 * 1024


@functools.lru_cache(maxsize=None)
def _core_counts_for_device(device):
    props = triton.runtime.driver.active.utils.get_device_properties(device)
    return int(props["num_aicore"]), int(props["num_vectorcore"])


def _get_core_counts():
    return _core_counts_for_device(torch_device_fn.current_device())


@functools.lru_cache(None)
def _load3d_backend(arch):
    if not arch.startswith("Ascend910B") or not shutil.which("bisheng"):
        return None
    version = get_cann_version(module="CANN")
    if not version:
        return None
    try:
        cann = Version(version)
    except InvalidVersion:
        return None
    if cann >= Version("9.2.0"):
        return "custom"
    # CANN 9.0 cannot lower hivm.hir.custom. Its FlagTree Cube launcher
    # accepts the same Load3D code after checking the argument layout.
    if cann.release[:2] == (9, 0):
        return "launcher"
    return None


def _norm_tuple(val, ndim, name):
    values = (val,) if isinstance(val, int) else tuple(val)
    if len(values) == 1:
        values = values * ndim
    if len(values) != ndim or any(not isinstance(v, int) or v <= 0 for v in values):
        raise ValueError(f"{name} must contain one or {ndim} positive integers")
    return values


def _contiguous(t):
    if t.is_contiguous():
        return t
    return copy_(torch.empty(t.shape, device=t.device, dtype=t.dtype), t)


# Pack into channel blocks, or transpose only the weights for NCHW input.
@triton.jit(
    do_not_specialize="N G CI_G C1 H W HP WP PT PL OC_G OC_PAD TAPS in_ns in_cs in_hs".split()
)
def _conv_mode_pack(
    X_ptr,
    XP_ptr,
    W_ptr,
    WT_ptr,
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
    C0: tl.constexpr,
    PACK_BP: tl.constexpr,
    R_STEP: tl.constexpr,
    W_BT: tl.constexpr,
    W_BOC: tl.constexpr,
    W_CI_CHUNK: tl.constexpr,
):
    pid, nprog = tl.program_id(0), tl.num_programs(0)
    o: tl.constexpr = (1, 0)
    b01: tl.constexpr = (0, 1)
    z0: tl.constexpr = (0, 0)
    w_dt = W_ptr.dtype.element_ty

    if PACK_MODE == _PACK_WEIGHTS_ONLY:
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
        n_wt, n_woc = tl.cdiv(TAPS, W_BT), tl.cdiv(OC_PAD, W_BOC)
        w_tasks = G * C1 * n_wci * n_woc * n_wt

        x_dt = XP_ptr.dtype.element_ty
        flat_ar = tl.arange(0, PACK_BP * C0)
        c0_ar, bp_ar = tl.arange(0, C0), tl.arange(0, PACK_BP)
        if PACK_MODE == _PACK_FLAT:
            plane = H * W
            n_pb = tl.cdiv(plane, PACK_BP)
            x_tasks = N * G * C1 * n_pb
        elif PACK_MODE == _PACK_NARROW:
            n_hb = tl.cdiv(H, R_STEP)
            x_tasks = N * G * C1 * n_hb
        else:
            n_wb, n_hb = tl.cdiv(W, PACK_BP), tl.cdiv(H, R_STEP)
            x_tasks = N * G * C1 * n_hb * n_wb

        total = x_tasks + w_tasks
        if PACK_MODE == _PACK_PADDED:
            z32 = tl.full([32 * C0], 0, dtype=x_dt)
            ar32 = tl.arange(0, 32 * C0)
            z_e, ar_e = tl.full([4 * C0], 0, dtype=x_dt), tl.arange(0, 4 * C0)
            PR = WP - W - PL
        elif PACK_MODE == _PACK_NARROW:
            z1d = tl.full([PACK_BP * C0], 0, dtype=x_dt)
            iw_r = bp_ar - PL
            w_ok = (iw_r >= 0) & (iw_r < W)
            row_e = WP * C0

        b_xp: tl.constexpr = (C0, PACK_BP)
        b_dx: tl.constexpr = (PACK_BP, C0)
        for task in range(pid, total, nprog):
            if task < x_tasks:
                if PACK_MODE == _PACK_FLAT:
                    pb, rem = task % n_pb, task // n_pb
                    c1, rem = rem % C1, rem // C1
                    g, n = rem % G, rem // G
                    p0 = pb * PACK_BP
                    x_ng = (
                        X_ptr + n.to(tl.int64) * in_ns + g.to(tl.int64) * CI_G * in_cs
                    )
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
                elif PACK_MODE == _PACK_NARROW:
                    hb, rem = task % n_hb, task // n_hb
                    c1, rem = rem % C1, rem // C1
                    g, n = rem % G, rem // G
                    ih0, ih1 = hb * R_STEP, tl.minimum((hb + 1) * R_STEP, H)
                    x_ng = (
                        X_ptr + n.to(tl.int64) * in_ns + g.to(tl.int64) * CI_G * in_cs
                    )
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
                    x_ng = (
                        X_ptr + n.to(tl.int64) * in_ns + g.to(tl.int64) * CI_G * in_cs
                    )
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
                        tl.store(db, tl.trans(v).to(x_dt), boundary_check=(0,))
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
                                        tl.store(dst, z32)
                                    else:
                                        tl.store(dst, z32, mask=ar32 < (WP - zp) * C0)
                                    zp += 32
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
                    tl.store(db, wv.to(WT_ptr.dtype.element_ty), boundary_check=b01)


# S0 and S1 are the batch and channel strides for direct NCHW loads.
# On the packed path they are the convolution's spatial strides.
@triton.jit(
    do_not_specialize="N G CI_G C1 OC_G OC_PAD HP WP OH OW KH KW DH DW tot_p S0 S1".split()
)
def _conv_mode_aic(
    XP_ptr,
    WT_ptr,
    Y_ptr,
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
    CONV_MODE: tl.constexpr,
    STRIDE_MODE: tl.constexpr,
    FUSED_W: tl.constexpr,
):
    pid, nprog = tl.program_id(0), tl.num_programs(0)
    m_ar, c0_ar = tl.arange(0, BLOCK_M), tl.arange(0, C0)
    o: tl.constexpr = (1, 0)
    b01: tl.constexpr = (0, 1)

    if CONV_MODE == _CONV_NCHW_3X3:
        oc_ar = tl.arange(0, BLOCK_OC)
        plane, n_p = HP * WP, tl.cdiv(OH * WP, BLOCK_M)
        ws, dh_w = BLOCK_OC * C0, DH * WP
        wb = WT_ptr + oc_ar[:, None] * C0 + c0_ar[None, :]
        w00, w01, w02 = tl.load(wb), tl.load(wb + ws), tl.load(wb + 2 * ws)
        w10, w11, w12 = tl.load(wb + 3 * ws), tl.load(wb + 4 * ws), tl.load(wb + 5 * ws)
        w20, w21, w22 = tl.load(wb + 6 * ws), tl.load(wb + 7 * ws), tl.load(wb + 8 * ws)
        y_cs = n_p * BLOCK_M
        y_ns = BLOCK_OC * y_cs.to(tl.int64)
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
            if FUSED_W:
                out_shape: tl.constexpr = (BLOCK_OC, BLOCK_M // FUSED_W, FUSED_W)
                out_order: tl.constexpr = (2, 1, 0)
                dst = Y_ptr + n.to(tl.int64) * OC_G * OH * OW
                dest = tl.make_block_ptr(
                    dst,
                    (OC_G, OH, OW),
                    (OH * OW, OW, 1),
                    (0, p0 // FUSED_W, 0),
                    out_shape,
                    out_order,
                )
                tl.store(
                    dest,
                    tl.reshape(acc, out_shape).to(Y_ptr.dtype.element_ty),
                    boundary_check=(0, 1, 2),
                )
            else:
                yp = Y_ptr + n.to(tl.int64) * y_ns + oc_ar[:, None].to(tl.int64) * y_cs
                tl.store(yp + (p0 + m_ar)[None, :], acc)
    elif CONV_MODE == _CONV_FLAT_3X3:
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
            yp = Y_ptr + p0 * OC_PAD + m_ar[:, None] * OC_PAD + oc_ar[None, :]
            tl.store(yp, acc)
    else:
        oc_ar, ws, dh_wp = tl.arange(0, BLOCK_OC), C0 * OC_PAD, DH * WP
        n_p, n_oc = tl.cdiv(tot_p, BLOCK_M), tl.cdiv(OC_G, BLOCK_OC)
        c1_s, taps = HP.to(tl.int64) * WP * C0, KH * KW
        w_c1_s = taps.to(tl.int64) * ws
        for task in range(pid, N * G * n_oc * n_p, nprog):
            p_b, rem = task % n_p, task // n_p
            oc_b, rem = rem % n_oc, rem // n_oc
            g, n = rem % G, rem // G
            p0, oc0 = p_b * BLOCK_M, oc_b * BLOCK_OC
            x_ng = XP_ptr + (n.to(tl.int64) * G + g) * C1 * c1_s
            wg0 = WT_ptr + g.to(tl.int64) * C1 * w_c1_s
            wt_g = wg0 + c0_ar[:, None] * OC_PAD + (oc0 + oc_ar)[None, :]
            if STRIDE_MODE == _STRIDE_TWO_1D:
                xb = (p0 + m_ar) * 2
            elif STRIDE_MODE:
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
            yp = Y_ptr + (n.to(tl.int64) * G + g) * (n_p * BLOCK_M) * OC_PAD
            tl.store(
                yp
                + (p0 + m_ar).to(tl.int64)[:, None] * OC_PAD
                + (oc0 + oc_ar)[None, :],
                acc,
            )


# Crop the direct NCHW result or transpose the packed output and add bias.
@triton.jit(do_not_specialize="N G OC_G OC_PAD WP OH OW Y_FS Y_RS".split())
def _conv_mode_unpack(
    Y_ptr,
    BIAS_ptr,
    Y_out_ptr,
    N,
    G,
    OC_G,
    OC_PAD,
    WP,
    OH,
    OW,
    Y_FS,
    Y_RS,
    HAS_BIAS: tl.constexpr,
    SINGLE_OC_TILE: tl.constexpr,
    CROP_NCHW: tl.constexpr,
    BLOCK_W: tl.constexpr,
    BLOCK_OC: tl.constexpr,
    R_STEP: tl.constexpr,
):
    pid, nprog = tl.program_id(0), tl.num_programs(0)
    n_wb, n_hb, plane = tl.cdiv(OW, BLOCK_W), tl.cdiv(OH, R_STEP), OH * OW
    o: tl.constexpr = (1, 0)
    b01: tl.constexpr = (0, 1)
    y_dt = Y_out_ptr.dtype.element_ty

    if CROP_NCHW:
        bs: tl.constexpr = (R_STEP, BLOCK_W)
        for task in range(pid, N * OC_G * n_hb * n_wb, nprog):
            wb, rem = task % n_wb, task // n_wb
            hb, rem = rem % n_hb, rem // n_hb
            oc, n = rem % OC_G, rem // OC_G
            r0, w0 = hb * R_STEP, wb * BLOCK_W
            sp = Y_ptr + (n.to(tl.int64) * OC_PAD + oc) * Y_FS
            bp = tl.make_block_ptr(sp, (OH, WP), (WP, 1), (r0, w0), bs, o)
            val = tl.load(bp, boundary_check=b01)
            if HAS_BIAS:
                val = val.to(tl.float32) + tl.load(BIAS_ptr + oc).to(tl.float32)
            dp = Y_out_ptr + (n.to(tl.int64) * OC_G + oc) * plane
            db = tl.make_block_ptr(dp, (OH, OW), (OW, 1), (r0, w0), bs, o)
            tl.store(db, val.to(y_dt), boundary_check=b01)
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
            src = Y_ptr + (n.to(tl.int64) * G + g) * Y_FS * OC_PAD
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


@triton.jit(
    do_not_specialize="tasks oc ci filters h w oh ow kh kw sh sw dh dw pt pl".split()
)
def _conv_mode_vector(
    X,
    W,
    B,
    Y,
    tasks,
    oc,
    ci,
    filters,
    h,
    w,
    oh,
    ow,
    kh,
    kw,
    sh,
    sw,
    dh,
    dw,
    pt,
    pl,
    HAS_BIAS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # Vector FP32 for windows outside Load3D's tiling or instruction limits.
    # A task owns one output channel and a flat block of spatial positions.
    tiles = tl.cdiv(oh * ow, BLOCK_M)
    size = ci * kh * kw
    for task in range(tl.program_id(0), tasks, tl.num_programs(0)):
        chan = task // tiles
        f = chan % oc
        p = task % tiles * BLOCK_M + tl.arange(0, BLOCK_M)
        row = p // ow * sh - pt
        col = p % ow * sw - pl
        x = X + (chan // filters).to(tl.int64) * ci * h * w
        weight = W + f.to(tl.int64) * size
        acc = tl.full((BLOCK_M,), 0.0, tl.float32)
        for k in range(0, size, BLOCK_K):
            idx = k + tl.arange(0, BLOCK_K)
            r = row[:, None] + ((idx // kw) % kh)[None, :] * dh
            c = col[:, None] + (idx % kw)[None, :] * dw
            channel = (idx // (kh * kw)).to(tl.int64)
            offset = (channel[None, :] * h + r) * w + c
            valid = (r >= 0) & (r < h) & (c >= 0) & (c < w) & (idx[None, :] < size)
            # Ascend may issue the scalar gather before selecting masked
            # values. At the start of an allocation a left halo would then
            # read unmapped GM. Give every inactive lane an in-bounds address.
            safe = tl.where(valid, offset, 0)
            a = tl.where(valid, tl.load(x + safe), 0.0)
            b = tl.load(weight + idx, idx < size, 0.0)
            acc += tl.sum(a * b[None, :], axis=1)
        if HAS_BIAS:
            acc += tl.load(B + f)
        tl.store(Y + chan.to(tl.int64) * oh * ow + p, acc, p < oh * ow)


def _vector(x, w, bias, stride, pad, dilation, groups, oh, ow, cores):
    n, _, h, width = x.shape
    oc, ci, kh, kw = w.shape
    y = x.new_empty((n, oc, oh, ow))
    m = 32
    k = min(128, triton.next_power_of_2(ci * kh * kw))
    tasks = n * oc * triton.cdiv(oh * ow, m)
    _conv_mode_vector[(min(cores, tasks),)](
        x,
        w,
        bias if bias is not None else y,
        y,
        tasks,
        oc,
        ci,
        oc // groups,
        h,
        width,
        oh,
        ow,
        kh,
        kw,
        *stride,
        *dilation,
        pad[0],
        pad[2],
        bias is not None,
        m,
        k,
    )
    return y


def _input_pack_tiles(h, w, padded_w, no_pad, bytes_per_position):
    """Return the packing mode, block width, rows and tasks per channel plane."""
    # Leave space for two input tiles, two transposes and the weight tile.
    capacity = min(512, _PACK_TILE_BYTES // bytes_per_position)
    if no_pad:
        plane = h * w
        width = 32 if plane < 128 else min(capacity, 1 << (plane.bit_length() - 1))
        return _PACK_FLAT, width, 1, triton.cdiv(plane, width)
    if padded_w <= 32:
        rows = 12 if h <= 24 else 8
        return _PACK_NARROW, 32, rows, triton.cdiv(h, rows)
    width = min(capacity, 256, max(64, triton.next_power_of_2(w)))
    tiles = triton.cdiv(h, 8) * triton.cdiv(w, width)
    return _PACK_PADDED, width, 8, tiles


def _conv2d_core(x, w, bias, stride, pad_tblr, dilation, groups):
    """Select Load3D, the FP32 vector fallback or the packed Triton kernels."""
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
    if N == 0 or OC == 0 or OH == 0 or OW == 0:
        return x.new_empty((N, OC, OH, OW))

    num_aic, num_aiv = _get_core_counts()
    OC_G = OC // groups
    # After depth folding, eight channels per group fill one FP32 Load3D
    # block. Widen while packing and round only after the bias addition.
    small_group = bias is not None and groups > 1 and CI_G <= 16 and OC_G <= 16
    load3d_dtype = torch.float32 if small_group else x.dtype
    # Load3D handles the halo in L1, so the dense 3x3 path needs neither
    # a padded input nor separate global loads for all nine filter taps.
    dense_3x3 = KH == KW == 3 and groups == 1 and OC <= 32
    large_window = (dense_3x3 or KH == KW == 5) and bias is None and H * W >= 4096
    if load3d_dtype == torch.float32 or large_window:
        arch = triton.runtime.driver.active.get_current_target().arch
        backend = _load3d_backend(arch)
        if backend:
            from ._convolution_mode_cube import convolution_cube

            result = convolution_cube(
                x,
                w,
                bias,
                stride,
                pad_tblr,
                dilation,
                groups,
                OH,
                OW,
                (num_aic, num_aiv),
                load3d_dtype,
                backend,
            )
            if result is not None:
                return result
        if x.dtype == torch.float32 and arch.startswith("Ascend910B"):
            return _vector(
                x, w, bias, stride, pad_tblr, dilation, groups, OH, OW, num_aiv
            )

    return _conv2d_packed(
        x,
        w,
        bias,
        stride,
        pad_tblr,
        dilation,
        groups,
        (OH, OW),
        (num_aic, num_aiv),
        small_group,
    )


def _conv2d_packed(
    x, w, bias, stride, pad, dilation, groups, output_hw, cores, small_group
):
    """Choose the input layout and launch pack, convolution and writeback."""
    N, _, H, W = x.shape
    OC, CI_G, KH, KW = w.shape
    SH, SW = stride
    DH, DW = dilation
    pt, pb, pl, pr = pad
    HP, WP = H + pt + pb, W + pl + pr
    OH, OW = output_hw
    num_aic, num_aiv = cores
    OC_G = OC // groups
    elem = x.element_size()
    has_b = bias is not None

    # The specialized 3x3 kernels require a single input and output
    # channel block. All other channel counts use the grouped reduction.
    use_64_channels = CI_G > 32 if elem == 2 else CI_G >= 64
    c0 = 64 if use_64_channels else (32 if CI_G > 16 else 16)
    C1 = triton.cdiv(CI_G, c0)
    boc = 16 if small_group or (x.dtype == torch.float32 and OC_G <= 16) else 32
    oc_pad = triton.cdiv(OC_G, boc) * boc
    taps = KH * KW
    no_pad = pt == pb == pl == pr == 0
    stride_mode = _STRIDE_GENERAL if SH > 1 or SW > 1 else 0
    if OH == 1 and SW == 2:
        stride_mode = _STRIDE_TWO_1D
    single_tile = groups == 1 and C1 == 1 and OC_G <= boc
    flat_3x3 = single_tile and not stride_mode and KH == KW == 3
    output_dtype = torch.float32 if has_b else x.dtype
    direct = flat_3x3 and no_pad and H * W >= 4096 and output_dtype == x.dtype
    store_width = min(256, max(32, triton.next_power_of_2(OW)))
    fused_width = 0
    weight_taps = 32 if taps > 16 else 16

    if direct:
        # Read NCHW directly and transpose only the weights. Full-width
        # 16-bit tiles can also crop the result in the Cube kernel.
        mode = _CONV_NCHW_3X3
        pack_mode = _PACK_WEIGHTS_ONLY
        pack_width, pack_rows, weight_channels = 32, 1, 4
        pack_tasks = oc_pad
        packed_x = x
        packed_w = w.new_empty((taps, oc_pad, c0))
        strides = x.stride()[:2]
        block_m = 1024 if elem == 2 else 512
        positions = OH * WP
        tiles = triton.cdiv(positions, block_m)
        cube_tasks = N * tiles
        plane_stride, row_stride = tiles * block_m, WP
        store_rows = min(128, max(32, triton.next_power_of_2(OH)))
        if elem == 2 and WP in (64, 128, 256):
            fused_width = WP
        shape = (N, OC, OH, OW) if fused_width else (N, oc_pad, plane_stride)
        result = x.new_empty(shape, dtype=output_dtype)
    else:
        strides = stride
        store_rows = 12 if OH <= 32 else 8
        if flat_3x3:
            # The nine taps share one set of weights across the batch.
            mode = _CONV_FLAT_3X3
            positions = N * HP * WP
            plane_stride, row_stride = HP * WP, WP
            block_m = 1024 if output_dtype.itemsize == 2 and HP * WP <= 1024 else 512
            cube_tasks = triton.cdiv(positions, block_m)
            result_size = cube_tasks * block_m * oc_pad
        else:
            mode = _CONV_GENERAL
            row_stride = OW if stride_mode else WP
            positions = OH * row_stride
            block_m = 512 if output_dtype.itemsize == 2 and not stride_mode else 256
            if small_group and stride_mode == _STRIDE_GENERAL and positions <= 128:
                block_m = 128
            tiles = triton.cdiv(positions, block_m)
            plane_stride = tiles * block_m
            cube_tasks = N * groups * triton.cdiv(OC_G, boc) * tiles
            result_size = N * groups * plane_stride * oc_pad

        # The last spatial tile reads a complete block even when the
        # epilogue discards its tail. Reserve the halo and the stride span.
        span = 2 * block_m if stride_mode == _STRIDE_TWO_1D else block_m
        halo = KH * DH * WP + KW * DW + span + 64
        # Keep 16-bit operands in their original type for tl.dot. Widening
        # here would expose unaligned groups to a previous native HF32 call.
        packed_x = x.new_empty((N * groups * C1 * HP * WP + halo) * c0)
        packed_w = w.new_empty((groups, C1, taps, c0, oc_pad))
        result = x.new_empty(result_size + store_width * oc_pad, dtype=output_dtype)
        pack_mode, pack_width, pack_rows, input_tiles = _input_pack_tiles(
            H, W, WP, no_pad, elem * c0
        )
        weight_channels = 2 if c0 < 32 else (8 if pack_mode == _PACK_NARROW else 4)
        weight_tiles = (
            triton.cdiv(c0, weight_channels)
            * triton.cdiv(oc_pad, boc)
            * triton.cdiv(taps, weight_taps)
        )
        pack_tasks = groups * C1 * (N * input_tiles + weight_tiles)

    # All modes use the same group counts and padded output channels.
    channels = (N, groups, CI_G, C1)
    _conv_mode_pack[(min(num_aiv, pack_tasks),)](
        x,
        packed_x,
        w,
        packed_w,
        *channels,
        H,
        W,
        HP,
        WP,
        pt,
        pl,
        OC_G,
        oc_pad,
        taps,
        *x.stride()[:3],
        pack_mode,
        c0,
        pack_width,
        pack_rows,
        weight_taps,
        boc,
        weight_channels,
    )
    _conv_mode_aic[(min(num_aic, cube_tasks),)](
        packed_x,
        packed_w,
        result,
        *channels,
        OC_G,
        oc_pad,
        HP,
        WP,
        OH,
        OW,
        KH,
        KW,
        DH,
        DW,
        positions,
        *strides,
        boc,
        block_m,
        c0,
        mode,
        stride_mode,
        fused_width,
        multibuffer=bool(mode == _CONV_GENERAL),
    )
    if fused_width:
        return result

    out = x.new_empty((N, OC, OH, OW))
    store_channels = OC if direct else groups * triton.cdiv(OC_G, boc)
    store_tasks = (
        N * store_channels * triton.cdiv(OH, store_rows) * triton.cdiv(OW, store_width)
    )
    _conv_mode_unpack[(min(num_aiv, store_tasks),)](
        result,
        bias if has_b else out,
        out,
        N,
        groups,
        OC_G,
        oc_pad,
        WP,
        OH,
        OW,
        plane_stride,
        row_stride,
        has_b,
        oc_pad == boc,
        direct,
        store_width,
        boc,
        store_rows,
    )
    return out


# Fold depth windows or restore NCDHW. Each task copies contiguous pixels
# from one plane and zero-fills out-of-range depth positions.
@triton.jit
def _copy_planes_kernel(
    X, Y, B, C, K, P, SN, SC, STEP, DIL, D, FRONT, TILES, BLOCK: tl.constexpr
):
    np = tl.cdiv(P, BLOCK)
    for i in range(tl.program_id(0), TILES, tl.num_programs(0)):
        t = i // np
        k = t % K
        c = t // K % C
        b = t // (K * C) % B
        n = t // (K * C * B)
        p = i % np * BLOCK + tl.arange(0, BLOCK)
        d = b * STEP + k * DIL - FRONT
        if d >= 0 and d < D:
            base = n.to(tl.int64) * SN + c.to(tl.int64) * SC + d.to(tl.int64) * P
            val = tl.load(X + base + p, mask=p < P, other=0)
        else:
            val = tl.full((BLOCK,), 0, X.dtype.element_ty)
        tl.store(Y + t.to(tl.int64) * P + p, val, mask=p < P)


def _depth_copy(x, planes, kernel, step, dil, front, cores):
    n, c, depth, h, w = x.shape
    dst = x.new_empty((n, planes, c, kernel, h, w))
    block = 1024
    tiles = n * planes * c * kernel * triton.cdiv(h * w, block)
    if tiles:
        _copy_planes_kernel[(min(tiles, cores),)](
            x,
            dst,
            planes,
            c,
            kernel,
            h * w,
            x.stride(0),
            x.stride(1),
            step,
            dil,
            depth,
            front,
            tiles,
            block,
        )
    return dst


def _conv3d(x, w, bias, stride, pads, dilation, groups):
    n, c, depth, h, width = x.shape
    oc, ci, kd, kh, kw = w.shape
    front, back = pads[:2]
    window = dilation[0] * (kd - 1) + 1
    if depth + front + back < window:
        raise RuntimeError("Kernel size can't be greater than actual input size")
    od = (depth + front + back - window) // stride[0] + 1
    # Fold (channel, kernel depth) in weight order within each group.
    # Each output plane becomes a batch item, so Cube accumulates the
    # complete reduction in FP32 and the epilogue adds bias exactly once.
    cores = _get_core_counts()[1]
    folded = _depth_copy(_contiguous(x), od, kd, stride[0], dilation[0], front, cores)
    out = _conv2d_core(
        folded.view(n * od, c * kd, h, width),
        w.view(oc, ci * kd, kh, kw),
        bias,
        stride[1:],
        pads[2:],
        dilation[1:],
        groups,
    )
    planes = out.view(n, od, oc, *out.shape[-2:])
    return _depth_copy(planes, oc, 1, 1, 1, 0, cores).squeeze(3)


def _mode_forward(x, weight, bias, params):
    stride, pads, dilation, groups = params
    ndim = len(stride)
    with torch_device_fn.device(x.device):
        if x.numel() == 0:
            spatial = []
            for i, (size, k, s, d) in enumerate(
                zip(x.shape[2:], weight.shape[2:], stride, dilation)
            ):
                available = size + pads[2 * i] + pads[2 * i + 1] - d * (k - 1) - 1
                if available < 0:
                    raise RuntimeError(
                        "Kernel size can't be greater than actual input size"
                    )
                spatial.append(available // s + 1)
            # ATen preserves an empty channel axis, even with nonempty filters.
            oc = weight.shape[0] if x.shape[1] else 0
            return x.new_empty((x.shape[0], oc, *spatial))
        w = _contiguous(weight)
        b = _contiguous(bias) if bias is not None else None
        if ndim == 3:
            return _conv3d(x, w, b, stride, pads, dilation, groups)
        if ndim == 1:
            x, w = x.unsqueeze(2), w.unsqueeze(2)
            stride, dilation = (1, *stride), (1, *dilation)
            pads = (0, 0, *pads)
        out = _conv2d_core(_contiguous(x), w, b, stride, pads, dilation, groups)
        return out.squeeze(2) if ndim == 1 else out


def _mode_vjp(dy, x, w, params, mask):
    from flag_gems.ops.convolution_backward import (
        _bias_gradient,
        _input_gradient,
        _weight_gradient,
    )

    dx = x.new_empty(x.shape) if mask[0] else None
    dw = w.new_empty(w.shape) if mask[1] else None
    db = dy.new_empty((w.size(0),)) if mask[2] else None
    if not x.numel():
        from .zeros import zero_

        for grad in (dw, db):
            if grad is not None and grad.numel():
                zero_(grad)
        return dx, dw, db

    # A preceding native HF32 call can affect tl.dot even with allow_tf32=False.
    # Use the shared Triton vector reductions, which accumulate in FP32. They
    # take the actual output extents, so asymmetric SAME needs only the leading
    # padding to map each output coordinate back to the original input.
    stride, pads, dilation, groups = params
    ndim = len(stride)
    ones = (1,) * (3 - ndim)
    zeros = (0,) * (3 - ndim)

    def strides(t):
        return (*t.stride()[:2], *zeros, *t.stride()[2:])

    i, o, k = (ones + tuple(t.shape[2:]) for t in (x, dy, w))
    dims = (x.size(0), x.size(1), w.size(0), groups, *i, *o, *k)
    steps = (*ones, *stride, *zeros, *pads[::2], *ones, *dilation)
    sizes = (math.prod(o), math.prod(k))
    # The strided operands may be views into a much larger allocation.
    acc, index = tl.float32, tl.int64
    if dx is not None:
        _input_gradient[(triton.cdiv(x.numel(), 8),)](
            dy,
            w,
            dx,
            *dims,
            math.prod(i),
            *sizes,
            *steps,
            *strides(dy),
            *strides(w),
            *strides(dx),
            False,
            acc,
            index,
            8,
            128,
        )
    if dw is not None:
        _weight_gradient[(triton.cdiv(w.numel(), 8), 1)](
            x,
            dy,
            dw,
            *dims,
            *sizes,
            *steps,
            *strides(x),
            *strides(dy),
            *strides(dw),
            acc,
            index,
            8,
            128,
            1,
        )
    if db is not None:
        _bias_gradient[(db.numel(),)](
            dy,
            db,
            x.size(0),
            *o,
            math.prod(o),
            *strides(dy),
            1,
            acc,
            index,
            1024,
        )
    return dx, dw, db


class _ModeBackward(torch.autograd.Function):
    @staticmethod
    def forward(ctx, dy, x, w, params, mask):
        ctx.save_for_backward(dy, x, w)
        ctx.params = params
        ctx.set_materialize_grads(False)
        with torch_device_fn.device(x.device):
            return _mode_vjp(dy, x, w, params, mask)

    @staticmethod
    def backward(ctx, ddx, ddw, ddb):
        # The input and weight gradients are bilinear in the other operand
        # and dY. Reuse the same grouped convolution for the mixed derivatives.
        dy, x, w = ctx.saved_tensors
        params = ctx.params
        need_y, need_x, need_w = ctx.needs_input_grad[:3]
        ddy = dx = dw = None
        with torch_device_fn.device(x.device):
            if need_y:
                if ddx is not None and ddw is not None:
                    from flag_gems.ops.to import to_copy

                    from .add import add

                    # Sum both terms in FP32 and round once. Separately rounded
                    # FP16/BF16 convolutions lose accuracy when the terms cancel.
                    def widen(t):
                        if t is None or t.dtype == torch.float32:
                            return t
                        return to_copy(t, dtype=torch.float32)

                    a = _Mode.apply(widen(ddx), widen(w), widen(ddb), params)
                    b = _Mode.apply(widen(x), widen(ddw), None, params)
                    ddy = add(a, b)
                    if dy.dtype != torch.float32:
                        ddy = to_copy(ddy, dtype=dy.dtype)
                elif ddx is not None:
                    ddy = _Mode.apply(ddx, w, ddb, params)
                elif ddw is not None:
                    ddy = _Mode.apply(x, ddw, ddb, params)
                if ddy is None and ddb is not None:
                    if dy.numel():
                        ddy = ddb.view(1, -1, *((1,) * (dy.ndim - 2))).expand_as(dy)
                    else:
                        ddy = dy.new_empty(dy.shape)
            mask = (need_x and ddw is not None, need_w and ddx is not None, False)
            if any(mask):
                dx, dw, _ = _ModeBackward.apply(
                    dy, ddx if mask[1] else x, ddw if mask[0] else w, params, mask
                )
        return ddy, dx, dw, None, None


class _Mode(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, bias, params):
        ctx.save_for_backward(x, w)
        ctx.params = params
        return _mode_forward(x, w, bias, params)

    @staticmethod
    def backward(ctx, grad_output):
        x, w = ctx.saved_tensors
        grads = _ModeBackward.apply(
            grad_output, x, w, ctx.params, ctx.needs_input_grad[:3]
        )
        return *grads, None


def _convolution_mode(input, weight, bias, stride, padding, dilation, groups):
    """Apply a grouped 1D, 2D or 3D convolution with same or valid padding."""
    logger.debug("GEMS_ASCEND _CONVOLUTION_MODE")
    if padding not in ("same", "valid"):
        raise ValueError(f"Invalid padding string: {padding!r}")
    ndim = weight.ndim - 2
    if ndim not in (1, 2, 3):
        raise ValueError(f"Unsupported convolution with {ndim} spatial dimensions")

    stride = _norm_tuple(stride, ndim, "stride")
    dilation = _norm_tuple(dilation, ndim, "dilation")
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

    if weight.shape[0] == 0 or min(weight.shape[2:]) == 0:
        raise RuntimeError("Expected positive output channel count and kernel sizes")
    if bias is not None and bias.shape != (weight.shape[0],):
        raise RuntimeError(f"Expected 1D bias with {weight.shape[0]} elements")
    for name, t in (("weight", weight), ("bias", bias)):
        if t is not None and (t.device != x.device or t.dtype != x.dtype):
            raise RuntimeError(f"{name} must have the same device and dtype as input")
    if x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise TypeError(f"Unsupported convolution dtype: {x.dtype}")

    pads = []
    for k, d in zip(weight.shape[2:], dilation):
        total = d * (k - 1) if padding == "same" else 0
        pads.extend((total // 2, total - total // 2))

    params = stride, tuple(pads), dilation, groups
    if torch.is_grad_enabled() and (
        x.requires_grad
        or weight.requires_grad
        or (bias is not None and bias.requires_grad)
    ):
        out = _Mode.apply(x, weight, bias, params)
    else:
        out = _mode_forward(x, weight, bias, params)
    return out.squeeze(0) if unbatched else out
