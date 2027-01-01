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
from functools import lru_cache

import torch
import triton
import triton.experimental.tle as tle
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)

# Continuous UB capacity thresholds on Ascend 910B/910C (192 KB UB).
_REAL_F32_UB_MAX = 64
_COMPLEX_C64_UB_MAX = 64
_COMPLEX_C128_UB_MAX = 8


@lru_cache(maxsize=None)
def _get_vectorcore_count(device_index: int) -> int:
    props = triton.runtime.driver.active.utils.get_device_properties(device_index)
    if isinstance(props, dict):
        cores = props.get("num_vectorcore") or props.get("num_aicore")
    else:
        cores = getattr(props, "num_vectorcore", None) or getattr(
            props, "multi_processor_count", None
        )
    return int(cores) if cores else 1


# ---------------------------------------------------------------------------
# Double-Float (df64: hi_f32 + lo_f32, ~48-bit precision) primitives for FP64.
# BiShengIR hivm.hir has no f64 lowering; df64 runs 100% on AIV float32 units.
# ---------------------------------------------------------------------------


@triton.jit
def _two_sum(a, b):
    s = a + b
    v = s - a
    return s, (a - (s - v)) + (b - v)


@triton.jit
def _two_prod(a, b):
    p = a * b
    ca, cb = 4097.0 * a, 4097.0 * b
    ah, bh = ca - (ca - a), cb - (cb - b)
    al, bl = a - ah, b - bh
    return p, ((ah * bh - p) + ah * bl + al * bh) + al * bl


@triton.jit
def _df_add(ah, al, bh, bl):
    sh, sl = _two_sum(ah, bh)
    th, tl_ = _two_sum(al, bl)
    sh, e = _two_sum(sh, sl + th)
    return _two_sum(sh, e + tl_)


@triton.jit
def _df_sub(ah, al, bh, bl):
    return _df_add(ah, al, -bh, -bl)


@triton.jit
def _df_mul(ah, al, bh, bl):
    ph, pl = _two_prod(ah, bh)
    return _two_sum(ph, pl + (ah * bl + al * bh))


@triton.jit
def _df_div(ah, al, bh, bl):
    q1 = ah / bh
    p1h, p1l = _df_mul(q1, 0.0, bh, bl)
    rh, rl = _df_sub(ah, al, p1h, p1l)
    return _two_sum(q1, (rh + rl) / bh)


@triton.jit
def _df_sqrt(xh, xl):
    r0 = tl.sqrt(xh)
    r2h, r2l = _two_prod(r0, r0)
    rh, rl = _df_sub(xh, xl, r2h, r2l)
    return _two_sum(r0, (rh + rl) / (2.0 * r0))


@triton.jit
def _df_cmul(arh, arl, aih, ail, brh, brl, bih, bil):
    r1h, r1l = _df_mul(arh, arl, brh, brl)
    r2h, r2l = _df_mul(aih, ail, bih, bil)
    i1h, i1l = _df_mul(arh, arl, bih, bil)
    i2h, i2l = _df_mul(aih, ail, brh, brl)
    rh, rl = _df_sub(r1h, r1l, r2h, r2l)
    ih, il = _df_add(i1h, i1l, i2h, i2l)
    return rh, rl, ih, il


@triton.jit
def _df_add_ln2(lsh, lsl, exp_f):
    eh, el = _df_mul(exp_f, 0.0, 0.6931471824645996, -1.904654299957768e-09)
    return _df_add(lsh, lsl, eh, el)


@triton.jit
def _df_log_abs(ph, pl):
    abs_h, abs_l = tl.abs(ph), tl.where(ph < 0.0, -pl, pl)
    ab = abs_h.to(tl.int32, bitcast=True)
    pe = ((ab >> 23) & 0xFF) - 127
    m_raw = ((ab & 0x7FFFFF) | 0x3F800000).to(tl.float32, bitcast=True)
    pe = pe + tl.where(m_raw >= 1.41421356, 1, 0)
    inv_s = ((127 - pe) << 23).to(tl.float32, bitcast=True)
    mh, ml = abs_h * inv_s, abs_l * inv_s
    th, tl_ = _df_div(*_df_sub(mh, ml, 1.0, 0.0), *_df_add(mh, ml, 1.0, 0.0))
    t2h, t2l = _df_mul(th, tl_, th, tl_)
    tail = 1.0 / 7.0 + t2h * (
        1.0 / 9.0 + t2h * (1.0 / 11.0 + t2h * (1.0 / 13.0 + t2h / 15.0))
    )
    sh, sl = _df_mul(t2h, t2l, tail, 0.0)
    sh, sl = _df_add(sh, sl, 0.20000000298023224, -2.9802322387695312e-09)
    sh, sl = _df_mul(t2h, t2l, sh, sl)
    sh, sl = _df_add(sh, sl, 0.3333333432674408, -9.934107462565104e-09)
    sh, sl = _df_add(*_df_mul(t2h, t2l, sh, sl), 1.0, 0.0)
    return _df_add_ln2(*_df_mul(2.0 * th, 2.0 * tl_, sh, sl), pe.to(tl.float32))


@triton.jit
def _f64_exp11(bits_i64):
    return (((bits_i64 >> 32) & 0xFFFFFFFF).to(tl.int32) >> 20) & 0x7FF


@triton.jit
def _f64_bits_to_df(bits_i64, exp_shift):
    hi32 = ((bits_i64 >> 32) & 0xFFFFFFFF).to(tl.int32)
    lo32 = (bits_i64 & 0xFFFFFFFF).to(tl.int32)
    sb, exp11, m20 = hi32 & (-2147483648), (hi32 >> 20) & 0x7FF, hi32 & 0xFFFFF
    iz = (exp11 == 0) & (m20 == 0) & (lo32 == 0)
    isp = exp11 == 0x7FF
    ina = isp & ((m20 != 0) | (lo32 != 0))
    ii = isp & (~ina)
    e32 = exp11 - 1023 - exp_shift + 127
    m23 = (m20 << 3) | ((lo32 >> 29) & 0x7)
    ve = (e32 > 0) & (e32 < 255) & (exp11 > 0) & (~isp)
    hi_f = tl.where(ve, sb | (e32 << 23) | m23, 0).to(tl.float32, bitcast=True)
    u29 = lo32 & 0x1FFFFFFF
    s1 = (tl.maximum(1, tl.minimum(254, e32 - 26)) << 23).to(tl.float32, bitcast=True)
    lo_mag = s1 * (
        (u29 >> 14).to(tl.float32) * 0.000244140625
        + (u29 & 0x3FFF).to(tl.float32) * 1.4901161193847656e-08
    )
    lo_f = tl.where(ve & (e32 > 26), tl.where(sb != 0, -1.0, 1.0) * lo_mag, 0.0)
    inf_v = tl.where(sb != 0, -float("inf"), float("inf"))
    hi_f = tl.where(iz, 0.0, tl.where(ii, inf_v, tl.where(ina, float("nan"), hi_f)))
    return hi_f, tl.where(ve, lo_f, 0.0)


@triton.jit
def _df_to_f64_bits(hi_f, lo_f):
    h, lo = _two_sum(hi_f, lo_f)
    hb = h.to(tl.int32, bitcast=True)
    sign64 = ((hb & (-2147483648)).to(tl.int64) & 0x80000000) << 32
    e32, m23 = (hb >> 23) & 0xFF, hb & 0x7FFFFF
    iz, isp = (e32 == 0) & (m23 == 0), e32 == 0xFF
    eu = e32 - 127
    eu1 = eu // 2
    s1 = ((153 - eu1) << 23).to(tl.float32, bitcast=True)
    s2 = ((153 - (eu - eu1)) << 23).to(tl.float32, bitcast=True)
    df = lo * tl.where(h < 0.0, -1.0, 1.0) * s1 * s2
    delta = tl.where(df >= 0.0, (df + 0.5).to(tl.int64), (df - 0.5).to(tl.int64))
    base = ((e32 + 896).to(tl.int64) << 52) | (m23.to(tl.int64) << 29)
    norm = sign64 | (base + tl.where((e32 > 0) & (e32 < 255), delta, 0))
    spec = tl.where(m23 != 0, 0x7FF8000000000000, sign64 | 0x7FF0000000000000)
    return tl.where(iz, sign64, tl.where(isp, spec, norm))


@triton.jit
def _select_log_val(lsh, zc, nc, ic):
    v = tl.where(ic > 0.0, float("inf"), lsh)
    return tl.where(nc > 0.0, float("nan"), tl.where(zc > 0.0, -float("inf"), v))


@triton.jit
def _store_real_det(
    s_out, l_out, b, lsh, lsl, neg_c, swap_i, zc, nc, ic, IS_DF64: tl.constexpr
):
    par = (neg_c.to(tl.int32) + swap_i) % 2
    sf = tl.where((zc > 0.0) | (nc > 0.0), 0.0, tl.where(par == 0, 1.0, -1.0))
    lsh = _select_log_val(lsh, zc, nc, ic)
    if IS_DF64:
        lsl = tl.where((nc > 0.0) | (zc > 0.0) | (ic > 0.0), 0.0, lsl)
        tl.store(s_out + b, _df_to_f64_bits(sf, 0.0))
        tl.store(l_out + b, _df_to_f64_bits(lsh, lsl))
    else:
        tl.store(s_out + b, sf)
        tl.store(l_out + b, lsh)


@triton.jit
def _pick_pivot_row(mag, act, rf, kf, BLOCK_N: tl.constexpr):
    ac = tl.where((act > 0.0) & (mag == mag), mag, -1.0)
    pval = tl.max(ac, axis=0)
    pf = tl.min(tl.where(ac == pval, rf, float(BLOCK_N)), axis=0)
    pf = tl.where(pf >= float(BLOCK_N), kf, pf)
    return pf, pf.to(tl.int32)


@triton.jit
def _row_slice(mat, row_idx, BLOCK_N: tl.constexpr):
    sl = tle.dsa.extract_slice(mat, (row_idx, 0), (1, BLOCK_N), (1, 1))
    return tl.reshape(sl, (BLOCK_N,))


@triton.jit
def _elem_slice(vec, idx):
    return tl.sum(tle.dsa.extract_slice(vec, (idx,), (1,), (1,)), axis=0)


@triton.jit
def _swap_rows(Ah, Al, base, k, prow, cols, mask, N, IS_DF64: tl.constexpr):
    rkh = tl.load(Ah + base + k * N + cols, mask=mask, other=0.0)
    rph = tl.load(Ah + base + prow * N + cols, mask=mask, other=0.0)
    tl.store(Ah + base + k * N + cols, rph, mask=mask)
    tl.store(Ah + base + prow * N + cols, rkh, mask=mask)
    if IS_DF64:
        rkl = tl.load(Al + base + k * N + cols, mask=mask, other=0.0)
        rpl = tl.load(Al + base + prow * N + cols, mask=mask, other=0.0)
        tl.store(Al + base + k * N + cols, rpl, mask=mask)
        tl.store(Al + base + prow * N + cols, rkl, mask=mask)
        return rph, rpl
    return rph, rph


# ---------------------------------------------------------------------------
# Kernel 1: UB-resident Real FP32 LU (N <= 64) with Virtual Pivoting & TLE
# ---------------------------------------------------------------------------


@libentry()
@triton.jit(do_not_specialize=["batch_size", "N"])
def _slogdet_real_ub_kernel(
    A_ptr, sign_out, log_out, batch_size, N, BLOCK_N: tl.constexpr
):
    pid, nprog = tl.program_id(0), tl.num_programs(0)
    rows, cols = tl.arange(0, BLOCK_N), tl.arange(0, BLOCK_N)
    rf, cf, nf = rows.to(tl.float32), cols.to(tl.float32), N.to(tl.float32)
    lmask = (rows[:, None] < N) & (cols[None, :] < N)
    mstride = N.to(tl.int64) * N.to(tl.int64)
    loffs = rows[:, None] * N + cols[None, :]

    for b in range(pid, batch_size, nprog):
        base = b.to(tl.int64) * mstride
        act = (rf < nf).to(tl.float32)
        inv_v = tl.zeros([BLOCK_N], dtype=tl.float32)
        neg_c = tl.zeros((), dtype=tl.float32)
        zc = tl.zeros((), dtype=tl.float32)
        ic = tl.zeros((), dtype=tl.float32)
        lsum = tl.zeros((), dtype=tl.float32)

        work = tl.load(A_ptr + base + loffs, mask=lmask, other=0.0)
        nc = tl.sum(tl.where(lmask & (work != work), 1.0, 0.0))
        work_T = tl.trans(work)

        for k in range(N):
            kf = k.to(tl.float32)
            ck = _row_slice(work_T, k, BLOCK_N)
            pf, pi = _pick_pivot_row(tl.abs(ck), act, rf, kf, BLOCK_N)
            inv_v = inv_v + act * (rf < pf).to(tl.float32)
            piv = _elem_slice(ck, pi)
            iz, ii, ina = piv == 0.0, tl.abs(piv) == float("inf"), piv != piv
            isp = iz | ii | ina
            spiv = tl.where(isp, 1.0, piv)
            neg_c += tl.where(piv < 0.0, 1.0, 0.0)
            zc += tl.where(iz, 1.0, 0.0)
            ic += tl.where(ii, 1.0, 0.0)
            nc += tl.where(ina, 1.0, 0.0)
            lsum += tl.log(tl.abs(spiv))
            act = act * (1.0 - (rf == pf).to(tl.float32))
            m = ck * (tl.where(isp, 0.0, 1.0 / spiv) * act)
            urow = tl.where(cf > kf, _row_slice(work, pi, BLOCK_N), 0.0)
            work = work - m[:, None] * urow[None, :]
            work_T = work_T - urow[:, None] * m[None, :]

        sw = tl.sum(inv_v, axis=0).to(tl.int32)
        _store_real_det(sign_out, log_out, b, lsum, 0.0, neg_c, sw, zc, nc, ic, False)


# ---------------------------------------------------------------------------
# Kernel 2: UB-resident Complex LU (complex64 N <= 64, complex128 N <= 16)
# ---------------------------------------------------------------------------


@libentry()
@triton.jit(do_not_specialize=["batch_size", "N"])
def _slogdet_complex_ub_kernel(
    A_real,
    sign_real_out,
    log_out,
    batch_size,
    N,
    BLOCK_N: tl.constexpr,
    IS_FP64: tl.constexpr,
):
    pid, nprog = tl.program_id(0), tl.num_programs(0)
    rows, cols = tl.arange(0, BLOCK_N), tl.arange(0, BLOCK_N)
    rf, cf, nf = rows.to(tl.float32), cols.to(tl.float32), N.to(tl.float32)
    lmask = (rows[:, None] < N) & (cols[None, :] < N)
    mstride = N.to(tl.int64) * N.to(tl.int64)
    loffs = rows[:, None] * N + cols[None, :]

    for b in range(pid, batch_size, nprog):
        flat = b.to(tl.int64) * mstride + loffs
        act = (rf < nf).to(tl.float32)
        inv_v = tl.zeros([BLOCK_N], dtype=tl.float32)
        zc, ic = tl.zeros((), dtype=tl.float32), tl.zeros((), dtype=tl.float32)

        if IS_FP64:
            r_re = tl.load(A_real + 2 * flat, mask=lmask, other=0)
            r_im = tl.load(A_real + 2 * flat + 1, mask=lmask, other=0)
            er, ei = _f64_exp11(r_re), _f64_exp11(r_im)
            er_v = tl.where(lmask & (er > 0) & (er < 0x7FF), er, 0)
            ei_v = tl.where(lmask & (ei > 0) & (ei < 0x7FF), ei, 0)
            rmax = tl.max(tl.maximum(er_v, ei_v), axis=1)
            rsh = tl.where((rows < N) & (rmax > 0), rmax - 1023, 0)
            ssh = tl.sum(rsh, axis=0)
            reh, rel = _f64_bits_to_df(r_re, rsh[:, None])
            imh, iml = _f64_bits_to_df(r_im, rsh[:, None])
            nc = tl.zeros((), dtype=tl.float32)
            lsh, lsl = tl.zeros((), dtype=tl.float32), tl.zeros((), dtype=tl.float32)
            arh = tl.full((), 1.0, dtype=tl.float32)
            arl = tl.zeros((), dtype=tl.float32)
            aih, ail = tl.zeros((), dtype=tl.float32), tl.zeros((), dtype=tl.float32)

            for k in range(N):
                kf = k.to(tl.float32)
                cmk = cf[None, :] == kf
                crh = tl.sum(tl.where(cmk, reh, 0.0), axis=1)
                crl = tl.sum(tl.where(cmk, rel, 0.0), axis=1)
                cih = tl.sum(tl.where(cmk, imh, 0.0), axis=1)
                cil = tl.sum(tl.where(cmk, iml, 0.0), axis=1)
                nc += tl.sum(
                    tl.where((act > 0.0) & ((crh != crh) | (cih != cih)), 1.0, 0.0),
                    axis=0,
                )
                pf, pi = _pick_pivot_row(
                    tl.abs(crh) + tl.abs(cih), act, rf, kf, BLOCK_N
                )
                inv_v = inv_v + act * (rf < pf).to(tl.float32)
                prh, prl = _elem_slice(crh, pi), _elem_slice(crl, pi)
                pih, pil = _elem_slice(cih, pi), _elem_slice(cil, pi)

                mabs = tl.maximum(tl.abs(prh), tl.abs(pih))
                iz = (mabs == 0.0) & (prl == 0.0) & (pil == 0.0)
                ii, ina = mabs == float("inf"), mabs != mabs
                isp = iz | ii | ina
                zc += tl.where(iz, 1.0, 0.0)
                ic += tl.where(ii, 1.0, 0.0)
                nc += tl.where(ina, 1.0, 0.0)
                sm = tl.where(isp, 1.0, mabs)
                ep = ((sm.to(tl.int32, bitcast=True) >> 23) & 0xFF) - 127
                iep = ((127 - ep) << 23).to(tl.float32, bitcast=True)
                srh, srl = tl.where(isp, 1.0, prh * iep), tl.where(isp, 0.0, prl * iep)
                sih, sil = tl.where(isp, 0.0, pih * iep), tl.where(isp, 0.0, pil * iep)
                n2h, n2l = _df_add(
                    *_df_mul(srh, srl, srh, srl), *_df_mul(sih, sil, sih, sil)
                )
                rmh, rml = _df_sqrt(n2h, n2l)
                lh, ll = _df_add_ln2(*_df_log_abs(rmh, rml), ep.to(tl.float32))
                lsh, lsl = _df_add(
                    lsh, lsl, tl.where(isp, 0.0, lh), tl.where(isp, 0.0, ll)
                )
                zrh, zrl = _df_div(srh, srl, rmh, rml)
                zih, zil = _df_div(sih, sil, rmh, rml)
                zrh, zrl = tl.where(isp, 1.0, zrh), tl.where(isp, 0.0, zrl)
                zih, zil = tl.where(isp, 0.0, zih), tl.where(isp, 0.0, zil)
                arh, arl, aih, ail = _df_cmul(arh, arl, aih, ail, zrh, zrl, zih, zil)
                act = act * (1.0 - (rf == pf).to(tl.float32))
                iprh, iprl = _df_div(srh, srl, n2h, n2l)
                ipih, ipil = _df_div(-sih, -sil, n2h, n2l)
                is_ = tl.where(isp, 0.0, iep)
                iprh, iprl, ipih, ipil = iprh * is_, iprl * is_, ipih * is_, ipil * is_
                mrh, mrl, mih, mil = _df_cmul(
                    crh * act, crl * act, cih * act, cil * act, iprh, iprl, ipih, ipil
                )
                urh = tl.where(cf > kf, _row_slice(reh, pi, BLOCK_N), 0.0)
                url = tl.where(cf > kf, _row_slice(rel, pi, BLOCK_N), 0.0)
                uih = tl.where(cf > kf, _row_slice(imh, pi, BLOCK_N), 0.0)
                uil = tl.where(cf > kf, _row_slice(iml, pi, BLOCK_N), 0.0)
                for step in range(4):
                    umr, uur = (step == 0) | (step == 2), (step == 0) | (step == 3)
                    ah_s = tl.where(umr, mrh, mih)[:, None]
                    al_s = tl.where(umr, mrl, mil)[:, None]
                    bh_s = tl.where(uur, urh, uih)[None, :]
                    bl_s = tl.where(uur, url, uil)[None, :]
                    qh, ql = _df_mul(ah_s, al_s, bh_s, bl_s)
                    sgn, is_re = tl.where(step == 1, 1.0, -1.0), step < 2
                    bh_c = tl.where(is_re, reh, imh)
                    bl_c = tl.where(is_re, rel, iml)
                    nh, nl = _df_add(bh_c, bl_c, qh * sgn, ql * sgn)
                    reh, rel = tl.where(is_re, nh, reh), tl.where(is_re, nl, rel)
                    imh, iml = tl.where(is_re, imh, nh), tl.where(is_re, iml, nl)

            lsh, lsl = _df_add_ln2(lsh, lsl, ssh.to(tl.float32))
            par = tl.where((tl.sum(inv_v, axis=0).to(tl.int32) % 2) == 0, 1.0, -1.0)
            sp = tl.where((zc > 0.0) | (nc > 0.0), 0.0, par)
            lsh = _select_log_val(lsh, zc, nc, ic)
            lsl = tl.where((nc > 0.0) | (zc > 0.0) | (ic > 0.0), 0.0, lsl)
            tl.store(sign_real_out + 2 * b, _df_to_f64_bits(arh * sp, arl * sp))
            tl.store(sign_real_out + 2 * b + 1, _df_to_f64_bits(aih * sp, ail * sp))
            tl.store(log_out + b, _df_to_f64_bits(lsh, lsl))
        else:
            re = tl.load(A_real + 2 * flat, mask=lmask, other=0.0)
            im = tl.load(A_real + 2 * flat + 1, mask=lmask, other=0.0)
            nc = tl.sum(tl.where(lmask & ((re != re) | (im != im)), 1.0, 0.0))
            re_T, im_T = tl.trans(re), tl.trans(im)
            lsum = tl.zeros((), dtype=tl.float32)
            are = tl.full((), 1.0, dtype=tl.float32)
            aim = tl.zeros((), dtype=tl.float32)

            for k in range(N):
                kf = k.to(tl.float32)
                cre = _row_slice(re_T, k, BLOCK_N)
                cim = _row_slice(im_T, k, BLOCK_N)
                pf, pi = _pick_pivot_row(
                    tl.abs(cre) + tl.abs(cim), act, rf, kf, BLOCK_N
                )
                inv_v = inv_v + act * (rf < pf).to(tl.float32)
                pre, pim = _elem_slice(cre, pi), _elem_slice(cim, pi)
                mabs = tl.maximum(tl.abs(pre), tl.abs(pim))
                iz, ii, ina = mabs == 0.0, mabs == float("inf"), mabs != mabs
                isp = iz | ii | ina
                sm = tl.where(isp, 1.0, mabs)
                sr, si = tl.where(isp, 1.0, pre / sm), tl.where(isp, 0.0, pim / sm)
                rmod = tl.sqrt(sr * sr + si * si)
                zc += tl.where(iz, 1.0, 0.0)
                ic += tl.where(ii, 1.0, 0.0)
                nc += tl.where(ina, 1.0, 0.0)
                lsum += tl.where(isp, 0.0, tl.log(sm) + tl.log(rmod))
                ir = tl.where(isp, 0.0, 1.0 / rmod)
                zr, zi = tl.where(isp, 1.0, sr * ir), tl.where(isp, 0.0, si * ir)
                are, aim = are * zr - aim * zi, are * zi + aim * zr
                act = act * (1.0 - (rf == pf).to(tl.float32))
                sc = tl.where(isp, 0.0, ir / sm) * act
                crs, cis = cre * sc, cim * sc
                mre, mim = crs * zr + cis * zi, cis * zr - crs * zi
                ure = tl.where(cf > kf, _row_slice(re, pi, BLOCK_N), 0.0)
                uim = tl.where(cf > kf, _row_slice(im, pi, BLOCK_N), 0.0)
                re = re - (mre[:, None] * ure[None, :] - mim[:, None] * uim[None, :])
                im = im - (mre[:, None] * uim[None, :] + mim[:, None] * ure[None, :])
                re_T = re_T - (
                    ure[:, None] * mre[None, :] - uim[:, None] * mim[None, :]
                )
                im_T = im_T - (
                    uim[:, None] * mre[None, :] + ure[:, None] * mim[None, :]
                )

            par = tl.where((tl.sum(inv_v, axis=0).to(tl.int32) % 2) == 0, 1.0, -1.0)
            sp = tl.where((zc > 0.0) | (nc > 0.0), 0.0, par)
            tl.store(sign_real_out + 2 * b, are * sp)
            tl.store(sign_real_out + 2 * b + 1, aim * sp)
            tl.store(log_out + b, _select_log_val(lsum, zc, nc, ic))


# ---------------------------------------------------------------------------
# Kernel 3: Multi-Core Blocked Right-Looking Panel LU
# Handles all float64 matrices (df64 + equilibration) and large float32 (N>128).
# ---------------------------------------------------------------------------


@libentry()
@triton.jit(do_not_specialize=["N", "k0", "pb", "is_last"])
def _slogdet_blocked_lu_kernel(
    A_i64_in,
    Ah,
    Al,
    pivs,
    state,
    sign_out,
    log_out,
    N,
    k0,
    pb,
    is_last,
    STAGE: tl.constexpr,
    IS_DF64: tl.constexpr,
    PANEL: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    if STAGE == 0:
        b = tl.program_id(0).to(tl.int64)
        base = b * N.to(tl.int64) * N.to(tl.int64)
        ssh, nc = tl.zeros((), dtype=tl.int32), tl.zeros((), dtype=tl.float32)
        for r in range(N):
            rmax = tl.zeros((), dtype=tl.int32)
            for c0 in range(0, N, BN):
                c = c0 + tl.arange(0, BN)
                cm = c < N
                e11 = _f64_exp11(tl.load(A_i64_in + base + r * N + c, mask=cm, other=0))
                ev = tl.where(cm & (e11 > 0) & (e11 < 0x7FF), e11, 0)
                rmax = tl.maximum(rmax, tl.max(ev, axis=0))
            rsh = tl.where(rmax > 0, rmax - 1023, 0)
            ssh += rsh
            for c0 in range(0, N, BN):
                c = c0 + tl.arange(0, BN)
                cm = c < N
                raw = tl.load(A_i64_in + base + r * N + c, mask=cm, other=0)
                fh, fl = _f64_bits_to_df(raw, rsh)
                nc += tl.sum(tl.where(cm & (fh != fh), 1.0, 0.0), axis=0)
                tl.store(Ah + base + r * N + c, fh, mask=cm)
                tl.store(Al + base + r * N + c, fl, mask=cm)
        st = b * 8
        tl.store(state + st + tl.arange(0, 8), 0.0)
        tl.store(state + st + 5, nc)
        tl.store(state + st + 7, ssh.to(tl.float32))

    elif STAGE == 1:
        b = tl.program_id(0).to(tl.int64)
        base, st = b * N.to(tl.int64) * N.to(tl.int64), b * 8
        lsh, lsl = tl.load(state + st + 0), tl.load(state + st + 1)
        swc, neg_c = tl.load(state + st + 2), tl.load(state + st + 3)
        zc, nc = tl.load(state + st + 4), tl.load(state + st + 5)
        ic, ssh = tl.load(state + st + 6), tl.load(state + st + 7)
        cp = tl.arange(0, PANEL)
        cmp = cp < pb

        for jj in range(pb):
            k = k0 + jj
            bval = tl.full((), -1.0, dtype=tl.float32)
            brow = tl.full((), k, dtype=tl.int32)
            for i0 in range(k, N, BM):
                r = i0 + tl.arange(0, BM)
                rm = r < N
                col = tl.load(Ah + base + r * N + k, mask=rm, other=0.0)
                nc += tl.sum(tl.where(rm & (col != col), 1.0, 0.0), axis=0)
                ac = tl.where(rm & (col == col), tl.abs(col), -1.0)
                tmax = tl.max(ac, axis=0)
                trow = tl.min(tl.where(ac == tmax, r, N), axis=0)
                better = tmax > bval
                brow = tl.where(better, trow, brow)
                bval = tl.where(better, tmax, bval)

            tl.store(pivs + b * PANEL + jj, brow)
            swc += tl.where(brow != k, 1.0, 0.0)
            rph, rpl = _swap_rows(Ah, Al, base, k, brow, k0 + cp, cmp, N, IS_DF64)
            tl.debug_barrier()

            ph = tl.sum(tl.where(cp == jj, rph, 0.0), axis=0)
            pl = tl.zeros((), dtype=tl.float32)
            if IS_DF64:
                pl = tl.sum(tl.where(cp == jj, rpl, 0.0), axis=0)
            iz, ii, ina = (
                (ph == 0.0) & (pl == 0.0),
                tl.abs(ph) == float("inf"),
                ph != ph,
            )
            isp = iz | ii | ina
            neg_c += tl.where(ph < 0.0, 1.0, 0.0)
            zc += tl.where(iz, 1.0, 0.0)
            ic += tl.where(ii, 1.0, 0.0)
            nc += tl.where(ina, 1.0, 0.0)
            uph = tl.where((cp > jj) & cmp, rph, 0.0)
            if IS_DF64:
                sph, spl = tl.where(isp, 1.0, ph), tl.where(isp, 0.0, pl)
                lsh, lsl = _df_add(lsh, lsl, *_df_log_abs(sph, spl))
                ih, il = _df_div(1.0, 0.0, sph, spl)
                ih, il = tl.where(isp, 0.0, ih), tl.where(isp, 0.0, il)
                upl = tl.where((cp > jj) & cmp, rpl, 0.0)
            else:
                sp = tl.where(isp, 1.0, ph)
                lsh += tl.log(tl.abs(sp))
                inv_p = tl.where(isp, 0.0, 1.0 / sp)

            for i0 in range(k + 1, N, BM):
                r = i0 + tl.arange(0, BM)
                rm = r < N
                po = base + r[:, None] * N + (k0 + cp[None, :])
                pm = rm[:, None] & cmp[None, :]
                th = tl.load(Ah + po, mask=pm, other=0.0)
                cjm = cp[None, :] == jj
                cjh = tl.sum(tl.where(cjm, th, 0.0), axis=1)
                if IS_DF64:
                    tl_ = tl.load(Al + po, mask=pm, other=0.0)
                    cjl = tl.sum(tl.where(cjm, tl_, 0.0), axis=1)
                    mh, ml = _df_mul(cjh, cjl, ih, il)
                    qh, ql = _df_mul(
                        mh[:, None], ml[:, None], uph[None, :], upl[None, :]
                    )
                    nh, nl = _df_sub(th, tl_, qh, ql)
                    tl.store(Ah + po, tl.where(cjm, mh[:, None], nh), mask=pm)
                    tl.store(Al + po, tl.where(cjm, ml[:, None], nl), mask=pm)
                else:
                    m = cjh * inv_p
                    nh = th - m[:, None] * uph[None, :]
                    tl.store(Ah + po, tl.where(cjm, m[:, None], nh), mask=pm)
            tl.debug_barrier()

        if is_last != 0:
            if IS_DF64:
                lsh, lsl = _df_add_ln2(lsh, lsl, ssh)
            sw = swc.to(tl.int32)
            _store_real_det(
                sign_out, log_out, b, lsh, lsl, neg_c, sw, zc, nc, ic, IS_DF64
            )
        else:
            tl.store(state + st + 0, lsh)
            tl.store(state + st + 1, lsl)
            tl.store(state + st + 2, swc)
            tl.store(state + st + 3, neg_c)
            tl.store(state + st + 4, zc)
            tl.store(state + st + 5, nc)
            tl.store(state + st + 6, ic)

    elif STAGE == 2:
        pid_n, b = tl.program_id(0), tl.program_id(1).to(tl.int64)
        base = b * N.to(tl.int64) * N.to(tl.int64)
        cols = k0 + pb + pid_n * BN + tl.arange(0, BN)
        cm = cols < N
        for jj in range(pb):
            k = k0 + jj
            prow = tl.load(pivs + b * PANEL + jj)
            if prow != k:
                _swap_rows(Ah, Al, base, k, prow, cols, cm, N, IS_DF64)
        tl.debug_barrier()

        pr = tl.arange(0, PANEL)
        pm = pr < pb
        uo = base + (k0 + pr[:, None]) * N + cols[None, :]
        um = pm[:, None] & cm[None, :]
        lo = base + (k0 + pr[:, None]) * N + (k0 + pr[None, :])
        lm = pm[:, None] & pm[None, :]
        lt = pr[:, None] > pr[None, :]
        uh = tl.load(Ah + uo, mask=um, other=0.0)
        lh_T = tl.trans(tl.where(lt, tl.load(Ah + lo, mask=lm, other=0.0), 0.0))
        if IS_DF64:
            ul = tl.load(Al + uo, mask=um, other=0.0)
            ll_T = tl.trans(tl.where(lt, tl.load(Al + lo, mask=lm, other=0.0), 0.0))
            for jj in range(pb):
                lch, lcl = _row_slice(lh_T, jj, PANEL), _row_slice(ll_T, jj, PANEL)
                urh = tle.dsa.extract_slice(uh, (jj, 0), (1, BN), (1, 1))
                url = tle.dsa.extract_slice(ul, (jj, 0), (1, BN), (1, 1))
                uh, ul = _df_sub(uh, ul, *_df_mul(lch[:, None], lcl[:, None], urh, url))
            tl.store(Ah + uo, uh, mask=um)
            tl.store(Al + uo, ul, mask=um)
        else:
            for jj in range(pb):
                lc = _row_slice(lh_T, jj, PANEL)[:, None]
                uh = uh - lc * tle.dsa.extract_slice(uh, (jj, 0), (1, BN), (1, 1))
            tl.store(Ah + uo, uh, mask=um)

    elif STAGE == 3:
        pid_m, pid_n = tl.program_id(0), tl.program_id(1)
        b = tl.program_id(2).to(tl.int64)
        base = b * N.to(tl.int64) * N.to(tl.int64)
        rows = k0 + pb + pid_m * BM + tl.arange(0, BM)
        cols = k0 + pb + pid_n * BN + tl.arange(0, BN)
        ks = tl.arange(0, PANEL)
        rm, cm, km = rows < N, cols < N, ks < pb
        ao = base + rows[:, None] * N + cols[None, :]
        am = rm[:, None] & cm[None, :]
        lo = base + rows[:, None] * N + (k0 + ks[None, :])
        uo = base + (k0 + ks[:, None]) * N + cols[None, :]
        lh = tl.load(Ah + lo, mask=rm[:, None] & km[None, :], other=0.0)
        uh = tl.load(Ah + uo, mask=km[:, None] & cm[None, :], other=0.0)
        ah = tl.load(Ah + ao, mask=am, other=0.0)
        if IS_DF64:
            ll = tl.load(Al + lo, mask=rm[:, None] & km[None, :], other=0.0)
            ul = tl.load(Al + uo, mask=km[:, None] & cm[None, :], other=0.0)
            al = tl.load(Al + ao, mask=am, other=0.0)
            lh_T, ll_T = tl.trans(lh), tl.trans(ll)
            for jj in range(pb):
                lch, lcl = _row_slice(lh_T, jj, BM), _row_slice(ll_T, jj, BM)
                urh = tle.dsa.extract_slice(uh, (jj, 0), (1, BN), (1, 1))
                url = tle.dsa.extract_slice(ul, (jj, 0), (1, BN), (1, 1))
                ah, al = _df_sub(ah, al, *_df_mul(lch[:, None], lcl[:, None], urh, url))
            tl.store(Ah + ao, ah, mask=am)
            tl.store(Al + ao, al, mask=am)
        else:
            tl.store(Ah + ao, ah - tl.dot(lh, uh, input_precision="ieee"), mask=am)


# ---------------------------------------------------------------------------
# Host Dispatch & Autograd Wrapper
# ---------------------------------------------------------------------------


def _real_dtype_of(dtype: torch.dtype) -> torch.dtype:
    if dtype == torch.complex64:
        return torch.float32
    if dtype == torch.complex128:
        return torch.float64
    return dtype


def _check_input(A: torch.Tensor) -> None:
    if A.dim() < 2:
        raise RuntimeError(
            "linalg.slogdet: The input tensor A must have at least 2 dimensions."
        )
    if A.shape[-1] != A.shape[-2]:
        raise RuntimeError(
            "linalg.slogdet: A must be batches of square matrices, "
            f"but they are {A.shape[-2]} by {A.shape[-1]} matrices"
        )
    if A.dtype in (torch.float16, torch.bfloat16):
        name = "Half" if A.dtype == torch.float16 else "BFloat16"
        raise RuntimeError(
            f"linalg.slogdet: Low precision dtypes not supported. Got {name}"
        )
    if A.dtype not in (
        torch.float32,
        torch.float64,
        torch.complex64,
        torch.complex128,
    ):
        raise RuntimeError(
            "linalg.slogdet: Expected a floating point or complex tensor as input. "
            f"Got {A.dtype}"
        )


def _slogdet_forward(A: torch.Tensor):
    _check_input(A)
    batch_shape, n = A.shape[:-2], A.shape[-1]
    real_dtype = _real_dtype_of(A.dtype)
    batch_size = 1
    for dim in batch_shape:
        batch_size *= dim

    if batch_size == 0:
        return (
            torch.empty(batch_shape, dtype=A.dtype, device=A.device),
            torch.empty(batch_shape, dtype=real_dtype, device=A.device),
        )
    if n == 0:
        if A.dtype.is_complex:
            sign = torch.zeros(batch_shape, dtype=A.dtype, device=A.device)
            torch.view_as_real(sign)[..., 0] = 1.0
        else:
            sign = torch.ones(batch_shape, dtype=A.dtype, device=A.device)
        return sign, torch.zeros(batch_shape, dtype=real_dtype, device=A.device)

    sign = torch.empty(batch_shape, dtype=A.dtype, device=A.device)
    logabsdet = torch.empty(batch_shape, dtype=real_dtype, device=A.device)
    dev_idx = A.device.index if A.device.index is not None else 0
    ub_grid = (min(batch_size, _get_vectorcore_count(dev_idx)),)
    A_src = A.resolve_conj().resolve_neg() if A.dtype.is_complex else A

    with torch_device_fn.device(A.device):
        if A.dtype in (torch.complex64, torch.complex128):
            is_fp64 = A.dtype == torch.complex128
            ub_max = _COMPLEX_C128_UB_MAX if is_fp64 else _COMPLEX_C64_UB_MAX
            if n > ub_max:
                raise NotImplementedError(
                    "FlagGems slogdet: complex matrices larger than "
                    f"{ub_max}x{ub_max} are not supported yet, got {n}x{n}"
                )
            A_c = A_src if A_src.is_contiguous() else A_src.contiguous()
            block_n = max(8 if is_fp64 else 16, triton.next_power_of_2(n))
            A_r, s_r = torch.view_as_real(A_c), torch.view_as_real(sign)
            _slogdet_complex_ub_kernel[ub_grid](
                A_r.view(torch.int64) if is_fp64 else A_r,
                s_r.view(torch.int64) if is_fp64 else s_r,
                logabsdet.view(torch.int64) if is_fp64 else logabsdet,
                batch_size,
                n,
                BLOCK_N=block_n,
                IS_FP64=is_fp64,
                num_warps=4,
            )
            return sign, logabsdet

        if A.dtype == torch.float32 and n <= _REAL_F32_UB_MAX:
            A_c = A_src if A_src.is_contiguous() else A_src.contiguous()
            block_n = max(16, triton.next_power_of_2(n))
            _slogdet_real_ub_kernel[ub_grid](
                A_c, sign, logabsdet, batch_size, n, BLOCK_N=block_n, num_warps=4
            )
            return sign, logabsdet

        is_fp64 = A.dtype == torch.float64
        A_flat = (A_src if A_src.is_contiguous() else A_src.contiguous()).reshape(
            batch_size, n, n
        )
        s_flat, l_flat = sign.reshape(batch_size), logabsdet.reshape(batch_size)
        panel, bm, bn = (16, 32, 32) if is_fp64 else (32, 64, 64)
        for b0 in range(0, batch_size, 65535):
            cb = min(65535, batch_size - b0)
            A_sub = A_flat[b0 : b0 + cb]
            if is_fp64:
                Ah = torch.empty((cb, n, n), dtype=torch.float32, device=A.device)
                Al = torch.empty((cb, n, n), dtype=torch.float32, device=A.device)
                A_i64 = A_sub.view(torch.int64)
                s_o = s_flat[b0 : b0 + cb].view(torch.int64)
                l_o = l_flat[b0 : b0 + cb].view(torch.int64)
            else:
                Ah = A_sub.clone(memory_format=torch.contiguous_format)
                Al, A_i64 = Ah, Ah
                s_o, l_o = s_flat[b0 : b0 + cb], l_flat[b0 : b0 + cb]
            pivs = torch.empty((cb, panel), dtype=torch.int32, device=A.device)
            state = torch.zeros((cb, 8), dtype=torch.float32, device=A.device)

            def _run(grid, stage, k0, pb, is_last, bn_cfg=bn):
                _slogdet_blocked_lu_kernel[grid](
                    A_i64,
                    Ah,
                    Al,
                    pivs,
                    state,
                    s_o,
                    l_o,
                    n,
                    k0,
                    pb,
                    is_last,
                    STAGE=stage,
                    IS_DF64=is_fp64,
                    PANEL=panel,
                    BM=bm,
                    BN=bn_cfg,
                    num_warps=4,
                )

            if is_fp64:
                _run((cb,), 0, 0, 0, 0, bn_cfg=64)
            for k0 in range(0, n, panel):
                pb = min(panel, n - k0)
                rem = n - (k0 + pb)
                _run((cb,), 1, k0, pb, 1 if rem == 0 else 0)
                if rem > 0:
                    _run((triton.cdiv(rem, bn), cb), 2, k0, pb, 0)
                    _run((triton.cdiv(rem, bm), triton.cdiv(rem, bn), cb), 3, k0, pb, 0)
    return sign, logabsdet


class _Slogdet(torch.autograd.Function):
    """ATen autograd rule: d logabsdet / dA = inv(A)^H; sign carries no gradient."""

    @staticmethod
    def forward(ctx, A):
        sign, logabsdet = _slogdet_forward(A)
        ctx.save_for_backward(A)
        return sign, logabsdet

    @staticmethod
    def backward(ctx, grad_sign, grad_logabsdet):
        (A,) = ctx.saved_tensors
        if grad_logabsdet is None:
            return None
        if A.dtype == torch.float32:
            from .inverse import inverse

            inv_h = inverse(A).mH
        else:
            inv_h = torch.linalg.inv(A).mH  # allow-torch-compute: fp64/complex backward
        return grad_logabsdet[..., None, None] * inv_h


def slogdet(A: torch.Tensor):
    """Compute (sign, logabsdet) for a square matrix or batch on Ascend."""
    logger.debug("GEMS_ASCEND SLOGDET")
    if torch.is_grad_enabled() and A.requires_grad:
        return _Slogdet.apply(A)
    return _slogdet_forward(A)
