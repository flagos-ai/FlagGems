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

"""Ascend NPU implementation of ``aten::_convolution_double_backward``.

Uses three dynamic Triton kernels without static shape specialization:
1. ``_im2col_tle_kernel``: Pure-AIV TLE im2col (pad-copy, unit-stride, stride-2,
   and general modes) with optional fused dual-tensor packing.
2. ``_col2im_tle_kernel``: Pure-AIV TLE col2im + optional fused bias (``KH=0``
   for bias-only broadcast) with unit-stride, 4-phase stride-2, 1D stride-2,
   and general fallback paths.
3. ``_conv_gemm_cube_kernel``: Persistent pure-AI_CORE grouped/batched Cube
   GEMM with optional dual-term accumulation, bias epilogue, transposed A,
   and batch-reduced weight gradient with dynamic Split-K.
"""

import logging
import warnings

import torch
import triton
import triton.experimental.tle as tle
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)
_DEVICE_CORES_CACHE = {}


def _get_device_cores(device):
    idx = 0 if device.index is None else int(device.index)
    if idx in _DEVICE_CORES_CACHE:
        return _DEVICE_CORES_CACHE[idx]
    num_aic, num_aiv = 1, 1
    try:
        p = triton.runtime.driver.active.utils.get_device_properties(idx)
        if isinstance(p, dict):
            num_aic = int(
                p.get("num_aicore") or p.get("ai_core_num") or p.get("num_sm") or 1
            )
            num_aiv = int(p.get("num_vectorcore") or num_aic)
    except Exception:
        try:
            num_aic = int(torch.npu.get_device_properties(idx).ai_core_num)
            num_aiv = num_aic * 2
        except Exception:
            num_aic, num_aiv = 1, 1
    res = (max(1, num_aic), max(1, num_aiv))
    _DEVICE_CORES_CACHE[idx] = res
    return res


def _pair(x):
    if isinstance(x, (list, tuple)):
        return (int(x[0]), int(x[0])) if len(x) == 1 else (int(x[0]), int(x[1]))
    return int(x), int(x)


def _widen1d(p, fill):
    return (fill, int(p[0])) if isinstance(p, (list, tuple)) else (fill, int(p))


def _tile_pow2(val, lo, hi):
    return min(hi, max(lo, triton.next_power_of_2(max(1, val))))


def _tile_div_pow2(val, lo, hi):
    if val >= lo:
        cand = hi
        while cand >= lo:
            if val % cand == 0:
                return cand
            cand //= 2
    return _tile_pow2(val, lo, hi)


def _floor_pow2(val, lo, hi):
    if val <= lo:
        return lo
    return max(lo, min(hi, 1 << (min(val, hi).bit_length() - 1)))


def _select_gemm_tiles(M, N_OUT, K, es, prefer_large_n=False):
    bm = _tile_div_pow2(M, 32 if M >= 32 else 16, 128)
    bn_lo = 64 if (prefer_large_n and N_OUT >= 64) else (32 if N_OUT >= 32 else 16)
    bn = _tile_div_pow2(N_OUT, bn_lo, 256 if es == 2 else 128)
    if prefer_large_n and N_OUT >= 64 and N_OUT % bn != 0:
        bn = _tile_pow2(N_OUT, 64, 128)
    bk = _tile_pow2(K, 16, 128 if es >= 4 else 256)
    lim = 128 * (128 if es >= 4 else 256)
    if bm * bn > lim:
        bn = min(bn, 128)
    if max(bm, bn) * bk > lim:
        bk = min(bk, 64 if es >= 4 else 128)
    return bm, bn, bk


# ===========================================================================
# Kernel 1: Pure-AIV TLE im2col (pad-copy + unit/stride-2/general modes)
# ===========================================================================


@libentry()
@triton.jit(do_not_specialize="IH IW OH OW KH KW SH SW PH PW DH DW total_tiles".split())
def _im2col_tle_kernel(
    x1_ptr,
    x2_ptr,
    col1_ptr,
    col2_ptr,
    IH,
    IW,
    OH,
    OW,
    KH,
    KW,
    SH,
    SW,
    PH,
    PW,
    DH,
    DW,
    total_tiles,
    HAS_X2: tl.constexpr,
    MODE: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    nprog = tl.num_programs(0).to(tl.int64)
    iw64, ow64 = IW.to(tl.int64), OW.to(tl.int64)
    in_plane = IH.to(tl.int64) * iw64
    out_plane = OH.to(tl.int64) * ow64
    rh, rw = tl.arange(0, BLOCK_H), tl.arange(0, BLOCK_W)
    dt = x1_ptr.dtype.element_ty
    d_step = rh[:, None] * OW + rw[None, :]

    if MODE == 1:
        th, tw = tl.cdiv(IH, BLOCK_H).to(tl.int64), tl.cdiv(IW, BLOCK_W).to(tl.int64)
        per_nc = th * tw
        ub = tle.dsa.alloc(
            [BLOCK_H, BLOCK_W], dtype=dt, mem_addr_space=tle.dsa.ascend.UB
        )
        s_step = rh[:, None] * IW + rw[None, :]
        for tid in range(pid, total_tiles.to(tl.int64), nprog):
            nc, rem = tid // per_nc, tid % per_nc
            hb, wb = (rem // tw).to(tl.int32), (rem % tw).to(tl.int32)
            h0, w0 = hb * BLOCK_H, wb * BLOCK_W
            s_off = nc * in_plane + h0.to(tl.int64) * iw64 + w0.to(tl.int64)
            d_off = (
                nc * out_plane + (h0 + PH).to(tl.int64) * ow64 + (w0 + PW).to(tl.int64)
            )
            full = (h0 + BLOCK_H <= IH) & (w0 + BLOCK_W <= IW)
            m = (h0 + rh < IH)[:, None] & (w0 + rw < IW)[None, :]
            for idx in tl.static_range(2 if HAS_X2 else 1):
                src = (x1_ptr if idx == 0 else x2_ptr) + s_off + s_step
                dst = (col1_ptr if idx == 0 else col2_ptr) + d_off + d_step
                if full:
                    tle.dsa.copy(src, ub, [BLOCK_H, BLOCK_W], inter_no_alias=True)
                    tle.dsa.copy(ub, dst, [BLOCK_H, BLOCK_W], inter_no_alias=True)
                else:
                    tl.store(dst, tl.load(src, mask=m, other=0.0), mask=m)
    else:
        th, tw = tl.cdiv(OH, BLOCK_H).to(tl.int64), tl.cdiv(OW, BLOCK_W).to(tl.int64)
        taps, per_tap = (KH * KW).to(tl.int64), th * tw
        kwp = tl.cdiv(KW, 2).to(tl.int64) if MODE == 3 else KW.to(tl.int64)
        per_nc = (KH.to(tl.int64) * kwp if MODE == 3 else taps) * per_tap
        if MODE == 2 or MODE == 3:
            ub = tle.dsa.alloc(
                [BLOCK_H, BLOCK_W], dtype=dt, mem_addr_space=tle.dsa.ascend.UB
            )

        for tid in range(pid, total_tiles.to(tl.int64), nprog):
            nc, rem = tid // per_nc, tid % per_nc
            tap, rem = (rem // per_tap).to(tl.int32), rem % per_tap
            hb, wb = (rem // tw).to(tl.int32), (rem % tw).to(tl.int32)
            oh0, ow0 = hb * BLOCK_H, wb * BLOCK_W
            oh_ok, ow_ok = (oh0 + rh) < OH, (ow0 + rw) < OW
            out_m = oh_ok[:, None] & ow_ok[None, :]

            if MODE == 3:
                kh = tap // kwp.to(tl.int32)
                kw = (tap - kh * kwp.to(tl.int32)) * 2
                tap0 = (kh * KW + kw).to(tl.int64)
                x_off = nc * in_plane + (oh0 * SH + kh * DH).to(tl.int64) * iw64
                x_off += (ow0 * 2 + kw).to(tl.int64)
                c_off = (nc * taps + tap0) * out_plane + oh0.to(tl.int64) * ow64
                c_off += ow0.to(tl.int64)
                src2 = rh[:, None] * (SH * IW) + tl.arange(0, 2 * BLOCK_W)[None, :]
                full = (oh0 + BLOCK_H <= OH) & (ow0 + BLOCK_W <= OW)
                has_odd = kw + 1 < KW
                for idx in tl.static_range(2 if HAS_X2 else 1):
                    xp = x1_ptr if idx == 0 else x2_ptr
                    dst = (col1_ptr if idx == 0 else col2_ptr) + c_off + d_step
                    w = tl.load(xp + x_off + src2)
                    ve, vo = tl.split(tl.reshape(w, [BLOCK_H, BLOCK_W, 2]))
                    if full:
                        tle.dsa.to_buffer(ve, space=tle.dsa.ascend.UB, bind_buffer=ub)
                        tle.dsa.copy(ub, dst, [BLOCK_H, BLOCK_W], inter_no_alias=True)
                        if has_odd:
                            tle.dsa.to_buffer(
                                vo, space=tle.dsa.ascend.UB, bind_buffer=ub
                            )
                            tle.dsa.copy(
                                ub,
                                dst + out_plane,
                                [BLOCK_H, BLOCK_W],
                                inter_no_alias=True,
                            )
                    else:
                        tl.store(dst, ve, mask=out_m)
                        if has_odd:
                            tl.store(dst + out_plane, vo, mask=out_m)
            else:
                kh, kw = tap // KW, tap % KW
                ih0, iw0 = oh0 * SH - PH + kh * DH, ow0 * SW - PW + kw * DW
                c_off = (nc * taps + tap.to(tl.int64)) * out_plane
                c_off += oh0.to(tl.int64) * ow64 + ow0.to(tl.int64)
                if MODE == 2:
                    x_off = nc * in_plane + ih0.to(tl.int64) * iw64 + iw0.to(tl.int64)
                    s_step = rh[:, None] * IW + rw[None, :]
                    is_int = (oh0 + BLOCK_H <= OH) & (ow0 + BLOCK_W <= OW)
                    is_int &= (ih0 >= 0) & (ih0 + BLOCK_H <= IH)
                    is_int &= (iw0 >= 0) & (iw0 + BLOCK_W <= IW)
                    ih_v, iw_v = ih0 + rh, iw0 + rw
                    in_m = out_m & ((ih_v >= 0) & (ih_v < IH))[:, None]
                    in_m &= ((iw_v >= 0) & (iw_v < IW))[None, :]
                    for idx in tl.static_range(2 if HAS_X2 else 1):
                        src = (x1_ptr if idx == 0 else x2_ptr) + x_off + s_step
                        dst = (col1_ptr if idx == 0 else col2_ptr) + c_off + d_step
                        if is_int:
                            tle.dsa.copy(
                                src, ub, [BLOCK_H, BLOCK_W], inter_no_alias=True
                            )
                            tle.dsa.copy(
                                ub, dst, [BLOCK_H, BLOCK_W], inter_no_alias=True
                            )
                        else:
                            tl.store(
                                dst, tl.load(src, mask=in_m, other=0.0), mask=out_m
                            )
                else:
                    ih_v, iw_v = ih0 + rh * SH, iw0 + rw * SW
                    in_m = out_m & ((ih_v >= 0) & (ih_v < IH))[:, None]
                    in_m &= ((iw_v >= 0) & (iw_v < IW))[None, :]
                    ih_c = tl.maximum(tl.minimum(ih_v, IH - 1), 0)
                    iw_c = tl.maximum(tl.minimum(iw_v, IW - 1), 0)
                    s_off = nc * in_plane + ih_c[:, None].to(tl.int64) * iw64
                    s_off += iw_c[None, :].to(tl.int64)
                    for idx in tl.static_range(2 if HAS_X2 else 1):
                        xp = x1_ptr if idx == 0 else x2_ptr
                        dst = (col1_ptr if idx == 0 else col2_ptr) + c_off + d_step
                        v = tl.load(xp + s_off, mask=in_m, other=0.0)
                        tl.store(dst, v, mask=out_m)


# ===========================================================================
# Kernel 2: Pure-AIV TLE col2im + optional fused bias (KH=0 for bias-only)
# ===========================================================================


@libentry()
@triton.jit(
    do_not_specialize="C IH_COL IW_COL OH OW KH KW SH SW PH PW DH DW total_tiles".split()
)
def _col2im_tle_kernel(
    col_ptr,
    bias_ptr,
    y_ptr,
    C,
    IH_COL,
    IW_COL,
    OH,
    OW,
    KH,
    KW,
    SH,
    SW,
    PH,
    PW,
    DH,
    DW,
    total_tiles,
    HAS_BIAS: tl.constexpr,
    MODE: tl.constexpr,
    FULL_OUT: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    nprog = tl.num_programs(0).to(tl.int64)
    iwc64, ow64 = IW_COL.to(tl.int64), OW.to(tl.int64)
    col_plane, out_plane = IH_COL.to(tl.int64) * iwc64, OH.to(tl.int64) * ow64
    rh, rw = tl.arange(0, BLOCK_H), tl.arange(0, BLOCK_W)
    th, tw = tl.cdiv(OH, BLOCK_H).to(tl.int64), tl.cdiv(OW, BLOCK_W).to(tl.int64)
    taps, per_nc = (KH * KW).to(tl.int64), th * tw
    dst_off = rh[:, None] * OW + rw[None, :]
    dt = y_ptr.dtype.element_ty
    if MODE == 1:
        out_ub = tle.dsa.alloc(
            [BLOCK_H, BLOCK_W], dtype=dt, mem_addr_space=tle.dsa.ascend.UB
        )

    for tid in range(pid, total_tiles.to(tl.int64), nprog):
        nc, rem = tid // per_nc, tid % per_nc
        hb, wb = (rem // tw).to(tl.int32), (rem % tw).to(tl.int32)
        c = nc % C.to(tl.int64)
        oh0, ow0 = hb * BLOCK_H, wb * BLOCK_W
        oh_ok, ow_ok = (oh0 + rh) < OH, (ow0 + rw) < OW
        out_m = oh_ok[:, None] & ow_ok[None, :]
        col_nc = col_ptr + nc * taps * col_plane
        y_base = y_ptr + nc * out_plane + oh0.to(tl.int64) * ow64 + ow0.to(tl.int64)
        dst = y_base + dst_off
        b_val = tl.load(bias_ptr + c).to(tl.float32) if HAS_BIAS else 0.0

        if MODE == 1:
            acc = tl.full((BLOCK_H, BLOCK_W), b_val, dtype=tl.float32)
            s_step = rh[:, None] * IW_COL + rw[None, :]
            for kh in range(0, KH):
                ih0 = oh0 + PH - kh * DH
                ih_ok = oh_ok & ((ih0 + rh) >= 0) & ((ih0 + rh) < IH_COL)
                for kw in range(0, KW):
                    iw0 = ow0 + PW - kw * DW
                    iw_ok = ow_ok & ((iw0 + rw) >= 0) & ((iw0 + rw) < IW_COL)
                    src = col_nc + (kh * KW + kw).to(tl.int64) * col_plane
                    src += ih0.to(tl.int64) * iwc64 + iw0.to(tl.int64)
                    m = ih_ok[:, None] & iw_ok[None, :]
                    acc += tl.load(src + s_step, mask=m, other=0.0).to(tl.float32)
            out_v = acc.to(dt)
            if (oh0 + BLOCK_H <= OH) & (ow0 + BLOCK_W <= OW):
                obuf = tle.dsa.to_buffer(out_v, bind_buffer=out_ub)
                tle.dsa.copy(obuf, dst, [BLOCK_H, BLOCK_W], inter_no_alias=True)
            else:
                tl.store(dst, out_v, mask=out_m)
        elif MODE == 2:
            HALF_H: tl.constexpr = BLOCK_H // 2
            HALF_W: tl.constexpr = BLOCK_W // 2
            ry_p, rx_p = tl.arange(0, HALF_H), tl.arange(0, HALF_W)
            py0, px0 = hb * HALF_H, wb * HALF_W
            s_step = ry_p[:, None] * IW_COL + rx_p[None, :]
            a00 = tl.full((HALF_H, HALF_W), b_val, dtype=tl.float32)
            a01 = tl.full((HALF_H, HALF_W), b_val, dtype=tl.float32)
            a10 = tl.full((HALF_H, HALF_W), b_val, dtype=tl.float32)
            a11 = tl.full((HALF_H, HALF_W), b_val, dtype=tl.float32)
            for kh in range(0, KH):
                nh0, nh1 = PH - kh * DH, 1 + PH - kh * DH
                for kw in range(0, KW):
                    tp = col_nc + (kh * KW + kw).to(tl.int64) * col_plane
                    nw0, nw1 = PW - kw * DW, 1 + PW - kw * DW
                    for ry in tl.static_range(2):
                        nh = nh0 if ry == 0 else nh1
                        if (nh % 2) == 0:
                            ih_s = py0 + (nh // 2)
                            mh = ((ih_s + ry_p) >= 0) & ((ih_s + ry_p) < IH_COL)
                            ih_b = tp + ih_s.to(tl.int64) * iwc64
                            for rx in tl.static_range(2):
                                nw = nw0 if rx == 0 else nw1
                                if (nw % 2) == 0:
                                    iw_s = px0 + (nw // 2)
                                    mw = ((iw_s + rx_p) >= 0) & ((iw_s + rx_p) < IW_COL)
                                    m = mh[:, None] & mw[None, :]
                                    p = ih_b + iw_s.to(tl.int64) + s_step
                                    v = tl.load(p, mask=m, other=0.0).to(tl.float32)
                                    if ry == 0 and rx == 0:
                                        a00 += v
                                    elif ry == 0 and rx == 1:
                                        a01 += v
                                    elif ry == 1 and rx == 0:
                                        a10 += v
                                    else:
                                        a11 += v
            re = tl.reshape(tl.join(a00.to(dt), a01.to(dt)), (HALF_H, BLOCK_W))
            ro = tl.reshape(tl.join(a10.to(dt), a11.to(dt)), (HALF_H, BLOCK_W))
            if FULL_OUT:
                step2 = ry_p[:, None] * (2 * OW) + rw[None, :]
                tl.store(y_base + step2, re)
                tl.store(y_base + ow64 + step2, ro)
            else:
                jt = tl.reshape(tl.join(tl.trans(re), tl.trans(ro)), (BLOCK_W, BLOCK_H))
                tl.store(dst, tl.trans(jt), mask=out_m)
        elif MODE == 3:
            HALF_W: tl.constexpr = BLOCK_W // 2
            rp, p0 = tl.arange(0, HALF_W), wb * HALF_W
            p0_v, p1_v = ((p0 + rp) * 2) < OW, ((p0 + rp) * 2 + 1) < OW
            a0 = tl.full((HALF_W,), b_val, dtype=tl.float32)
            a1 = tl.full((HALF_W,), b_val, dtype=tl.float32)
            for kh in range(0, KH):
                nh = oh0 + PH - kh * DH
                if nh % SH == 0:
                    ih = nh // SH
                    if (ih >= 0) & (ih < IH_COL):
                        ih_off = ih.to(tl.int64) * iwc64
                        for kw in range(0, KW):
                            srow = col_nc + (kh * KW + kw).to(tl.int64) * col_plane
                            srow += ih_off
                            for rx in tl.static_range(2):
                                nw = (PW - kw * DW) if rx == 0 else (1 + PW - kw * DW)
                                if nw % 2 == 0:
                                    iw_s = p0 + (nw // 2)
                                    pv = p0_v if rx == 0 else p1_v
                                    m = pv & ((iw_s + rp) >= 0) & ((iw_s + rp) < IW_COL)
                                    v = tl.load(
                                        srow + iw_s.to(tl.int64) + rp, mask=m, other=0.0
                                    ).to(tl.float32)
                                    if rx == 0:
                                        a0 += v
                                    else:
                                        a1 += v
            out1 = tl.reshape(tl.join(a0.to(dt), a1.to(dt)), (1, BLOCK_W))
            tl.store(dst, out1, mask=out_m)
        else:
            acc = tl.full((BLOCK_H, BLOCK_W), b_val, dtype=tl.float32)
            for kh in range(0, KH):
                nh = (oh0 + rh) + PH - kh * DH
                ih_v = nh // SH
                ok_h = oh_ok & ((nh % SH) == 0) & (ih_v >= 0) & (ih_v < IH_COL)
                ih_c = tl.maximum(tl.minimum(ih_v, IH_COL - 1), 0)
                for kw in range(0, KW):
                    nw = (ow0 + rw) + PW - kw * DW
                    iw_v = nw // SW
                    ok_w = ow_ok & ((nw % SW) == 0) & (iw_v >= 0) & (iw_v < IW_COL)
                    iw_c = tl.maximum(tl.minimum(iw_v, IW_COL - 1), 0)
                    src = col_nc + (kh * KW + kw).to(tl.int64) * col_plane
                    src += ih_c[:, None].to(tl.int64) * iwc64 + iw_c[None, :].to(
                        tl.int64
                    )
                    m = ok_h[:, None] & ok_w[None, :]
                    acc += tl.load(src, mask=m, other=0.0).to(tl.float32)
            tl.store(dst, acc.to(dt), mask=out_m)


# ===========================================================================
# Kernel 3: Pure AI_CORE Dynamic Grouped/Batched Cube GEMM
# ===========================================================================


@libentry()
@triton.jit(do_not_specialize="N_BATCH G M N_OUT K split_k".split())
def _conv_gemm_cube_kernel(
    a1_ptr,
    b1_ptr,
    a2_ptr,
    b2_ptr,
    bias_ptr,
    c_ptr,
    N_BATCH,
    G,
    M,
    N_OUT,
    K,
    split_k,
    TRANS_A: tl.constexpr,
    REDUCE_N: tl.constexpr,
    HAS_SECOND: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    EVEN_M_N: tl.constexpr,
    EVEN_K: tl.constexpr,
    PEEL_K0: tl.constexpr,
):
    grid_m, grid_n = tl.cdiv(M, BLOCK_M), tl.cdiv(N_OUT, BLOCK_N)
    tiles_mn = grid_m * grid_n
    total_tiles = (split_k * G if REDUCE_N else N_BATCH * G) * tiles_mn
    pid0, nprog = tl.program_id(0), tl.num_programs(0)
    rm, rn, rk = tl.arange(0, BLOCK_M), tl.arange(0, BLOCK_N), tl.arange(0, BLOCK_K)
    num_k = tl.cdiv(K, BLOCK_K)
    g64, m64 = G.to(tl.int64), M.to(tl.int64)
    n64, k64 = N_OUT.to(tl.int64), K.to(tl.int64)
    a_sg, b_sg, c_sg = m64 * k64, k64 * n64, m64 * n64

    for flat in range(pid0, total_tiles, nprog):
        outer, tile_id = flat // tiles_mn, flat % tiles_mn
        r0, c0 = (tile_id // grid_n) * BLOCK_M, (tile_id % grid_n) * BLOCK_N
        r0_64, c0_64 = r0.to(tl.int64), c0.to(tl.int64)
        mask_m, mask_n = (r0 + rm) < M, (c0 + rn) < N_OUT

        if not REDUCE_N:
            n_idx, g_idx = (outer // G).to(tl.int64), (outer % G).to(tl.int64)
            ng_idx = n_idx * g64 + g_idx
            c_base = c_ptr + ng_idx * c_sg
            a_step = (BLOCK_K * m64) if TRANS_A else BLOCK_K
            b_step = BLOCK_K * n64
            a_off = (
                (r0_64 + rk[:, None] * m64 + rm[None, :])
                if TRANS_A
                else (r0_64 * k64 + rm[:, None] * k64 + rk[None, :])
            )
            b_off = c0_64 + rk[:, None] * n64 + rn[None, :]
            a1_p = a1_ptr + g_idx * a_sg + a_off
            b1_p = b1_ptr + ng_idx * b_sg + b_off

            if PEEL_K0:
                a0, b0 = tl.load(a1_p), tl.load(b1_p)
                acc = tl.dot(tl.trans(a0) if TRANS_A else a0, b0, allow_tf32=False)
                k_start, a1_p, b1_p = 1, a1_p + a_step, b1_p + b_step
            else:
                acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
                k_start = 0

            for term in tl.static_range(2 if HAS_SECOND else 1):
                ap = a1_p if term == 0 else (a2_ptr + g_idx * a_sg + a_off)
                bp = b1_p if term == 0 else (b2_ptr + ng_idx * b_sg + b_off)
                ks = k_start if term == 0 else 0
                for kb in range(ks, num_k):
                    if EVEN_M_N and EVEN_K:
                        a, b = tl.load(ap), tl.load(bp)
                    else:
                        mk = rk < (K - kb * BLOCK_K)
                        ma = (
                            (mk[:, None] & mask_m[None, :])
                            if TRANS_A
                            else (mask_m[:, None] & mk[None, :])
                        )
                        a = tl.load(ap, mask=ma, other=0.0)
                        b = tl.load(bp, mask=mk[:, None] & mask_n[None, :], other=0.0)
                    acc = tl.dot(
                        tl.trans(a) if TRANS_A else a, b, acc, allow_tf32=False
                    )
                    ap += a_step
                    bp += b_step

            if HAS_BIAS:
                bp_bias = bias_ptr + g_idx * m64 + (r0 + rm).to(tl.int64)
                bv = (
                    tl.load(bp_bias)
                    if EVEN_M_N
                    else tl.load(bp_bias, mask=mask_m, other=0.0)
                ).to(tl.float32)
                acc = acc + bv[:, None]
        else:
            sk_idx, g_idx = outer // G, (outer % G).to(tl.int64)
            n_per_sk = tl.cdiv(N_BATCH, split_k)
            n_start = sk_idx * n_per_sk
            n_end = tl.minimum(n_start + n_per_sk, N_BATCH)
            c_base = c_ptr + (sk_idx.to(tl.int64) * g64 + g_idx) * c_sg
            acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            a_off = g_idx * a_sg + r0_64 * k64 + rm[:, None] * k64 + rk[None, :]
            b_off = g_idx * b_sg + c0_64 * k64 + rn[:, None] * k64 + rk[None, :]
            for n_i in range(n_start, n_end):
                n_i64 = n_i.to(tl.int64)
                ap = a1_ptr + n_i64 * g64 * a_sg + a_off
                bp = b1_ptr + n_i64 * g64 * b_sg + b_off
                for kb in range(0, num_k):
                    if EVEN_M_N and EVEN_K:
                        a, b = tl.load(ap), tl.load(bp)
                    else:
                        mk = rk < (K - kb * BLOCK_K)
                        a = tl.load(ap, mask=mask_m[:, None] & mk[None, :], other=0.0)
                        b = tl.load(bp, mask=mask_n[:, None] & mk[None, :], other=0.0)
                    acc = tl.dot(a, tl.trans(b), acc, allow_tf32=False)
                    ap += BLOCK_K
                    bp += BLOCK_K

        c_ptrs = c_base + r0_64 * n64 + c0_64 + rm[:, None] * n64 + rn[None, :]
        out_val = acc.to(c_ptr.dtype.element_ty)
        if EVEN_M_N:
            tl.store(c_ptrs, out_val)
        else:
            tl.store(c_ptrs, out_val, mask=mask_m[:, None] & mask_n[None, :])


def _launch_im2col(x1, out_hw, k_hw, stride, padding, dilation, groups, x2=None):
    N, C_total, IH, IW = x1.shape
    OH, OW = out_hw
    KH, KW = k_hw
    SH, SW = stride
    PH, PW = padding
    DH, DW = dilation
    K, P = (C_total // groups) * KH * KW, OH * OW

    col1 = torch.empty((N, groups, K, P), device=x1.device, dtype=x1.dtype)
    has_x2 = x2 is not None
    col2 = torch.empty_like(col1) if has_x2 else col1
    if col1.numel() == 0:
        return (col1, col2) if has_x2 else (col1, None)

    _, num_aiv = _get_device_cores(x1.device)
    es = x1.element_size()
    src1, src2 = x1, (x2 if has_x2 else x1)
    s_ih, s_iw, s_ph, s_pw = IH, IW, PH, PW

    if SH == 1 and SW == 1:
        mode = 2
        if OH == 1:
            bh, bw = 1, _tile_pow2(OW, 16, 512 if es == 2 else 256)
        else:
            bw = _tile_pow2(OW, 16, 64)
            bh = _tile_pow2(OH, 16, 64 if (es == 2 and bw <= 64) else 32)
        tot = N * C_total * KH * KW * triton.cdiv(OH, bh) * triton.cdiv(OW, bw)
    elif SW == 2 and DW == 1 and (OH == 1 or OH >= 8) and OW >= 16:
        mode = 3
        if OH == 1:
            bh, bw = 1, _floor_pow2(OW, 16, 256 if es == 2 else 128)
        else:
            bw = _floor_pow2(OW, 16, 32)
            bh = _floor_pow2(OH, 8, 16 if (es == 2 and bw <= 32) else 8)
        oh_pad = triton.cdiv(OH, bh) * bh
        ow_pad = triton.cdiv(OW, bw) * bw
        need_h = max(IH + 2 * PH, (oh_pad - 1) * SH + (KH - 1) * DH + 1)
        need_w = max(IW + 2 * PW, ow_pad * 2 + (KW - 1) * DW)
        align_e = 32 // es
        hp, wp = need_h, triton.cdiv(need_w, align_e) * align_e
        if has_x2:
            xp_both = torch.zeros(
                (2, N, C_total, hp, wp), device=x1.device, dtype=x1.dtype
            )
            xp1, xp2 = xp_both[0], xp_both[1]
        else:
            xp1 = torch.zeros((N, C_total, hp, wp), device=x1.device, dtype=x1.dtype)
            xp2 = xp1
        bh_p = 1 if IH == 1 else _tile_pow2(IH, 16, 64)
        bw_p = _tile_pow2(IW, 16, 512 if IH == 1 else 64)
        tot_p = N * C_total * triton.cdiv(IH, bh_p) * triton.cdiv(IW, bw_p)
        _im2col_tle_kernel[(min(tot_p, num_aiv),)](
            x1,
            src2,
            xp1,
            xp2,
            IH,
            IW,
            hp,
            wp,
            1,
            1,
            1,
            1,
            PH,
            PW,
            1,
            1,
            tot_p,
            HAS_X2=has_x2,
            MODE=1,
            BLOCK_H=bh_p,
            BLOCK_W=bw_p,
        )
        src1, src2, s_ih, s_iw, s_ph, s_pw = xp1, xp2, hp, wp, 0, 0
        tot = (
            N
            * C_total
            * KH
            * triton.cdiv(KW, 2)
            * triton.cdiv(OH, bh)
            * triton.cdiv(OW, bw)
        )
    else:
        mode = 0
        bh = 1 if OH == 1 else _tile_pow2(OH, 4, 16)
        bw = _tile_pow2(OW, 16, 64)
        tot = N * C_total * KH * KW * triton.cdiv(OH, bh) * triton.cdiv(OW, bw)

    _im2col_tle_kernel[(min(tot, num_aiv),)](
        src1,
        src2,
        col1,
        col2,
        s_ih,
        s_iw,
        OH,
        OW,
        KH,
        KW,
        SH,
        SW,
        s_ph,
        s_pw,
        DH,
        DW,
        tot,
        HAS_X2=has_x2,
        MODE=mode,
        BLOCK_H=bh,
        BLOCK_W=bw,
    )
    return (col1, col2) if has_x2 else (col1, None)


def _launch_col2im(col, out_shape, col_hw, k_hw, stride, padding, dilation, bias=None):
    ref_t = col if col is not None else bias
    y = torch.empty(out_shape, device=ref_t.device, dtype=ref_t.dtype)
    if y.numel() == 0:
        return y
    N, C_total, OH, OW = out_shape
    _, num_aiv = _get_device_cores(y.device)
    es = y.element_size()

    if col is None:
        col_arg = y
        IH_col = IW_col = 1
        KH, KW, SH, SW, PH, PW, DH, DW = 0, 1, 1, 1, 0, 0, 1, 1
        mode = 1
        bh = 1 if OH == 1 else _tile_pow2(OH, 16, 64 if es == 2 else 32)
        bw = _tile_pow2(OW, 16, 512 if OH == 1 else 64)
    else:
        col_arg = col
        IH_col, IW_col = col_hw
        KH, KW = k_hw
        SH, SW = stride
        PH, PW = padding
        DH, DW = dilation
        if SH == 1 and SW == 1:
            mode = 1
            if OH == 1:
                bh, bw = 1, _tile_pow2(OW, 16, 512 if es == 2 else 256)
            else:
                bw = _tile_pow2(OW, 16, 64)
                bh = _tile_pow2(OH, 16, 64 if (es == 2 and bw <= 64) else 32)
        elif SH == 2 and SW == 2 and OH >= 2:
            mode = 2
            bw = _tile_pow2(OW, 16, 64)
            bh = _tile_pow2(OH, 8, 64 if (es == 2 and bw <= 64) else 32)
            if not (OH % bh == 0 and OW % bw == 0):
                bw = min(bw, 16)
                bh = min(bh, 16 if es == 2 else 8)
        elif OH == 1 and SW == 2:
            mode, bh, bw = 3, 1, _tile_pow2(OW, 16, 256 if es == 2 else 128)
        else:
            mode = 0
            bh = 1 if OH == 1 else _tile_pow2(OH, 4, 16)
            bw = _tile_pow2(OW, 16, 64)

    tot = N * C_total * triton.cdiv(OH, bh) * triton.cdiv(OW, bw)
    _col2im_tle_kernel[(min(tot, num_aiv),)](
        col_arg,
        bias if bias is not None else y,
        y,
        C_total,
        IH_col,
        IW_col,
        OH,
        OW,
        KH,
        KW,
        SH,
        SW,
        PH,
        PW,
        DH,
        DW,
        tot,
        HAS_BIAS=(bias is not None),
        MODE=mode,
        FULL_OUT=((OH % bh == 0) and (OW % bw == 0)),
        BLOCK_H=bh,
        BLOCK_W=bw,
    )
    return y


def _launch_gemm(
    a1, b1, a2=None, b2=None, bias=None, trans_a=False, reduce_n=False, out_shape=None
):
    num_aic, _ = _get_device_cores(a1.device)
    if not reduce_n:
        N_BATCH, G, K, N_OUT = b1.shape
        M = a1.shape[2] if trans_a else a1.shape[1]
        out = torch.empty((N_BATCH, G, M, N_OUT), device=b1.device, dtype=b1.dtype)
        if out.numel() == 0:
            return out
        bm, bn, bk = _select_gemm_tiles(M, N_OUT, K, b1.element_size(), False)
        sk = 1
        tot = N_BATCH * G * triton.cdiv(M, bm) * triton.cdiv(N_OUT, bn)
        has_second, has_bias = a2 is not None, bias is not None
        even_mn, even_k = (M % bm == 0) and (N_OUT % bn == 0), (K % bk == 0)
        peel = even_mn and even_k and (not has_bias) and (triton.cdiv(K, bk) <= 16)
    else:
        N_BATCH, G, M, K = a1.shape
        N_OUT = b1.shape[2]
        if N_BATCH == 0 or G == 0 or M == 0 or N_OUT == 0 or K == 0:
            return torch.zeros(out_shape, device=a1.device, dtype=a1.dtype)
        bm, bn, bk = _select_gemm_tiles(M, N_OUT, K, a1.element_size(), True)
        base_tiles = G * triton.cdiv(M, bm) * triton.cdiv(N_OUT, bn)
        sk = (
            min(triton.cdiv(num_aic, base_tiles), N_BATCH)
            if (base_tiles < num_aic and N_BATCH >= 2)
            else 1
        )
        tot = sk * base_tiles
        out = torch.empty(
            (G, M, N_OUT) if sk == 1 else (sk, G, M, N_OUT),
            device=a1.device,
            dtype=a1.dtype if sk == 1 else torch.float32,
        )
        has_second = has_bias = peel = False
        even_mn, even_k = (M % bm == 0) and (N_OUT % bn == 0), (K % bk == 0)

    _conv_gemm_cube_kernel[(min(tot, num_aic),)](
        a1,
        b1,
        a2 if has_second else a1,
        b2 if has_second else b1,
        bias if has_bias else out,
        out,
        N_BATCH,
        G,
        M,
        N_OUT,
        K,
        sk,
        TRANS_A=trans_a,
        REDUCE_N=reduce_n,
        HAS_SECOND=has_second,
        HAS_BIAS=has_bias,
        BLOCK_M=bm,
        BLOCK_N=bn,
        BLOCK_K=bk,
        EVEN_M_N=even_mn,
        EVEN_K=even_k,
        PEEL_K0=peel,
    )
    if not reduce_n:
        return out
    if sk == 1:
        return out.view(out_shape)
    from .sum import sum_dim

    return sum_dim(out, dim=[0], keepdim=False, dtype=a1.dtype).view(out_shape)


def _as_contig(t):
    return None if t is None else (t if t.is_contiguous() else t.contiguous())


def convolution_double_backward(
    ggI,
    ggW,
    ggb,
    gO,
    weight,
    self,
    stride,
    padding,
    dilation,
    transposed,
    output_padding,
    groups,
    output_mask,
):
    """Compute second-order backward of 1D/2D convolution on Ascend NPU."""
    logger.debug("GEMS_ASCEND CONVOLUTION_DOUBLE_BACKWARD")

    spatial_ndim = weight.ndim - 2
    if spatial_ndim not in (1, 2):
        raise NotImplementedError(
            "_convolution_double_backward: FlagGems supports 1D (3-D operands) and "
            "2D (4-D operands) convolutions, but 3D (5-D operands) is not yet "
            f"implemented. got ndim self={self.ndim}, weight={weight.ndim}, gO={gO.ndim}."
        )

    is_1d = spatial_ndim == 1
    if is_1d:
        ggI = ggI.unsqueeze(-2) if ggI is not None else None
        ggW = ggW.unsqueeze(-2) if ggW is not None else None
        gO, weight, self = gO.unsqueeze(-2), weight.unsqueeze(-2), self.unsqueeze(-2)
        stride, padding = _widen1d(stride, 1), _widen1d(padding, 0)
        dilation = _widen1d(dilation, 1)

    SH, SW = _pair(stride)
    PH, PW = _pair(padding)
    DH, DW = _pair(dilation)
    ggI, ggW, ggb = _as_contig(ggI), _as_contig(ggW), _as_contig(ggb)
    gO, weight, self = _as_contig(gO), _as_contig(weight), _as_contig(self)

    N, IH, IW = self.shape[0], self.shape[2], self.shape[3]
    OH, OW, KH, KW = gO.shape[2], gO.shape[3], weight.shape[2], weight.shape[3]
    geom = ((KH, KW), (SH, SW), (PH, PW), (DH, DW))
    grad_ggO = grad_self = grad_weight = None

    with torch_device_fn.device(self.device):
        if not transposed:
            Co_g, Ci_g = weight.shape[0] // groups, weight.shape[1]
            K, P = Ci_g * KH * KW, OH * OW
            W_m = weight.view(groups, Co_g, K)
            ggW_m = ggW.view(groups, Co_g, K) if ggW is not None else None
            gO_m = gO.view(N, groups, Co_g, P)
            col_ggI = col_X = None
            if ggI is not None and ggW is not None:
                col_ggI, col_X = _launch_im2col(ggI, (OH, OW), *geom, groups, x2=self)
            elif ggI is not None:
                col_ggI, _ = _launch_im2col(ggI, (OH, OW), *geom, groups)
            elif ggW is not None:
                col_X, _ = _launch_im2col(self, (OH, OW), *geom, groups)
            if ggI is not None or ggW is not None:
                a1, b1 = (W_m, col_ggI) if ggI is not None else (ggW_m, col_X)
                dual = ggI is not None and ggW is not None
                a2, b2 = (ggW_m, col_X) if dual else (None, None)
                grad_ggO = _launch_gemm(a1, b1, a2, b2, ggb).view(gO.shape)
            elif ggb is not None:
                grad_ggO = _launch_col2im(
                    None, tuple(gO.shape), (1, 1), *geom, bias=ggb
                )
            if ggW is not None:
                col_s = _launch_gemm(ggW_m, gO_m, trans_a=True)
                grad_self = _launch_col2im(col_s, tuple(self.shape), (OH, OW), *geom)
            if ggI is not None:
                grad_weight = _launch_gemm(
                    gO_m, col_ggI, reduce_n=True, out_shape=tuple(weight.shape)
                )
        else:
            Ci_g, Co_g = weight.shape[0] // groups, weight.shape[1]
            K_tr, P_in = Co_g * KH * KW, IH * IW
            W_m = weight.view(groups, Ci_g, K_tr)
            ggW_m = ggW.view(groups, Ci_g, K_tr) if ggW is not None else None
            X_m = self.view(N, groups, Ci_g, P_in)
            ggI_m = ggI.view(N, groups, Ci_g, P_in) if ggI is not None else None
            if ggI is not None or ggW is not None:
                a1, b1 = (W_m, ggI_m) if ggI is not None else (ggW_m, X_m)
                dual = ggI is not None and ggW is not None
                a2, b2 = (ggW_m, X_m) if dual else (None, None)
                col_ggO = _launch_gemm(a1, b1, a2, b2, trans_a=True)
                grad_ggO = _launch_col2im(
                    col_ggO, tuple(gO.shape), (IH, IW), *geom, bias=ggb
                )
            elif ggb is not None:
                grad_ggO = _launch_col2im(
                    None, tuple(gO.shape), (1, 1), *geom, bias=ggb
                )
            if ggW is not None or ggI is not None:
                col_gO, _ = _launch_im2col(gO, (IH, IW), *geom, groups)
                if ggW is not None:
                    grad_self = _launch_gemm(ggW_m, col_gO).view(self.shape)
                if ggI is not None:
                    grad_weight = _launch_gemm(
                        ggI_m, col_gO, reduce_n=True, out_shape=tuple(weight.shape)
                    )

    if is_1d:
        grad_ggO = grad_ggO.squeeze(-2) if grad_ggO is not None else None
        grad_self = grad_self.squeeze(-2) if grad_self is not None else None
        grad_weight = grad_weight.squeeze(-2) if grad_weight is not None else None
    return grad_ggO, grad_self, grad_weight


def _convolution_double_backward(
    ggI,
    ggW,
    ggb,
    gO,
    weight,
    self,
    stride,
    padding,
    dilation,
    transposed,
    output_padding,
    groups,
    output_mask,
):
    warnings.warn(
        "_convolution_double_backward is deprecated and will be removed in a future release; "
        "use convolution_double_backward instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return convolution_double_backward(
        ggI,
        ggW,
        ggb,
        gO,
        weight,
        self,
        stride,
        padding,
        dilation,
        transposed,
        output_padding,
        groups,
        output_mask,
    )
