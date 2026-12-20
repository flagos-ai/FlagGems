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

"""Ascend TLE implementation of ``aten::triplet_margin_loss``.

Semantics (ATen-compatible):
    d_p(x, y) = norm(x - y + eps, p, dim=-1)      # eps added before abs/norm
    dist_pos  = d_p(anchor, positive)
    dist_neg  = d_p(anchor, negative)             # swap: min(., d_p(pos, neg))
    loss      = clamp_min(margin + dist_pos - dist_neg, 0)
    reduction : 0 ("none") -> loss (shape S[:-1]), 1 ("mean"), 2 ("sum")

Active dynamic kernel set (3 kernels, zero shape/stride constexpr):
  1. ``_triplet_row_tle_kernel``: row-parallel fused TLE kernel with 2-D
     ``[BM, BC]`` ``tle.dsa`` double-buffered UB pipeline on aligned contiguous
     rows, masked 2-D tiles for unaligned single-tile rows, 1-D ``tle.dsa``
     pipeline for multi-tile unit-stride rows, and collapsed stride metadata
     decoding for general non-contiguous/broadcast layouts.
  2. ``_triplet_col_split_tle_kernel``: column-split fused TLE kernel for
     few-row / large-feature inputs, partitioning columns contiguously across
     vector cores with ``tle.dsa.alloc`` + ``tle.dsa.pipeline`` + ``tle.dsa.copy``.
  3. ``_triplet_combine_reduce_kernel``: single-block kernel that combines
     column-split partials or reduces per-core row-loss partials.
"""

import logging
import math

import torch
import torch_npu  # noqa: F401
import triton
import triton.experimental.tle as tle
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)

_NCORES = {}
_MAX_LEAD = 4
_COMB_BG = 64
_UB_TIERS_FAST = (64, 128, 256, 512, 1024, 2048, 4096)
_UB_TIERS_GEN = (64, 128, 256, 512, 1024, 2048)

_TL_DTYPE = {
    torch.float16: tl.float16,
    torch.bfloat16: tl.bfloat16,
    torch.float32: tl.float32,
}

_ROW_NOS = "R C margin eps pp scale mode sa sp sn".split()
_COL_NOS = "R C eps pp Gc mode sa sp sn".split()
_COMB_NOS = "R G margin pp scale mode".split()


def _vector_cores(device):
    dev = device.index
    if dev is None:
        dev = torch.npu.current_device()
    n = _NCORES.get(dev)
    if n is None:
        n = 0
        try:
            n = int(torch.npu.get_device_properties(dev).vector_core_num or 0)
        except Exception:
            n = 0
        if n <= 0:
            try:
                props = triton.runtime.driver.active.utils.get_device_properties(dev)
                n = int(props.get("num_vectorcore", props.get("num_aicore", 0)) or 0)
            except Exception:
                n = 0
        if n <= 0:
            n = 20
        _NCORES[dev] = n
    return n


@triton.jit
def _nan_max_zero(x):
    return tl.where(x != x, x, tl.maximum(x, 0.0))


@triton.jit
def _nan_min(a, b):
    return tl.where(a != a, a, tl.where(b != b, b, tl.minimum(a, b)))


@triton.jit
def _nan_max(a, b):
    return tl.where(a != a, a, tl.where(b != b, b, tl.maximum(a, b)))


@triton.jit
def _elem_term(d, mode, pp, FAST_L2: tl.constexpr):
    if FAST_L2:
        return d * d
    ad = tl.abs(d)
    safe_pp = tl.where(mode == 5, pp, 1.0)
    safe_ad = tl.where(ad == 0.0, 1.0, ad)
    zero_val = tl.where(safe_pp > 0.0, 0.0, float("inf"))
    pow_val = tl.where(ad == 0.0, zero_val, tl.exp2(safe_pp * tl.log2(safe_ad)))
    return tl.where(
        mode == 2,
        d * d,
        tl.where(
            mode == 0,
            (d != 0.0).to(tl.float32),
            tl.where(mode == 5, pow_val, ad),
        ),
    )


@triton.jit
def _accum_step(acc, val, mode, FAST_L2: tl.constexpr):
    if FAST_L2:
        return acc + val
    return tl.where(
        mode == 3,
        _nan_max(acc, val),
        tl.where(mode == 4, _nan_min(acc, val), acc + val),
    )


@triton.jit
def _finish_dist(part, mode, pp, FAST_L2: tl.constexpr):
    if FAST_L2:
        return tl.sqrt(part)
    safe_pp = tl.where(mode == 5, pp, 1.0)
    safe_part = tl.where(part == 0.0, 1.0, part)
    zval = tl.where(safe_pp > 0.0, 0.0, float("inf"))
    pow_res = tl.where(part == 0.0, zval, tl.exp2((1.0 / safe_pp) * tl.log2(safe_part)))
    return tl.where(mode == 2, tl.sqrt(part), tl.where(mode == 5, pow_res, part))


@triton.jit
def _reduce_vec(val, mode, axis: tl.constexpr, FAST_L2: tl.constexpr):
    if FAST_L2:
        return tl.sum(val, axis=axis)
    s = tl.sum(val, axis=axis)
    mx = tl.max(val, axis=axis)
    mn = tl.min(val, axis=axis)
    has_nan = tl.sum((val != val).to(tl.int32), axis=axis) > 0
    ext = tl.where(has_nan, float("nan"), tl.where(mode == 3, mx, mn))
    return tl.where((mode == 3) | (mode == 4), ext, s)


@triton.jit
def _finish_row_loss(
    p_ap, p_an, p_pn, margin, pp, mode, FAST_L2: tl.constexpr, SWAP: tl.constexpr
):
    d_ap = _finish_dist(p_ap, mode, pp, FAST_L2)
    d_an = _finish_dist(p_an, mode, pp, FAST_L2)
    if SWAP:
        d_an = _nan_min(d_an, _finish_dist(p_pn, mode, pp, FAST_L2))
    return _nan_max_zero(margin + d_ap - d_an)


@triton.jit
def _tile2d_loss(
    av,
    pv,
    nv,
    margin,
    eps,
    pp,
    mode,
    mc,
    pad_val,
    MASKED_C: tl.constexpr,
    FAST_L2: tl.constexpr,
    SWAP: tl.constexpr,
):
    t_ap = _elem_term(av - pv + eps, mode, pp, FAST_L2)
    t_an = _elem_term(av - nv + eps, mode, pp, FAST_L2)
    if MASKED_C:
        t_ap = tl.where(mc, t_ap, pad_val)
        t_an = tl.where(mc, t_an, pad_val)
    p_ap = _reduce_vec(t_ap, mode, 1, FAST_L2)
    p_an = _reduce_vec(t_an, mode, 1, FAST_L2)
    if SWAP:
        t_pn = _elem_term(pv - nv + eps, mode, pp, FAST_L2)
        if MASKED_C:
            t_pn = tl.where(mc, t_pn, pad_val)
        p_pn = _reduce_vec(t_pn, mode, 1, FAST_L2)
    else:
        p_pn = p_an
    return _finish_row_loss(p_ap, p_an, p_pn, margin, pp, mode, FAST_L2, SWAP)


@triton.jit
def _unit_tail_accum(
    a_ptr,
    p_ptr,
    n_ptr,
    ba,
    bp,
    bn,
    c0,
    rem_c,
    eps,
    pp,
    mode,
    init_v,
    p_ap,
    p_an,
    p_pn,
    BC: tl.constexpr,
    FAST_L2: tl.constexpr,
    SWAP: tl.constexpr,
):
    cols = tl.arange(0, BC)
    mc = cols < rem_c
    av = tl.load((a_ptr + ba + c0) + cols, mask=mc, other=0.0).to(tl.float32)
    pv = tl.load((p_ptr + bp + c0) + cols, mask=mc, other=0.0).to(tl.float32)
    nv = tl.load((n_ptr + bn + c0) + cols, mask=mc, other=0.0).to(tl.float32)
    r_ap = _reduce_vec(
        tl.where(mc, _elem_term(av - pv + eps, mode, pp, FAST_L2), init_v),
        mode,
        0,
        FAST_L2,
    )
    r_an = _reduce_vec(
        tl.where(mc, _elem_term(av - nv + eps, mode, pp, FAST_L2), init_v),
        mode,
        0,
        FAST_L2,
    )
    p_ap = _accum_step(p_ap, r_ap, mode, FAST_L2)
    p_an = _accum_step(p_an, r_an, mode, FAST_L2)
    if SWAP:
        r_pn = _reduce_vec(
            tl.where(mc, _elem_term(pv - nv + eps, mode, pp, FAST_L2), init_v),
            mode,
            0,
            FAST_L2,
        )
        p_pn = _accum_step(p_pn, r_pn, mode, FAST_L2)
    return p_ap, p_an, p_pn


@triton.jit
def _decode_meta_offs(r, meta_ptr):
    rem = r
    oa = tl.zeros((), dtype=tl.int64)
    op = tl.zeros((), dtype=tl.int64)
    on = tl.zeros((), dtype=tl.int64)
    for k in tl.static_range(0, 4):
        gs = tl.load(meta_ptr + k)
        idx = rem % gs
        rem = rem // gs
        oa += idx * tl.load(meta_ptr + 4 + k)
        op += idx * tl.load(meta_ptr + 8 + k)
        on += idx * tl.load(meta_ptr + 12 + k)
    return oa, op, on


@libentry()
@triton.jit(do_not_specialize=_ROW_NOS)
def _triplet_row_tle_kernel(
    a_ptr,
    p_ptr,
    n_ptr,
    o_ptr,
    meta_ptr,
    R,
    C,
    margin,
    eps,
    pp,
    scale,
    mode,
    sa,
    sp,
    sn,
    DT: tl.constexpr,
    BM: tl.constexpr,
    BC: tl.constexpr,
    SINGLE_C_TILE: tl.constexpr,
    CONTIG_FULL_ROW: tl.constexpr,
    UNIT_COL: tl.constexpr,
    FAST_L2: tl.constexpr,
    SWAP: tl.constexpr,
    WRITE_ROWS: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    nprog = tl.num_programs(0).to(tl.int64)
    R64, C64 = R.to(tl.int64), C.to(tl.int64)
    q, rem_p = R64 // nprog, R64 % nprog
    r_start = pid * q + tl.minimum(pid, rem_p)
    n_rows = q + tl.where(pid < rem_p, 1, 0)
    out_dt = o_ptr.dtype.element_ty
    lsum = tl.zeros((), dtype=tl.float32)

    if SINGLE_C_TILE and CONTIG_FULL_ROW and BC == 1:
        n_full = n_rows // BM
        a_buf = tle.dsa.alloc([BM], dtype=DT, mem_addr_space=tle.dsa.ascend.UB)
        p_buf = tle.dsa.alloc([BM], dtype=DT, mem_addr_space=tle.dsa.ascend.UB)
        n_buf = tle.dsa.alloc([BM], dtype=DT, mem_addr_space=tle.dsa.ascend.UB)
        rm1 = tl.arange(0, BM)
        is_p0 = (not FAST_L2) and (mode == 0)
        for i in tle.dsa.pipeline(0, n_full, 1, num_stages=2):
            r0 = r_start + i.to(tl.int64) * BM
            with tle.dsa.hint(inter_no_alias=True):
                tle.dsa.copy((a_ptr + r0) + rm1, a_buf, [BM])
                tle.dsa.copy((p_ptr + r0) + rm1, p_buf, [BM])
                tle.dsa.copy((n_ptr + r0) + rm1, n_buf, [BM])
            av = tle.dsa.to_tensor(a_buf, writable=False).to(tl.float32)
            pv = tle.dsa.to_tensor(p_buf, writable=False).to(tl.float32)
            nv = tle.dsa.to_tensor(n_buf, writable=False).to(tl.float32)
            d_ap = av - pv + eps
            d_an = av - nv + eps
            d_ap = (d_ap != 0.0).to(tl.float32) if is_p0 else tl.abs(d_ap)
            d_an = (d_an != 0.0).to(tl.float32) if is_p0 else tl.abs(d_an)
            if SWAP:
                d_pn = pv - nv + eps
                d_pn = (d_pn != 0.0).to(tl.float32) if is_p0 else tl.abs(d_pn)
                d_an = _nan_min(d_an, d_pn)
            loss = _nan_max_zero(margin + d_ap - d_an)
            if WRITE_ROWS:
                tl.store((o_ptr + r0) + rm1, loss.to(out_dt))
            else:
                lsum += tl.sum(loss, axis=0)
        rem_r = n_rows - n_full * BM
        if rem_r > 0:
            r0 = r_start + n_full * BM
            mr1 = rm1 < rem_r
            av = tl.load((a_ptr + r0) + rm1, mask=mr1, other=0.0).to(tl.float32)
            pv = tl.load((p_ptr + r0) + rm1, mask=mr1, other=0.0).to(tl.float32)
            nv = tl.load((n_ptr + r0) + rm1, mask=mr1, other=0.0).to(tl.float32)
            d_ap = av - pv + eps
            d_an = av - nv + eps
            d_ap = (d_ap != 0.0).to(tl.float32) if is_p0 else tl.abs(d_ap)
            d_an = (d_an != 0.0).to(tl.float32) if is_p0 else tl.abs(d_an)
            if SWAP:
                d_pn = pv - nv + eps
                d_pn = (d_pn != 0.0).to(tl.float32) if is_p0 else tl.abs(d_pn)
                d_an = _nan_min(d_an, d_pn)
            loss = _nan_max_zero(margin + d_ap - d_an)
            if WRITE_ROWS:
                tl.store((o_ptr + r0) + rm1, loss.to(out_dt), mask=mr1)
            else:
                lsum += tl.sum(tl.where(mr1, loss, 0.0), axis=0)

    elif SINGLE_C_TILE and CONTIG_FULL_ROW:
        n_full = n_rows // BM
        a_buf = tle.dsa.alloc([BM, BC], dtype=DT, mem_addr_space=tle.dsa.ascend.UB)
        p_buf = tle.dsa.alloc([BM, BC], dtype=DT, mem_addr_space=tle.dsa.ascend.UB)
        n_buf = tle.dsa.alloc([BM, BC], dtype=DT, mem_addr_space=tle.dsa.ascend.UB)
        rm = tl.arange(0, BM)[:, None]
        rm1 = tl.arange(0, BM)
        offs2d = rm * BC + tl.arange(0, BC)[None, :]

        for i in tle.dsa.pipeline(0, n_full, 1, num_stages=2):
            r0 = r_start + i.to(tl.int64) * BM
            base = r0 * C64
            with tle.dsa.hint(inter_no_alias=True):
                tle.dsa.copy((a_ptr + base) + offs2d, a_buf, [BM, BC])
                tle.dsa.copy((p_ptr + base) + offs2d, p_buf, [BM, BC])
                tle.dsa.copy((n_ptr + base) + offs2d, n_buf, [BM, BC])
            av = tle.dsa.to_tensor(a_buf, writable=False).to(tl.float32)
            pv = tle.dsa.to_tensor(p_buf, writable=False).to(tl.float32)
            d_ap = _finish_dist(
                _reduce_vec(
                    _elem_term(av - pv + eps, mode, pp, FAST_L2), mode, 1, FAST_L2
                ),
                mode,
                pp,
                FAST_L2,
            )
            nv = tle.dsa.to_tensor(n_buf, writable=False).to(tl.float32)
            d_an = _finish_dist(
                _reduce_vec(
                    _elem_term(av - nv + eps, mode, pp, FAST_L2), mode, 1, FAST_L2
                ),
                mode,
                pp,
                FAST_L2,
            )
            if SWAP:
                d_pn = _finish_dist(
                    _reduce_vec(
                        _elem_term(pv - nv + eps, mode, pp, FAST_L2), mode, 1, FAST_L2
                    ),
                    mode,
                    pp,
                    FAST_L2,
                )
                d_an = _nan_min(d_an, d_pn)
            loss = _nan_max_zero(margin + d_ap - d_an)
            if WRITE_ROWS:
                tl.store((o_ptr + r0) + rm1, loss.to(out_dt))
            else:
                lsum += tl.sum(loss, axis=0)

        rem_r = n_rows - n_full * BM
        if rem_r > 0:
            r0 = r_start + n_full * BM
            base = r0 * C64
            mr, mr1 = rm < rem_r, rm1 < rem_r
            av = tl.load((a_ptr + base) + offs2d, mask=mr, other=0.0).to(tl.float32)
            pv = tl.load((p_ptr + base) + offs2d, mask=mr, other=0.0).to(tl.float32)
            nv = tl.load((n_ptr + base) + offs2d, mask=mr, other=0.0).to(tl.float32)
            loss = _tile2d_loss(
                av, pv, nv, margin, eps, pp, mode, True, 0.0, False, FAST_L2, SWAP
            )
            if WRITE_ROWS:
                tl.store((o_ptr + r0) + rm1, loss.to(out_dt), mask=mr1)
            else:
                lsum += tl.sum(tl.where(mr1, loss, 0.0), axis=0)

    elif SINGLE_C_TILE and UNIT_COL:
        rm = tl.arange(0, BM)[:, None]
        rm1 = tl.arange(0, BM)
        cm = tl.arange(0, BC)[None, :]
        mc = cm < C
        sa64, sp64, sn64 = sa.to(tl.int64), sp.to(tl.int64), sn.to(tl.int64)
        n_full = n_rows // BM
        pad_val = 0.0 if FAST_L2 else tl.where(mode == 4, float("inf"), 0.0)
        for i in tle.dsa.pipeline(0, n_full, 1, num_stages=2):
            r0 = r_start + i.to(tl.int64) * BM
            av = tl.load((a_ptr + r0 * sa64) + rm * sa + cm, mask=mc, other=0.0).to(
                tl.float32
            )
            pv = tl.load((p_ptr + r0 * sp64) + rm * sp + cm, mask=mc, other=0.0).to(
                tl.float32
            )
            nv = tl.load((n_ptr + r0 * sn64) + rm * sn + cm, mask=mc, other=0.0).to(
                tl.float32
            )
            loss = _tile2d_loss(
                av, pv, nv, margin, eps, pp, mode, mc, pad_val, True, FAST_L2, SWAP
            )
            if WRITE_ROWS:
                tl.store((o_ptr + r0) + rm1, loss.to(out_dt))
            else:
                lsum += tl.sum(loss, axis=0)
        rem_r = n_rows - n_full * BM
        if rem_r > 0:
            r0 = r_start + n_full * BM
            mr, mr1 = rm < rem_r, rm1 < rem_r
            m2d = mr & mc
            av = tl.load((a_ptr + r0 * sa64) + rm * sa + cm, mask=m2d, other=0.0).to(
                tl.float32
            )
            pv = tl.load((p_ptr + r0 * sp64) + rm * sp + cm, mask=m2d, other=0.0).to(
                tl.float32
            )
            nv = tl.load((n_ptr + r0 * sn64) + rm * sn + cm, mask=m2d, other=0.0).to(
                tl.float32
            )
            loss = _tile2d_loss(
                av, pv, nv, margin, eps, pp, mode, mc, pad_val, True, FAST_L2, SWAP
            )
            if WRITE_ROWS:
                tl.store((o_ptr + r0) + rm1, loss.to(out_dt), mask=mr1)
            else:
                lsum += tl.sum(tl.where(mr1, loss, 0.0), axis=0)

    elif UNIT_COL:
        n_full_c = C64 // BC
        rem_c = C64 - n_full_c * BC
        cols = tl.arange(0, BC)
        a_buf = tle.dsa.alloc([BC], dtype=DT, mem_addr_space=tle.dsa.ascend.UB)
        p_buf = tle.dsa.alloc([BC], dtype=DT, mem_addr_space=tle.dsa.ascend.UB)
        n_buf = tle.dsa.alloc([BC], dtype=DT, mem_addr_space=tle.dsa.ascend.UB)
        sa64, sp64, sn64 = sa.to(tl.int64), sp.to(tl.int64), sn.to(tl.int64)
        init_v = 0.0 if FAST_L2 else tl.where(mode == 4, float("inf"), 0.0)
        for ri in range(0, n_rows):
            r = r_start + ri
            ba, bp, bn = r * sa64, r * sp64, r * sn64
            acc_ap = tl.full([BC], init_v, dtype=tl.float32)
            acc_an = tl.full([BC], init_v, dtype=tl.float32)
            acc_pn = tl.full([BC], init_v, dtype=tl.float32)
            for ci in tle.dsa.pipeline(0, n_full_c, 1, num_stages=2):
                c0 = ci.to(tl.int64) * BC
                with tle.dsa.hint(inter_no_alias=True):
                    tle.dsa.copy((a_ptr + ba + c0) + cols, a_buf, [BC])
                    tle.dsa.copy((p_ptr + bp + c0) + cols, p_buf, [BC])
                    tle.dsa.copy((n_ptr + bn + c0) + cols, n_buf, [BC])
                av = tle.dsa.to_tensor(a_buf, writable=False).to(tl.float32)
                pv = tle.dsa.to_tensor(p_buf, writable=False).to(tl.float32)
                nv = tle.dsa.to_tensor(n_buf, writable=False).to(tl.float32)
                acc_ap = _accum_step(
                    acc_ap, _elem_term(av - pv + eps, mode, pp, FAST_L2), mode, FAST_L2
                )
                acc_an = _accum_step(
                    acc_an, _elem_term(av - nv + eps, mode, pp, FAST_L2), mode, FAST_L2
                )
                if SWAP:
                    acc_pn = _accum_step(
                        acc_pn,
                        _elem_term(pv - nv + eps, mode, pp, FAST_L2),
                        mode,
                        FAST_L2,
                    )
            p_ap = _reduce_vec(acc_ap, mode, 0, FAST_L2)
            p_an = _reduce_vec(acc_an, mode, 0, FAST_L2)
            p_pn = _reduce_vec(acc_pn, mode, 0, FAST_L2) if SWAP else p_an
            if rem_c > 0:
                p_ap, p_an, p_pn = _unit_tail_accum(
                    a_ptr,
                    p_ptr,
                    n_ptr,
                    ba,
                    bp,
                    bn,
                    n_full_c * BC,
                    rem_c,
                    eps,
                    pp,
                    mode,
                    init_v,
                    p_ap,
                    p_an,
                    p_pn,
                    BC,
                    FAST_L2,
                    SWAP,
                )
            loss = _finish_row_loss(p_ap, p_an, p_pn, margin, pp, mode, FAST_L2, SWAP)
            if WRITE_ROWS:
                tl.store(o_ptr + r, loss.to(out_dt))
            else:
                lsum += loss

    else:
        ca64 = tl.load(meta_ptr + 16)
        cp64 = tl.load(meta_ptr + 17)
        cn64 = tl.load(meta_ptr + 18)
        cols = tl.arange(0, BC)
        init_v = 0.0 if FAST_L2 else tl.where(mode == 4, float("inf"), 0.0)
        for ri in range(0, n_rows):
            r = r_start + ri
            ba, bp, bn = _decode_meta_offs(r, meta_ptr)
            acc_ap = tl.full([BC], init_v, dtype=tl.float32)
            acc_an = tl.full([BC], init_v, dtype=tl.float32)
            acc_pn = tl.full([BC], init_v, dtype=tl.float32)
            for c0 in range(0, C64, BC):
                cc = c0 + cols
                mc = cc < C64
                av = tl.load(a_ptr + ba + cc * ca64, mask=mc, other=0.0).to(tl.float32)
                pv = tl.load(p_ptr + bp + cc * cp64, mask=mc, other=0.0).to(tl.float32)
                nv = tl.load(n_ptr + bn + cc * cn64, mask=mc, other=0.0).to(tl.float32)
                t_ap = tl.where(
                    mc, _elem_term(av - pv + eps, mode, pp, FAST_L2), init_v
                )
                t_an = tl.where(
                    mc, _elem_term(av - nv + eps, mode, pp, FAST_L2), init_v
                )
                acc_ap = _accum_step(acc_ap, t_ap, mode, FAST_L2)
                acc_an = _accum_step(acc_an, t_an, mode, FAST_L2)
                if SWAP:
                    t_pn = tl.where(
                        mc, _elem_term(pv - nv + eps, mode, pp, FAST_L2), init_v
                    )
                    acc_pn = _accum_step(acc_pn, t_pn, mode, FAST_L2)
            p_ap = _reduce_vec(acc_ap, mode, 0, FAST_L2)
            p_an = _reduce_vec(acc_an, mode, 0, FAST_L2)
            p_pn = _reduce_vec(acc_pn, mode, 0, FAST_L2) if SWAP else p_an
            loss = _finish_row_loss(p_ap, p_an, p_pn, margin, pp, mode, FAST_L2, SWAP)
            if WRITE_ROWS:
                tl.store(o_ptr + r, loss.to(out_dt))
            else:
                lsum += loss

    if not WRITE_ROWS:
        tl.store(o_ptr + pid, (lsum * scale).to(out_dt))


@libentry()
@triton.jit(do_not_specialize=_COL_NOS)
def _triplet_col_split_tle_kernel(
    a_ptr,
    p_ptr,
    n_ptr,
    ap_ptr,
    an_ptr,
    pn_ptr,
    R,
    C,
    eps,
    pp,
    Gc,
    mode,
    sa,
    sp,
    sn,
    DT: tl.constexpr,
    BC: tl.constexpr,
    FAST_L2: tl.constexpr,
    SWAP: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    Gc64, C64, R64 = Gc.to(tl.int64), C.to(tl.int64), R.to(tl.int64)
    q, rem_g = C64 // Gc64, C64 % Gc64
    c_start = pid * q + tl.minimum(pid, rem_g)
    n_el = q + tl.where(pid < rem_g, 1, 0)
    n_full = n_el // BC
    rem_c = n_el - n_full * BC
    cols = tl.arange(0, BC)
    init_v = 0.0 if FAST_L2 else tl.where(mode == 4, float("inf"), 0.0)

    a_buf = tle.dsa.alloc([BC], dtype=DT, mem_addr_space=tle.dsa.ascend.UB)
    p_buf = tle.dsa.alloc([BC], dtype=DT, mem_addr_space=tle.dsa.ascend.UB)
    n_buf = tle.dsa.alloc([BC], dtype=DT, mem_addr_space=tle.dsa.ascend.UB)
    sa64, sp64, sn64 = sa.to(tl.int64), sp.to(tl.int64), sn.to(tl.int64)

    for r in range(0, R64):
        ba, bp, bn = r * sa64 + c_start, r * sp64 + c_start, r * sn64 + c_start
        acc_ap = tl.full([BC], init_v, dtype=tl.float32)
        acc_an = tl.full([BC], init_v, dtype=tl.float32)
        acc_pn = tl.full([BC], init_v, dtype=tl.float32)
        for i in tle.dsa.pipeline(0, n_full, 1, num_stages=2):
            c0 = i.to(tl.int64) * BC
            with tle.dsa.hint(inter_no_alias=True):
                tle.dsa.copy((a_ptr + ba + c0) + cols, a_buf, [BC])
                tle.dsa.copy((p_ptr + bp + c0) + cols, p_buf, [BC])
                tle.dsa.copy((n_ptr + bn + c0) + cols, n_buf, [BC])
            av = tle.dsa.to_tensor(a_buf, writable=False).to(tl.float32)
            pv = tle.dsa.to_tensor(p_buf, writable=False).to(tl.float32)
            nv = tle.dsa.to_tensor(n_buf, writable=False).to(tl.float32)
            acc_ap = _accum_step(
                acc_ap, _elem_term(av - pv + eps, mode, pp, FAST_L2), mode, FAST_L2
            )
            acc_an = _accum_step(
                acc_an, _elem_term(av - nv + eps, mode, pp, FAST_L2), mode, FAST_L2
            )
            if SWAP:
                acc_pn = _accum_step(
                    acc_pn, _elem_term(pv - nv + eps, mode, pp, FAST_L2), mode, FAST_L2
                )
        p_ap = _reduce_vec(acc_ap, mode, 0, FAST_L2)
        p_an = _reduce_vec(acc_an, mode, 0, FAST_L2)
        p_pn = _reduce_vec(acc_pn, mode, 0, FAST_L2) if SWAP else p_an
        if rem_c > 0:
            p_ap, p_an, p_pn = _unit_tail_accum(
                a_ptr,
                p_ptr,
                n_ptr,
                ba,
                bp,
                bn,
                n_full * BC,
                rem_c,
                eps,
                pp,
                mode,
                init_v,
                p_ap,
                p_an,
                p_pn,
                BC,
                FAST_L2,
                SWAP,
            )
        pos = r * Gc64 + pid
        tl.store(ap_ptr + pos, p_ap)
        tl.store(an_ptr + pos, p_an)
        if SWAP:
            tl.store(pn_ptr + pos, p_pn)


@libentry()
@triton.jit(do_not_specialize=_COMB_NOS)
def _triplet_combine_reduce_kernel(
    ap_ptr,
    an_ptr,
    pn_ptr,
    o_ptr,
    R,
    G,
    margin,
    pp,
    scale,
    mode,
    BG: tl.constexpr,
    COMBINE_COLS: tl.constexpr,
    FAST_L2: tl.constexpr,
    SWAP: tl.constexpr,
    WRITE_ROWS: tl.constexpr,
):
    kk = tl.arange(0, BG)
    out_dt = o_ptr.dtype.element_ty
    G64 = G.to(tl.int64)

    if not COMBINE_COLS:
        acc = tl.zeros([BG], dtype=tl.float32)
        for g0 in range(0, G64, BG):
            gg = g0 + kk
            acc += tl.load(ap_ptr + gg, mask=gg < G64, other=0.0).to(tl.float32)
        tl.store(o_ptr, (tl.sum(acc, axis=0) * scale).to(out_dt))
        return

    R64 = R.to(tl.int64)
    init_v = 0.0 if FAST_L2 else tl.where(mode == 4, float("inf"), 0.0)
    lsum = tl.zeros((), dtype=tl.float32)
    for r in range(0, R64):
        base = r * G64
        acc_ap = tl.full([BG], init_v, dtype=tl.float32)
        acc_an = tl.full([BG], init_v, dtype=tl.float32)
        acc_pn = tl.full([BG], init_v, dtype=tl.float32)
        for g0 in range(0, G64, BG):
            gg = g0 + kk
            mg = gg < G64
            vp = tl.load(ap_ptr + base + gg, mask=mg, other=init_v).to(tl.float32)
            vn = tl.load(an_ptr + base + gg, mask=mg, other=init_v).to(tl.float32)
            acc_ap = _accum_step(acc_ap, vp, mode, FAST_L2)
            acc_an = _accum_step(acc_an, vn, mode, FAST_L2)
            if SWAP:
                vq = tl.load(pn_ptr + base + gg, mask=mg, other=init_v).to(tl.float32)
                acc_pn = _accum_step(acc_pn, vq, mode, FAST_L2)
        p_ap = _reduce_vec(acc_ap, mode, 0, FAST_L2)
        p_an = _reduce_vec(acc_an, mode, 0, FAST_L2)
        p_pn = _reduce_vec(acc_pn, mode, 0, FAST_L2) if SWAP else p_an
        loss = _finish_row_loss(p_ap, p_an, p_pn, margin, pp, mode, FAST_L2, SWAP)
        if WRITE_ROWS:
            tl.store(o_ptr + r, loss.to(out_dt))
        else:
            lsum += loss
    if not WRITE_ROWS:
        tl.store(o_ptr, (lsum * scale).to(out_dt))


def _lead_groups(tensors, shape):
    nd = len(shape) - 1
    if nd <= 0:
        return []
    groups = []
    cur_size = shape[nd - 1]
    cur_strides = [t.stride(nd - 1) for t in tensors]
    for i in range(nd - 2, -1, -1):
        if all(t.stride(i) == cur_strides[j] * cur_size for j, t in enumerate(tensors)):
            cur_size *= shape[i]
        else:
            groups.append((cur_size, cur_strides))
            cur_size = shape[i]
            cur_strides = [t.stride(i) for t in tensors]
    groups.append((cur_size, cur_strides))
    return groups


def _mode_of(pval):
    if pval == 2.0:
        return 2
    if pval == 1.0:
        return 1
    if pval == 0.0:
        return 0
    if pval == float("inf"):
        return 3
    if pval == float("-inf"):
        return 4
    return 5


def _select_bc(c_len, fast_l2, swap, unit_contig=False):
    if c_len == 1 and unit_contig:
        return 1
    tiers = _UB_TIERS_FAST if (fast_l2 and not swap) else _UB_TIERS_GEN
    for t in tiers:
        if c_len <= t:
            return t
    return tiers[-1]


def _select_bm(bc, elem_bytes, fast_l2, swap):
    if bc == 1:
        return 4096 if (fast_l2 and not swap) else 2048
    if not fast_l2:
        budget, max_bm = (2048 if swap else 4096), 32
    elif swap:
        budget, max_bm = 4096, 32
    elif elem_bytes == 2 or bc <= 2048:
        budget, max_bm = 8192, 64
    else:
        budget, max_bm = 4096, 64
    return min(max(1, budget // bc), max_bm)


def triplet_margin_loss(
    anchor,
    positive,
    negative,
    margin=1.0,
    p=2.0,
    eps=1e-6,
    swap=False,
    reduction="mean",
):
    logger.debug("GEMS_ASCEND TRIPLET_MARGIN_LOSS")

    if isinstance(reduction, str):
        red = {"none": 0, "mean": 1, "sum": 2}[reduction.lower()]
    elif reduction is None:
        red = 0
    else:
        red = int(reduction)
    if red not in (0, 1, 2):
        raise ValueError("triplet_margin_loss: invalid reduction")

    shape = torch.broadcast_shapes(
        tuple(anchor.shape), tuple(positive.shape), tuple(negative.shape)
    )
    res_dtype = torch.promote_types(
        torch.promote_types(anchor.dtype, positive.dtype), negative.dtype
    )
    dev = anchor.device

    if len(shape) == 0:
        R, C, out_shape = 1, 1, ()
        a, b, c = anchor.reshape(1, 1), positive.reshape(1, 1), negative.reshape(1, 1)
        work_shape = (1, 1)
    else:
        C = shape[-1]
        R = math.prod(shape[:-1])
        out_shape = tuple(shape[:-1])
        a = anchor if tuple(anchor.shape) == shape else anchor.expand(shape)
        b = positive if tuple(positive.shape) == shape else positive.expand(shape)
        c = negative if tuple(negative.shape) == shape else negative.expand(shape)
        work_shape = shape

    if R == 0:
        if red == 0:
            return torch.empty(out_shape, dtype=res_dtype, device=dev)
        if red == 1:
            return torch.full((), float("nan"), dtype=res_dtype, device=dev)
        return torch.zeros((), dtype=res_dtype, device=dev)

    margin_f = float(margin)
    if C == 0:
        loss_val = margin_f if math.isnan(margin_f) else max(margin_f, 0.0)
        if red == 0:
            return torch.full(out_shape, loss_val, dtype=res_dtype, device=dev)
        if red == 1:
            return torch.full((), loss_val, dtype=res_dtype, device=dev)
        return torch.full((), loss_val * R, dtype=res_dtype, device=dev)

    work_dtype = torch.float32 if res_dtype not in _TL_DTYPE else res_dtype
    a, b, c = (t if t.dtype == work_dtype else t.to(work_dtype) for t in (a, b, c))
    tl_dt = _TL_DTYPE[work_dtype]

    groups = _lead_groups([a, b, c], work_shape)
    if len(groups) > _MAX_LEAD:
        a, b, c = a.contiguous(), b.contiguous(), c.contiguous()
        groups = _lead_groups([a, b, c], work_shape)

    ca, cp, cn = int(a.stride(-1)), int(b.stride(-1)), int(c.stride(-1))
    unit_col = len(groups) <= 1 and ca == 1 and cp == 1 and cn == 1
    sa, sp, sn = (int(groups[0][1][j]) for j in range(3)) if groups else (0, 0, 0)

    pval, mode, swap_b, eps_f = float(p), _mode_of(float(p)), bool(swap), float(eps)
    fast_l2 = mode == 2
    scale = (1.0 / R) if red == 1 else 1.0
    ncores = _vector_cores(dev)

    out = torch.empty(out_shape if red == 0 else (), dtype=work_dtype, device=dev)
    out_flat = out.reshape(-1) if red == 0 else out
    unit_contig = unit_col and (R == 1 or (sa == C and sp == C and sn == C))
    bc = _select_bc(C, fast_l2, swap_b, unit_contig)
    total = R * C

    with torch_device_fn.device(dev):
        if unit_col and R < ncores and C > bc and total > 65536:
            gc = min(ncores, (C + bc - 1) // bc)
            ap = torch.empty((R, gc), dtype=torch.float32, device=dev)
            an = torch.empty((R, gc), dtype=torch.float32, device=dev)
            pn = torch.empty((R, gc), dtype=torch.float32, device=dev) if swap_b else an
            col_args = (a, b, c, ap, an, pn, R, C, eps_f, pval, gc, mode, sa, sp, sn)
            _triplet_col_split_tle_kernel[(gc,)](
                *col_args, DT=tl_dt, BC=bc, FAST_L2=fast_l2, SWAP=swap_b
            )
            cmb_args = (ap, an, pn, out_flat, R, gc, margin_f, pval, scale, mode)
            _triplet_combine_reduce_kernel[(1,)](
                *cmb_args,
                BG=_COMB_BG,
                COMBINE_COLS=True,
                FAST_L2=fast_l2,
                SWAP=swap_b,
                WRITE_ROWS=(red == 0),
            )
        else:
            if unit_col:
                meta = a
            else:
                gs, ga, gp, gn = ([1] * 4, [0] * 4, [0] * 4, [0] * 4)
                for k, (sz, st) in enumerate(groups):
                    gs[k], ga[k], gp[k], gn[k] = (
                        int(sz),
                        int(st[0]),
                        int(st[1]),
                        int(st[2]),
                    )
                meta = torch.tensor(
                    [*gs, *ga, *gp, *gn, ca, cp, cn], dtype=torch.int64, device=dev
                )
            single_c_tile = C <= bc
            contig_full = (
                single_c_tile
                and unit_col
                and (C == bc)
                and (R == 1 or (sa == C and sp == C and sn == C))
            )
            bm = (
                _select_bm(bc, a.element_size(), fast_l2, swap_b)
                if (single_c_tile and unit_col)
                else 1
            )
            g = (
                1
                if (total <= 32768 and red != 0)
                else max(1, min(ncores, (R + bm - 1) // bm))
            )
            use_parts = red != 0 and g > 1
            dst = (
                torch.empty((g,), dtype=torch.float32, device=dev)
                if use_parts
                else out_flat
            )
            row_args = (
                a,
                b,
                c,
                dst,
                meta,
                R,
                C,
                margin_f,
                eps_f,
                pval,
                1.0 if use_parts else scale,
                mode,
                sa,
                sp,
                sn,
            )
            _triplet_row_tle_kernel[(g,)](
                *row_args,
                DT=tl_dt,
                BM=bm,
                BC=bc,
                SINGLE_C_TILE=single_c_tile,
                CONTIG_FULL_ROW=contig_full,
                UNIT_COL=unit_col,
                FAST_L2=fast_l2,
                SWAP=swap_b,
                WRITE_ROWS=(red == 0),
            )
            if use_parts:
                red_args = (dst, dst, dst, out_flat, 1, g, margin_f, pval, scale, mode)
                _triplet_combine_reduce_kernel[(1,)](
                    *red_args,
                    BG=_COMB_BG,
                    COMBINE_COLS=False,
                    FAST_L2=fast_l2,
                    SWAP=False,
                    WRITE_ROWS=False,
                )

    return out.to(res_dtype) if res_dtype != work_dtype else out
