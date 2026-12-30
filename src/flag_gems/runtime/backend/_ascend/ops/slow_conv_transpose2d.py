# Copyright 2026, The FlagOS Contributors.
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

"""Ascend NPU implementation of ``aten::slow_conv_transpose2d``.

Uses a 3-kernel NHWC Cube + TLE pipeline for contiguous fp16/bf16/fp32
tensors with unit dilation and stride (1, 1) or (2, 2):
1. ``_pack_nhwc_kernel``: parallel 2D contiguous-burst weight packing (with
   one packed matrix per real tap), border zeroing, and NCHW->NHWC packing.
2. ``_cube_nhwc_to_nchw_kernel``: Cube GEMM with peeled step 0
   writing ``W_T @ X_nhwc^T`` directly in NCHW ``raw`` layout.
3. ``_store_or_direct_tle_kernel``: TLE-pipelined output extraction & bias
   epilogue (``MODE`` 0/1/2). Nonfinite weights, fp64, dilation > 1, general
   strides and strided inputs use the masked direct FMA path.
"""

import logging

import torch
import triton
import triton.experimental.tle as tle
import triton.language as tl
from triton.runtime import driver

from flag_gems.ops.slow_conv_transpose2d import _backward, _grad_bias, _pair
from flag_gems.runtime import torch_device_fn

from .copy import copy_

logger = logging.getLogger(__name__)

_CORE_CACHE = {}
_MAX_WS_BYTES = 128 * 1024 * 1024

_PACK_DNS = ("N Cin Hin Win Cout KH KW PC PO START WP SP t_groups pack_w").split()
_CUBE_DNS = ("total_tiles PC PO SP Q ORIGIN WP KH KW tiles_m tiles_n").split()
_FMA_DNS = (
    "N Cout Hout Wout ph pw bs Cin Hin Win KH KW sh sw dh dw "
    "xs0 xs1 xs2 xs3 ws0 ws1 ws2 ws3 os0 os1 os2 os3"
).split()
_STORE_DNS = (
    "N Cout Hout Wout ph pw bs PO batch_stride Q WP qh_min qw_min "
    "strips nc_chunks chunk_size num_flags Cin Hin Win KH KW"
).split()


def _device_cores(device):
    """Query (num_aicore, num_vectorcore) dynamically from the Ascend driver."""
    dev_idx = (
        device.index if device.index is not None else torch_device_fn.current_device()
    )
    cached = _CORE_CACHE.get(dev_idx)
    if cached is not None:
        return cached
    props = driver.active.utils.get_device_properties(dev_idx)
    n_ai = int(props.get("num_aicore", 0) or 0)
    n_vec = int(props.get("num_vectorcore", 0) or 0)
    if n_ai <= 0:
        n_ai = max(1, n_vec // 2) if n_vec > 0 else 1
    if n_vec <= 0:
        n_vec = n_ai * 2
    _CORE_CACHE[dev_idx] = (n_ai, n_vec)
    return n_ai, n_vec


def _may_alias(a, b):
    return (
        a is not None
        and b is not None
        and a.device == b.device
        and a.untyped_storage().data_ptr() == b.untyped_storage().data_ptr()
    )


@triton.jit
def _pack_input_tile(
    x_ptr,
    px_ptr,
    xt,
    hwc_tiles,
    hw_tiles,
    w_tiles,
    Cin,
    Hin,
    Win,
    SP,
    START,
    WP,
    PC,
    BK_X: tl.constexpr,
    BW_X: tl.constexpr,
    ROW_PAD: tl.constexpr,
    ROWS_X: tl.constexpr,
    PAD_C: tl.constexpr,
):
    n_idx = xt // hwc_tiles
    rem = xt % hwc_tiles
    ci0 = (rem // hw_tiles) * BK_X
    hw = rem % hw_tiles
    r0 = (hw // w_tiles) * ROWS_X
    c0 = (hw % w_tiles) * BW_X
    sb = x_ptr + (n_idx * Cin * Hin + r0) * Win
    db = px_ptr + (n_idx * SP + START + r0 * WP) * PC
    if ROW_PAD:
        # Treat adjacent complete rows as one contiguous read per
        # channel. Only split rows when writing the interleaved halo.
        if PAD_C:
            src = tl.make_block_ptr(
                sb,
                (Cin, Win * ROWS_X),
                (Hin * Win, 1),
                (0, c0),
                (BK_X, BW_X * ROWS_X),
                (1, 0),
            )
            data = tl.load(src, boundary_check=(0,), padding_option="zero")
        else:
            ci = tl.arange(0, BK_X)
            col = tl.arange(0, BW_X * ROWS_X)
            data = tl.load(sb + c0 + ci[:, None] * (Hin * Win) + col[None, :])
        rows = tl.arange(0, ROWS_X)[:, None]
        body = tl.arange(0, BW_X * BK_X)[None, :]
        dst = db + rows * WP * BK_X
        tl.store(
            dst + c0 * BK_X + body,
            tl.trans(data).reshape((ROWS_X, BW_X * BK_X)),
        )
        if c0 + BW_X == Win:
            pad = tl.arange(0, ROW_PAD * BK_X)[None, :]
            tl.store(
                dst + Win * BK_X + pad,
                tl.full((ROWS_X, ROW_PAD * BK_X), 0, px_ptr.dtype.element_ty),
            )
    else:
        src = tl.make_block_ptr(
            sb, (Cin, Win), (Hin * Win, 1), (ci0, c0), (BK_X, BW_X), (1, 0)
        )
        val = tl.load(src, boundary_check=(0, 1), padding_option="zero")
        dst = tl.make_block_ptr(db, (WP, PC), (PC, 1), (c0, ci0), (BW_X, BK_X), (1, 0))
        tl.store(dst, tl.trans(val), boundary_check=(0, 1))


@triton.jit(do_not_specialize=_PACK_DNS)
def _pack_nhwc_kernel(
    x_ptr,
    w_ptr,
    px_ptr,
    pw_ptr,
    flags_ptr,
    N,
    Cin,
    Hin,
    Win,
    Cout,
    KH,
    KW,
    PC,
    PO,
    START,
    WP,
    SP,
    t_groups,
    pack_w,
    BK_X: tl.constexpr,
    BW_X: tl.constexpr,
    B_CT: tl.constexpr,
    ROW_PAD: tl.constexpr,
    ROWS_X: tl.constexpr,
    PAD_C: tl.constexpr,
    GROUPS: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    taps = KH * KW
    ci_tw = PC // 16
    co_tw = PO // 16
    w_tasks = (t_groups * ci_tw * co_tw) if pack_w != 0 else 0

    co_local = tl.arange(0, 16)
    ci_local = tl.arange(0, 16)
    ct_total = Cout * taps
    zeros16 = tl.zeros((16, 16), dtype=pw_ptr.dtype.element_ty)
    base_idx = co_local[:, None] * taps + ci_local[None, :] * B_CT

    if GROUPS:
        # One wave covers all full weight tiles. Each program gathers
        # the same number of taps, so the loop can be unrolled.
        if pid < w_tasks:
            tg = pid % GROUPS
            cc = pid // GROUPS
            ci0 = (cc % ci_tw) * 16
            co0 = (cc // ci_tw) * 16
            t0 = (B_CT // 16 // GROUPS) * tg
            val = tl.load(
                w_ptr
                + (ci0 + ci_local[:, None]) * ct_total
                + co0 * taps
                + tl.arange(0, B_CT)[None, :]
            )
            # Gather directly from the original [Cin, Cout * taps] block.
            w_flat = val.reshape((B_CT * 16,))
            for t in tl.static_range(B_CT // 16 // GROUPS):
                tap = t0 + t
                idx = (base_idx + tap).reshape((256,))
                sl = tl.gather(w_flat, idx, axis=0).reshape((16, 16))
                dst = pw_ptr + (tap * PO + co0 + co_local[:, None]) * PC
                tl.store(dst + ci0 + ci_local[None, :], sl)

            if tg == 0:
                # Integer magnitudes preserve NaNs through the max reduction.
                bits = w_flat.to(tl.float32).to(tl.int32, bitcast=True)
                tl.store(flags_ptr + cc, tl.max(bits & 0x7FFFFFFF, 0))
    else:
        for task in range(pid, w_tasks, nprog):
            tg = task % t_groups
            cc = task // t_groups
            ci0 = (cc % ci_tw) * 16
            co0 = (cc // ci_tw) * 16
            # Divide real taps evenly. The first group also checks the weight tile.
            t0 = tg * taps // t_groups
            end = (tg + 1) * taps // t_groups
            if ci0 >= Cin:
                if tg == 0:
                    tl.store(flags_ptr + cc, 0)
                for tap in range(t0, end):
                    dst = pw_ptr + (tap * PO + co0 + co_local[:, None]) * PC
                    tl.store(dst + ci0 + ci_local[None, :], zeros16)
            else:
                src_w = tl.make_block_ptr(
                    w_ptr,
                    (Cin, ct_total),
                    (ct_total, 1),
                    (ci0, co0 * taps),
                    (16, B_CT),
                    (1, 0),
                )
                val = tl.load(src_w, boundary_check=(0, 1), padding_option="zero")
                # Gather directly from the original [Cin, Cout * taps] block.
                w_flat = val.reshape((B_CT * 16,))
                if tg == 0:
                    # Integer magnitudes preserve NaNs through the max reduction.
                    bits = w_flat.to(tl.float32).to(tl.int32, bitcast=True)
                    tl.store(flags_ptr + cc, tl.max(bits & 0x7FFFFFFF, 0))
                for tap in range(t0, end):
                    idx = (base_idx + tap).reshape((256,))
                    sl = tl.gather(w_flat, idx, axis=0).reshape((16, 16))
                    dst = pw_ptr + (tap * PO + co0 + co_local[:, None]) * PC
                    tl.store(dst + ci0 + ci_local[None, :], sl)

    tail_start = START + Hin * WP
    tail_len = SP - tail_start
    head_chunks = (START * PC + 2047) // 2048
    z_per_n = head_chunks + (tail_len * PC + 2047) // 2048
    z_tasks = N * z_per_n
    pid_z = (pid + nprog - (w_tasks % nprog)) % nprog
    if z_tasks > 0:
        z_t = tl.zeros((2048,), dtype=px_ptr.dtype.element_ty)
        lo2048 = tl.arange(0, 2048)
        for zt in range(pid_z, z_tasks, nprog):
            n_idx = zt // z_per_n
            loc = zt % z_per_n
            base_n = px_ptr + n_idx * SP * PC
            if loc < head_chunks:
                off = loc * 2048
                tl.store(base_n + off + lo2048, z_t, mask=(off + lo2048) < (START * PC))
            else:
                off = (loc - head_chunks) * 2048
                tl.store(
                    base_n + tail_start * PC + off + lo2048,
                    z_t,
                    mask=(off + lo2048) < (tail_len * PC),
                )

    w_tiles = (WP - ROW_PAD + BW_X - 1) // BW_X
    ci_tiles_x = (PC + BK_X - 1) // BK_X
    hw_tiles = (Hin // ROWS_X) * w_tiles
    hwc_tiles = ci_tiles_x * hw_tiles
    pid_x = (pid + nprog - ((w_tasks + z_tasks) % nprog)) % nprog
    if GROUPS:
        for i in tle.dsa.pipeline(
            0, tl.cdiv(N * hwc_tiles - pid_x, nprog), 1, num_stages=2
        ):
            xt = pid_x + i * nprog
            _pack_input_tile(
                x_ptr,
                px_ptr,
                xt,
                hwc_tiles,
                hw_tiles,
                w_tiles,
                Cin,
                Hin,
                Win,
                SP,
                START,
                WP,
                PC,
                BK_X,
                BW_X,
                ROW_PAD,
                ROWS_X,
                PAD_C,
            )
    else:
        for xt in range(pid_x, N * hwc_tiles, nprog):
            _pack_input_tile(
                x_ptr,
                px_ptr,
                xt,
                hwc_tiles,
                hw_tiles,
                w_tiles,
                Cin,
                Hin,
                Win,
                SP,
                START,
                WP,
                PC,
                BK_X,
                BW_X,
                ROW_PAD,
                ROWS_X,
                PAD_C,
            )


@triton.jit(do_not_specialize=_CUBE_DNS)
def _cube_nhwc_to_nchw_kernel(
    px_ptr,
    pw_ptr,
    raw_ptr,
    total_tiles,
    PC,
    PO,
    SP,
    Q,
    ORIGIN,
    WP,
    KH,
    KW,
    tiles_m,
    tiles_n,
    STRIDE: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    SINGLE_K_3X3: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    k_blocks = 1 if SINGLE_K_3X3 else PC // BK
    m_offs = tl.arange(0, BM)
    n_offs = tl.arange(0, BN)
    k_offs = tl.arange(0, BK)
    tiles_mn = tiles_m * tiles_n

    # At stride two each parity has its own set of taps. A zero weight
    # cannot stand in for an absent tap: 0 * NaN would contaminate the
    # adjacent phase. Keep each Cube tile inside a single phase.
    for tile in range(pid, total_tiles, nprog):
        if STRIDE == 2:
            # Odd kernels give the phases different numbers of taps. Make
            # each phase span the whole batch so its heavy tiles are
            # distributed across the Cube cores before starting the next.
            phase_tiles = total_tiles // 4
            group = tile // phase_tiles
            within = tile % phase_tiles
            image = within // (tiles_mn // 4)
            rem = within % (tiles_mn // 4)
            row = group * PO + (rem // tiles_n) * BM
        else:
            image = tile // tiles_mn
            rem = tile % tiles_mn
            row = (rem // tiles_n) * BM
        pos = (rem % tiles_n) * BN + n_offs
        if STRIDE == 2:
            ph = group // 2
            pw = group % 2
            oc = row - group * PO + m_offs
            nh = (KH + 1 - ph) // 2
            nw = (KW + 1 - pw) // 2
            first = ph * KW + pw
        else:
            oc = row + m_offs
            nh = 3 if SINGLE_K_3X3 else KH
            nw = 3 if SINGLE_K_3X3 else KW
            first = 0

        # The packer zeroes a halo around the input. ORIGIN covers the
        # largest backward shift. The final tile has storage up to BN.
        x_img = px_ptr + (image * SP + ORIGIN) * PC
        a0 = tl.load(pw_ptr + (first * PO + oc[:, None]) * PC + k_offs[None, :])
        b0 = tl.load(x_img + pos[:, None] * PC + k_offs[None, :])
        acc = tl.dot(a0, tl.trans(b0), allow_tf32=False)

        for step in range(1, nh * nw * k_blocks):
            tap = step // k_blocks
            th = tap // nw
            tw = tap % nw
            w_idx = step if SINGLE_K_3X3 else first + STRIDE * (th * KW + tw)
            ic = (step % k_blocks) * BK + k_offs
            a = tl.load(pw_ptr + (w_idx * PO + oc[:, None]) * PC + ic[None, :])
            b = tl.load(x_img + (pos[:, None] - th * WP - tw) * PC + ic[None, :])
            acc = tl.dot(a, tl.trans(b), acc=acc, allow_tf32=False)

        raw_row = image * (PO * STRIDE * STRIDE) + row + m_offs
        tl.store(
            raw_ptr + raw_row[:, None] * Q + pos[None, :],
            acc.to(raw_ptr.dtype.element_ty),
        )


@triton.jit(do_not_specialize=_FMA_DNS)
def _masked_fma_kernel(
    x_ptr,
    w_ptr,
    b_ptr,
    o_ptr,
    N,
    Cout,
    Hout,
    Wout,
    ph,
    pw,
    bs,
    Cin,
    Hin,
    Win,
    KH,
    KW,
    sh,
    sw,
    dh,
    dw,
    xs0,
    xs1,
    xs2,
    xs3,
    ws0,
    ws1,
    ws2,
    ws3,
    os0,
    os1,
    os2,
    os3,
    HAS_BIAS: tl.constexpr,
    OUT_BLK: tl.constexpr,
    ACC64: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    out_ty = o_ptr.dtype.element_ty
    plane_out = Hout * Wout
    lane = tl.arange(0, OUT_BLK)
    per_n = Cout * plane_out
    blk_per_n = (per_n + OUT_BLK - 1) // OUT_BLK
    for blk in range(pid, N * blk_per_n, nprog):
        n_idx = blk // blk_per_n
        loc = (blk % blk_per_n) * OUT_BLK + lane
        valid = loc < per_n
        safe_loc = tl.where(valid, loc, 0)
        ow = safe_loc % Wout
        t = safe_loc // Wout
        oh = t % Hout
        co = t // Hout
        acc = tl.zeros((OUT_BLK,), dtype=tl.float64 if ACC64 else tl.float32)
        x_n = x_ptr + n_idx * xs0
        for ci in range(0, Cin):
            xbase = x_n + ci * xs1
            wbase = w_ptr + ci * ws0 + co * ws1
            for kh in range(0, KH):
                nh = oh + ph - kh * dh
                nh_nn = nh >= 0
                nh_s = tl.where(nh_nn, nh, 0)
                qh = nh_s // sh
                vh = nh_nn & (qh * sh == nh_s) & (qh < Hin)
                ih = tl.where(vh, qh, 0)
                for kw in range(0, KW):
                    nw = ow + pw - kw * dw
                    nw_nn = nw >= 0
                    nw_s = tl.where(nw_nn, nw, 0)
                    qw = nw_s // sw
                    vw = nw_nn & (qw * sw == nw_s) & (qw < Win)
                    iw = tl.where(vw, qw, 0)
                    ok = valid & vh & vw
                    xv = tl.load(xbase + ih * xs2 + iw * xs3, mask=ok, other=0.0)
                    wv = tl.load(wbase + kh * ws2 + kw * ws3, mask=ok, other=0.0)
                    if ACC64:
                        acc = acc + xv.to(tl.float64) * wv.to(tl.float64)
                    else:
                        acc = acc + xv.to(tl.float32) * wv.to(tl.float32)
        if HAS_BIAS:
            bv = tl.load(b_ptr + co * bs, mask=valid, other=0.0)
            acc = acc + (bv.to(tl.float64) if ACC64 else bv.to(tl.float32))
        tl.store(
            o_ptr + n_idx * os0 + co * os1 + oh * os2 + ow * os3,
            acc.to(out_ty),
            mask=valid,
        )


@triton.jit(do_not_specialize=_STORE_DNS)
def _store_or_direct_tle_kernel(
    raw_ptr,
    x_ptr,
    w_ptr,
    b_ptr,
    o_ptr,
    N,
    Cout,
    Hout,
    Wout,
    ph,
    pw,
    bs,
    PO,
    batch_stride,
    Q,
    WP,
    qh_min,
    qw_min,
    strips,
    nc_chunks,
    chunk_size,
    flags_ptr,
    num_flags,
    Cin,
    Hin,
    Win,
    KH,
    KW,
    FLAG_BLOCK: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    MODE: tl.constexpr,
    OUT_BLK: tl.constexpr,
    WIN_BLK: tl.constexpr,
    CAST_BIAS_F32: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    out_ty = o_ptr.dtype.element_ty
    plane_out = Hout * Wout
    total_nc = N * Cout

    # One integer summary per 16 x 16 channel tile, shared by every
    # batch chunk. Bound scratch use for large or irregular channel counts.
    if FLAG_BLOCK:
        flags = tl.load(flags_ptr + tl.arange(0, FLAG_BLOCK))
        max_bits = tl.max(flags, 0)
    else:
        max_bits = 0
        for start in range(0, num_flags, 256):
            offsets = start + tl.arange(0, 256)
            flags = tl.load(flags_ptr + offsets, mask=offsets < num_flags, other=0)
            max_bits = tl.maximum(max_bits, tl.max(flags, 0))
    # Zero padding cannot represent an absent product with a nonfinite
    # weight. Only in that case, recompute with explicit spatial masks.
    if max_bits >= 0x7F800000:
        stride: tl.constexpr = 2 if MODE == 2 else 1
        _masked_fma_kernel(
            x_ptr,
            w_ptr,
            b_ptr,
            o_ptr,
            N,
            Cout,
            Hout,
            Wout,
            ph,
            pw,
            bs,
            Cin,
            Hin,
            Win,
            KH,
            KW,
            stride,
            stride,
            1,
            1,
            Cin * Hin * Win,
            Hin * Win,
            Win,
            1,
            Cout * KH * KW,
            KH * KW,
            KW,
            1,
            Cout * plane_out,
            plane_out,
            Wout,
            1,
            HAS_BIAS,
            256,
            False,
        )
        return
    if MODE == 0:
        total_jobs = strips * nc_chunks
        lane = tl.arange(0, OUT_BLK)
        for job in range(pid, total_jobs, nprog):
            first = (job // nc_chunks) * OUT_BLK
            nc_start = (job % nc_chunks) * chunk_size
            nc_end = tl.minimum(nc_start + chunk_size, total_nc)
            offset = first + lane
            valid = offset < plane_out
            is_full = (first + OUT_BLK) <= plane_out
            for nc in tle.dsa.pipeline(nc_start, nc_end, 1, num_stages=2):
                co = nc % Cout
                src = raw_ptr + (nc // Cout) * batch_stride + co * Q + offset
                v = tl.load(src)
                if HAS_BIAS:
                    bv = tl.load(b_ptr + co * bs)
                    v = (
                        (v.to(tl.float32) + bv.to(tl.float32)).to(out_ty)
                        if CAST_BIAS_F32
                        else (v + bv)
                    )
                dst = o_ptr + nc * plane_out + offset
                if is_full:
                    tl.store(dst, v)
                else:
                    tl.store(dst, v, mask=valid)
    elif MODE == 1:
        total_jobs = strips * nc_chunks
        lane = tl.arange(0, OUT_BLK)
        ext = tl.arange(0, WIN_BLK)
        diff_w = WP - Wout
        for job in range(pid, total_jobs, nprog):
            first = (job // nc_chunks) * OUT_BLK
            nc_start = (job % nc_chunks) * chunk_size
            nc_end = tl.minimum(nc_start + chunk_size, total_nc)
            r_first = first // Wout
            c_first = first - r_first * Wout
            begin = r_first * WP + c_first
            offset = first + lane
            valid = offset < plane_out
            is_full = (first + OUT_BLK) <= plane_out
            local = tl.where(valid, ((c_first + lane) // Wout) * diff_w + lane, 0)
            for nc in tle.dsa.pipeline(nc_start, nc_end, 1, num_stages=2):
                co = nc % Cout
                data = tl.load(
                    raw_ptr + (nc // Cout) * batch_stride + co * Q + begin + ext
                )
                val = tl.gather(data, local, axis=0)
                if HAS_BIAS:
                    bv = tl.load(b_ptr + co * bs)
                    val = (
                        (val.to(tl.float32) + bv.to(tl.float32)).to(out_ty)
                        if CAST_BIAS_F32
                        else (val + bv)
                    )
                if is_full:
                    tl.store(o_ptr + nc * plane_out + offset, val)
                else:
                    tl.store(o_ptr + nc * plane_out + offset, val, mask=valid)
    elif MODE == 2:
        total_jobs = strips * nc_chunks
        lane = tl.arange(0, OUT_BLK)
        p_grid = tl.arange(0, 4)[:, None] * (PO * Q) + tl.arange(0, WIN_BLK)[None, :]
        for job in range(pid, total_jobs, nprog):
            first = (job // nc_chunks) * OUT_BLK
            nc_start = (job % nc_chunks) * chunk_size
            nc_end = tl.minimum(nc_start + chunk_size, total_nc)
            offset = first + lane
            valid = offset < plane_out
            is_full = (first + OUT_BLK) <= plane_out
            oh = offset // Wout
            ow = offset - oh * Wout
            base_qh = tl.maximum((((first // Wout) + ph) // 2) - qh_min, 0)
            base_pos = base_qh * WP
            ohp, owp = oh + ph, ow + pw
            phase = (ohp & 1) * 2 + (owp & 1)
            local_pos = (((ohp >> 1) - qh_min) - base_qh) * WP + ((owp >> 1) - qw_min)
            idx = tl.where(valid, phase * WIN_BLK + local_pos, 0)
            for nc in tle.dsa.pipeline(nc_start, nc_end, 1, num_stages=2):
                co = nc % Cout
                raw_nc = raw_ptr + (nc // Cout) * batch_stride + co * Q + base_pos
                data = tl.load(raw_nc + p_grid).reshape((4 * WIN_BLK,))
                if CAST_BIAS_F32:
                    # Gather the 16-bit payload without promoting the full
                    # window to fp32. Only the selected values need a cast.
                    bits = tl.gather(data.to(tl.float16, bitcast=True), idx, axis=0)
                    val = bits.to(out_ty, bitcast=True)
                else:
                    val = tl.gather(data, idx, axis=0)
                if HAS_BIAS:
                    bv = tl.load(b_ptr + co * bs)
                    val = (
                        (val.to(tl.float32) + bv.to(tl.float32)).to(out_ty)
                        if CAST_BIAS_F32
                        else (val + bv)
                    )
                if is_full:
                    tl.store(o_ptr + nc * plane_out + offset, val)
                else:
                    tl.store(o_ptr + nc * plane_out + offset, val, mask=valid)


def _select_store_mode(stack4, wp, hout, wout):
    """Pick (mode, out_blk, win_blk, raw_guard) or None if fallback needed."""
    plane_out = hout * wout
    if stack4:
        for out_blk, win_blk, min_p in (
            (2048, 1024, 2048),
            (1024, 512, 0),
            (1024, 1024, 0),
            (256, 1024, 0),
        ):
            if plane_out < min_p:
                continue
            if (((out_blk + wout - 1) // wout + 1) // 2 + 2) * wp <= win_blk:
                return 2, out_blk, win_blk, win_blk
        return None
    if wp == wout:
        out_blk = 2048 if plane_out >= 1024 else 1024
        return 0, out_blk, out_blk, out_blk
    diff_w = wp - wout
    for out_blk, win_blk in ((2048, 4096), (1024, 2048), (512, 2048)):
        if out_blk == 2048 and plane_out < 2048:
            continue
        if (triton.cdiv(out_blk, wout) + 1) * diff_w + out_blk <= win_blk:
            return 1, out_blk, win_blk, win_blk
    return None


def _run_direct_fma(x, weight, bias, out, st, pd, dl, aliased):
    n, cin, hin, win = x.shape
    _, cout, kh, kw = weight.shape
    hout, wout = out.shape[2], out.shape[3]
    has_bias = bias is not None
    dst = (
        torch.empty((n, cout, hout, wout), device=x.device, dtype=x.dtype)
        if aliased
        else out
    )
    _, n_vec = _device_cores(x.device)
    acc64 = x.dtype == torch.float64
    out_blk = 128 if acc64 else 256
    total_blks = n * triton.cdiv(cout * hout * wout, out_blk)
    xs = x.stride()
    ws = weight.stride()
    os_ = dst.stride()
    b_ptr = bias if has_bias else x
    bs = bias.stride(0) if has_bias else 0

    _masked_fma_kernel[(min(total_blks, n_vec),)](
        x,
        weight,
        b_ptr,
        dst,
        n,
        cout,
        hout,
        wout,
        pd[0],
        pd[1],
        bs,
        cin,
        hin,
        win,
        kh,
        kw,
        st[0],
        st[1],
        dl[0],
        dl[1],
        *xs,
        *ws,
        *os_,
        HAS_BIAS=has_bias,
        OUT_BLK=out_blk,
        ACC64=acc64,
    )
    if aliased:
        copy_(out, dst)
    return out


def _forward(x, weight, bias, out, st, pd, dl):
    with torch_device_fn.device(x.device):
        return _forward_on_device(x, weight, bias, out, st, pd, dl)


def _forward_on_device(x, weight, bias, out, st, pd, dl):
    """Execute Ascend forward pass for 4-D ``x`` into ``out``."""
    n, cin, hin, win = x.shape
    if n == 0:
        return out
    _, cout, kh, kw = weight.shape
    hout, wout = out.shape[2], out.shape[3]
    has_bias = bias is not None
    sh, sw = st
    ph, pw = pd
    dh, dw = dl
    taps = kh * kw
    elem_bytes = x.element_size()

    aliased = _may_alias(out, x) or _may_alias(out, weight) or _may_alias(out, bias)
    use_fast = (
        x.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and dh == 1
        and dw == 1
        and (st == (1, 1) or st == (2, 2))
        # Every phase needs a first dot product. Smaller kernels leave
        # whole output phases empty and use the masked direct path.
        and kh >= sh
        and kw >= sw
        and x.is_contiguous()
        and weight.is_contiguous()
        and 16 * taps <= 1024
        and (cin >= 16 and cout >= 16 or hout * wout >= 256)
    )

    store_cfg = None
    if use_fast:
        stack4 = sh == 2 and sw == 2
        qh_min, qh_max = ph // sh, (hout - 1 + ph) // sh
        qw_min, qw_max = pw // sw, (wout - 1 + pw) // sw
        qh = qh_max - qh_min + 1
        num_th, num_tw = (kh + sh - 1) // sh, (kw + sw - 1) // sw
        pad_top = max(0, (num_th - 1) - qh_min)
        pad_left = max(0, (num_tw - 1) - qw_min)
        wp = max(win + pad_left, qw_max + 1)
        store_cfg = _select_store_mode(stack4, wp, hout, wout)

    if not use_fast or store_cfg is None:
        return _run_direct_fma(x, weight, bias, out, st, pd, dl, aliased)

    mode, out_blk, win_blk, raw_guard = store_cfg
    # A wider gather amortizes the conversion and bias work on long BF16 planes.
    if mode == 2 and x.dtype == torch.bfloat16 and hout * wout >= 8192:
        if ((triton.cdiv(4096, wout) + 1) // 2 + 2) * wp <= 2048:
            out_blk, win_blk, raw_guard = 4096, 2048, 2048
    n_ai, n_vec = _device_cores(x.device)

    align_pc = 32 if elem_bytes == 2 else 16
    pc = triton.cdiv(cin, align_pc) * align_pc
    po = triton.cdiv(cout, 16) * 16
    po_eff = 4 * po if stack4 else po

    bm = next(tile for tile in (128, 64, 32, 16) if po % tile == 0)
    bk = 64 if pc % 64 == 0 else (32 if pc % 32 == 0 else 16)
    bn = 256 if (bm <= 64 and n * hout * wout >= 8192) else 128

    # Amortize the per-tile loop for narrow channel blocks, provided
    # the spatial extent leaves enough work for all Cube cores.
    if bm == 16 and bk <= 32 and qh * wp >= 4096 and n * po_eff // bm >= n_ai:
        bn = 1024 if elem_bytes == 2 else 512
    elif bm == 32 and elem_bytes == 2 and not stack4 and qh * wp >= 1024 and n >= n_ai:
        bn = 512
    elif elem_bytes == 4 and bm >= 64 and qh * wp <= 512:
        bn = 128

    # With full 64-channel K blocks, trade larger fp32 spatial tiles
    # for fewer trips through the tap loop. Keep a full wave of cores.
    if not stack4 and elem_bytes == 4 and bk == 64 and bm in (32, 64):
        wide_bn = 384 if bm == 64 else 400
        if qh * wp >= 1024 and n * (po // bm) * triton.cdiv(qh * wp, wide_bn) >= n_ai:
            bn = wide_bn

    start = pad_top * wp + pad_left
    origin = start + qh_min * wp + qw_min
    q_compute = triton.cdiv(qh * wp, bn) * bn
    q_stride = q_compute + raw_guard
    sp = max(origin + q_compute, start + hin * wp)

    per_n_bytes = (sp * pc + po_eff * q_stride) * elem_bytes
    if per_n_bytes > 2 * _MAX_WS_BYTES:
        return _run_direct_fma(x, weight, bias, out, st, pd, dl, aliased)

    need_out_copy = aliased or not out.is_contiguous()
    dst_out = (
        torch.empty((n, cout, hout, wout), device=x.device, dtype=x.dtype)
        if need_out_copy
        else out
    )

    n_chunk = max(1, min(n, _MAX_WS_BYTES // max(1, per_n_bytes)))
    # For long stride-two planes, round up once per batch instead of
    # computing a mostly empty final tile for every image and phase.
    # The halo remains private to each image. Gaps between images in
    # the flattened plane are skipped when gathering the output.
    compact_sp = max(origin + qh * wp, start + hin * wp)
    flatten = stack4 and bn >= 512 and n_chunk > 1 and compact_sp < q_compute
    if flatten:
        sp = compact_sp
        q_compute = triton.cdiv((n_chunk - 1) * sp + qh * wp, bn) * bn
        q_stride = q_compute + raw_guard
    tail_len = sp - (start + hin * wp)
    batch_stride = sp if flatten else po_eff * q_stride
    # Reserve the last rounded tile. Its extra columns are never selected.
    px_size = max(n_chunk * sp, origin + q_compute)
    px = torch.empty((px_size, pc), device=x.device, dtype=x.dtype)
    pw_buf = torch.empty((taps, po, pc), device=x.device, dtype=x.dtype)
    raw_images = 1 if flatten else n_chunk
    raw = torch.empty((raw_images, po_eff, q_stride), device=x.device, dtype=x.dtype)

    b_ct = 16 * taps
    bk_x = min(pc, 64)
    bw_x = (
        128
        if (wp > 64 and bk_x <= 32 and elem_bytes == 2)
        else (64 if wp > 32 else (32 if wp > 16 else 16))
    )
    if wp > bw_x and bw_x < 64:
        bw_x = 64
    row_pad, rows_x = 0, 1
    if (
        pc == bk_x
        and pc in (16, 32, 64)
        and win in (16, 32, 64, 128)
        and wp - win in (1, 2)
    ):
        row_pad = wp - win
        bw_x = min(win, 64)
        # Stay within a 16 KiB input tile and leave enough vector jobs.
        for rows in (4, 2):
            if (
                bw_x == win
                and hin % rows == 0
                and n_chunk * hin >= n_vec * rows
                and rows * win * pc * elem_bytes <= 16384
            ):
                rows_x = rows
                break
    w_tp, ci_tx = triton.cdiv(wp - row_pad, bw_x), triton.cdiv(pc, bk_x)
    z_per_n = triton.cdiv(start * pc, 2048) + triton.cdiv(tail_len * pc, 2048)
    ci_tw, co_tw = pc // 16, po // 16
    t_groups = min(taps, max(1, triton.cdiv(n_vec, ci_tw * co_tw)))
    w_tasks_full = t_groups * ci_tw * co_tw

    full_wave = (
        row_pad > 0
        and bw_x < win
        and pc == cin
        and po == cout
        and w_tasks_full <= n_vec
        and taps % t_groups == 0
        and taps // t_groups <= 4
    )

    tiles_m, tiles_n = po_eff // bm, q_compute // bn
    strips = triton.cdiv(hout * wout, out_blk)
    b_ptr = bias if has_bias else x
    bs = bias.stride(0) if has_bias else 0
    cast_bias = x.dtype == torch.bfloat16
    num_flags = ci_tw * co_tw
    flag_block = (
        num_flags if num_flags <= 256 and num_flags & (num_flags - 1) == 0 else 0
    )
    flags = torch.empty((num_flags,), device=x.device, dtype=torch.int32)

    for n0 in range(0, n, n_chunk):
        cur_n = min(n_chunk, n - n0)
        x_slice = x if (n0 == 0 and cur_n == n) else x[n0 : n0 + cur_n]
        o_slice = dst_out if (n0 == 0 and cur_n == n) else dst_out[n0 : n0 + cur_n]

        pack_w = 1 if n0 == 0 else 0
        max_tasks = max(
            w_tasks_full if pack_w else 0,
            cur_n * z_per_n,
            cur_n * ci_tx * (hin // rows_x) * w_tp,
        )
        _pack_nhwc_kernel[(min(max_tasks, n_vec),)](
            x_slice,
            weight,
            px,
            pw_buf,
            flags,
            cur_n,
            cin,
            hin,
            win,
            cout,
            kh,
            kw,
            pc,
            po,
            start,
            wp,
            sp,
            t_groups,
            pack_w,
            BK_X=bk_x,
            BW_X=bw_x,
            B_CT=b_ct,
            ROW_PAD=row_pad,
            ROWS_X=rows_x,
            PAD_C=bool(row_pad and cin < pc),
            GROUPS=t_groups if full_wave else 0,
        )

        if flatten:
            tiles_n = triton.cdiv((cur_n - 1) * sp + qh * wp, bn)
        total_tiles = (1 if flatten else cur_n) * tiles_m * tiles_n
        _cube_nhwc_to_nchw_kernel[(min(total_tiles, n_ai),)](
            px,
            pw_buf,
            raw,
            total_tiles,
            pc,
            po,
            sp,
            q_stride,
            origin,
            wp,
            kh,
            kw,
            tiles_m,
            tiles_n,
            STRIDE=sh,
            BM=bm,
            BN=bn,
            BK=bk,
            SINGLE_K_3X3=not stack4 and pc == bk and kh == kw == 3 and full_wave,
        )

        total_nc = cur_n * cout
        nc_chunks = min(total_nc, max(1, triton.cdiv(n_vec, strips)))
        chunk_size = triton.cdiv(total_nc, nc_chunks)
        nc_chunks = triton.cdiv(total_nc, chunk_size)
        _store_or_direct_tle_kernel[(min(strips * nc_chunks, n_vec),)](
            raw,
            x_slice,
            weight,
            b_ptr,
            o_slice,
            cur_n,
            cout,
            hout,
            wout,
            ph,
            pw,
            bs,
            po,
            batch_stride,
            q_stride,
            wp,
            qh_min,
            qw_min,
            strips,
            nc_chunks,
            chunk_size,
            flags,
            num_flags,
            cin,
            hin,
            win,
            kh,
            kw,
            FLAG_BLOCK=flag_block,
            HAS_BIAS=has_bias,
            MODE=mode,
            OUT_BLK=out_blk,
            WIN_BLK=win_blk,
            CAST_BIAS_F32=cast_bias,
        )

    if need_out_copy:
        copy_(out, dst_out)
    return out


class _SlowConvTranspose2dAscend(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, st, pd, op, dl, kh, kw, has_bias):
        hin, win = x.shape[2], x.shape[3]
        cout = weight.shape[1]
        hout = (hin - 1) * st[0] - 2 * pd[0] + dl[0] * (kh - 1) + op[0] + 1
        wout = (win - 1) * st[1] - 2 * pd[1] + dl[1] * (kw - 1) + op[1] + 1
        out = torch.empty(
            (x.shape[0], cout, hout, wout), device=x.device, dtype=x.dtype
        )
        _forward(x, weight, bias, out, st, pd, dl)
        ctx.save_for_backward(x, weight)
        ctx.has_bias = has_bias
        ctx.cout = cout
        ctx.params = (st, pd, dl, kh, kw)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        x, weight = ctx.saved_tensors
        st, pd, dl, kh, kw = ctx.params
        gi, gw = _backward(grad_out, x, weight, st, pd, dl, kh, kw)
        gb = _grad_bias(grad_out, ctx.cout) if ctx.has_bias else None
        return gi, gw, gb, None, None, None, None, None, None, None


def slow_conv_transpose2d(
    input,
    weight,
    kernel_size,
    bias=None,
    stride=(1, 1),
    padding=(0, 0),
    output_padding=(0, 0),
    dilation=(1, 1),
    out=None,
):
    logger.debug("GEMS_ASCEND SLOW_CONV_TRANSPOSE2D")
    if not isinstance(input, torch.Tensor) or not isinstance(weight, torch.Tensor):
        raise TypeError("slow_conv_transpose2d(): input and weight must be Tensors")

    ks = _pair(kernel_size, "kernel_size")
    st = _pair(stride, "stride")
    pd = _pair(padding, "padding")
    op = _pair(output_padding, "output_padding")
    dl = _pair(dilation, "dilation")

    if input.dim() not in (3, 4):
        raise RuntimeError(
            "slow_conv_transpose2d(): expected 3D or 4D input, got %dD" % input.dim()
        )
    if weight.dim() != 4:
        raise RuntimeError(
            "slow_conv_transpose2d(): expected 4D weight, got %dD" % weight.dim()
        )
    if not input.is_floating_point() or not weight.is_floating_point():
        raise RuntimeError("slow_conv_transpose2d(): only floating point is supported")

    for tensor in (weight, bias, out):
        if tensor is not None and not isinstance(tensor, torch.Tensor):
            raise TypeError("slow_conv_transpose2d(): expected Tensor or None")
        if tensor is not None and (
            tensor.device != input.device or tensor.dtype != input.dtype
        ):
            raise RuntimeError(
                "slow_conv_transpose2d(): expected matching device and dtype"
            )
    if bias is not None and bias.ndim != 1:
        raise RuntimeError("slow_conv_transpose2d(): bias must be one-dimensional")
    x = input.unsqueeze(0) if input.dim() == 3 else input
    n, cin, hin, win = x.shape
    wcin, cout, kh, kw = weight.shape
    if min(cin, hin, win, cout, kh, kw) <= 0:
        raise RuntimeError(
            "slow_conv_transpose2d(): non-batch dimensions must be positive"
        )
    if wcin != cin:
        raise RuntimeError(
            "slow_conv_transpose2d(): input and weight channel sizes differ (%d vs %d)"
            % (cin, wcin)
        )
    if ks != (kh, kw):
        raise RuntimeError(
            "slow_conv_transpose2d(): kernel_size %s does not match weight %s"
            % (ks, (kh, kw))
        )
    if min(st) <= 0:
        raise RuntimeError("slow_conv_transpose2d(): stride must be positive")
    if min(dl) <= 0:
        raise RuntimeError("slow_conv_transpose2d(): dilation must be positive")
    if min(pd) < 0 or min(op) < 0:
        raise RuntimeError(
            "slow_conv_transpose2d(): padding and output_padding must be non-negative"
        )
    for i in range(2):
        if not (op[i] < st[i] or op[i] < dl[i]):
            raise RuntimeError(
                "slow_conv_transpose2d(): output_padding must be smaller than "
                "stride or dilation"
            )

    hout = (hin - 1) * st[0] - 2 * pd[0] + dl[0] * (kh - 1) + op[0] + 1
    wout = (win - 1) * st[1] - 2 * pd[1] + dl[1] * (kw - 1) + op[1] + 1
    if hout <= 0 or wout <= 0:
        raise RuntimeError("slow_conv_transpose2d(): computed an empty output")

    has_bias = bias is not None
    if has_bias:
        if bias.numel() != cout:
            raise RuntimeError("slow_conv_transpose2d(): bias size mismatch")

    needs_grad = torch.is_grad_enabled() and (
        x.requires_grad or weight.requires_grad or (has_bias and bias.requires_grad)
    )
    if out is not None:
        if needs_grad or (torch.is_grad_enabled() and out.requires_grad):
            raise RuntimeError(
                "slow_conv_transpose2d(): functions with out=... arguments "
                "don't support automatic differentiation"
            )
        if tuple(out.shape) != (n, cout, hout, wout):
            raise RuntimeError(
                "slow_conv_transpose2d(): out shape %s does not match expected %s"
                % (tuple(out.shape), (n, cout, hout, wout))
            )
        _forward(x, weight, bias, out, st, pd, dl)
        return out

    if needs_grad:
        return _SlowConvTranspose2dAscend.apply(
            x, weight, bias, st, pd, op, dl, kh, kw, has_bias
        )

    res = torch.empty((n, cout, hout, wout), device=x.device, dtype=x.dtype)
    _forward(x, weight, bias, res, st, pd, dl)
    return res
