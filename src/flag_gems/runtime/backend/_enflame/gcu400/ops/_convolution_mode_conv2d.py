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

from .constant_pad_nd import constant_pad_nd

logger = logging.getLogger(__name__)

_MIN_DOT_DIM = 16
_MAX_GRID_X = 65535
_PAD_PLANE_DIV = 131072


@triton.jit(
    do_not_specialize=[
        "N",
        "CO_PG",
        "OH",
        "OW",
        "x_ns",
        "x_cs",
        "x_hs",
        "w_co_stride",
        "w_t_stride",
        "w_g_stride",
        "o_ns",
        "o_cs",
        "o_hs",
        "x_pg_stride",
    ]
)
def _conv2d_opt_kernel(
    x_ptr,
    w_ptr,
    b_ptr,
    out_ptr,
    N,
    CO_PG,
    OH,
    OW,
    x_ns,
    x_cs,
    x_hs,
    x_pg_stride,
    w_co_stride,
    w_t_stride,
    w_g_stride,
    o_ns,
    o_cs,
    o_hs,
    NROW_BLOCKS,
    TOTAL_TILES,
    WO_BLOCKS,
    CO_TOTAL,
    GROUPS: tl.constexpr,
    CI: tl.constexpr,
    KH: tl.constexpr,
    KW: tl.constexpr,
    S_H: tl.constexpr,
    S_W: tl.constexpr,
    DL_H: tl.constexpr,
    DL_W: tl.constexpr,
    BLOCK_CI: tl.constexpr,
    BLOCK_CO: tl.constexpr,
    BLOCK_WO: tl.constexpr,
    ROWS: tl.constexpr,
    EVEN_WO: tl.constexpr,
    EVEN_CO: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    CO_BLOCKS_PER_GROUP: tl.constexpr,
    UNROLL: tl.constexpr,
    FAST_2D: tl.constexpr,
):
    m_off = tl.arange(0, BLOCK_WO)
    r_off = tl.arange(0, ROWS)
    c_vec0 = tl.arange(0, BLOCK_CI)
    CI_COUNT: tl.constexpr = CI // BLOCK_CI
    NTAP: tl.constexpr = KH * KW
    N_OUT: tl.constexpr = ROWS * BLOCK_WO
    x_row_stride = S_H * x_hs
    n_off = tl.arange(0, N_OUT)
    r2_off = n_off // BLOCK_WO
    m2_off = n_off % BLOCK_WO

    pid0 = tl.program_id(0)
    nprog = tl.num_programs(0)
    for tile_id in tl.range(pid0, TOTAL_TILES, nprog):
        pid_co = tile_id % CO_TOTAL
        t1 = tile_id // CO_TOTAL
        pid_wo = t1 % WO_BLOCKS
        pid_row = t1 // WO_BLOCKS
        pid_g = pid_co // CO_BLOCKS_PER_GROUP
        pid_cob = pid_co % CO_BLOCKS_PER_GROUP
        pid_n = pid_row // NROW_BLOCKS
        pid_rb = pid_row % NROW_BLOCKS
        ho0 = pid_rb * ROWS
        wo0 = pid_wo * BLOCK_WO

        co = pid_cob * BLOCK_CO + tl.arange(0, BLOCK_CO)
        co_ok = co < CO_PG

        if FAST_2D:
            x_base = x_ptr + pid_n * x_ns + pid_g * x_pg_stride + ho0 * x_hs + wo0
        else:
            x_base = (
                x_ptr
                + pid_n * x_ns
                + pid_g * x_pg_stride
                + x_row_stride * ho0
                + S_W * wo0
            )
        w_base = w_ptr + pid_g * w_g_stride + co * w_co_stride
        o_base = out_ptr + pid_n * o_ns + pid_g * CO_PG * o_cs + ho0 * o_hs + wo0

        acc = tl.zeros((BLOCK_CO, N_OUT), dtype=tl.float32)
        for t in tl.range(0, NTAP, loop_unroll_factor=UNROLL):
            hh = t // KW
            ww = t % KW
            x_hw = x_base + x_hs * (hh * DL_H) + ww * DL_W
            w_tap = w_base + t * w_t_stride
            for cb in tl.static_range(CI_COUNT):
                c_vec = cb * BLOCK_CI + c_vec0
                wp = w_tap[:, None] + c_vec[None, :]
                if EVEN_CO:
                    wv = tl.load(wp)
                else:
                    wv = tl.load(wp, mask=co_ok[:, None], other=0.0)
                if FAST_2D:
                    xp = (x_hw + x_cs * c_vec)[:, None] + n_off[None, :]
                    xv = tl.load(xp)
                    acc += tl.dot(wv, xv, allow_tf32=False)
                else:
                    xp = (
                        (x_hw + x_cs * c_vec)[:, None, None]
                        + (x_row_stride * r_off)[None, :, None]
                        + (S_W * m_off)[None, None, :]
                    )
                    if EVEN_WO:
                        xv = tl.load(xp)
                    else:
                        xv = tl.load(
                            xp, mask=((wo0 + m_off) < OW)[None, None, :], other=0.0
                        )
                    acc += tl.dot(
                        wv, tl.reshape(xv, (BLOCK_CI, N_OUT)), allow_tf32=False
                    )

        if HAS_BIAS:
            bv = tl.load(b_ptr + pid_g * CO_PG + co, mask=co_ok, other=0.0).to(
                tl.float32
            )
            acc = acc + bv[:, None]

        res = acc.to(out_ptr.dtype.element_ty)
        if FAST_2D:
            o_off = r2_off * o_hs + m2_off
            optr = o_base + (o_cs * co)[:, None] + o_off[None, :]
            if EVEN_WO and EVEN_CO:
                tl.store(optr, res)
            elif EVEN_WO:
                tl.store(optr, res, mask=co_ok[:, None])
            elif EVEN_CO:
                tl.store(optr, res, mask=((wo0 + m2_off) < OW)[None, :])
            else:
                tl.store(
                    optr,
                    res,
                    mask=co_ok[:, None] & ((wo0 + m2_off) < OW)[None, :],
                )
        else:
            acc3 = tl.reshape(acc, (BLOCK_CO, ROWS, BLOCK_WO))
            optr = (
                o_base
                + (o_cs * co)[:, None, None]
                + (o_hs * r_off)[None, :, None]
                + m_off[None, None, :]
            )
            res3 = acc3.to(out_ptr.dtype.element_ty)
            if EVEN_WO and EVEN_CO:
                tl.store(optr, res3)
            elif EVEN_WO:
                tl.store(optr, res3, mask=co_ok[:, None, None])
            elif EVEN_CO:
                tl.store(
                    optr,
                    res3,
                    mask=((wo0 + m_off) < OW)[None, None, :],
                )
            else:
                tl.store(
                    optr,
                    res3,
                    mask=co_ok[:, None, None] & ((wo0 + m_off) < OW)[None, None, :],
                )


@triton.jit(
    do_not_specialize=[
        "planes_total",
        "in_h",
        "in_w",
        "dst_h",
        "dst_w",
        "pad_top",
        "pad_left",
        "h_blocks",
        "copy_blocks",
        "wr_total",
        "CO_PG_PAD",
        "wcp",
        "CO_PG",
        "CI_PG",
    ]
)
def _pad_fill_kernel(
    src_pointer,
    dst_pointer,
    w_ptr,
    wr_ptr,
    planes_total,
    in_h,
    in_w,
    dst_h,
    dst_w,
    pad_top,
    pad_left,
    h_blocks,
    copy_blocks,
    wr_total,
    CO_PG_PAD,
    wcp,
    CO_PG,
    CI_PG,
    BLOCK_P: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_W: tl.constexpr,
    KW: tl.constexpr,
    KH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    if pid < copy_blocks:
        pb = pid // h_blocks
        hb = pid % h_blocks
        p = pb * BLOCK_P + tl.arange(0, BLOCK_P)
        r = hb * BLOCK_H + tl.arange(0, BLOCK_H)
        c = tl.arange(0, BLOCK_W)
        src = (
            src_pointer
            + p[:, None, None] * (in_h * in_w)
            + r[None, :, None] * in_w
            + c[None, None, :]
        )
        dst = (
            dst_pointer
            + p[:, None, None] * (dst_h * dst_w)
            + (r + pad_top)[None, :, None] * dst_w
            + (pad_left + c)[None, None, :]
        )
        m = (
            (p < planes_total)[:, None, None]
            & (r < in_h)[None, :, None]
            & (c < in_w)[None, None, :]
        )
        v = tl.load(src, mask=m, other=0.0)
        tl.store(dst, v, mask=m)
    else:
        idx = (pid - copy_blocks) * BLOCK + tl.arange(0, BLOCK)
        mask = idx < wr_total
        ci = idx % wcp
        co = (idx // wcp) % CO_PG_PAD
        t1 = idx // (wcp * CO_PG_PAD)
        t = t1 % (KH * KW)
        g = t1 // (KH * KW)
        hh = t // KW
        ww = t % KW
        valid = mask & (co < CO_PG) & (ci < CI_PG)
        src_idx = ((g * CO_PG + co) * CI_PG + ci) * (KH * KW) + hh * KW + ww
        val = tl.load(w_ptr + src_idx, mask=valid, other=0.0)
        tl.store(wr_ptr + idx, val, mask=mask)


def _next_pow2(v, lo, hi):
    p = lo
    while p < v and p < hi:
        p *= 2
    return p


def _pair(value):
    if isinstance(value, (list, tuple)):
        return int(value[0]), int(value[1])
    return int(value), int(value)


def _pad_channels(input, groups, ci_pg, pad_c):
    if pad_c <= 0:
        return input
    if groups == 1:
        return constant_pad_nd(input, [0, 0, 0, 0, 0, pad_c])
    in_n, _, in_h, in_w = input.shape
    input = input.reshape(in_n, groups, ci_pg, in_h, in_w)
    input = constant_pad_nd(input, [0, 0, 0, 0, 0, pad_c])
    return input.reshape(in_n, groups * (ci_pg + pad_c), in_h, in_w)


def _select_config(in_n, oh, ow, co_pg, ci_pg):
    """Pick (block_wo, block_ci, block_co, rows) for the row-block kernel."""
    block_wo = _next_pow2(ow, _MIN_DOT_DIM, 256)
    block_co = _next_pow2(co_pg, _MIN_DOT_DIM, 64)
    block_ci = _next_pow2(ci_pg, _MIN_DOT_DIM, 64)
    co_blocks = triton.cdiv(co_pg, block_co)
    target_n = 1024
    max_rows = max(1, target_n // block_wo)
    max_rows = min(max_rows, _next_pow2(oh, 1, 1 << 20))
    wo_blocks = triton.cdiv(ow, block_wo)
    rows = max_rows
    while rows > 1:
        nrow_blocks = triton.cdiv(oh, rows)
        ctas = in_n * nrow_blocks * wo_blocks * co_blocks
        if ctas >= 48:
            break
        rows //= 2
    return block_wo, block_ci, block_co, rows


_PLAN_CACHE = {}
_PLAN_LIMIT = 64
_PLAN_MISS = object()
_WORKSPACE_KEY = None
_WORKSPACE_TENSOR = None
_WR_KEY = None
_WR_TENSOR = None


def _get_padded_workspace(key, shape, device, dtype, need_zero):
    global _WORKSPACE_KEY, _WORKSPACE_TENSOR
    buf = _WORKSPACE_TENSOR
    if (
        _WORKSPACE_KEY == key
        and buf is not None
        and buf.shape == shape
        and buf.dtype == dtype
        and buf.device == device
    ):
        return buf
    if need_zero:
        buf = torch.zeros(shape, device=device, dtype=dtype)
    else:
        buf = torch.empty(shape, device=device, dtype=dtype)
    _WORKSPACE_KEY = key
    _WORKSPACE_TENSOR = buf
    return buf


def _get_wr_workspace(key, numel, device, dtype):
    global _WR_KEY, _WR_TENSOR
    buf = _WR_TENSOR
    if (
        _WR_KEY == key
        and buf is not None
        and buf.numel() == numel
        and buf.dtype == dtype
        and buf.device == device
    ):
        return buf
    buf = torch.empty(numel, device=device, dtype=dtype)
    _WR_KEY = key
    _WR_TENSOR = buf
    return buf


def _make_plan(
    in_n,
    in_c,
    in_h,
    in_w,
    out_c,
    ci_pg,
    kh,
    kw,
    stride_h,
    stride_w,
    pad_h,
    pad_w,
    dil_h,
    dil_w,
    groups,
    is_f32,
):
    oh = (in_h + 2 * pad_h - dil_h * (kh - 1) - 1) // stride_h + 1
    ow = (in_w + 2 * pad_w - dil_w * (kw - 1) - 1) // stride_w + 1
    if oh <= 0 or ow <= 0:
        return None
    if triton.next_power_of_2(in_w) > 4096:
        return None
    co_pg = out_c // groups
    block_wo, block_ci, block_co, rows = _select_config(in_n, oh, ow, co_pg, ci_pg)
    wcp = triton.cdiv(ci_pg, block_ci) * block_ci
    co_pg_pad = triton.cdiv(co_pg, block_co) * block_co
    co_blocks = co_pg_pad // block_co
    nrow_blocks = triton.cdiv(oh, rows)
    oh_pad = nrow_blocks * rows
    wo_blocks = triton.cdiv(ow, block_wo)
    co_total = groups * co_blocks
    total_tiles = in_n * nrow_blocks * wo_blocks * co_total
    if total_tiles > _MAX_GRID_X * 48:
        return None
    fast_2d = (
        stride_h == 1
        and stride_w == 1
        and (in_w + 2 * pad_w) <= block_wo
        and (in_h + 2 * pad_h) <= 4096
    )
    if fast_2d:
        dst_w = block_wo
        row_max = (oh_pad - 1) + (kh - 1) * dil_h
        slack_rows = 2 + ((kw - 1) * dil_w) // dst_w
        dst_h = max(pad_h + in_h + pad_h, row_max + 1) + slack_rows
    else:
        dst_w = ((in_w + 2 * pad_w + 63) // 64) * 64
        ro_max = (oh_pad - 1) * stride_h + (kh - 1) * dil_h
        col_max = (wo_blocks * block_wo - 1) * stride_w + (kw - 1) * dil_w
        slack_rows = 2 + col_max // dst_w
        dst_h = max(in_h + 2 * pad_h, ro_max + 1) + slack_rows
    padded_chan = groups * wcp
    planes_total = in_n * padded_chan
    block_w = triton.next_power_of_2(in_w)
    plane_div = _PAD_PLANE_DIV // (2 if is_f32 else 1)
    want_h = plane_div // (16 * block_w)
    block_h = min(
        64,
        max(
            1, min(triton.next_power_of_2(in_h), triton.next_power_of_2(max(1, want_h)))
        ),
    )
    block_p = max(1, min(16, plane_div // (block_h * block_w)))
    h_blocks = triton.cdiv(in_h, block_h)
    copy_blocks = triton.cdiv(planes_total, block_p) * h_blocks
    ntap = kh * kw
    wr_numel = groups * co_pg_pad * ntap * wcp
    repack_blocks = triton.cdiv(wr_numel, 1024)
    out_numel = in_n * out_c * oh_pad * ow
    slack = block_wo + 32
    unroll = 1 if fast_2d else (2 if (not is_f32 and ntap >= 25) else 1)
    nw_main = 2 if fast_2d else 1
    return (
        oh,
        ow,
        wcp,
        co_pg_pad,
        co_blocks,
        nrow_blocks,
        oh_pad,
        wo_blocks,
        co_total,
        total_tiles,
        fast_2d,
        dst_w,
        dst_h,
        padded_chan,
        planes_total,
        block_w,
        block_h,
        block_p,
        h_blocks,
        copy_blocks,
        ntap,
        wr_numel,
        repack_blocks,
        out_numel,
        slack,
        (ow % block_wo == 0),
        (co_pg % block_co == 0),
        unroll,
        nw_main,
        min(total_tiles, 48),
        block_wo,
        block_ci,
        block_co,
        rows,
    )


def _get_plan(
    in_n,
    in_c,
    in_h,
    in_w,
    out_c,
    ci_pg,
    kh,
    kw,
    stride_h,
    stride_w,
    pad_h,
    pad_w,
    dil_h,
    dil_w,
    groups,
    is_f32,
):
    key = (
        in_n,
        in_c,
        in_h,
        in_w,
        out_c,
        ci_pg,
        kh,
        kw,
        stride_h,
        stride_w,
        pad_h,
        pad_w,
        dil_h,
        dil_w,
        groups,
        is_f32,
    )
    plan = _PLAN_CACHE.get(key, _PLAN_MISS)
    if plan is _PLAN_MISS:
        plan = _make_plan(
            in_n,
            in_c,
            in_h,
            in_w,
            out_c,
            ci_pg,
            kh,
            kw,
            stride_h,
            stride_w,
            pad_h,
            pad_w,
            dil_h,
            dil_w,
            groups,
            is_f32,
        )
        if len(_PLAN_CACHE) >= _PLAN_LIMIT:
            _PLAN_CACHE.clear()
        _PLAN_CACHE[key] = plan
    return plan


def conv2d_forward_opt(input, weight, bias, stride, padding, dilation, groups):
    """Optimized 2D NCHW forward; returns None when the shape is unsupported."""
    if input.dim() != 4 or weight.dim() != 4:
        return None
    if input.dtype != weight.dtype or input.dtype not in (
        torch.float16,
        torch.bfloat16,
        torch.float32,
    ):
        return None
    if not input.is_contiguous() or not weight.is_contiguous():
        return None
    if bias is not None:
        if bias.dim() != 1 or bias.dtype != input.dtype:
            return None
        if bias.numel() != weight.shape[0] or not bias.is_contiguous():
            return None

    stride_h, stride_w = _pair(stride)
    pad_h, pad_w = _pair(padding)
    dil_h, dil_w = _pair(dilation)

    in_n, in_c, in_h, in_w = input.shape
    out_c, ci_pg, kh, kw = weight.shape
    if groups <= 0 or out_c % groups != 0 or in_c != groups * ci_pg:
        return None
    if in_n <= 0 or ci_pg <= 0 or kh <= 0 or kw <= 0 or out_c <= 0:
        return None
    if stride_h <= 0 or stride_w <= 0 or dil_h <= 0 or dil_w <= 0:
        return None

    is_f32 = input.dtype == torch.float32
    plan = _get_plan(
        in_n,
        in_c,
        in_h,
        in_w,
        out_c,
        ci_pg,
        kh,
        kw,
        stride_h,
        stride_w,
        pad_h,
        pad_w,
        dil_h,
        dil_w,
        groups,
        is_f32,
    )
    if plan is None:
        return None
    (
        oh,
        ow,
        wcp,
        co_pg_pad,
        co_blocks,
        nrow_blocks,
        oh_pad,
        wo_blocks,
        co_total,
        total_tiles,
        fast_2d,
        dst_w,
        dst_h,
        padded_chan,
        planes_total,
        block_w,
        block_h,
        block_p,
        h_blocks,
        copy_blocks,
        ntap,
        wr_numel,
        repack_blocks,
        out_numel,
        slack,
        even_wo,
        even_co,
        unroll,
        nw_main,
        grid_x,
        block_wo,
        block_ci,
        block_co,
        rows,
    ) = plan

    x = _pad_channels(input, groups, ci_pg, wcp - ci_pg)
    ws_key = (
        input.device,
        input.dtype,
        in_n,
        in_c,
        in_h,
        in_w,
        out_c,
        kh,
        kw,
        stride_h,
        stride_w,
        pad_h,
        pad_w,
        dil_h,
        dil_w,
        groups,
    )
    padded = _get_padded_workspace(
        ws_key,
        (in_n, padded_chan, dst_h, dst_w),
        input.device,
        input.dtype,
        pad_h > 0 or pad_w > 0,
    )
    wr_flat = _get_wr_workspace(
        (input.device, input.dtype, wr_numel), wr_numel, input.device, input.dtype
    )
    _pad_fill_kernel[(copy_blocks + repack_blocks,)](
        x,
        padded,
        weight,
        wr_flat,
        planes_total,
        in_h,
        in_w,
        dst_h,
        dst_w,
        pad_h,
        pad_w,
        h_blocks,
        copy_blocks,
        wr_numel,
        co_pg_pad,
        wcp,
        out_c // groups,
        ci_pg,
        BLOCK_P=block_p,
        BLOCK_H=block_h,
        BLOCK_W=block_w,
        KW=kw,
        KH=kh,
        BLOCK=1024,
        num_warps=1,
        num_stages=2,
    )
    wr = wr_flat.view(groups, ntap, co_pg_pad, wcp)

    out_flat = torch.empty(out_numel + slack, device=input.device, dtype=input.dtype)
    out_full = out_flat[:out_numel].view(in_n, out_c, oh_pad, ow)

    has_bias = bias is not None
    bias_arg = bias if has_bias else out_full
    _conv2d_opt_kernel[(grid_x,)](
        padded,
        wr,
        bias_arg,
        out_full,
        in_n,
        out_c // groups,
        oh,
        ow,
        padded.stride(0),
        padded.stride(1),
        padded.stride(2),
        wcp * padded.stride(1),
        wcp,
        co_pg_pad * wcp,
        ntap * co_pg_pad * wcp,
        out_full.stride(0),
        out_full.stride(1),
        out_full.stride(2),
        nrow_blocks,
        total_tiles,
        wo_blocks,
        co_total,
        GROUPS=groups,
        CI=wcp,
        KH=kh,
        KW=kw,
        S_H=stride_h,
        S_W=stride_w,
        DL_H=dil_h,
        DL_W=dil_w,
        BLOCK_CI=block_ci,
        BLOCK_CO=block_co,
        BLOCK_WO=block_wo,
        ROWS=rows,
        EVEN_WO=even_wo,
        EVEN_CO=even_co,
        HAS_BIAS=has_bias,
        CO_BLOCKS_PER_GROUP=co_blocks,
        UNROLL=unroll,
        FAST_2D=fast_2d,
        num_warps=nw_main,
        num_stages=2,
    )
    if oh_pad == oh:
        return out_full
    return out_full[:, :, :oh, :]
