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
import math

import torch
import triton
import triton.experimental.tle as tle
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils.codegen_config_utils import get_codegen_config

logger = logging.getLogger(__name__)

_MAX_IN_CAP = 4096
_MAX_OUT_CAP = 2048
_FUSED_VOL_MAX_IN = 2048
_FUSED_VOL_MAX_W = 1024
_FUSED_VOL_MAX_H = 512
_FUSED_VOL_MAX_OUT = 512
_FUSED_HD_MAX_IN = 2048
_FUSED_HD_MAX_H = 1024
_FUSED_HD_MAX_OUT = 512
_FP16_EXACT_INT_MAX = 2048
_FP32_EXACT_INT_MAX = 16_777_216
_I32_MAX = (1 << 31) - 1
_NUM_VC_CACHE: dict[int, int] = {}


def _get_num_vectorcore(device_index: int) -> int:
    num_vc = _NUM_VC_CACHE.get(device_index)
    if num_vc is None:
        props = triton.runtime.driver.active.utils.get_device_properties(device_index)
        raw_vc = int(props.get("num_vectorcore") or props.get("num_aicore") or 1)
        max_grid = int(get_codegen_config().max_grid_size[0])
        num_vc = max(1, min(raw_vc, max_grid))
        _NUM_VC_CACHE[device_index] = num_vc
    return num_vc


def _next_pow2(val: int, min_val: int = 256) -> int:
    v = min_val
    while v < val:
        v <<= 1
    return v


def _align64(nbytes: int) -> int:
    return (nbytes + 63) & ~63


def _parse_pool3d_params(kernel_size, stride, padding, dilation):
    """Parse and validate 3-D pooling parameters (int, 1-tuple, or 3-tuple)."""

    def _parse(param, name, default=None):
        if param is None or (isinstance(param, (list, tuple)) and len(param) == 0):
            return default
        if isinstance(param, int):
            return param, param, param
        if isinstance(param, (list, tuple)):
            if len(param) == 1:
                v = int(param[0])
                return v, v, v
            if len(param) == 3:
                return int(param[0]), int(param[1]), int(param[2])
        raise ValueError(f"Invalid {name}: {param}")

    kd, kh, kw = _parse(kernel_size, "kernel_size")
    sd, sh, sw = _parse(stride, "stride", default=(kd, kh, kw))
    pd, ph, pw = _parse(padding, "padding", default=(0, 0, 0))
    dd, dh, dw = _parse(dilation, "dilation", default=(1, 1, 1))

    if kd <= 0 or kh <= 0 or kw <= 0:
        raise ValueError(
            f"kernel_size must be positive, but got kernel_size=({kd}, {kh}, {kw})"
        )
    if sd <= 0 or sh <= 0 or sw <= 0:
        raise ValueError(f"stride must be positive, but got stride=({sd}, {sh}, {sw})")
    if pd < 0 or ph < 0 or pw < 0:
        raise ValueError(
            f"padding must be non-negative, but got padding=({pd}, {ph}, {pw})"
        )
    if dd <= 0 or dh <= 0 or dw <= 0:
        raise ValueError(
            f"dilation must be positive, but got dilation=({dd}, {dh}, {dw})"
        )

    for pad, k in ((pd, kd), (ph, kh), (pw, kw)):
        if pad > k // 2:
            raise RuntimeError(
                f"pad should be smaller than or equal to half of kernel size, "
                f"but got pad={pad} and kernel_size={k}"
            )

    return kd, kh, kw, sd, sh, sw, pd, ph, pw, dd, dh, dw


def _pool3d_output_size(
    in_size: int,
    kernel_size: int,
    stride: int,
    padding: int,
    dilation: int,
    ceil_mode: bool = False,
) -> int:
    """Compute one spatial dimension of 3-D max pooling output."""
    eff_k = (kernel_size - 1) * dilation + 1
    numerator = in_size + 2 * padding - eff_k
    if ceil_mode:
        out_size = (numerator + stride - 1) // stride + 1
        if (out_size - 1) * stride >= in_size + padding:
            out_size -= 1
    else:
        out_size = numerator // stride + 1
    return out_size


def _tap_bounds_mode(in_len: int, out_len: int, k: int, s: int, p: int, d: int) -> int:
    """Classify compile-time tap bounds safety for ``k in (2, 3), d == 1``.

    Returns:
      2: All taps are guaranteed in-bounds for every valid lane (for ``k == 2``,
         ``p == 0`` and ``l1 < in_len``; for ``k == 3``, ``p <= 1`` and
         ``l2 < in_len``) with ``in_len >= k``.
      1: Tap 1 is guaranteed in-bounds for all valid lanes and ``in_len >= 2``.
      0: General bounds checking on all taps.
    """
    if k not in (2, 3) or d != 1 or p > 1 or in_len < 2 or out_len <= 0:
        return 0
    max_l1 = (out_len - 1) * s - p + 1
    if max_l1 >= in_len:
        return 0
    if k == 2:
        return 2 if p == 0 else 1
    if in_len >= 3 and (max_l1 + 1) < in_len:
        return 2
    return 1


@triton.jit
def _reduce_1d_taps_ub(
    val_slab,
    o_valid,
    l_base,
    base_slot,
    in_len,
    k,
    d,
    d_inner,
    K_UNROLL: tl.constexpr,
    OUT_CAP: tl.constexpr,
    CMP_FP32: tl.constexpr,
    BOUNDS_MODE: tl.constexpr,
    WIN_FP16: tl.constexpr,
):
    """Evaluate K-tap max and argmax over a UB slab on ``OUT_CAP`` output lanes.

    When ``BOUNDS_MODE >= 1`` (``K_UNROLL == 3, d == 1, p <= 1``), callers must
    pre-clamp ``base_slot`` and ``l_base`` to ``0`` on invalid lanes so Taps 1/2
    can gather directly from UB without per-iteration ``tl.where`` masking.
    """
    cmp_ty: tl.constexpr = tl.float32 if CMP_FP32 else val_slab.dtype
    if K_UNROLL == 3:
        if BOUNDS_MODE >= 1:
            ok0 = l_base >= 0
            v0 = tl.gather(val_slab, tl.maximum(base_slot, 0), axis=0)
            v1 = tl.gather(val_slab, base_slot + d_inner, axis=0)
            if CMP_FP32:
                v0 = v0.to(tl.float32)
                v1 = v1.to(tl.float32)
            t1 = (~ok0) | (v1 > v0) | (v1 != v1)
            mv = tl.where(t1, v1, v0)
            l1 = l_base + d
            if WIN_FP16:
                win_l = tl.where(t1, l1.to(tl.float16), l_base.to(tl.float16))
            else:
                win_l = tl.where(t1, l1, l_base)

            l2 = l1 + d
            if BOUNDS_MODE == 2:
                v2 = tl.gather(val_slab, base_slot + 2 * d_inner, axis=0)
                if CMP_FP32:
                    v2 = v2.to(tl.float32)
                t2 = (v2 > mv) | (v2 != v2)
            else:
                ok2 = o_valid & (l2 < in_len)
                v2 = tl.gather(
                    val_slab, tl.where(ok2, base_slot + 2 * d_inner, 0), axis=0
                )
                if CMP_FP32:
                    v2 = v2.to(tl.float32)
                t2 = ok2 & ((v2 > mv) | (v2 != v2))
            mv = tl.where(t2, v2, mv)
            if WIN_FP16:
                win_l = tl.where(t2, l2.to(tl.float16), win_l)
            else:
                win_l = tl.where(t2, l2, win_l)
            return mv, win_l
        else:
            ok0 = o_valid & (l_base >= 0) & (l_base < in_len)
            v0 = tl.gather(val_slab, tl.where(ok0, base_slot, 0), axis=0)
            if CMP_FP32:
                v0 = v0.to(tl.float32)
            mv = tl.where(ok0, v0, float("-inf"))
            if WIN_FP16:
                win_l = tl.where(
                    ok0, l_base.to(tl.float16), tl.full([OUT_CAP], -1.0, tl.float16)
                )
            else:
                win_l = tl.where(ok0, l_base, -1)

            l1 = l_base + d
            ok1 = o_valid & (l1 >= 0) & (l1 < in_len)
            v1 = tl.gather(val_slab, tl.where(ok1, base_slot + d_inner, 0), axis=0)
            if CMP_FP32:
                v1 = v1.to(tl.float32)
            t1 = ok1 & ((~ok0) | (v1 > mv) | (v1 != v1))
            mv = tl.where(t1, v1, mv)
            if WIN_FP16:
                win_l = tl.where(t1, l1.to(tl.float16), win_l)
            else:
                win_l = tl.where(t1, l1, win_l)

            l2 = l1 + d
            ok2 = o_valid & (l2 >= 0) & (l2 < in_len)
            v2 = tl.gather(val_slab, tl.where(ok2, base_slot + 2 * d_inner, 0), axis=0)
            if CMP_FP32:
                v2 = v2.to(tl.float32)
            t2 = ok2 & ((~(ok0 | ok1)) | (v2 > mv) | (v2 != v2))
            mv = tl.where(t2, v2, mv)
            if WIN_FP16:
                win_l = tl.where(t2, l2.to(tl.float16), win_l)
            else:
                win_l = tl.where(t2, l2, win_l)
            return mv, win_l
    elif K_UNROLL == 2:
        if BOUNDS_MODE == 2:
            v0 = tl.gather(val_slab, base_slot, axis=0)
            v1 = tl.gather(val_slab, base_slot + d_inner, axis=0)
            if CMP_FP32:
                v0 = v0.to(tl.float32)
                v1 = v1.to(tl.float32)
            t1 = (v1 > v0) | (v1 != v1)
            mv = tl.where(t1, v1, v0)
            l1 = l_base + d
            if WIN_FP16:
                win_l = tl.where(t1, l1.to(tl.float16), l_base.to(tl.float16))
            else:
                win_l = tl.where(t1, l1, l_base)
            return mv, win_l
        elif BOUNDS_MODE == 1:
            ok0 = l_base >= 0
            v0 = tl.gather(val_slab, tl.maximum(base_slot, 0), axis=0)
            v1 = tl.gather(val_slab, base_slot + d_inner, axis=0)
            if CMP_FP32:
                v0 = v0.to(tl.float32)
                v1 = v1.to(tl.float32)
            t1 = (~ok0) | (v1 > v0) | (v1 != v1)
            mv = tl.where(t1, v1, v0)
            l1 = l_base + d
            if WIN_FP16:
                win_l = tl.where(t1, l1.to(tl.float16), l_base.to(tl.float16))
            else:
                win_l = tl.where(t1, l1, l_base)
            return mv, win_l
        else:
            ok0 = o_valid & (l_base >= 0) & (l_base < in_len)
            v0 = tl.gather(val_slab, tl.where(ok0, base_slot, 0), axis=0)
            if CMP_FP32:
                v0 = v0.to(tl.float32)
            mv = tl.where(ok0, v0, float("-inf"))
            if WIN_FP16:
                win_l = tl.where(
                    ok0, l_base.to(tl.float16), tl.full([OUT_CAP], -1.0, tl.float16)
                )
            else:
                win_l = tl.where(ok0, l_base, -1)

            l1 = l_base + d
            ok1 = o_valid & (l1 >= 0) & (l1 < in_len)
            v1 = tl.gather(val_slab, tl.where(ok1, base_slot + d_inner, 0), axis=0)
            if CMP_FP32:
                v1 = v1.to(tl.float32)
            t1 = ok1 & ((~ok0) | (v1 > mv) | (v1 != v1))
            mv = tl.where(t1, v1, mv)
            if WIN_FP16:
                win_l = tl.where(t1, l1.to(tl.float16), win_l)
            else:
                win_l = tl.where(t1, l1, win_l)
            return mv, win_l
    else:
        mv = tl.full([OUT_CAP], float("-inf"), cmp_ty)
        win_l = tl.full([OUT_CAP], -1, tl.int32)
        for ik in range(0, k):
            l_in = l_base + ik * d
            ok = o_valid & (l_in >= 0) & (l_in < in_len)
            val = tl.gather(val_slab, tl.where(ok, base_slot + ik * d_inner, 0), axis=0)
            if CMP_FP32:
                val = val.to(tl.float32)
            t = ok & ((win_l < 0) | (val > mv) | (val != val))
            mv = tl.where(t, val, mv)
            win_l = tl.where(t, l_in, win_l)
        if WIN_FP16:
            return mv, win_l.to(tl.float16)
        return mv, win_l


@libentry()
@triton.jit(
    do_not_specialize=[
        "nc",
        "in_d",
        "in_h",
        "in_w",
        "in_hw",
        "in_vol",
        "out_d",
        "out_h",
        "out_w",
        "out_hw",
        "out_vol",
        "w_vol",
        "h_vol",
        "kd",
        "kh",
        "kw",
        "sd",
        "sh",
        "sw",
        "pd",
        "ph",
        "pw",
        "dd",
        "dh",
        "dw",
        "g_vol",
        "total_tasks",
        "full_tle_tasks",
    ]
)
def _fused_vol_tle_kernel(
    in_ptr,
    out_ptr,
    idx_ptr,
    nc,
    in_d,
    in_h,
    in_w,
    in_hw,
    in_vol,
    out_d,
    out_h,
    out_w,
    out_hw,
    out_vol,
    w_vol,
    h_vol,
    kd,
    kh,
    kw,
    sd,
    sh,
    sw,
    pd,
    ph,
    pw,
    dd,
    dh,
    dw,
    g_vol,
    total_tasks,
    full_tle_tasks,
    IN_CAP: tl.constexpr,
    W_CAP: tl.constexpr,
    H_CAP: tl.constexpr,
    OUT_CAP: tl.constexpr,
    K_U_W: tl.constexpr,
    K_U_H: tl.constexpr,
    K_U_D: tl.constexpr,
    CMP_FP32: tl.constexpr,
    IDX_FP16: tl.constexpr,
    W_BM: tl.constexpr,
    H_BM: tl.constexpr,
    D_BM: tl.constexpr,
):
    """Single-launch fused W->H->D pooling in UB for small spatial volumes.

    Eliminates all intermediate workspace allocations, GM reads/writes, and
    inter-kernel stream gaps.
    """
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    dtype = in_ptr.dtype.element_ty
    idx_ty: tl.constexpr = tl.float16 if IDX_FP16 else tl.float32
    w_win_fp16: tl.constexpr = IDX_FP16 and ((K_U_W == 2) or (K_U_W == 3))
    dh_inner = dh * out_w
    dd_inner = dd * out_hw
    h_in_be = in_h * out_w
    d_in_be = in_d * out_hw

    in_lane = tl.arange(0, IN_CAP)
    w_lane = tl.arange(0, W_CAP)
    w_row = w_lane // out_w
    w_col = w_lane - w_row * out_w
    raw_wl = w_col * sw - pw
    raw_ws = w_row * in_w + raw_wl

    h_lane = tl.arange(0, H_CAP)
    h_outer = h_lane // out_hw
    h_rem = h_lane - h_outer * out_hw
    h_o = h_rem // out_w
    h_w_o = h_rem - h_o * out_w
    raw_hl = h_o * sh - ph
    raw_hs = h_outer * h_in_be + raw_hl * out_w + h_w_o

    d_lane = tl.arange(0, OUT_CAP)
    d_outer = d_lane // out_vol
    d_rem = d_lane - d_outer * out_vol
    d_o = d_rem // out_hw
    d_hw_o = d_rem - d_o * out_hw
    raw_dl = d_o * sd - pd
    raw_ds = d_outer * d_in_be + raw_dl * out_hw + d_hw_o

    w_valid_f = w_lane < g_vol * w_vol
    h_valid_f = h_lane < g_vol * h_vol
    d_valid_f = d_lane < g_vol * out_vol
    wl_f = tl.where(w_valid_f, raw_wl, 0)
    ws_f = tl.where(w_valid_f, raw_ws, 0)
    hl_f = tl.where(h_valid_f, raw_hl, 0)
    hs_f = tl.where(h_valid_f, raw_hs, 0)
    dl_f = tl.where(d_valid_f, raw_dl, 0)
    ds_f = tl.where(d_valid_f, raw_ds, 0)

    x_ub = tle.dsa.alloc([IN_CAP], dtype, tle.dsa.ascend.UB)
    for task in range(pid, full_tle_tasks, nprog):
        nc_start = task.to(tl.int64) * g_vol
        tle.dsa.copy(in_ptr + nc_start * in_vol + in_lane, x_ub, [IN_CAP])
        x_slab = tle.dsa.to_tensor(x_ub)

        wv, wi = _reduce_1d_taps_ub(
            x_slab,
            w_valid_f,
            wl_f,
            ws_f,
            in_w,
            kw,
            dw,
            dw,
            K_U_W,
            W_CAP,
            CMP_FP32,
            W_BM,
            w_win_fp16,
        )
        wi_f = wi if w_win_fp16 else wi.to(idx_ty)

        hv, win_h = _reduce_1d_taps_ub(
            wv,
            h_valid_f,
            hl_f,
            hs_f,
            in_h,
            kh,
            dh,
            dh_inner,
            K_U_H,
            H_CAP,
            False,
            H_BM,
            False,
        )
        if H_BM >= 1:
            h_ws = hs_f + (win_h - hl_f) * out_w
        else:
            h_ws = tl.where(h_valid_f, hs_f + (win_h - hl_f) * out_w, 0)
        prev_w = tl.gather(wi_f, h_ws, axis=0).to(tl.int32)
        hi_f = (win_h * in_w + prev_w).to(idx_ty)

        dv, win_d = _reduce_1d_taps_ub(
            hv,
            d_valid_f,
            dl_f,
            ds_f,
            in_d,
            kd,
            dd,
            dd_inner,
            K_U_D,
            OUT_CAP,
            False,
            D_BM,
            False,
        )
        if D_BM >= 1:
            d_ws = ds_f + (win_d - dl_f) * out_hw
        else:
            d_ws = tl.where(d_valid_f, ds_f + (win_d - dl_f) * out_hw, 0)
        prev_hw = tl.gather(hi_f, d_ws, axis=0).to(tl.int32)
        di = win_d * in_hw + prev_hw

        out_base = nc_start * out_vol
        tl.store(out_ptr + out_base + d_lane, dv.to(dtype), mask=d_valid_f)
        tl.store(idx_ptr + out_base + d_lane, di.to(tl.int64), mask=d_valid_f)

    for task in range(full_tle_tasks + pid, total_tasks, nprog):
        nc_start = task.to(tl.int64) * g_vol
        o_cnt = tl.minimum(nc - task * g_vol, g_vol)
        x_slab = tl.load(
            in_ptr + nc_start * in_vol + in_lane,
            mask=in_lane < o_cnt * in_vol,
            other=float("-inf"),
        )
        w_valid = w_lane < o_cnt * w_vol
        h_valid = h_lane < o_cnt * h_vol
        d_valid = d_lane < o_cnt * out_vol
        wl = tl.where(w_valid, raw_wl, 0)
        ws = tl.where(w_valid, raw_ws, 0)
        hl = tl.where(h_valid, raw_hl, 0)
        hs = tl.where(h_valid, raw_hs, 0)
        dl = tl.where(d_valid, raw_dl, 0)
        ds = tl.where(d_valid, raw_ds, 0)

        wv, wi = _reduce_1d_taps_ub(
            x_slab,
            w_valid,
            wl,
            ws,
            in_w,
            kw,
            dw,
            dw,
            K_U_W,
            W_CAP,
            CMP_FP32,
            0,
            w_win_fp16,
        )
        wi_f = wi if w_win_fp16 else wi.to(idx_ty)

        hv, win_h = _reduce_1d_taps_ub(
            wv,
            h_valid,
            hl,
            hs,
            in_h,
            kh,
            dh,
            dh_inner,
            K_U_H,
            H_CAP,
            False,
            0,
            False,
        )
        h_ws = tl.where(h_valid, hs + (win_h - hl) * out_w, 0)
        prev_w = tl.gather(wi_f, h_ws, axis=0).to(tl.int32)
        hi_f = (win_h * in_w + prev_w).to(idx_ty)

        dv, win_d = _reduce_1d_taps_ub(
            hv,
            d_valid,
            dl,
            ds,
            in_d,
            kd,
            dd,
            dd_inner,
            K_U_D,
            OUT_CAP,
            False,
            0,
            False,
        )
        d_ws = tl.where(d_valid, ds + (win_d - dl) * out_hw, 0)
        prev_hw = tl.gather(hi_f, d_ws, axis=0).to(tl.int32)
        di = win_d * in_hw + prev_hw

        out_base = nc_start * out_vol
        tl.store(out_ptr + out_base + d_lane, dv.to(dtype), mask=d_valid)
        tl.store(idx_ptr + out_base + d_lane, di.to(tl.int64), mask=d_valid)


@libentry()
@triton.jit(
    do_not_specialize=[
        "nc",
        "in_d",
        "in_h",
        "in_w",
        "in_hw",
        "out_d",
        "out_h",
        "out_w",
        "out_hw",
        "w_plane",
        "w_vol",
        "h_vol",
        "out_vol",
        "kd",
        "kh",
        "sd",
        "sh",
        "pd",
        "ph",
        "dd",
        "dh",
        "g_vol",
        "total_tasks",
        "full_tle_tasks",
    ]
)
def _fused_hd_tle_kernel(
    wv_ptr,
    wi_ptr,
    out_ptr,
    idx_ptr,
    nc,
    in_d,
    in_h,
    in_w,
    in_hw,
    out_d,
    out_h,
    out_w,
    out_hw,
    w_plane,
    w_vol,
    h_vol,
    out_vol,
    kd,
    kh,
    sd,
    sh,
    pd,
    ph,
    dd,
    dh,
    g_vol,
    total_tasks,
    full_tle_tasks,
    IN_CAP: tl.constexpr,
    H_CAP: tl.constexpr,
    OUT_CAP: tl.constexpr,
    K_U_H: tl.constexpr,
    K_U_D: tl.constexpr,
    CMP_FP32: tl.constexpr,
    SAME_IDX_TY: tl.constexpr,
    H_IDX_FP16: tl.constexpr,
    H_BM: tl.constexpr,
    D_BM: tl.constexpr,
):
    """Fused H->D pooling stage consuming W-pass outputs in UB.

    Eliminates H-stage intermediate workspace traffic and one kernel launch.
    """
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    dtype = wv_ptr.dtype.element_ty
    h_idx_ty: tl.constexpr = tl.float16 if H_IDX_FP16 else tl.float32
    dh_inner = dh * out_w
    dd_inner = dd * out_hw
    d_in_be = in_d * out_hw

    in_lane = tl.arange(0, IN_CAP)
    h_lane = tl.arange(0, H_CAP)
    h_outer = h_lane // out_hw
    h_rem = h_lane - h_outer * out_hw
    h_o = h_rem // out_w
    h_w_o = h_rem - h_o * out_w
    raw_hl = h_o * sh - ph
    raw_hs = h_outer * w_plane + raw_hl * out_w + h_w_o

    d_lane = tl.arange(0, OUT_CAP)
    d_outer = d_lane // out_vol
    d_rem = d_lane - d_outer * out_vol
    d_o = d_rem // out_hw
    d_hw_o = d_rem - d_o * out_hw
    raw_dl = d_o * sd - pd
    raw_ds = d_outer * d_in_be + raw_dl * out_hw + d_hw_o

    h_valid_f = h_lane < g_vol * h_vol
    d_valid_f = d_lane < g_vol * out_vol
    hl_f = tl.where(h_valid_f, raw_hl, 0)
    hs_f = tl.where(h_valid_f, raw_hs, 0)
    dl_f = tl.where(d_valid_f, raw_dl, 0)
    ds_f = tl.where(d_valid_f, raw_ds, 0)

    val_ub = tle.dsa.alloc([IN_CAP], dtype, tle.dsa.ascend.UB)
    if not SAME_IDX_TY:
        idx_ub = tle.dsa.alloc([IN_CAP], wi_ptr.dtype.element_ty, tle.dsa.ascend.UB)

    for task in range(pid, full_tle_tasks, nprog):
        nc_start = task.to(tl.int64) * g_vol
        in_base = nc_start * w_vol
        tle.dsa.copy(wv_ptr + in_base + in_lane, val_ub, [IN_CAP])
        v_slab = tle.dsa.to_tensor(val_ub)
        hv, win_h = _reduce_1d_taps_ub(
            v_slab,
            h_valid_f,
            hl_f,
            hs_f,
            in_h,
            kh,
            dh,
            dh_inner,
            K_U_H,
            H_CAP,
            CMP_FP32,
            H_BM,
            False,
        )
        if SAME_IDX_TY:
            tle.dsa.copy(wi_ptr + in_base + in_lane, val_ub, [IN_CAP])
            i_slab = tle.dsa.to_tensor(val_ub)
        else:
            tle.dsa.copy(wi_ptr + in_base + in_lane, idx_ub, [IN_CAP])
            i_slab = tle.dsa.to_tensor(idx_ub)
        if H_BM >= 1:
            h_ws = hs_f + (win_h - hl_f) * out_w
        else:
            h_ws = tl.where(h_valid_f, hs_f + (win_h - hl_f) * out_w, 0)
        prev_w = tl.gather(i_slab, h_ws, axis=0).to(tl.int32)
        hi_f = (win_h * in_w + prev_w).to(h_idx_ty)

        dv, win_d = _reduce_1d_taps_ub(
            hv,
            d_valid_f,
            dl_f,
            ds_f,
            in_d,
            kd,
            dd,
            dd_inner,
            K_U_D,
            OUT_CAP,
            False,
            D_BM,
            False,
        )
        if D_BM >= 1:
            d_ws = ds_f + (win_d - dl_f) * out_hw
        else:
            d_ws = tl.where(d_valid_f, ds_f + (win_d - dl_f) * out_hw, 0)
        prev_hw = tl.gather(hi_f, d_ws, axis=0).to(tl.int32)
        di = win_d * in_hw + prev_hw

        out_base = nc_start * out_vol
        tl.store(out_ptr + out_base + d_lane, dv.to(dtype), mask=d_valid_f)
        tl.store(idx_ptr + out_base + d_lane, di.to(tl.int64), mask=d_valid_f)

    for task in range(full_tle_tasks + pid, total_tasks, nprog):
        nc_start = task.to(tl.int64) * g_vol
        o_cnt = tl.minimum(nc - task * g_vol, g_vol)
        in_base = nc_start * w_vol
        in_cnt = o_cnt * w_vol
        v_slab = tl.load(
            wv_ptr + in_base + in_lane, mask=in_lane < in_cnt, other=float("-inf")
        )
        i_slab = tl.load(wi_ptr + in_base + in_lane, mask=in_lane < in_cnt, other=-1)
        h_valid = h_lane < o_cnt * h_vol
        d_valid = d_lane < o_cnt * out_vol
        hl = tl.where(h_valid, raw_hl, 0)
        hs = tl.where(h_valid, raw_hs, 0)
        dl = tl.where(d_valid, raw_dl, 0)
        ds = tl.where(d_valid, raw_ds, 0)

        hv, win_h = _reduce_1d_taps_ub(
            v_slab,
            h_valid,
            hl,
            hs,
            in_h,
            kh,
            dh,
            dh_inner,
            K_U_H,
            H_CAP,
            CMP_FP32,
            0,
            False,
        )
        h_ws = tl.where(h_valid, hs + (win_h - hl) * out_w, 0)
        prev_w = tl.gather(i_slab, h_ws, axis=0).to(tl.int32)
        hi_f = (win_h * in_w + prev_w).to(h_idx_ty)

        dv, win_d = _reduce_1d_taps_ub(
            hv,
            d_valid,
            dl,
            ds,
            in_d,
            kd,
            dd,
            dd_inner,
            K_U_D,
            OUT_CAP,
            False,
            0,
            False,
        )
        d_ws = tl.where(d_valid, ds + (win_d - dl) * out_hw, 0)
        prev_hw = tl.gather(hi_f, d_ws, axis=0).to(tl.int32)
        di = win_d * in_hw + prev_hw

        out_base = nc_start * out_vol
        tl.store(out_ptr + out_base + d_lane, dv.to(dtype), mask=d_valid)
        tl.store(idx_ptr + out_base + d_lane, di.to(tl.int64), mask=d_valid)


@libentry()
@triton.jit(
    do_not_specialize=[
        "num_outer",
        "in_len",
        "out_len",
        "inner",
        "idx_stride",
        "in_be",
        "out_be",
    ]
)
def _pool1d_s1_p0_nogather_kernel(
    in_val_ptr,
    in_idx_ptr,
    out_val_ptr,
    out_idx_ptr,
    num_outer,
    in_len,
    out_len,
    inner,
    idx_stride,
    in_be,
    out_be,
    K_UNROLL: tl.constexpr,
    OUT_CAP: tl.constexpr,
    CMP_FP32: tl.constexpr,
):
    """Zero-gather contiguous 1-D pooling for ``stride == 1, padding == 0, dilation == 1``."""
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    dtype = in_val_ptr.dtype.element_ty
    out_idx_ty: tl.constexpr = out_idx_ptr.dtype.element_ty
    o_lane = tl.arange(0, OUT_CAP)
    l_o = o_lane // inner
    o_valid = o_lane < out_be

    for task in range(pid, num_outer, nprog):
        in_base = task.to(tl.int64) * in_be
        out_base = task.to(tl.int64) * out_be
        v0 = tl.load(in_val_ptr + in_base + o_lane, mask=o_valid, other=float("-inf"))
        i0 = tl.load(in_idx_ptr + in_base + o_lane, mask=o_valid, other=-1).to(tl.int32)
        if CMP_FP32:
            v0 = v0.to(tl.float32)
        mv = v0
        mi = l_o * idx_stride + i0

        for ik in tl.static_range(1, K_UNROLL):
            shift = ik * inner
            vk = tl.load(
                in_val_ptr + (in_base + shift) + o_lane,
                mask=o_valid,
                other=float("-inf"),
            )
            ik_prev = tl.load(
                in_idx_ptr + (in_base + shift) + o_lane, mask=o_valid, other=-1
            ).to(tl.int32)
            if CMP_FP32:
                vk = vk.to(tl.float32)
            tk = o_valid & ((vk > mv) | (vk != vk))
            mv = tl.where(tk, vk, mv)
            mi = tl.where(tk, (l_o + ik) * idx_stride + ik_prev, mi)

        tl.store(out_val_ptr + out_base + o_lane, mv.to(dtype), mask=o_valid)
        tl.store(out_idx_ptr + out_base + o_lane, mi.to(out_idx_ty), mask=o_valid)


@libentry()
@triton.jit(
    do_not_specialize=[
        "num_outer",
        "in_len",
        "out_len",
        "inner",
        "idx_stride",
        "in_block_elems",
        "out_block_elems",
        "k",
        "s",
        "p",
        "d",
        "outer_per_task",
        "total_tasks",
        "full_tle_tasks",
    ]
)
def _pool1d_tle_axis_kernel(
    in_val_ptr,
    in_idx_ptr,
    out_val_ptr,
    out_idx_ptr,
    num_outer,
    in_len,
    out_len,
    inner,
    idx_stride,
    in_block_elems,
    out_block_elems,
    k,
    s,
    p,
    d,
    outer_per_task,
    total_tasks,
    full_tle_tasks,
    IS_FIRST: tl.constexpr,
    INNER_IS_ONE: tl.constexpr,
    SAME_IDX_TY: tl.constexpr,
    K_UNROLL: tl.constexpr,
    IN_CAP: tl.constexpr,
    OUT_CAP: tl.constexpr,
    CMP_FP32: tl.constexpr,
    BOUNDS_MODE: tl.constexpr,
    WIN_FP16: tl.constexpr,
):
    """Separable 1-D axis max-pooling over ``[num_outer, in_len, inner]``.

    Loads each contiguous input slab into explicit UB via ``tle.dsa.alloc`` /
    ``tle.dsa.copy`` on full tasks, evaluates the K-tap reduction strictly on
    ``OUT_CAP`` output lanes via hardware UB ``tl.gather``, and preserves exact
    PyTorch tie, ``-inf``, and NaN rules.
    """
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    dtype = in_val_ptr.dtype.element_ty
    out_idx_ty: tl.constexpr = out_idx_ptr.dtype.element_ty

    in_lane = tl.arange(0, IN_CAP)
    o_lane = tl.arange(0, OUT_CAP)
    o_out = o_lane // out_block_elems
    rem_o = o_lane - o_out * out_block_elems
    if INNER_IS_ONE:
        l_o = rem_o
        raw_base_slot = o_out * in_block_elems + (l_o * s - p)
    else:
        l_o = rem_o // inner
        out_inner = rem_o - l_o * inner
        raw_base_slot = o_out * in_block_elems + (l_o * s - p) * inner + out_inner
    raw_l_base = l_o * s - p
    d_inner = d * inner

    out_cnt_f = outer_per_task * out_block_elems
    o_valid_f = o_lane < out_cnt_f
    base_slot_f = tl.where(o_valid_f, raw_base_slot, 0)
    l_base_f = tl.where(o_valid_f, raw_l_base, 0)

    val_ub = tle.dsa.alloc([IN_CAP], dtype, tle.dsa.ascend.UB)
    if (not IS_FIRST) and (not SAME_IDX_TY):
        idx_ub = tle.dsa.alloc([IN_CAP], in_idx_ptr.dtype.element_ty, tle.dsa.ascend.UB)

    for task in range(pid, full_tle_tasks, nprog):
        o_start = task.to(tl.int64) * outer_per_task
        in_base = o_start * in_block_elems
        out_base = o_start * out_block_elems

        tle.dsa.copy(in_val_ptr + in_base + in_lane, val_ub, [IN_CAP])
        val_slab = tle.dsa.to_tensor(val_ub)
        mv, win_l = _reduce_1d_taps_ub(
            val_slab,
            o_valid_f,
            l_base_f,
            base_slot_f,
            in_len,
            k,
            d,
            d_inner,
            K_UNROLL,
            OUT_CAP,
            CMP_FP32,
            BOUNDS_MODE,
            WIN_FP16,
        )

        if IS_FIRST:
            final_i = win_l
        else:
            if SAME_IDX_TY:
                tle.dsa.copy(in_idx_ptr + in_base + in_lane, val_ub, [IN_CAP])
                idx_slab = tle.dsa.to_tensor(val_ub)
            else:
                tle.dsa.copy(in_idx_ptr + in_base + in_lane, idx_ub, [IN_CAP])
                idx_slab = tle.dsa.to_tensor(idx_ub)
            if BOUNDS_MODE >= 1:
                win_slot = base_slot_f + (win_l - l_base_f) * inner
            else:
                win_slot = tl.where(
                    o_valid_f, base_slot_f + (win_l - l_base_f) * inner, 0
                )
            prev_i = tl.gather(idx_slab, win_slot, axis=0).to(tl.int32)
            final_i = win_l * idx_stride + prev_i

        tl.store(out_val_ptr + out_base + o_lane, mv.to(dtype), mask=o_valid_f)
        tl.store(
            out_idx_ptr + out_base + o_lane, final_i.to(out_idx_ty), mask=o_valid_f
        )

    for task in range(full_tle_tasks + pid, total_tasks, nprog):
        o_start = task.to(tl.int64) * outer_per_task
        o_cnt = tl.minimum(num_outer - task * outer_per_task, outer_per_task)
        in_cnt = o_cnt * in_block_elems
        out_cnt = o_cnt * out_block_elems
        o_valid = o_lane < out_cnt
        in_base = o_start * in_block_elems
        out_base = o_start * out_block_elems
        bs_t = tl.where(o_valid, raw_base_slot, 0)
        lb_t = tl.where(o_valid, raw_l_base, 0)

        val_slab = tl.load(
            in_val_ptr + in_base + in_lane, mask=in_lane < in_cnt, other=float("-inf")
        )
        mv, win_l = _reduce_1d_taps_ub(
            val_slab,
            o_valid,
            lb_t,
            bs_t,
            in_len,
            k,
            d,
            d_inner,
            K_UNROLL,
            OUT_CAP,
            CMP_FP32,
            0,
            WIN_FP16,
        )

        if IS_FIRST:
            final_i = win_l
        else:
            idx_slab = tl.load(
                in_idx_ptr + in_base + in_lane, mask=in_lane < in_cnt, other=-1
            )
            win_slot = tl.where(o_valid, bs_t + (win_l - lb_t) * inner, 0)
            prev_i = tl.gather(idx_slab, win_slot, axis=0).to(tl.int32)
            final_i = win_l * idx_stride + prev_i

        tl.store(out_val_ptr + out_base + o_lane, mv.to(dtype), mask=o_valid)
        tl.store(out_idx_ptr + out_base + o_lane, final_i.to(out_idx_ty), mask=o_valid)


@libentry()
@triton.jit(
    do_not_specialize=[
        "num_outer",
        "in_len",
        "out_len",
        "inner",
        "idx_stride",
        "in_be",
        "out_be",
        "k",
        "s",
        "p",
        "d",
    ]
)
def _pool1d_inner_slice_kernel(
    in_val_ptr,
    in_idx_ptr,
    out_val_ptr,
    out_idx_ptr,
    num_outer,
    in_len,
    out_len,
    inner,
    idx_stride,
    in_be,
    out_be,
    k,
    s,
    p,
    d,
    K_UNROLL: tl.constexpr,
    BLOCK: tl.constexpr,
    CMP_FP32: tl.constexpr,
):
    """Contiguous inner-slice 1-D axis pooling for large ``in_len * inner``."""
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    dtype = in_val_ptr.dtype.element_ty
    cmp_ty: tl.constexpr = tl.float32 if CMP_FP32 else dtype
    out_idx_ty: tl.constexpr = out_idx_ptr.dtype.element_ty
    inner_tiles = tl.cdiv(inner, BLOCK)
    total_tasks = num_outer.to(tl.int64) * out_len * inner_tiles
    lane = tl.arange(0, BLOCK)

    for task in range(pid, total_tasks, nprog):
        ol = task // inner_tiles
        it = (task - ol * inner_tiles).to(tl.int32)
        o_idx = ol // out_len
        l_o = (ol - o_idx * out_len).to(tl.int32)
        in_off = it * BLOCK + lane
        valid = in_off < inner
        o_in_base = o_idx * in_be
        mv = tl.full([BLOCK], float("-inf"), cmp_ty)
        mi = tl.full([BLOCK], -1, tl.int32)
        if K_UNROLL > 0:
            for ik in tl.static_range(0, K_UNROLL):
                l_in = l_o * s - p + ik * d
                if (l_in >= 0) and (l_in < in_len):
                    off = o_in_base + l_in.to(tl.int64) * inner + in_off
                    val = tl.load(in_val_ptr + off, mask=valid, other=float("-inf"))
                    prev_i = tl.load(in_idx_ptr + off, mask=valid, other=-1).to(
                        tl.int32
                    )
                    if CMP_FP32:
                        val = val.to(tl.float32)
                    take = valid & ((mi < 0) | (val > mv) | (val != val))
                    mv = tl.where(take, val, mv)
                    mi = tl.where(take, l_in * idx_stride + prev_i, mi)
        else:
            for ik in range(0, k):
                l_in = l_o * s - p + ik * d
                if (l_in >= 0) and (l_in < in_len):
                    off = o_in_base + l_in.to(tl.int64) * inner + in_off
                    val = tl.load(in_val_ptr + off, mask=valid, other=float("-inf"))
                    prev_i = tl.load(in_idx_ptr + off, mask=valid, other=-1).to(
                        tl.int32
                    )
                    if CMP_FP32:
                        val = val.to(tl.float32)
                    take = valid & ((mi < 0) | (val > mv) | (val != val))
                    mv = tl.where(take, val, mv)
                    mi = tl.where(take, l_in * idx_stride + prev_i, mi)

        out_off = o_idx * out_be + l_o.to(tl.int64) * inner + in_off
        tl.store(out_val_ptr + out_off, mv.to(dtype), mask=valid)
        tl.store(out_idx_ptr + out_off, mi.to(out_idx_ty), mask=valid)


@libentry()
@triton.jit(
    do_not_specialize=[
        "nc",
        "in_d",
        "in_h",
        "in_w",
        "in_hw",
        "in_vol",
        "out_d",
        "out_h",
        "out_w",
        "out_hw",
        "out_vol",
        "kd",
        "kh",
        "kw",
        "sd",
        "sh",
        "sw",
        "pd",
        "ph",
        "pw",
        "dd",
        "dh",
        "dw",
    ]
)
def _max_pool3d_general_kernel(
    in_ptr,
    out_ptr,
    idx_ptr,
    nc,
    in_d,
    in_h,
    in_w,
    in_hw,
    in_vol,
    out_d,
    out_h,
    out_w,
    out_hw,
    out_vol,
    kd,
    kh,
    kw,
    sd,
    sh,
    sw,
    pd,
    ph,
    pw,
    dd,
    dh,
    dw,
    BLOCK: tl.constexpr,
    CMP_FP32: tl.constexpr,
    USE_INT64_IDX: tl.constexpr,
):
    """General 3-D pooling fallback for ``float64``, extreme widths,
    ``in_vol >= 2^31``, or padded dilated windows where an intermediate 1-D
    sub-window may be empty.
    """
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    dtype = in_ptr.dtype.element_ty
    cmp_ty: tl.constexpr = tl.float32 if CMP_FP32 else dtype
    idx_ty: tl.constexpr = tl.int64 if USE_INT64_IDX else tl.int32
    w_tiles = tl.cdiv(out_w, BLOCK)
    dhw_tiles = out_d.to(tl.int64) * out_h * w_tiles
    total_tasks = nc.to(tl.int64) * dhw_tiles
    lane = tl.arange(0, BLOCK)

    for task in range(pid, total_tasks, nprog):
        c_idx = task // dhw_tiles
        rem0 = task - c_idx * dhw_tiles
        hw_tiles = out_h.to(tl.int64) * w_tiles
        d_o = (rem0 // hw_tiles).to(tl.int32)
        rem1 = rem0 - d_o.to(tl.int64) * hw_tiles
        h_o = (rem1 // w_tiles).to(tl.int32)
        wt = (rem1 - h_o.to(tl.int64) * w_tiles).to(tl.int32)

        w_o = wt * BLOCK + lane
        valid = w_o < out_w
        c_in_base = c_idx * in_vol

        mv = tl.full([BLOCK], float("-inf"), cmp_ty)
        # Match PyTorch ATen's initial maxindex when a padded dilated window
        # has no in-bounds samples: advance each negative start by dilation.
        d_raw = d_o * sd - pd
        d_init = d_raw + ((-d_raw + dd - 1) // dd) * dd if d_raw < 0 else d_raw
        h_raw = h_o * sh - ph
        h_init = h_raw + ((-h_raw + dh - 1) // dh) * dh if h_raw < 0 else h_raw
        w_raw = w_o * sw - pw
        w_init = tl.where(w_raw < 0, w_raw + ((-w_raw + dw - 1) // dw) * dw, w_raw)
        mi = d_init.to(idx_ty) * in_hw + h_init.to(idx_ty) * in_w + w_init.to(idx_ty)
        has_val = tl.zeros([BLOCK], dtype=tl.int1)

        for id_k in range(0, kd):
            d_in = d_o * sd - pd + id_k * dd
            if (d_in >= 0) and (d_in < in_d):
                d_off = d_in.to(idx_ty) * in_hw
                for ih_k in range(0, kh):
                    h_in = h_o * sh - ph + ih_k * dh
                    if (h_in >= 0) and (h_in < in_h):
                        dh_off = d_off + h_in.to(idx_ty) * in_w
                        for iw_k in range(0, kw):
                            w_in = w_o * sw - pw + iw_k * dw
                            ok = valid & (w_in >= 0) & (w_in < in_w)
                            sp = dh_off + w_in.to(idx_ty)
                            val = tl.load(
                                in_ptr + c_in_base + sp.to(tl.int64),
                                mask=ok,
                                other=float("-inf"),
                            )
                            if CMP_FP32:
                                val = val.to(tl.float32)
                            take = ok & ((~has_val) | (val > mv) | (val != val))
                            mv = tl.where(take, val, mv)
                            mi = tl.where(take, sp, mi)
                            has_val = has_val | ok

        out_off = (
            c_idx * out_vol + d_o.to(tl.int64) * out_hw + h_o.to(tl.int64) * out_w + w_o
        )
        tl.store(out_ptr + out_off, mv.to(dtype), mask=valid)
        tl.store(idx_ptr + out_off, mi.to(tl.int64), mask=valid)


def _launch_separable_axis(
    in_val: torch.Tensor,
    in_idx: torch.Tensor,
    out_val: torch.Tensor,
    out_idx: torch.Tensor,
    num_outer: int,
    in_len: int,
    out_len: int,
    inner: int,
    idx_stride: int,
    k: int,
    s: int,
    p: int,
    d: int,
    is_first: bool,
    num_vc: int,
) -> None:
    in_be = in_len * inner
    out_be = out_len * inner
    k_unroll = k if k in (2, 3) else 0
    cmp_fp32 = in_val.dtype == torch.bfloat16

    # Zero-gather fast path for unit-stride unpadded non-first axes (e.g. D in k=(2,3,3), s=(1,2,2)).
    if (
        (not is_first)
        and (s == 1)
        and (p == 0)
        and (d == 1)
        and (k in (2, 3))
        and (out_len == in_len - k + 1)
        and (256 <= out_be <= _MAX_OUT_CAP)
    ):
        out_cap = _next_pow2(out_be, 256)
        _pool1d_s1_p0_nogather_kernel[(min(num_outer, num_vc),)](
            in_val,
            in_idx,
            out_val,
            out_idx,
            num_outer,
            in_len,
            out_len,
            inner,
            idx_stride,
            in_be,
            out_be,
            K_UNROLL=k,
            OUT_CAP=out_cap,
            CMP_FP32=cmp_fp32,
        )
        return

    if (not is_first) and (in_be > _MAX_IN_CAP or out_be > _MAX_OUT_CAP):
        blk = _next_pow2(min(inner, 1024), 64)
        total_tasks = num_outer * out_len * math.ceil(inner / blk)
        _pool1d_inner_slice_kernel[(min(total_tasks, num_vc),)](
            in_val,
            in_idx,
            out_val,
            out_idx,
            num_outer,
            in_len,
            out_len,
            inner,
            idx_stride,
            in_be,
            out_be,
            k,
            s,
            p,
            d,
            K_UNROLL=k_unroll,
            BLOCK=blk,
            CMP_FP32=cmp_fp32,
        )
        return

    opt = max(
        1, min(num_outer, _MAX_IN_CAP // max(in_be, 1), _MAX_OUT_CAP // max(out_be, 1))
    )
    while opt > 1 and math.ceil(num_outer / opt) < num_vc * 2:
        opt = max(1, opt // 2)
    in_cap = _next_pow2(opt * in_be, 256)
    out_cap = _next_pow2(opt * out_be, 256)
    total_tasks = math.ceil(num_outer / opt)
    total_in = num_outer * in_be
    if total_in >= in_cap:
        step_in = opt * in_be
        full_tle_tasks = min(num_outer // opt, (total_in - in_cap) // step_in + 1)
    else:
        full_tle_tasks = 0
    same_idx_ty = (not is_first) and (in_val.dtype == in_idx.dtype)
    bounds_mode = (
        _tap_bounds_mode(in_len, out_len, k, s, p, d)
        if (full_tle_tasks > 0 and in_cap >= 512)
        else 0
    )
    win_fp16 = is_first and (k_unroll in (2, 3)) and (out_idx.dtype == torch.float16)

    _pool1d_tle_axis_kernel[(min(total_tasks, num_vc),)](
        in_val,
        in_idx,
        out_val,
        out_idx,
        num_outer,
        in_len,
        out_len,
        inner,
        idx_stride,
        in_be,
        out_be,
        k,
        s,
        p,
        d,
        opt,
        total_tasks,
        full_tle_tasks,
        IS_FIRST=is_first,
        INNER_IS_ONE=(inner == 1),
        SAME_IDX_TY=same_idx_ty,
        K_UNROLL=k_unroll,
        IN_CAP=in_cap,
        OUT_CAP=out_cap,
        CMP_FP32=cmp_fp32,
        BOUNDS_MODE=bounds_mode,
        WIN_FP16=win_fp16,
    )


def max_pool3d_with_indices(
    input: torch.Tensor,
    kernel_size,
    stride=None,
    padding=0,
    dilation=1,
    ceil_mode=False,
):
    """Compute 3-D max pooling on Ascend NPU, returning ``(output, indices)``.

    Indices are ``int64`` flat offsets into each ``(D, H, W)`` spatial volume.
    """
    logger.debug("GEMS_ASCEND MAX_POOL3D_WITH_INDICES")

    if input.ndim not in (4, 5):
        raise ValueError(
            f"Expected 4D or 5D input tensor, but got {input.ndim}D tensor"
        )
    if min(input.shape[-4:]) <= 0:
        raise RuntimeError(
            "max_pool3d_with_indices(): Expected input's non-batch dimensions "
            f"to have positive length, but got shape {list(input.shape)}"
        )

    is_4d = input.ndim == 4
    x = input.unsqueeze(0) if is_4d else input
    x = x.contiguous()

    kd, kh, kw, sd, sh, sw, pd, ph, pw, dd, dh, dw = _parse_pool3d_params(
        kernel_size, stride, padding, dilation
    )

    in_n, in_c, in_d, in_h, in_w = x.shape
    out_d = _pool3d_output_size(in_d, kd, sd, pd, dd, ceil_mode)
    out_h = _pool3d_output_size(in_h, kh, sh, ph, dh, ceil_mode)
    out_w = _pool3d_output_size(in_w, kw, sw, pw, dw, ceil_mode)

    if out_d <= 0 or out_h <= 0 or out_w <= 0:
        raise RuntimeError(
            f"Given input size: ({in_c}x{in_d}x{in_h}x{in_w}). "
            f"Calculated output size: ({in_c}x{out_d}x{out_h}x{out_w}). "
            "Output size is too small"
        )

    out_shape = (
        (in_c, out_d, out_h, out_w) if is_4d else (in_n, in_c, out_d, out_h, out_w)
    )
    output = torch.empty(out_shape, device=x.device, dtype=x.dtype)
    indices = torch.empty(out_shape, device=x.device, dtype=torch.int64)

    if output.numel() == 0:
        return output, indices

    nc = in_n * in_c
    in_hw = in_h * in_w
    in_vol = in_d * in_hw
    out_hw = out_h * out_w
    out_vol = out_d * out_hw
    w_plane = in_h * out_w
    w_vol = in_d * w_plane
    h_vol = in_d * out_hw

    # Separable/fused TLE paths apply whenever:
    # 1. Dtype is supported by Ascend UB copy/gather (fp16/bf16/fp32; not fp64);
    # 2. Input/output W slices fit within UB capacity buckets;
    # 3. Intermediate (W, H*W) indices fit exact float16/float32 integer ranges
    #    and final spatial volume fits int32;
    # 4. No padded dilated axis can produce an empty 1-D sub-window.
    padded_dilated = (dd > 1 and pd > 0) or (dh > 1 and ph > 0) or (dw > 1 and pw > 0)
    use_separable = (
        (x.dtype in (torch.float16, torch.bfloat16, torch.float32))
        and (in_w <= _MAX_IN_CAP)
        and (out_w <= _MAX_OUT_CAP)
        and (in_hw <= _FP32_EXACT_INT_MAX)
        and (in_vol <= _I32_MAX)
        and (not padded_dilated)
    )

    dev_id = x.device.index if x.device.index is not None else 0
    num_vc = _get_num_vectorcore(dev_id)

    with torch_device_fn.device(x.device):
        if use_separable:
            cmp_fp32 = x.dtype == torch.bfloat16
            can_1vol = (
                (kd in (2, 3))
                and (kh in (2, 3))
                and (kw in (2, 3))
                and (in_vol <= _FUSED_VOL_MAX_IN // 2)
                and (w_vol <= _FUSED_VOL_MAX_W // 2)
                and (h_vol <= _FUSED_VOL_MAX_H // 2)
                and (out_vol <= _FUSED_VOL_MAX_OUT // 2)
                and (nc * in_vol >= _FUSED_VOL_MAX_IN)
            )
            can_2hd = (
                (kd in (2, 3))
                and (kh in (2, 3))
                and (w_vol <= _FUSED_HD_MAX_IN // 2)
                and (h_vol <= _FUSED_HD_MAX_H // 2)
                and (out_vol <= _FUSED_HD_MAX_OUT // 2)
                and (nc * w_vol >= _FUSED_HD_MAX_IN)
            )
            g_2hd = (
                max(
                    1,
                    min(
                        nc,
                        _FUSED_HD_MAX_IN // w_vol,
                        _FUSED_HD_MAX_H // h_vol,
                        _FUSED_HD_MAX_OUT // out_vol,
                    ),
                )
                if can_2hd
                else 0
            )
            prefer_2hd = can_2hd and (g_2hd * w_vol >= 1536) and (in_vol > 512)

            if can_1vol and (not prefer_2hd):
                g_vol = max(
                    1,
                    min(
                        nc,
                        _FUSED_VOL_MAX_IN // in_vol,
                        _FUSED_VOL_MAX_W // w_vol,
                        _FUSED_VOL_MAX_H // h_vol,
                        _FUSED_VOL_MAX_OUT // out_vol,
                    ),
                )
                while g_vol > 1 and math.ceil(nc / g_vol) < num_vc * 2:
                    g_vol = max(1, g_vol // 2)
                in_cap = _next_pow2(g_vol * in_vol, 256)
                w_cap = _next_pow2(g_vol * w_vol, 256)
                h_cap = _next_pow2(g_vol * h_vol, 256)
                out_cap = _next_pow2(g_vol * out_vol, 256)
                total_tasks = math.ceil(nc / g_vol)
                total_in = nc * in_vol
                full_tle_tasks = (
                    min(nc // g_vol, (total_in - in_cap) // (g_vol * in_vol) + 1)
                    if total_in >= in_cap
                    else 0
                )
                w_bm = (
                    _tap_bounds_mode(in_w, out_w, kw, sw, pw, dw)
                    if full_tle_tasks > 0
                    else 0
                )
                h_bm = (
                    _tap_bounds_mode(in_h, out_h, kh, sh, ph, dh)
                    if full_tle_tasks > 0
                    else 0
                )
                d_bm = (
                    _tap_bounds_mode(in_d, out_d, kd, sd, pd, dd)
                    if full_tle_tasks > 0
                    else 0
                )
                _fused_vol_tle_kernel[(min(total_tasks, num_vc),)](
                    x,
                    output,
                    indices,
                    nc,
                    in_d,
                    in_h,
                    in_w,
                    in_hw,
                    in_vol,
                    out_d,
                    out_h,
                    out_w,
                    out_hw,
                    out_vol,
                    w_vol,
                    h_vol,
                    kd,
                    kh,
                    kw,
                    sd,
                    sh,
                    sw,
                    pd,
                    ph,
                    pw,
                    dd,
                    dh,
                    dw,
                    g_vol,
                    total_tasks,
                    full_tle_tasks,
                    IN_CAP=in_cap,
                    W_CAP=w_cap,
                    H_CAP=h_cap,
                    OUT_CAP=out_cap,
                    K_U_W=kw,
                    K_U_H=kh,
                    K_U_D=kd,
                    CMP_FP32=cmp_fp32,
                    IDX_FP16=(in_hw <= _FP16_EXACT_INT_MAX),
                    W_BM=w_bm,
                    H_BM=h_bm,
                    D_BM=d_bm,
                )
                return output, indices

            w_idx_dt = torch.float16 if in_w <= _FP16_EXACT_INT_MAX else torch.float32
            w_n = nc * w_vol
            es_v = x.element_size()
            es_wi = 2 if w_idx_dt == torch.float16 else 4

            if prefer_2hd:
                b0 = _align64(w_n * es_v)
                b1 = _align64(w_n * es_wi)
                ws = torch.empty((b0 + b1,), device=x.device, dtype=torch.uint8)
                w_val = ws[0 : w_n * es_v].view(x.dtype)
                w_idx = ws[b0 : b0 + w_n * es_wi].view(w_idx_dt)

                _launch_separable_axis(
                    x,
                    w_idx,
                    w_val,
                    w_idx,
                    nc * in_d * in_h,
                    in_w,
                    out_w,
                    1,
                    1,
                    kw,
                    sw,
                    pw,
                    dw,
                    True,
                    num_vc,
                )

                while g_2hd > 1 and math.ceil(nc / g_2hd) < num_vc * 2:
                    g_2hd = max(1, g_2hd // 2)
                in_cap = _next_pow2(g_2hd * w_vol, 256)
                h_cap = _next_pow2(g_2hd * h_vol, 256)
                out_cap = _next_pow2(g_2hd * out_vol, 256)
                total_tasks = math.ceil(nc / g_2hd)
                total_w = nc * w_vol
                full_tle_tasks = (
                    min(nc // g_2hd, (total_w - in_cap) // (g_2hd * w_vol) + 1)
                    if total_w >= in_cap
                    else 0
                )
                h_bm = (
                    _tap_bounds_mode(in_h, out_h, kh, sh, ph, dh)
                    if full_tle_tasks > 0
                    else 0
                )
                d_bm = (
                    _tap_bounds_mode(in_d, out_d, kd, sd, pd, dd)
                    if full_tle_tasks > 0
                    else 0
                )
                _fused_hd_tle_kernel[(min(total_tasks, num_vc),)](
                    w_val,
                    w_idx,
                    output,
                    indices,
                    nc,
                    in_d,
                    in_h,
                    in_w,
                    in_hw,
                    out_d,
                    out_h,
                    out_w,
                    out_hw,
                    w_plane,
                    w_vol,
                    h_vol,
                    out_vol,
                    kd,
                    kh,
                    sd,
                    sh,
                    pd,
                    ph,
                    dd,
                    dh,
                    g_2hd,
                    total_tasks,
                    full_tle_tasks,
                    IN_CAP=in_cap,
                    H_CAP=h_cap,
                    OUT_CAP=out_cap,
                    K_U_H=kh,
                    K_U_D=kd,
                    CMP_FP32=cmp_fp32,
                    SAME_IDX_TY=(x.dtype == w_idx_dt),
                    H_IDX_FP16=(in_hw <= _FP16_EXACT_INT_MAX),
                    H_BM=h_bm,
                    D_BM=d_bm,
                )
                return output, indices

            h_idx_dt = torch.float16 if in_hw <= _FP16_EXACT_INT_MAX else torch.float32
            h_n = nc * h_vol
            es_hi = 2 if h_idx_dt == torch.float16 else 4

            b0 = _align64(w_n * es_v)
            b1 = _align64(w_n * es_wi)
            b2 = _align64(h_n * es_v)
            b3 = _align64(h_n * es_hi)
            ws = torch.empty((b0 + b1 + b2 + b3,), device=x.device, dtype=torch.uint8)
            w_val = ws[0 : w_n * es_v].view(x.dtype)
            w_idx = ws[b0 : b0 + w_n * es_wi].view(w_idx_dt)
            h_val = ws[b0 + b1 : b0 + b1 + h_n * es_v].view(x.dtype)
            h_idx = ws[b0 + b1 + b2 : b0 + b1 + b2 + h_n * es_hi].view(h_idx_dt)

            _launch_separable_axis(
                x,
                w_idx,
                w_val,
                w_idx,
                nc * in_d * in_h,
                in_w,
                out_w,
                1,
                1,
                kw,
                sw,
                pw,
                dw,
                True,
                num_vc,
            )
            _launch_separable_axis(
                w_val,
                w_idx,
                h_val,
                h_idx,
                nc * in_d,
                in_h,
                out_h,
                out_w,
                in_w,
                kh,
                sh,
                ph,
                dh,
                False,
                num_vc,
            )
            _launch_separable_axis(
                h_val,
                h_idx,
                output,
                indices,
                nc,
                in_d,
                out_d,
                out_hw,
                in_hw,
                kd,
                sd,
                pd,
                dd,
                False,
                num_vc,
            )
        else:
            blk = _next_pow2(min(out_w, 256), 64)
            total_tasks = nc * out_d * out_h * math.ceil(out_w / blk)
            _max_pool3d_general_kernel[(min(total_tasks, num_vc),)](
                x,
                output,
                indices,
                nc,
                in_d,
                in_h,
                in_w,
                in_hw,
                in_vol,
                out_d,
                out_h,
                out_w,
                out_hw,
                out_vol,
                kd,
                kh,
                kw,
                sd,
                sh,
                sw,
                pd,
                ph,
                pw,
                dd,
                dh,
                dw,
                BLOCK=blk,
                CMP_FP32=(x.dtype == torch.bfloat16),
                USE_INT64_IDX=(in_vol > _I32_MAX),
            )

    return output, indices
