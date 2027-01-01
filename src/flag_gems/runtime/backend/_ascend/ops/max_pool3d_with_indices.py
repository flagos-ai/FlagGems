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

logger = logging.getLogger(__name__)

_MAX_IN_CAP = 4096
_MAX_OUT_CAP = 2048
_FP16_EXACT_INT_MAX = 2048
_FP32_EXACT_INT_MAX = 16_777_216
_I32_MAX = (1 << 31) - 1
_NUM_VC_CACHE: dict[int, int] = {}


def _get_num_vectorcore(device_index: int) -> int:
    num_vc = _NUM_VC_CACHE.get(device_index)
    if num_vc is None:
        props = triton.runtime.driver.active.utils.get_device_properties(device_index)
        num_vc = int(props.get("num_vectorcore") or props.get("num_aicore") or 1)
        _NUM_VC_CACHE[device_index] = num_vc
    return num_vc


def _next_pow2(val: int, min_val: int = 64) -> int:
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
):
    """Evaluate K-tap max and argmax over a UB slab on ``OUT_CAP`` output lanes."""
    cmp_ty: tl.constexpr = tl.float32 if CMP_FP32 else val_slab.dtype
    if K_UNROLL == 3:
        ok0 = o_valid & (l_base >= 0) & (l_base < in_len)
        v0 = tl.gather(val_slab, tl.where(ok0, base_slot, 0), axis=0)
        if CMP_FP32:
            v0 = v0.to(tl.float32)
        mv = tl.where(ok0, v0, float("-inf"))
        win_l = tl.where(ok0, l_base, -1)

        l1 = l_base + d
        ok1 = o_valid & (l1 >= 0) & (l1 < in_len)
        v1 = tl.gather(val_slab, tl.where(ok1, base_slot + d_inner, 0), axis=0)
        if CMP_FP32:
            v1 = v1.to(tl.float32)
        t1 = ok1 & ((win_l < 0) | (v1 > mv) | (v1 != v1))
        mv = tl.where(t1, v1, mv)
        win_l = tl.where(t1, l1, win_l)

        l2 = l1 + d
        ok2 = o_valid & (l2 >= 0) & (l2 < in_len)
        v2 = tl.gather(val_slab, tl.where(ok2, base_slot + 2 * d_inner, 0), axis=0)
        if CMP_FP32:
            v2 = v2.to(tl.float32)
        t2 = ok2 & ((win_l < 0) | (v2 > mv) | (v2 != v2))
        mv = tl.where(t2, v2, mv)
        win_l = tl.where(t2, l2, win_l)
        return mv, win_l

    if K_UNROLL == 2:
        ok0 = o_valid & (l_base >= 0) & (l_base < in_len)
        v0 = tl.gather(val_slab, tl.where(ok0, base_slot, 0), axis=0)
        if CMP_FP32:
            v0 = v0.to(tl.float32)
        mv = tl.where(ok0, v0, float("-inf"))
        win_l = tl.where(ok0, l_base, -1)

        l1 = l_base + d
        ok1 = o_valid & (l1 >= 0) & (l1 < in_len)
        v1 = tl.gather(val_slab, tl.where(ok1, base_slot + d_inner, 0), axis=0)
        if CMP_FP32:
            v1 = v1.to(tl.float32)
        t1 = ok1 & ((win_l < 0) | (v1 > mv) | (v1 != v1))
        mv = tl.where(t1, v1, mv)
        win_l = tl.where(t1, l1, win_l)
        return mv, win_l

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
    return mv, win_l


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
    USE_TLE_COPY: tl.constexpr,
):
    """Separable 1-D axis max-pooling over ``[num_outer, in_len, inner]``.

    Loads each contiguous input slab into explicit UB via ``tle.dsa.alloc`` /
    ``tle.dsa.copy`` on full tasks (eliminating strided GM loads), evaluates
    the K-tap reduction strictly on ``OUT_CAP`` output lanes via hardware UB
    ``tl.gather``, and preserves exact PyTorch tie, ``-inf``, and NaN rules.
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
        base_slot = o_out * in_block_elems + (l_o * s - p)
    else:
        l_o = rem_o // inner
        out_inner = rem_o - l_o * inner
        base_slot = o_out * in_block_elems + (l_o * s - p) * inner + out_inner
    l_base = l_o * s - p
    d_inner = d * inner

    if USE_TLE_COPY:
        val_ub = tle.dsa.alloc([IN_CAP], dtype, tle.dsa.ascend.UB)
        if (not IS_FIRST) and (not SAME_IDX_TY):
            idx_ub = tle.dsa.alloc(
                [IN_CAP], in_idx_ptr.dtype.element_ty, tle.dsa.ascend.UB
            )

    if USE_TLE_COPY:
        out_cnt_f = outer_per_task * out_block_elems
        o_valid_f = o_lane < out_cnt_f
        for task in range(pid, full_tle_tasks, nprog):
            o_start = task.to(tl.int64) * outer_per_task
            in_base = o_start * in_block_elems
            out_base = o_start * out_block_elems

            tle.dsa.copy(in_val_ptr + in_base + in_lane, val_ub, [IN_CAP])
            val_slab = tle.dsa.to_tensor(val_ub)
            mv, win_l = _reduce_1d_taps_ub(
                val_slab,
                o_valid_f,
                l_base,
                base_slot,
                in_len,
                k,
                d,
                d_inner,
                K_UNROLL,
                OUT_CAP,
                CMP_FP32,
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
                win_ok = o_valid_f & (win_l >= 0)
                win_slot = tl.where(win_ok, base_slot + (win_l - l_base) * inner, 0)
                prev_i = tl.gather(idx_slab, win_slot, axis=0).to(tl.int32)
                final_i = tl.where(
                    win_ok & (prev_i >= 0), win_l * idx_stride + prev_i, -1
                )

            tl.store(out_val_ptr + out_base + o_lane, mv.to(dtype), mask=o_valid_f)
            tl.store(
                out_idx_ptr + out_base + o_lane, final_i.to(out_idx_ty), mask=o_valid_f
            )
        tail_start = full_tle_tasks
    else:
        tail_start = 0

    for task in range(tail_start + pid, total_tasks, nprog):
        o_start = task.to(tl.int64) * outer_per_task
        o_cnt = tl.minimum(num_outer - task * outer_per_task, outer_per_task)
        in_cnt = o_cnt * in_block_elems
        out_cnt = o_cnt * out_block_elems
        o_valid = o_lane < out_cnt
        in_base = o_start * in_block_elems
        out_base = o_start * out_block_elems

        val_slab = tl.load(
            in_val_ptr + in_base + in_lane, mask=in_lane < in_cnt, other=float("-inf")
        )
        mv, win_l = _reduce_1d_taps_ub(
            val_slab,
            o_valid,
            l_base,
            base_slot,
            in_len,
            k,
            d,
            d_inner,
            K_UNROLL,
            OUT_CAP,
            CMP_FP32,
        )

        if IS_FIRST:
            final_i = win_l
        else:
            idx_slab = tl.load(
                in_idx_ptr + in_base + in_lane, mask=in_lane < in_cnt, other=-1
            )
            win_ok = o_valid & (win_l >= 0)
            win_slot = tl.where(win_ok, base_slot + (win_l - l_base) * inner, 0)
            prev_i = tl.gather(idx_slab, win_slot, axis=0).to(tl.int32)
            final_i = tl.where(win_ok & (prev_i >= 0), win_l * idx_stride + prev_i, -1)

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
    total_tasks = num_outer * out_len * inner_tiles
    lane = tl.arange(0, BLOCK)

    for task in range(pid, total_tasks, nprog):
        ol = task // inner_tiles
        it = task - ol * inner_tiles
        o_idx = ol // out_len
        l_o = ol - o_idx * out_len
        in_off = it * BLOCK + lane
        valid = in_off < inner
        o_in_base = o_idx.to(tl.int64) * in_be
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
                    take = (
                        valid & (prev_i >= 0) & ((mi < 0) | (val > mv) | (val != val))
                    )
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
                    take = (
                        valid & (prev_i >= 0) & ((mi < 0) | (val > mv) | (val != val))
                    )
                    mv = tl.where(take, val, mv)
                    mi = tl.where(take, l_in * idx_stride + prev_i, mi)

        out_off = o_idx.to(tl.int64) * out_be + l_o.to(tl.int64) * inner + in_off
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
    """General 3-D pooling fallback for extreme widths, ``in_vol >= 2^31``,
    or padded dilated windows where an intermediate 1-D slice may be empty.
    """
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    dtype = in_ptr.dtype.element_ty
    cmp_ty: tl.constexpr = tl.float32 if CMP_FP32 else dtype
    idx_ty: tl.constexpr = tl.int64 if USE_INT64_IDX else tl.int32
    w_tiles = tl.cdiv(out_w, BLOCK)
    dhw_tiles = out_d * out_h * w_tiles
    total_tasks = nc * dhw_tiles
    lane = tl.arange(0, BLOCK)

    for task in range(pid, total_tasks, nprog):
        c_idx = task // dhw_tiles
        rem0 = task - c_idx * dhw_tiles
        d_o = rem0 // (out_h * w_tiles)
        rem1 = rem0 - d_o * (out_h * w_tiles)
        h_o = rem1 // w_tiles
        wt = rem1 - h_o * w_tiles

        w_o = wt * BLOCK + lane
        valid = w_o < out_w
        c_in_base = c_idx.to(tl.int64) * in_vol

        mv = tl.full([BLOCK], float("-inf"), cmp_ty)
        mi = tl.full([BLOCK], -1, idx_ty)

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
                            take = ok & ((mi < 0) | (val > mv) | (val != val))
                            mv = tl.where(take, val, mv)
                            mi = tl.where(take, sp, mi)

        out_off = (
            c_idx.to(tl.int64) * out_vol
            + d_o.to(tl.int64) * out_hw
            + h_o.to(tl.int64) * out_w
            + w_o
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
    in_cap = _next_pow2(opt * in_be, 64)
    out_cap = _next_pow2(opt * out_be, 64)
    total_tasks = math.ceil(num_outer / opt)
    total_in = num_outer * in_be
    tle_ok = total_in >= in_cap
    if tle_ok:
        step_in = opt * in_be
        full_tle_tasks = min(num_outer // opt, (total_in - in_cap) // step_in + 1)
    else:
        full_tle_tasks = 0
    same_idx_ty = (not is_first) and (in_val.dtype == in_idx.dtype)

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
        USE_TLE_COPY=tle_ok,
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

    # Separable W->H->D TLE path applies whenever:
    # 1. Input/output W slices fit within UB capacity buckets;
    # 2. Intermediate (W, H*W) indices fit exact float16/float32 integer ranges
    #    and final spatial volume fits int32;
    # 3. No padded dilated axis can produce an empty 1-D sub-window.
    padded_dilated = (dd > 1 and pd > 0) or (dh > 1 and ph > 0) or (dw > 1 and pw > 0)
    use_separable = (
        (in_w <= _MAX_IN_CAP)
        and (out_w <= _MAX_OUT_CAP)
        and (in_hw <= _FP32_EXACT_INT_MAX)
        and (in_vol <= _I32_MAX)
        and (not padded_dilated)
    )

    dev_id = x.device.index if x.device.index is not None else 0
    num_vc = _get_num_vectorcore(dev_id)

    with torch_device_fn.device(x.device):
        if use_separable:
            w_idx_dt = torch.float16 if in_w <= _FP16_EXACT_INT_MAX else torch.float32
            h_idx_dt = torch.float16 if in_hw <= _FP16_EXACT_INT_MAX else torch.float32
            w_n = nc * in_d * in_h * out_w
            h_n = nc * in_d * out_hw
            es_v = x.element_size()
            es_wi = 2 if w_idx_dt == torch.float16 else 4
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
