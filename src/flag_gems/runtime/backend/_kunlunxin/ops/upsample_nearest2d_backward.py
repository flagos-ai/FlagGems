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

"""Kunlunxin implementation of ``upsample_nearest2d_backward``.

The XPU backend needs affine hot addresses, clamped tail tiles and bounded
inverse corrections; the generic implementation keeps the other backends'
behavior unchanged.
"""

import importlib
import logging
import warnings
from functools import lru_cache

import numpy as np
import torch
import triton
import triton.language as tl

from flag_gems.runtime import device as runtime_device
from flag_gems.runtime import torch_device_fn

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Kunlunxin fast paths
#
# On this backend the arithmetic and memory access pattern decide the speed by
# more than an order of magnitude: affine block loads/stores run at full block
# throughput, while a mask/select in the address expression (or a small vector
# width) falls back to a scalar gather.  Every kernel below therefore keeps the
# hot address expression affine in the flat lane index, runs full unmasked
# tiles followed by a separate tail tile whose addresses are clamped to a valid
# element (masked stores are not guaranteed to be honoured, so idle lanes
# recompute the first element and write its own value again), and selects the
# window structure from a cached host-side plan derived from the exact float32
# boundary map.
# ---------------------------------------------------------------------------

_KLX_DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.uint8)


_KLX_MAX_BOUND_STEPS = 4096


def _klx_simulate_bounds(input_len, output_len, scale_kernel):
    """Return (exact_bounds, left_steps, right_steps).

    ``bounds[i]`` is the first output index ``j`` whose rounded float32
    product ``fp32(j) * fp32(scale_kernel)`` reaches ``i``.  The initial
    reciprocal estimate can be off by more than two integers once the
    quotient exceeds the float32 exact-integer range (for example input width
    10 -> output width 22097681, where input 9 starts at output 19887911).
    Converge with exact fixed-point corrections and return the maximum
    correction steps needed in each direction so the kernel fallback reproduces
    this boundary statically.
    """
    i = np.arange(input_len + 1, dtype=np.int64)
    if input_len == output_len:
        return i.copy(), 0, 0
    if output_len == 2 * input_len:
        return 2 * i, 0, 0
    if scale_kernel == 0:
        return np.where(i == 0, 0, output_len).astype(np.int64), 0, 0
    f = i.astype(np.float32)
    s = np.float32(scale_kernel)
    initial = np.minimum(np.ceil(f / s), output_len).astype(np.int64)
    b = initial.copy()
    for _ in range(_KLX_MAX_BOUND_STEPS):
        left = (b > 0) & ((b - 1).astype(np.float32) * s >= f)
        right = (b < output_len) & (b.astype(np.float32) * s < f)
        if not left.any() and not right.any():
            break
        b = b - left.astype(np.int64) + right.astype(np.int64)
    else:
        raise RuntimeError(
            "upsample_nearest2d_backward boundary simulation did not converge"
        )
    left_steps = int(np.max(np.maximum(initial - b, 0)))
    right_steps = int(np.max(np.maximum(b - initial, 0)))
    b[input_len] = output_len
    return b, left_steps, right_steps


@lru_cache(maxsize=4096)
def _klx_axis_plan(input_len, output_len, scale_arg):
    """Return (formula, min_span, max_span, uniform_k, scale_arg,
    scale_kernel, left_steps, right_steps).

    formula: 0 identity, 1 exact 2x, 2 ceil(i*out/in), 3
    ceil(fp32(i)*fp32(scale_arg)) capped at out, 4 exact float32 inversion.
    For formula 4 the correction step counts come from the converged host
    simulation; they are at most two inside the proven small range and grow
    as needed for extreme axes where a two-step bound is insufficient.
    """
    if input_len == output_len:
        return (0, 1, 1, 1, scale_arg, 0.0, 0, 0)
    if output_len == 2 * input_len:
        return (1, 2, 2, 2, scale_arg, 0.0, 0, 0)
    scale_kernel = (
        1.0 / scale_arg
        if scale_arg is not None
        else float(input_len) / float(output_len)
    )
    b, left_steps, right_steps = _klx_simulate_bounds(
        input_len, output_len, scale_kernel
    )
    i = np.arange(input_len + 1, dtype=np.int64)
    if scale_arg is None:
        cand = (i * output_len + input_len - 1) // input_len
        formula = 2 if np.array_equal(b, cand) else 4
    else:
        cand = np.minimum(
            np.ceil(i.astype(np.float32) * np.float32(scale_arg)), output_len
        ).astype(np.int64)
        cand[input_len] = output_len
        formula = 3 if np.array_equal(b, cand) else 4
    if formula == 2 and max(input_len, output_len) > (1 << 14):
        # Keep the integer product inside int32; the exact float path is safer
        # for extreme shapes and is not performance relevant here.
        formula = 4
    d = np.diff(b)
    if d.size:
        mn = int(d.min())
        mx = int(d.max())
    else:
        mn = mx = 0
    if mn < 0:
        formula = 4
    uniform = mn if (mn == mx and mn >= 1) else 0
    if formula != 4:
        left_steps = right_steps = 0
    return (
        formula,
        mn,
        mx,
        uniform,
        scale_arg,
        scale_kernel,
        left_steps,
        right_steps,
    )


def _klx_order_factor(shape, strides):
    """Detect a dense (possibly factor-strided) storage order.

    Returns (order, factor) where ``order`` lists the dimensions with size > 1
    from innermost (smallest stride) to outermost, and the offset of every
    element is ``factor * dense_index_in_that_order``.  Returns None when the
    layout is not dense or uses negative strides.
    """
    dims = [d for d in range(4) if shape[d] > 1]
    if not dims:
        return ((), 1)
    order = sorted(dims, key=lambda d: strides[d])
    factor = strides[order[0]]
    if factor <= 0:
        return None
    p = 1
    for d in order:
        if strides[d] != factor * p:
            return None
        p *= int(shape[d])
    return (tuple(order), int(factor))


def _klx_match_order(order, shape):
    """Return 'nchw', 'nhwc' or None for the dense order of a 4-D tensor."""
    dims = tuple(d for d in range(4) if shape[d] > 1)
    if order == tuple(sorted(dims, reverse=True)):
        return "nchw"
    if order == (1, 3, 2, 0) and len(dims) == 4:
        return "nhwc"
    return None


@triton.jit
def _klx_copy_kernel(
    SRC,
    DST,
    TOTAL: tl.constexpr,
    SRC_STEP: tl.constexpr,
    DST_STEP: tl.constexpr,
    BLOCK: tl.constexpr,
    FULL: tl.constexpr,
    START: tl.constexpr,
):
    off = START + tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    if FULL:
        tl.store(DST + off * DST_STEP, tl.load(SRC + off * SRC_STEP))
    else:
        valid = off < TOTAL
        safe = tl.where(valid, off, 0)
        tl.store(
            DST + safe * DST_STEP,
            tl.load(SRC + safe * SRC_STEP),
            mask=valid,
        )


@triton.jit
def _klx_block_sum_kernel(
    GO,
    GI,
    TOTAL_IN: tl.constexpr,
    C: tl.constexpr,
    IH: tl.constexpr,
    IW: tl.constexpr,
    OH: tl.constexpr,
    OW: tl.constexpr,
    KH: tl.constexpr,
    KW: tl.constexpr,
    GO_N: tl.constexpr,
    GO_C: tl.constexpr,
    GO_H: tl.constexpr,
    GO_W: tl.constexpr,
    GI_N: tl.constexpr,
    GI_C: tl.constexpr,
    GI_H: tl.constexpr,
    GI_W: tl.constexpr,
    GI_FLAT: tl.constexpr,
    GI_STEP: tl.constexpr,
    NHWC_DECODE: tl.constexpr,
    BLOCK: tl.constexpr,
    FULL: tl.constexpr,
    START: tl.constexpr,
):
    idx = START + tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    if FULL:
        in_idx = idx
    else:
        valid = idx < TOTAL_IN
        in_idx = tl.where(valid, idx, 0)
    if NHWC_DECODE:
        c = in_idx % C
        tmp = in_idx // C
        iw = tmp % IW
        tmp = tmp // IW
        ih = tmp % IH
        n = tmp // IH
    else:
        iw = in_idx % IW
        tmp = in_idx // IW
        ih = tmp % IH
        tmp = tmp // IH
        c = tmp % C
        n = tmp // C
    go_base = n * GO_N + c * GO_C + (ih * KH) * GO_H + (iw * KW) * GO_W
    if GI_FLAT:
        gi_off = in_idx * GI_STEP
    else:
        gi_off = n * GI_N + c * GI_C + ih * GI_H + iw * GI_W
    if GI.dtype.element_ty == tl.uint8:
        acc = tl.zeros((BLOCK,), dtype=tl.int32)
    else:
        acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for dy in tl.static_range(KH):
        for dx in tl.static_range(KW):
            value = tl.load(GO + go_base + dy * GO_H + dx * GO_W)
            acc += value.to(acc.dtype)
    if FULL:
        tl.store(GI + gi_off, acc.to(GI.dtype.element_ty))
    else:
        tl.store(GI + gi_off, acc.to(GI.dtype.element_ty), mask=valid)


@triton.jit
def _klx_exact_bound(
    index,
    INPUT: tl.constexpr,
    OUTPUT: tl.constexpr,
    SCALE: tl.constexpr,
    LEFT_STEPS: tl.constexpr,
    RIGHT_STEPS: tl.constexpr,
):
    if INPUT == OUTPUT:
        return index.to(index.dtype)
    elif OUTPUT == 2 * INPUT:
        return (index * 2).to(index.dtype)
    elif SCALE == 0:
        return tl.where(index == 0, 0, OUTPUT).to(index.dtype)
    bound = tl.minimum(tl.ceil(tl.div_rn(index.to(tl.float32), SCALE)), OUTPUT).to(
        index.dtype
    )
    if LEFT_STEPS > 0:
        for _ in tl.static_range(LEFT_STEPS):
            left = (bound > 0) & (
                (bound - 1).to(tl.float32) * SCALE >= index.to(tl.float32)
            )
            bound -= left.to(index.dtype)
    if RIGHT_STEPS > 0:
        for _ in tl.static_range(RIGHT_STEPS):
            right = (bound < OUTPUT) & (
                bound.to(tl.float32) * SCALE < index.to(tl.float32)
            )
            bound += right.to(index.dtype)
    # Forward clamps every remaining output pixel to the last input pixel.
    return tl.where(index == INPUT, OUTPUT, bound)


@triton.jit
def _klx_axis_bound(
    i,
    INPUT: tl.constexpr,
    OUTPUT: tl.constexpr,
    FORM: tl.constexpr,
    SCALE: tl.constexpr,
    SCALE_ARG: tl.constexpr,
    LEFT_STEPS: tl.constexpr,
    RIGHT_STEPS: tl.constexpr,
):
    if FORM == 0:
        return i.to(tl.int32)
    elif FORM == 1:
        return (i * 2).to(tl.int32)
    elif FORM == 2:
        return ((i * OUTPUT + INPUT - 1) // INPUT).to(tl.int32)
    elif FORM == 3:
        b = tl.minimum(tl.ceil(i.to(tl.float32) * SCALE_ARG), OUTPUT).to(tl.int32)
        return tl.where(i == INPUT, OUTPUT, b)
    else:
        return _klx_exact_bound(i, INPUT, OUTPUT, SCALE, LEFT_STEPS, RIGHT_STEPS)


@triton.jit
def _klx_general_kernel(
    GO,
    GI,
    TOTAL_IN: tl.constexpr,
    C: tl.constexpr,
    IH: tl.constexpr,
    IW: tl.constexpr,
    OH: tl.constexpr,
    OW: tl.constexpr,
    GO_N: tl.constexpr,
    GO_C: tl.constexpr,
    GO_H: tl.constexpr,
    GO_W: tl.constexpr,
    GI_N: tl.constexpr,
    GI_C: tl.constexpr,
    GI_H: tl.constexpr,
    GI_W: tl.constexpr,
    FORM_H: tl.constexpr,
    FORM_W: tl.constexpr,
    SCALE_H: tl.constexpr,
    SCALE_W: tl.constexpr,
    SCALE_ARG_H: tl.constexpr,
    SCALE_ARG_W: tl.constexpr,
    H_LEFT: tl.constexpr,
    H_RIGHT: tl.constexpr,
    W_LEFT: tl.constexpr,
    W_RIGHT: tl.constexpr,
    HMAX: tl.constexpr,
    WMAX: tl.constexpr,
    GI_FLAT: tl.constexpr,
    GI_STEP: tl.constexpr,
    NHWC_DECODE: tl.constexpr,
    STATIC: tl.constexpr,
    BLOCK: tl.constexpr,
    FULL: tl.constexpr,
    START: tl.constexpr,
):
    idx = START + tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    if FULL:
        in_idx = idx
    else:
        valid = idx < TOTAL_IN
        in_idx = tl.where(valid, idx, 0)
    if NHWC_DECODE:
        c = in_idx % C
        tmp = in_idx // C
        iw = tmp % IW
        tmp = tmp // IW
        ih = tmp % IH
        n = tmp // IH
    else:
        iw = in_idx % IW
        tmp = in_idx // IW
        ih = tmp % IH
        tmp = tmp // IH
        c = tmp % C
        n = tmp // C
    h0 = _klx_axis_bound(ih, IH, OH, FORM_H, SCALE_H, SCALE_ARG_H, H_LEFT, H_RIGHT)
    h1 = _klx_axis_bound(ih + 1, IH, OH, FORM_H, SCALE_H, SCALE_ARG_H, H_LEFT, H_RIGHT)
    w0 = _klx_axis_bound(iw, IW, OW, FORM_W, SCALE_W, SCALE_ARG_W, W_LEFT, W_RIGHT)
    w1 = _klx_axis_bound(iw + 1, IW, OW, FORM_W, SCALE_W, SCALE_ARG_W, W_LEFT, W_RIGHT)
    if GI_FLAT:
        gi_off = in_idx * GI_STEP
    else:
        gi_off = n * GI_N + c * GI_C + ih * GI_H + iw * GI_W
    if GI.dtype.element_ty == tl.uint8:
        acc = tl.zeros((BLOCK,), dtype=tl.int32)
    else:
        acc = tl.zeros((BLOCK,), dtype=tl.float32)
    base = n * GO_N + c * GO_C
    if STATIC:
        for dy in tl.static_range(HMAX):
            oy_raw = h0 + dy
            oy = oy_raw % OH
            hok = oy_raw < h1
            row = base + oy * GO_H
            for dx in tl.static_range(WMAX):
                ox_raw = w0 + dx
                ox = ox_raw % OW
                if FULL:
                    ok = hok & (ox_raw < w1)
                else:
                    ok = valid & hok & (ox_raw < w1)
                value = tl.load(GO + row + ox * GO_W)
                acc += tl.where(ok, value, 0).to(acc.dtype)
    else:
        if FULL:
            h_count = tl.max(h1 - h0, 0)
            w_count = tl.max(w1 - w0, 0)
        else:
            h_count = tl.max(tl.where(valid, h1 - h0, 0), 0)
            w_count = tl.max(tl.where(valid, w1 - w0, 0), 0)
        for dy in range(h_count):
            oy_raw = h0 + dy
            oy = oy_raw % OH
            hok = oy_raw < h1
            row = base + oy * GO_H
            for dx in range(w_count):
                ox_raw = w0 + dx
                ox = ox_raw % OW
                if FULL:
                    ok = hok & (ox_raw < w1)
                else:
                    ok = valid & hok & (ox_raw < w1)
                value = tl.load(GO + row + ox * GO_W)
                acc += tl.where(ok, value, 0).to(acc.dtype)
    if FULL:
        tl.store(GI + gi_off, acc.to(GI.dtype.element_ty))
    else:
        tl.store(GI + gi_off, acc.to(GI.dtype.element_ty), mask=valid)


@triton.jit
def _klx_zero_kernel(
    DST,
    TOTAL: tl.constexpr,
    BLOCK: tl.constexpr,
    FULL: tl.constexpr,
    START: tl.constexpr,
):
    off = START + tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    if FULL:
        tl.store(DST + off, tl.zeros((BLOCK,), DST.dtype.element_ty))
    else:
        valid = off < TOTAL
        safe = tl.where(valid, off, 0)
        tl.store(
            DST + safe,
            tl.zeros((BLOCK,), DST.dtype.element_ty),
            mask=valid,
        )


@triton.jit
def _klx_scatter_kernel(
    GO,
    GI,
    TOTAL_OUT: tl.constexpr,
    C: tl.constexpr,
    IH: tl.constexpr,
    IW: tl.constexpr,
    OH: tl.constexpr,
    OW: tl.constexpr,
    GI_N: tl.constexpr,
    GI_C: tl.constexpr,
    GI_H: tl.constexpr,
    GI_W: tl.constexpr,
    BLOCK: tl.constexpr,
    FULL: tl.constexpr,
    START: tl.constexpr,
):
    o = START + tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    if FULL:
        idx = o
    else:
        valid = o < TOTAL_OUT
        idx = tl.where(valid, o, 0)
    ox = idx % OW
    tmp = idx // OW
    oy = tmp % OH
    tmp = tmp // OH
    c = tmp % C
    n = tmp // C
    ih = (oy * IH) // OH
    iw = (ox * IW) // OW
    dst = n * GI_N + c * GI_C + ih * GI_H + iw * GI_W
    value = tl.load(GO + idx)
    if FULL:
        tl.store(GI + dst, value)
    else:
        tl.store(GI + dst, value, mask=valid)


@triton.jit
def _klx_reduce_plane_kernel(
    GO,
    GI,
    C: tl.constexpr,
    PLANE_N: tl.constexpr,
    GO_N: tl.constexpr,
    GO_C: tl.constexpr,
    GI_N: tl.constexpr,
    GI_C: tl.constexpr,
    BLOCK: tl.constexpr,
    CHUNKS: tl.constexpr,
):
    pid = tl.program_id(0)
    n = pid // C
    c = pid - n * C
    base = n * GO_N + c * GO_C
    if GI.dtype.element_ty == tl.uint8:
        acc = tl.zeros((), dtype=tl.int32)
    else:
        acc = tl.zeros((), dtype=tl.float32)
    lanes = tl.arange(0, BLOCK)
    for k in tl.static_range(CHUNKS):
        offs = k * BLOCK + lanes
        if CHUNKS == 1 and PLANE_N == BLOCK:
            value = tl.load(GO + base + offs)
        else:
            valid = offs < PLANE_N
            safe = tl.where(valid, offs, 0)
            value = tl.where(valid, tl.load(GO + base + safe), 0)
        acc += tl.sum(value.to(acc.dtype), 0)
    tl.store(GI + n * GI_N + c * GI_C, acc.to(GI.dtype.element_ty))


def _klx_pick_block(dtype, work=1, cap=4096):
    esize = max(4, dtype.itemsize)
    raw = 65536 // (esize * max(1, work))
    block = 1
    while block < raw and block < cap:
        block <<= 1
    block = max(64, min(block, cap))
    if dtype == torch.bfloat16 and block == 1024:
        block = 512 if cap < 2048 else 2048
    return block


def _klx_tail_block(total, base_block, dtype):
    if total <= 0:
        return base_block
    block = min(base_block, max(32, triton.next_power_of_2(total)))
    if block < 64:
        block = 64
    if dtype == torch.bfloat16 and block == 1024:
        block = 512
    return block


def _klx_launch_tiled(kernel, grid_total, dtype, block, consts, full_prefix):
    """Run full unmasked programs followed by one clamped tail program."""
    fast = (grid_total // block) * block
    if fast > 0:
        kernel[(fast // block,)](**{**consts, "BLOCK": block, "FULL": True, "START": 0})
    if fast < grid_total:
        rem = grid_total - fast
        tb = _klx_tail_block(rem, block, dtype)
        kernel[(triton.cdiv(rem, tb),)](
            **{**consts, "BLOCK": tb, "FULL": False, "START": fast}
        )


def _klx_try_wide_pair(src, dst, total, dtype):
    elem = src.element_size()
    for wide, block in ((torch.int64, 16384), (torch.int32, 8192)):
        wb = wide.itemsize
        if wb < elem or (total * elem) % wb != 0:
            continue
        if src.data_ptr() % wb != 0 or dst.data_ptr() % wb != 0:
            continue
        try:
            s = src.detach().reshape(-1).view(wide)
            d = dst.detach().reshape(-1).view(wide)
        except (RuntimeError, ValueError):
            continue
        return s, d, wide, block
    return None


def _klx_dispatch_identity(grad_output, grad_input, n, c, ih, iw, dtype):
    shape = (n, c, ih, iw)
    total = n * c * ih * iw
    go_of = _klx_order_factor(shape, grad_output.stride())
    gi_of = _klx_order_factor(shape, grad_input.stride())
    if go_of is not None and gi_of is not None and go_of[0] == gi_of[0]:
        fgo, fgi = go_of[1], gi_of[1]
        if (
            fgo == 1
            and fgi == 1
            and grad_output.is_contiguous()
            and grad_input.is_contiguous()
        ):
            wide = _klx_try_wide_pair(grad_output, grad_input, total, dtype)
            if wide is not None:
                src, dst, wide_dtype, block = wide
                count = src.numel()
                consts = {
                    "SRC": src,
                    "DST": dst,
                    "TOTAL": count,
                    "SRC_STEP": 1,
                    "DST_STEP": 1,
                }
                _klx_launch_tiled(
                    _klx_copy_kernel, count, wide_dtype, block, consts, None
                )
                return True
        if dtype == torch.uint8:
            # A full-width vectorized byte load with a stepped address crashes
            # ConvertTritonXPUToLLVM on this backend; the coordinate block
            # kernel is the same copy with 1x1 windows and lowers safely.
            return _klx_dispatch_block(
                grad_output, grad_input, n, c, ih, iw, ih, iw, 1, 1, dtype
            )
        block = _klx_pick_block(dtype, 1, 8192 if fgo == fgi == 1 else 4096)
        consts = {
            "SRC": grad_output,
            "DST": grad_input,
            "TOTAL": total,
            "SRC_STEP": fgo,
            "DST_STEP": fgi,
        }
        _klx_launch_tiled(_klx_copy_kernel, total, dtype, block, consts, None)
        return True
    # Different dense orders (for example NCHW grad_output with a transposed
    # grad_input) cannot use the flat copy; the coordinate block kernel handles
    # arbitrary strides with 1x1 windows.
    return _klx_dispatch_block(
        grad_output, grad_input, n, c, ih, iw, ih, iw, 1, 1, dtype
    )


def _klx_dispatch_block(grad_output, grad_input, n, c, ih, iw, oh, ow, kh, kw, dtype):
    shape = (n, c, ih, iw)
    total_in = n * c * ih * iw
    gi_of = _klx_order_factor(shape, grad_input.stride())
    go_of = _klx_order_factor((n, c, oh, ow), grad_output.stride())
    nhwc_decode = False
    gi_flat = False
    gi_step = 1
    if gi_of is not None:
        mode = _klx_match_order(gi_of[0], shape)
        if mode is not None:
            nhwc_decode = mode == "nhwc"
            gi_flat = True
            gi_step = gi_of[1]
    if not gi_flat:
        if go_of is not None:
            mode = _klx_match_order(go_of[0], (n, c, oh, ow))
            if mode is not None:
                nhwc_decode = mode == "nhwc"
    cap = 2048 if nhwc_decode else 4096
    if dtype == torch.uint8 and (
        grad_output.stride(3) != 1 or grad_input.stride(3) != 1
    ):
        # Full-width vectorized byte loads/stores with a stepped address crash
        # ConvertTritonXPUToLLVM above 2048 lanes.
        cap = 2048
    block = _klx_pick_block(dtype, kh * kw, cap)
    consts = {
        "GO": grad_output,
        "GI": grad_input,
        "TOTAL_IN": total_in,
        "C": c,
        "IH": ih,
        "IW": iw,
        "OH": oh,
        "OW": ow,
        "KH": kh,
        "KW": kw,
        "GO_N": grad_output.stride(0),
        "GO_C": grad_output.stride(1),
        "GO_H": grad_output.stride(2),
        "GO_W": grad_output.stride(3),
        "GI_N": grad_input.stride(0),
        "GI_C": grad_input.stride(1),
        "GI_H": grad_input.stride(2),
        "GI_W": grad_input.stride(3),
        "GI_FLAT": gi_flat,
        "GI_STEP": gi_step,
        "NHWC_DECODE": nhwc_decode,
    }
    _klx_launch_tiled(_klx_block_sum_kernel, total_in, dtype, block, consts, None)
    return True


def _klx_dispatch_general(
    grad_output, grad_input, n, c, ih, iw, oh, ow, plan_h, plan_w, dtype
):
    shape = (n, c, ih, iw)
    total_in = n * c * ih * iw
    form_h, mn_h, mx_h, unif_h, sarg_h, skern_h, h_left, h_right = plan_h
    form_w, mn_w, mx_w, unif_w, sarg_w, skern_w, w_left, w_right = plan_w
    # Zero-fill + scatter is exact and fast when every input owns at most one
    # output pixel and the inverse map is the integer ratio formula.
    if (
        mn_h == 0
        and mx_h <= 1
        and mn_w == 0
        and mx_w <= 1
        and form_h == 2
        and form_w == 2
        and grad_output.is_contiguous()
        and grad_input.is_contiguous()
        and max(ih, iw, oh, ow) <= (1 << 13)
    ):
        total_out = n * c * oh * ow
        gi_block = _klx_pick_block(dtype, 1, 4096)
        consts = {"DST": grad_input, "TOTAL": total_in}
        _klx_launch_tiled(_klx_zero_kernel, total_in, dtype, gi_block, consts, None)
        sc_block = _klx_pick_block(dtype, 1, 2048)
        consts = {
            "GO": grad_output,
            "GI": grad_input,
            "TOTAL_OUT": total_out,
            "C": c,
            "IH": ih,
            "IW": iw,
            "OH": oh,
            "OW": ow,
            "GI_N": grad_input.stride(0),
            "GI_C": grad_input.stride(1),
            "GI_H": grad_input.stride(2),
            "GI_W": grad_input.stride(3),
        }
        _klx_launch_tiled(_klx_scatter_kernel, total_out, dtype, sc_block, consts, None)
        return True
    gi_of = _klx_order_factor(shape, grad_input.stride())
    nhwc_decode = False
    gi_flat = False
    gi_step = 1
    if gi_of is not None:
        mode = _klx_match_order(gi_of[0], shape)
        if mode is not None:
            nhwc_decode = mode == "nhwc"
            gi_flat = True
            gi_step = gi_of[1]
    if not gi_flat:
        go_of = _klx_order_factor((n, c, oh, ow), grad_output.stride())
        if go_of is not None:
            mode = _klx_match_order(go_of[0], shape)
            if mode is not None:
                nhwc_decode = mode == "nhwc"
    static = (mx_h * mx_w) <= 16
    work = mx_h * mx_w if static else 4
    block = _klx_pick_block(dtype, work, 2048)
    consts = {
        "GO": grad_output,
        "GI": grad_input,
        "TOTAL_IN": total_in,
        "C": c,
        "IH": ih,
        "IW": iw,
        "OH": oh,
        "OW": ow,
        "GO_N": grad_output.stride(0),
        "GO_C": grad_output.stride(1),
        "GO_H": grad_output.stride(2),
        "GO_W": grad_output.stride(3),
        "GI_N": grad_input.stride(0),
        "GI_C": grad_input.stride(1),
        "GI_H": grad_input.stride(2),
        "GI_W": grad_input.stride(3),
        "FORM_H": form_h,
        "FORM_W": form_w,
        "SCALE_H": skern_h,
        "SCALE_W": skern_w,
        "SCALE_ARG_H": 0.0 if sarg_h is None else sarg_h,
        "SCALE_ARG_W": 0.0 if sarg_w is None else sarg_w,
        "H_LEFT": h_left,
        "H_RIGHT": h_right,
        "W_LEFT": w_left,
        "W_RIGHT": w_right,
        "HMAX": max(mx_h, 1),
        "WMAX": max(mx_w, 1),
        "GI_FLAT": gi_flat,
        "GI_STEP": gi_step,
        "NHWC_DECODE": nhwc_decode,
        "STATIC": static,
    }
    _klx_launch_tiled(_klx_general_kernel, total_in, dtype, block, consts, None)
    return True


def _klx_dispatch_reduce_plane(grad_output, grad_input, n, c, ih, iw, oh, ow, dtype):
    if ih != 1 or iw != 1:
        return False
    if not (grad_output.is_contiguous() and grad_input.is_contiguous()):
        return False
    plane_n = oh * ow
    if plane_n > 8192:
        return False
    block = max(64, triton.next_power_of_2(plane_n))
    if dtype == torch.bfloat16 and block == 1024:
        block = 512
    chunks = triton.cdiv(plane_n, block)
    if chunks > 8:
        return False
    consts = {
        "GO": grad_output,
        "GI": grad_input,
        "C": c,
        "PLANE_N": plane_n,
        "GO_N": grad_output.stride(0),
        "GO_C": grad_output.stride(1),
        "GI_N": grad_input.stride(0),
        "GI_C": grad_input.stride(1),
        "BLOCK": block,
        "CHUNKS": chunks,
    }
    _klx_reduce_plane_kernel[(n * c,)](
        **consts,
        num_warps=1,
        buffer_size_limit=2048,
    )
    return True


def _klx_upsample_nearest2d_backward(
    grad_output,
    grad_input,
    n,
    c,
    ih,
    iw,
    oh,
    ow,
    scales_h,
    scales_w,
):
    dtype = grad_output.dtype
    if dtype not in _KLX_DTYPES:
        return False
    if n <= 0 or c <= 0:
        return False
    plan_h = _klx_axis_plan(ih, oh, scales_h)
    plan_w = _klx_axis_plan(iw, ow, scales_w)
    form_h, mn_h, mx_h, unif_h, _, _, _, _ = plan_h
    form_w, mn_w, mx_w, unif_w, _, _, _, _ = plan_w
    with torch_device_fn.device(grad_output.device):
        if form_h == 0 and form_w == 0:
            return _klx_dispatch_identity(grad_output, grad_input, n, c, ih, iw, dtype)
        if _klx_dispatch_reduce_plane(
            grad_output, grad_input, n, c, ih, iw, oh, ow, dtype
        ):
            return True
        if unif_h >= 1 and unif_w >= 1 and unif_h * unif_w <= 16:
            if _klx_dispatch_block(
                grad_output,
                grad_input,
                n,
                c,
                ih,
                iw,
                oh,
                ow,
                unif_h,
                unif_w,
                dtype,
            ):
                return True
        if _klx_dispatch_general(
            grad_output,
            grad_input,
            n,
            c,
            ih,
            iw,
            oh,
            ow,
            plan_h,
            plan_w,
            dtype,
        ):
            return True
    return False


def _upsample_nearest2d_backward(
    grad_output, output_size, input_size, scales_h, scales_w, grad_input
):
    if len(output_size) != 2 or len(input_size) != 4:
        raise RuntimeError("output_size must have length 2 and input_size length 4")
    n, c, ih, iw = input_size
    oh, ow = output_size
    if min(ih, iw, oh, ow) <= 0 or n < 0 or c < 0:
        raise RuntimeError("Input and output spatial sizes must be greater than 0")
    if grad_output.ndim != 4:
        raise RuntimeError("Expected grad_output to be a tensor of dimension 4")
    if tuple(grad_output.shape) != (n, c, oh, ow):
        raise RuntimeError("Expected grad_output to have the same shape as output")
    for scale in (scales_h, scales_w):
        if scale is not None and not scale > 0:
            raise RuntimeError("Explicit scales must be greater than 0")
    if grad_output.dtype not in (
        torch.float16,
        torch.bfloat16,
        torch.float32,
        torch.float64,
        torch.uint8,
    ):
        raise RuntimeError("upsample_nearest2d_backward received an unsupported dtype")
    if grad_output.device.type != runtime_device.name:
        raise RuntimeError("grad_output must be on the active accelerator backend")
    if grad_input is None:
        if grad_output.is_contiguous(memory_format=torch.channels_last):
            # Explicit strides also work on backends whose tensor factories
            # reject the channels_last memory_format keyword.
            grad_input = torch.empty_strided(
                input_size,
                (c * ih * iw, 1, c * iw, c),
                dtype=grad_output.dtype,
                device=grad_output.device,
            )
        else:
            grad_input = torch.empty(
                input_size, dtype=grad_output.dtype, device=grad_output.device
            )
    else:
        if grad_input.dtype != grad_output.dtype:
            raise RuntimeError(
                f"Expected out tensor to have dtype {grad_output.dtype}, "
                f"but got {grad_input.dtype} instead"
            )
        if grad_input.device != grad_output.device:
            raise RuntimeError(
                f"Expected out tensor to have device {grad_output.device}, "
                f"but got {grad_input.device} instead"
            )
        if tuple(grad_input.shape) != tuple(input_size):
            if grad_input.numel():
                warnings.warn(
                    "An output with one or more elements was resized since it "
                    "had a different shape from the required output shape.",
                    UserWarning,
                    stacklevel=3,
                )
            grad_input.resize_(input_size)
    total = n * c * ih * iw
    if total == 0:
        return grad_input
    int64_index = any(
        sum((size - 1) * stride for size, stride in zip(t.shape, t.stride()))
        > torch.iinfo(torch.int32).max
        for t in (grad_output, grad_input)
    )
    if not int64_index and _klx_upsample_nearest2d_backward(
        grad_output, grad_input, n, c, ih, iw, oh, ow, scales_h, scales_w
    ):
        return grad_input
    # Unsupported dtypes or 64-bit index spans keep the generic implementation.
    generic = importlib.import_module("flag_gems.ops.upsample_nearest2d_backward")
    return generic._upsample_nearest2d_backward(
        grad_output, output_size, input_size, scales_h, scales_w, grad_input
    )


def upsample_nearest2d_backward(
    grad_output, output_size, input_size, scales_h=None, scales_w=None
):
    logger.debug("GEMS_KUNLUNXIN UPSAMPLE_NEAREST2D_BACKWARD")
    return _upsample_nearest2d_backward(
        grad_output, output_size, input_size, scales_h, scales_w, None
    )


def upsample_nearest2d_backward_grad_input(
    grad_output,
    output_size,
    input_size,
    scales_h=None,
    scales_w=None,
    *,
    grad_input,
):
    logger.debug("GEMS_KUNLUNXIN UPSAMPLE_NEAREST2D_BACKWARD.GRAD_INPUT")
    return _upsample_nearest2d_backward(
        grad_output, output_size, input_size, scales_h, scales_w, grad_input
    )
