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
import struct
import warnings
from functools import lru_cache

import numpy as np
import torch
import triton
import triton.language as tl

from flag_gems.runtime import device as runtime_device
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)

# These native backends use ceil intervals. CPU instead transposes its legacy
# forward floor map, which differs when explicit scales disagree with size.
_CEIL_BACKWARD = runtime_device.vendor_name in (
    "nvidia",
    "ascend",
    "mthreads",
    "hygon",
    "iluvatar",
    "thead",
    "metax",
)

# The XPU MLIR unroll pass miscompiles the dynamic while-loop inverse used by
# the floor path.  Kunlunxin corrects a fixed number of steps instead; the
# inverse is evaluated in float32, so it is at most two integers away from the
# first output index whose rounded product reaches the source coordinate.
_BOUNDED_INVERSE = runtime_device.vendor_name == "kunlunxin"


# Cache the installed CANN version once. Direct aclnn calls in 8.5.0 ignore
# explicit scales; 9.0.0 honors them. This is independent of torch-npu version.
_ASCEND_SIZE_ONLY = False
if runtime_device.vendor_name == "ascend":
    from torch_npu.npu.utils import get_cann_version

    _ASCEND_SIZE_ONLY = get_cann_version() == "8.5.0"


@lru_cache(maxsize=256)
def _ceil_span_bound(scale, input_length, output_length):
    scale = struct.unpack("f", struct.pack("f", scale))[0]
    maximum = min(input_length * scale, output_length)
    if scale.is_integer() and maximum <= 2**24:
        return min(int(scale), output_length)
    # Input coordinates below 2^20 are exactly representable in FP32. The
    # difference of the two rounded products adds at most one product ULP.
    product_ulp = math.ldexp(1.0, math.frexp(maximum)[1] - 24)
    return min(math.ceil(scale + product_ulp), output_length)


@lru_cache(maxsize=16)
def _ascend_vector_cores(device_index):
    properties = triton.runtime.driver.active.utils.get_device_properties(device_index)
    return properties["num_vectorcore"]


@libentry()
@triton.jit
def _nearest2d_backward_ascend_copy(GO, GI, TOTAL: tl.constexpr, BLOCK: tl.constexpr):
    tiles: tl.constexpr = triton.cdiv(TOTAL, BLOCK)
    count = tl.cdiv(tiles, tl.num_programs(0))
    first = tl.program_id(0) * count
    for tile in range(first, tl.minimum(first + count, tiles)):
        index = tile * BLOCK + tl.arange(0, BLOCK)
        mask = index.to(tl.float32) < TOTAL
        value = tl.load(GO + index, mask, other=0)
        tl.store(GI + index, value, mask)


@libentry()
@triton.jit
def _nearest2d_backward_ascend_rows(
    GO,
    GI,
    PLANES: tl.constexpr,
    IH: tl.constexpr,
    IW: tl.constexpr,
    OH: tl.constexpr,
    OW: tl.constexpr,
    SCALE_H: tl.constexpr,
    SCALE_W: tl.constexpr,
    H_STEPS: tl.constexpr,
    W_STEPS: tl.constexpr,
    ROWS: tl.constexpr,
    BLOCK: tl.constexpr,
    PATCH: tl.constexpr,
):
    # Load a contiguous group of output rows once, then gather the short
    # inverse windows in local memory. Each core owns consecutive row tiles.
    tiles: tl.constexpr = triton.cdiv(IH, ROWS)
    tasks: tl.constexpr = PLANES * tiles
    count = tl.cdiv(tasks, tl.num_programs(0))
    first = tl.program_id(0) * count
    index = tl.arange(0, BLOCK)
    index_f = index.to(tl.float32)
    row = tl.floor(tl.div_rn(index_f, IW))
    column = index_f - row * IW
    patch_index = tl.arange(0, PATCH)
    for task in range(first, tl.minimum(first + count, tasks)):
        plane = task // tiles
        first_row = (task - plane * tiles) * ROWS
        ih = first_row + row
        # An affine prefix lets the compiler shorten the physical store.
        # A row-coordinate mask instead reads and rewrites neighboring tiles.
        valid = index < tl.minimum(ROWS, IH - first_row) * IW
        h0 = tl.minimum(tl.ceil(ih * SCALE_H), OH)
        h1 = tl.minimum(tl.ceil((ih.to(tl.int32) + 1).to(tl.float32) * SCALE_H), OH)
        w0 = tl.minimum(tl.ceil(column * SCALE_W), OW)
        w1 = tl.minimum(tl.ceil((column.to(tl.int32) + 1).to(tl.float32) * SCALE_W), OW)
        patch_row = tl.minimum(tl.ceil(first_row.to(tl.float32) * SCALE_H), OH)
        if PATCH == 1:
            values = tl.load(GO + plane * OH * OW).to(tl.float32)
        else:
            values = tl.load(
                GO + plane * OH * OW + patch_row.to(tl.int32) * OW + patch_index,
                patch_index < (OH - patch_row.to(tl.int32)) * OW,
                other=0,
            ).to(tl.float32)
        acc = tl.full((BLOCK,), 0, tl.float32)
        for dy in tl.static_range(H_STEPS):
            for dx in tl.static_range(W_STEPS):
                oy = h0 + dy
                ox = w0 + dx
                local = ((oy - patch_row) * OW + ox).to(tl.int32)
                local = tl.minimum(tl.maximum(local, 0), PATCH - 1)
                if PATCH == 1:
                    value = values
                else:
                    value = tl.gather(values, local, 0)
                acc += tl.where(valid & (oy < h1) & (ox < w1), value, 0.0)
        tl.store(GI + plane * IH * IW + first_row * IW + index, acc, valid)


@libentry()
@triton.jit
def _nearest2d_backward_ascend_reduce(
    GO,
    GI,
    PLANES: tl.constexpr,
    OH: tl.constexpr,
    OW: tl.constexpr,
    SCALE_H: tl.constexpr,
    SCALE_W: tl.constexpr,
    BLOCK: tl.constexpr,
):
    count = tl.cdiv(PLANES, tl.num_programs(0))
    first = tl.program_id(0) * count
    index = tl.arange(0, BLOCK)
    index_f = index.to(tl.float32)
    row = tl.floor(tl.div_rn(index_f, OW))
    column = index_f - row * OW
    mask = (row < tl.ceil(SCALE_H)) & (column < tl.ceil(SCALE_W)) & (index_f < OH * OW)
    for plane in range(first, tl.minimum(first + count, PLANES)):
        value = tl.load(GO + plane * OH * OW + index, mask, other=0).to(tl.float32)
        tl.store(GI + plane, tl.sum(value, 0))


@triton.jit
def _nearest2d_backward_bound(
    index,
    INPUT: tl.constexpr,
    OUTPUT: tl.constexpr,
    SCALE: tl.constexpr,
    CEIL_BACKWARD: tl.constexpr,
    BOUNDED_INVERSE: tl.constexpr,
):
    if CEIL_BACKWARD:
        bound = tl.minimum(tl.ceil(index.to(tl.float32) * SCALE), OUTPUT).to(
            index.dtype
        )
    elif INPUT == OUTPUT:
        bound = index.to(index.dtype)
    elif OUTPUT == 2 * INPUT:
        bound = index.to(index.dtype) * 2
    elif SCALE == 0:
        bound = tl.where(index == 0, 0, OUTPUT).to(index.dtype)
    else:
        # Invert the actual float32 forward map, including rounding at integer
        # boundaries, rather than assuming that reciprocal scales are exact.
        bound = tl.minimum(tl.ceil(tl.div_rn(index.to(tl.float32), SCALE)), OUTPUT).to(
            index.dtype
        )
        if BOUNDED_INVERSE:
            for _ in tl.static_range(2):
                left = (bound > 0) & (
                    (bound - 1).to(tl.float32) * SCALE >= index.to(tl.float32)
                )
                bound -= left.to(index.dtype)
            for _ in tl.static_range(2):
                right = (bound < OUTPUT) & (
                    bound.to(tl.float32) * SCALE < index.to(tl.float32)
                )
                bound += right.to(index.dtype)
        else:
            left = (bound > 0) & (
                (bound - 1).to(tl.float32) * SCALE >= index.to(tl.float32)
            )
            while tl.max(left.to(tl.int32), 0) != 0:
                bound -= left.to(index.dtype)
                left = (bound > 0) & (
                    (bound - 1).to(tl.float32) * SCALE >= index.to(tl.float32)
                )
            right = (bound < OUTPUT) & (
                bound.to(tl.float32) * SCALE < index.to(tl.float32)
            )
            while tl.max(right.to(tl.int32), 0) != 0:
                bound += right.to(index.dtype)
                right = (bound < OUTPUT) & (
                    bound.to(tl.float32) * SCALE < index.to(tl.float32)
                )
        # Forward clamps every remaining output pixel to the last input pixel.
        bound = tl.where(index == INPUT, OUTPUT, bound)
    return bound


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


def _klx_simulate_bounds(input_len, output_len, scale_kernel):
    i = np.arange(input_len + 1, dtype=np.int64)
    if input_len == output_len:
        return i.copy()
    if output_len == 2 * input_len:
        return 2 * i
    if scale_kernel == 0:
        return np.where(i == 0, 0, output_len).astype(np.int64)
    f = i.astype(np.float32)
    s = np.float32(scale_kernel)
    b = np.minimum(np.ceil(f / s), output_len).astype(np.int64)
    for _ in range(2):
        left = (b > 0) & ((b - 1).astype(np.float32) * s >= f)
        b = b - left.astype(np.int64)
    for _ in range(2):
        right = (b < output_len) & (b.astype(np.float32) * s < f)
        b = b + right.astype(np.int64)
    b[input_len] = output_len
    return b


@lru_cache(maxsize=4096)
def _klx_axis_plan(input_len, output_len, scale_arg):
    """Return (formula, min_span, max_span, uniform_k, scale_arg, scale_kernel).

    formula: 0 identity, 1 exact 2x, 2 ceil(i*out/in), 3
    ceil(fp32(i)*fp32(scale_arg)) capped at out, 4 exact float32 inversion.
    """
    if input_len == output_len:
        return (0, 1, 1, 1, scale_arg, 0.0)
    if output_len == 2 * input_len:
        return (1, 2, 2, 2, scale_arg, 0.0)
    scale_kernel = (
        1.0 / scale_arg
        if scale_arg is not None
        else float(input_len) / float(output_len)
    )
    b = _klx_simulate_bounds(input_len, output_len, scale_kernel)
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
    return (formula, mn, mx, uniform, scale_arg, scale_kernel)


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
def _klx_axis_bound(
    i,
    INPUT: tl.constexpr,
    OUTPUT: tl.constexpr,
    FORM: tl.constexpr,
    SCALE: tl.constexpr,
    SCALE_ARG: tl.constexpr,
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
        return _nearest2d_backward_bound(i, INPUT, OUTPUT, SCALE, False, True)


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
    h0 = _klx_axis_bound(ih, IH, OH, FORM_H, SCALE_H, SCALE_ARG_H)
    h1 = _klx_axis_bound(ih + 1, IH, OH, FORM_H, SCALE_H, SCALE_ARG_H)
    w0 = _klx_axis_bound(iw, IW, OW, FORM_W, SCALE_W, SCALE_ARG_W)
    w1 = _klx_axis_bound(iw + 1, IW, OW, FORM_W, SCALE_W, SCALE_ARG_W)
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
    return False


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
    form_h, mn_h, mx_h, unif_h, sarg_h, skern_h = plan_h
    form_w, mn_w, mx_w, unif_w, sarg_w, skern_w = plan_w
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
    form_h, mn_h, mx_h, unif_h, _, _ = plan_h
    form_w, mn_w, mx_w, unif_w, _, _ = plan_w
    with torch_device_fn.device(grad_output.device):
        if form_h == 0 and form_w == 0:
            if _klx_dispatch_identity(grad_output, grad_input, n, c, ih, iw, dtype):
                return True
            return False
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


@libentry()
@triton.jit
def _upsample_nearest2d_backward_kernel(
    GO,
    GI,
    TOTAL: tl.constexpr,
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
    SCALE_H: tl.constexpr,
    SCALE_W: tl.constexpr,
    CEIL_BACKWARD: tl.constexpr,
    BOUNDED_INVERSE: tl.constexpr,
    CHANNELS_LAST: tl.constexpr,
    IDENTITY: tl.constexpr,
    INT64_INDEX: tl.constexpr,
    H_STEPS: tl.constexpr,
    W_STEPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    if INT64_INDEX:
        pid = pid.to(tl.int64)
    index = pid * BLOCK + tl.arange(0, BLOCK)
    valid = index < TOTAL
    if CHANNELS_LAST:
        channel = index % C
        iw = index // C % IW
        ih = index // (C * IW) % IH
        batch = index // (C * IW * IH)
    else:
        iw = index % IW
        ih = index // IW % IH
        channel = index // (IW * IH) % C
        batch = index // (C * IW * IH)
    if BOUNDED_INVERSE:
        # Lanes past TOTAL still need an in-range address because the XPU
        # backend ignores dense load predicates; their stores are masked.
        batch = tl.minimum(batch, TOTAL // (C * IW * IH) - 1)
    output_offset = batch * GI_N + channel * GI_C + ih * GI_H + iw * GI_W
    input_base = batch * GO_N + channel * GO_C
    if IDENTITY:
        value = tl.load(GO + input_base + ih * GO_H + iw * GO_W, valid, other=0)
        tl.store(GI + output_offset, value, valid)
    else:
        h0 = _nearest2d_backward_bound(
            ih, IH, OH, SCALE_H, CEIL_BACKWARD, BOUNDED_INVERSE
        )
        h1 = _nearest2d_backward_bound(
            ih + 1, IH, OH, SCALE_H, CEIL_BACKWARD, BOUNDED_INVERSE
        )
        w0 = _nearest2d_backward_bound(
            iw, IW, OW, SCALE_W, CEIL_BACKWARD, BOUNDED_INVERSE
        )
        w1 = _nearest2d_backward_bound(
            iw + 1, IW, OW, SCALE_W, CEIL_BACKWARD, BOUNDED_INVERSE
        )
        if GI.dtype.element_ty == tl.float64:
            acc = tl.full((BLOCK,), 0, tl.float64)
        elif GI.dtype.element_ty == tl.uint8:
            acc = tl.full((BLOCK,), 0, tl.int32)
        else:
            acc = tl.full((BLOCK,), 0, tl.float32)
        # Each input pixel has a single writer. The traversal is deterministic
        # and accumulates low precision inputs in FP32 before the final cast.
        if H_STEPS > 0:
            for step in tl.static_range(H_STEPS * W_STEPS):
                oy = h0 + step // W_STEPS
                ox = w0 + step % W_STEPS
                value = tl.load(
                    GO + input_base + oy * GO_H + ox * GO_W,
                    valid & (oy < h1) & (ox < w1),
                    other=0,
                )
                acc += value.to(acc.dtype)
        else:
            h_count = tl.max(tl.where(valid, h1 - h0, 0), 0)
            w_count = tl.max(tl.where(valid, w1 - w0, 0), 0)
            for dy in range(h_count):
                oy = h0 + dy
                for dx in range(w_count):
                    ox = w0 + dx
                    if BOUNDED_INVERSE:
                        inside = valid & (oy < h1) & (ox < w1)
                        value = tl.load(
                            GO
                            + input_base
                            + tl.minimum(oy, OH - 1) * GO_H
                            + tl.minimum(ox, OW - 1) * GO_W
                        )
                        acc += tl.where(inside, value, 0).to(acc.dtype)
                    else:
                        value = tl.load(
                            GO + input_base + oy * GO_H + ox * GO_W,
                            valid & (oy < h1) & (ox < w1),
                            other=0,
                        )
                        acc += value.to(acc.dtype)
        tl.store(GI + output_offset, acc, valid)


@libentry()
@triton.jit
def _upsample_nearest2d_backward_scalar_kernel(
    GO,
    GI,
    TOTAL: tl.constexpr,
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
    SCALE_H: tl.constexpr,
    SCALE_W: tl.constexpr,
    IDENTITY: tl.constexpr,
):
    # Keep address arithmetic scalar where the backend vector gather
    # fails on the validated sparse strides above 32 bits.
    for index in range(tl.program_id(0).to(tl.int64), TOTAL, tl.num_programs(0)):
        iw = index % IW
        ih = index // IW % IH
        channel = index // (IW * IH) % C
        batch = index // (C * IW * IH)
        input_base = GO + batch * GO_N + channel * GO_C
        output = GI + batch * GI_N + channel * GI_C + ih * GI_H + iw * GI_W
        if IDENTITY:
            value = tl.load(input_base + ih * GO_H + iw * GO_W)
        else:
            h0 = _nearest2d_backward_bound(ih, IH, OH, SCALE_H, True, False)
            h1 = _nearest2d_backward_bound(ih + 1, IH, OH, SCALE_H, True, False)
            w0 = _nearest2d_backward_bound(iw, IW, OW, SCALE_W, True, False)
            w1 = _nearest2d_backward_bound(iw + 1, IW, OW, SCALE_W, True, False)
            if GI.dtype.element_ty == tl.float64:
                value = tl.full((), 0, tl.float64)
            elif GI.dtype.element_ty == tl.uint8:
                value = tl.full((), 0, tl.int32)
            else:
                value = tl.full((), 0, tl.float32)
            for oy in range(h0, h1):
                for ox in range(w0, w1):
                    value += tl.load(input_base + oy * GO_H + ox * GO_W).to(value.dtype)
        tl.store(output, value)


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
    if runtime_device.vendor_name == "iluvatar" and grad_output.dtype == torch.float64:
        raise RuntimeError("Iluvatar does not support FP64 backward arithmetic")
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
    if _CEIL_BACKWARD:
        scale_h = oh / ih if scales_h is None or _ASCEND_SIZE_ONLY else scales_h
        scale_w = ow / iw if scales_w is None or _ASCEND_SIZE_ONLY else scales_w
    else:
        scale_h = 1.0 / scales_h if scales_h is not None else ih / oh
        scale_w = 1.0 / scales_w if scales_w is not None else iw / ow
    # Infinity is a positive scale: bound every nonzero source coordinate to
    # the output extent without passing infinity through an integer cast.
    if _CEIL_BACKWARD:
        scale_h = min(scale_h, float(oh))
        scale_w = min(scale_w, float(ow))
    int64_index = any(
        sum((size - 1) * stride for size, stride in zip(t.shape, t.stride()))
        > torch.iinfo(torch.int32).max
        for t in (grad_output, grad_input)
    )
    identity = (ih, iw) == (oh, ow)
    if runtime_device.vendor_name == "kunlunxin" and not int64_index:
        if _klx_upsample_nearest2d_backward(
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
            return grad_input
    if (
        runtime_device.vendor_name == "ascend"
        and not _ASCEND_SIZE_ONLY
        and not int64_index
        and total <= 2**24
        and max(ih, iw, oh, ow) <= 4096
        and grad_output.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and (not grad_output.is_contiguous() or not grad_input.is_contiguous())
        and grad_output.is_contiguous(memory_format=torch.channels_last)
        and grad_input.is_contiguous(memory_format=torch.channels_last)
    ):
        cores = _ascend_vector_cores(grad_output.device.index)
        with torch_device_fn.device(grad_output.device):
            if identity:
                block = 4096
                _nearest2d_backward_ascend_copy[
                    (min(cores, triton.cdiv(total, block)),)
                ](grad_output, grad_input, total, block)
                return grad_input
            h_steps = _ceil_span_bound(scale_h, ih, oh)
            w_steps = _ceil_span_bound(scale_w, iw, ow)
            pixels = min(
                triton.next_power_of_2(iw),
                max(1, 1024 // triton.next_power_of_2(c)),
            )
            block = triton.next_power_of_2(pixels * c)
            patch = triton.next_power_of_2(min(ow, pixels * w_steps) * c)
            patch_limit = 4096 if grad_output.dtype == torch.float32 else 8192
            while pixels > 1 and patch > patch_limit:
                pixels //= 2
                block = triton.next_power_of_2(pixels * c)
                patch = triton.next_power_of_2(min(ow, pixels * w_steps) * c)
            if h_steps * w_steps <= 16 and block <= 1024 and patch <= patch_limit:
                from flag_gems.runtime.backend._ascend.ops.upsample_nearest2d_backward import (
                    _nearest2d_backward_channels_last,
                )

                _nearest2d_backward_channels_last[
                    (min(cores, n * ih * triton.cdiv(iw, pixels)),)
                ](
                    grad_output,
                    grad_input,
                    n,
                    c,
                    ih,
                    iw,
                    oh,
                    ow,
                    scale_h,
                    scale_w,
                    h_steps,
                    w_steps,
                    pixels,
                    block,
                    patch,
                )
                return grad_input
    if (
        runtime_device.vendor_name == "ascend"
        and not _ASCEND_SIZE_ONLY
        and not int64_index
        and total <= 2**24
        and max(ih, iw, oh, ow) <= 4096
        and grad_output.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and (not grad_output.is_contiguous() or not grad_input.is_contiguous())
        and grad_output.stride(3) in (1, 2, c)
        and grad_output.stride(2) == ow * grad_output.stride(3)
        and grad_input.stride(3) in (1, 2)
        and grad_input.stride(2) == iw * grad_input.stride(3)
        and grad_input.stride(1) == ih * grad_input.stride(2)
        and grad_input.stride(0) == c * grad_input.stride(1)
    ):
        source_step = grad_output.stride(3)
        h_steps = 1 if identity else _ceil_span_bound(scale_h, ih, oh)
        w_steps = 1 if identity else _ceil_span_bound(scale_w, iw, ow)
        rows = min(8, triton.next_power_of_2(ih))
        block = triton.next_power_of_2(rows * iw)
        patch = triton.next_power_of_2(
            (block if identity else min(oh, rows * h_steps) * ow) * source_step
        )
        while rows > 1 and (block > 2048 or patch > 4096):
            rows //= 2
            block = triton.next_power_of_2(rows * iw)
            patch = triton.next_power_of_2(
                (block if identity else min(oh, rows * h_steps) * ow) * source_step
            )
        if h_steps * w_steps <= 16 and block <= 2048 and patch <= 4096:
            from flag_gems.runtime.backend._ascend.ops.upsample_nearest2d_backward import (
                _nearest2d_backward_scatter,
                _nearest2d_backward_strided_rows,
            )

            cores = _ascend_vector_cores(grad_output.device.index)
            # A contiguous workspace avoids the compiler's faulty lowering
            # of a local gather directly into a strided destination.
            target = (
                grad_input
                if grad_input.stride(3) == 1
                else torch.empty(
                    input_size, dtype=grad_output.dtype, device=grad_output.device
                )
            )
            with torch_device_fn.device(grad_output.device):
                _nearest2d_backward_strided_rows[
                    (min(cores, n * c * triton.cdiv(ih, rows)),)
                ](
                    grad_output,
                    target,
                    n * c,
                    c,
                    grad_output.stride(0),
                    grad_output.stride(1),
                    source_step,
                    identity,
                    ih,
                    iw,
                    oh,
                    ow,
                    scale_h,
                    scale_w,
                    h_steps,
                    w_steps,
                    rows,
                    block,
                    patch,
                )
                if target is not grad_input:
                    block = 256
                    _nearest2d_backward_scatter[
                        (min(cores, triton.cdiv(total, block)),)
                    ](target, grad_input, total, grad_input.stride(3), block)
            return grad_input
    if (
        runtime_device.vendor_name == "ascend"
        and not _ASCEND_SIZE_ONLY
        and not int64_index
        and total <= 2**24
        and max(ih, iw, oh, ow) <= 4096
        and grad_output.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and grad_output.is_contiguous()
        and grad_input.is_contiguous()
    ):
        cores = _ascend_vector_cores(grad_output.device.index)
        with torch_device_fn.device(grad_output.device):
            if identity:
                block = 4096
                _nearest2d_backward_ascend_copy[
                    (min(cores, triton.cdiv(total, block)),)
                ](grad_output, grad_input, total, block)
                return grad_input
            if ih == 1 and iw == 1 and oh * ow <= 16384:
                _nearest2d_backward_ascend_reduce[(min(cores, n * c),)](
                    grad_output,
                    grad_input,
                    n * c,
                    oh,
                    ow,
                    scale_h,
                    scale_w,
                    triton.next_power_of_2(oh * ow),
                )
                return grad_input
            h_steps = _ceil_span_bound(scale_h, ih, oh)
            w_steps = _ceil_span_bound(scale_w, iw, ow)
            patch_limit = 4096 if grad_output.dtype == torch.float32 else 8192
            rows = min(16, triton.next_power_of_2(ih))
            patch = triton.next_power_of_2(min(oh, rows * h_steps) * ow)
            block = triton.next_power_of_2(rows * iw)
            # The installed compiler enables multiple buffers automatically.
            # These measured bounds keep the live row and patch tiles in UB.
            while rows > 1 and (block > 2048 or patch > patch_limit):
                rows //= 2
                block = triton.next_power_of_2(rows * iw)
                patch = triton.next_power_of_2(min(oh, rows * h_steps) * ow)
            if h_steps * w_steps <= 16 and block <= 2048 and patch <= patch_limit:
                _nearest2d_backward_ascend_rows[
                    (min(cores, n * c * triton.cdiv(ih, rows)),)
                ](
                    grad_output,
                    grad_input,
                    n * c,
                    ih,
                    iw,
                    oh,
                    ow,
                    scale_h,
                    scale_w,
                    h_steps,
                    w_steps,
                    rows,
                    block,
                    patch,
                )
                return grad_input
    if int64_index and (_ASCEND_SIZE_ONLY or runtime_device.vendor_name == "hygon"):
        with torch_device_fn.device(grad_output.device):
            _upsample_nearest2d_backward_scalar_kernel[(min(total, 65535),)](
                grad_output,
                grad_input,
                total,
                c,
                ih,
                iw,
                oh,
                ow,
                *grad_output.stride(),
                *grad_input.stride(),
                scale_h,
                scale_w,
                identity,
            )
        return grad_input
    h_steps, w_steps = 0, 0
    if runtime_device.vendor_name == "mthreads" and max(ih, iw, oh, ow) <= 2**20:
        h_steps = _ceil_span_bound(scale_h, ih, oh)
        w_steps = _ceil_span_bound(scale_w, iw, ow)
        if h_steps * w_steps > 16:
            h_steps, w_steps = 0, 0
    block = 1024 if identity else 256
    with torch_device_fn.device(grad_output.device):
        _upsample_nearest2d_backward_kernel[(triton.cdiv(total, block),)](
            grad_output,
            grad_input,
            total,
            c,
            ih,
            iw,
            oh,
            ow,
            *grad_output.stride(),
            *grad_input.stride(),
            scale_h,
            scale_w,
            _CEIL_BACKWARD,
            _BOUNDED_INVERSE,
            grad_input.stride(1) == 1,
            identity,
            int64_index,
            h_steps,
            w_steps,
            block,
        )
    return grad_input


def upsample_nearest2d_backward(
    grad_output, output_size, input_size, scales_h=None, scales_w=None
):
    logger.debug("GEMS UPSAMPLE_NEAREST2D_BACKWARD")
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
    logger.debug("GEMS UPSAMPLE_NEAREST2D_BACKWARD.GRAD_INPUT")
    return _upsample_nearest2d_backward(
        grad_output, output_size, input_size, scales_h, scales_w, grad_input
    )
