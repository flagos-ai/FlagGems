import logging
import math
from collections import namedtuple

import numpy as np
import torch
import triton
import triton.language as tl

from flag_gems.ops.copy import copy_ as _gems_copy_
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils import triton_lang_extension as ext
from flag_gems.utils.limits import get_dtype_max, get_dtype_min

from .sort import convert_to_uint_preverse_order

logger = logging.getLogger(__name__)

MedianResult = namedtuple("median", ["values", "indices"])
MAX_BLOCK_N = 128
BOOL_BLOCK_N = 1024
MAX_NDIM = 8
KEY_BLOCK_LIMIT = 32768


@triton.jit
def _median_is_nan(vals):
    vals_fp32 = vals.to(tl.float32)
    return vals_fp32 != vals_fp32


@triton.jit
def _median_keys(vals, KEY_BITS: tl.constexpr):
    if KEY_BITS == 64:
        if not vals.dtype.is_floating() and vals.dtype.primitive_bitwidth < 64:
            w = vals.to(tl.int64)
        else:
            w = vals
        return convert_to_uint_preverse_order(w, False)
    if vals.dtype.is_floating():
        w = vals
    elif vals.dtype.primitive_bitwidth < 32:
        w = vals.to(tl.int32)
    else:
        w = vals
    k = convert_to_uint_preverse_order(w, False)
    return k.to(tl.uint32)


@libentry()
@triton.jit
def median_direct_select_kernel(
    inp,
    out_values,
    out_indices,
    N: tl.constexpr,
    STRIDE_DIM: tl.constexpr,
    S0: tl.constexpr,
    S1: tl.constexpr,
    S2: tl.constexpr,
    S3: tl.constexpr,
    S4: tl.constexpr,
    S5: tl.constexpr,
    S6: tl.constexpr,
    S7: tl.constexpr,
    T0: tl.constexpr,
    T1: tl.constexpr,
    T2: tl.constexpr,
    T3: tl.constexpr,
    T4: tl.constexpr,
    T5: tl.constexpr,
    T6: tl.constexpr,
    T7: tl.constexpr,
    DIM: tl.constexpr,
    NDIM: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid = ext.program_id(0)
    offsets = tl.arange(0, BLOCK_N)
    mask = offsets < N
    dtype = inp.dtype.element_ty
    max_value = get_dtype_max(dtype)
    fallback_value = get_dtype_min(dtype)

    idx = pid
    base = tl.full((), 0, dtype=tl.int64)
    if NDIM >= 8:
        if DIM != 7:
            coord = idx % S7
            idx = idx // S7
            base += coord * T7
    if NDIM >= 7:
        if DIM != 6:
            coord = idx % S6
            idx = idx // S6
            base += coord * T6
    if NDIM >= 6:
        if DIM != 5:
            coord = idx % S5
            idx = idx // S5
            base += coord * T5
    if NDIM >= 5:
        if DIM != 4:
            coord = idx % S4
            idx = idx // S4
            base += coord * T4
    if NDIM >= 4:
        if DIM != 3:
            coord = idx % S3
            idx = idx // S3
            base += coord * T3
    if NDIM >= 3:
        if DIM != 2:
            coord = idx % S2
            idx = idx // S2
            base += coord * T2
    if NDIM >= 2:
        if DIM != 1:
            coord = idx % S1
            idx = idx // S1
            base += coord * T1
    if NDIM >= 1:
        if DIM != 0:
            coord = idx % S0
            base += coord * T0
    data = tl.load(inp + base + offsets * STRIDE_DIM, mask=mask, other=max_value)

    if data.dtype.is_floating():
        nan_mask = mask & _median_is_nan(data)
        has_nan = tl.max(nan_mask.to(tl.int32), axis=0) != 0
        first_nan_idx = tl.min(tl.where(nan_mask, offsets, BLOCK_N), axis=0)
    else:
        has_nan = False
        first_nan_idx = tl.full((), 0, dtype=tl.int32)

    median_rank = (N - 1) // 2

    active = mask
    median_val = tl.full((), fallback_value, dtype=data.dtype)
    median_idx = tl.full((), 0, dtype=tl.int32)
    for select_iter in tl.static_range(0, BLOCK_N):
        select_vals = tl.where(active, data, max_value)
        cur_val = tl.min(select_vals, axis=0)
        cur_idx = tl.min(tl.where(active & (data == cur_val), offsets, BLOCK_N), axis=0)
        take = select_iter == median_rank
        median_val = tl.where(take, cur_val, median_val)
        median_idx = tl.where(take, cur_idx, median_idx)
        active = active & (offsets != cur_idx)

    if data.dtype.is_floating():
        median_val = tl.where(has_nan, float("nan"), median_val)
        median_idx = tl.where(has_nan, first_nan_idx, median_idx)

    tl.store(out_values + pid, median_val)
    tl.store(out_indices + pid, median_idx.to(tl.int64))


@libentry()
@triton.jit
def median_key_info_chunk_kernel(
    inp,
    keybuf,
    chunk_mins,
    chunk_maxs,
    chunk_nan,
    N,
    NCHUNK,
    NCHUNK_FULL: tl.constexpr,
    BLOCK_R: tl.constexpr,
    CHUNK: tl.constexpr,
    KEY_BITS: tl.constexpr,
    PREORDERED: tl.constexpr,
):
    pid = ext.program_id(0)
    row = pid // NCHUNK_FULL
    chunk = pid % NCHUNK_FULL
    cols = tl.arange(0, CHUNK)
    slot = row * NCHUNK + chunk
    offsets = chunk * CHUNK + cols
    mask = offsets < N
    if PREORDERED:
        keys = tl.load(inp + row * N + offsets, mask=mask, other=0)
        keys_lo = tl.load(inp + row * N + offsets, mask=mask, other=0xFFFFFFFFFFFFFFFF)
        keys_hi = tl.load(inp + row * N + offsets, mask=mask, other=0)
    else:
        dtype = inp.dtype.element_ty
        is_float: tl.constexpr = dtype.is_floating()
        if is_float:
            min_fill = float("-inf")
            max_fill = float("inf")
        else:
            min_fill = get_dtype_min(dtype)
            max_fill = get_dtype_max(dtype)
        vals = tl.load(inp + row * N + offsets, mask=mask, other=max_fill)
        keys = _median_keys(vals, KEY_BITS)
        vals_lo = tl.load(inp + row * N + offsets, mask=mask, other=min_fill)
        vals_hi = tl.load(inp + row * N + offsets, mask=mask, other=max_fill)
        keys_lo = _median_keys(vals_lo, KEY_BITS)
        keys_hi = _median_keys(vals_hi, KEY_BITS)
    tl.store(keybuf + slot * CHUNK + cols, keys, mask=mask)
    cidx = row * BLOCK_R + chunk
    if not PREORDERED and vals.dtype.is_floating():
        nan = mask & _median_is_nan(vals)
        local_first = tl.min(tl.where(nan, cols, CHUNK), axis=0)
        pack = tl.where(local_first < CHUNK, local_first + chunk * CHUNK, 2147483647)
        tl.store(chunk_nan + cidx, pack)
    else:
        tl.store(chunk_nan + cidx, 2147483647)
    lo = tl.min(keys_lo, axis=0)
    hi = tl.max(keys_hi, axis=0)
    tl.store(chunk_mins + cidx, lo)
    tl.store(chunk_maxs + cidx, hi)


@libentry()
@triton.jit
def median_count_chunk_kernel(
    keys,
    mid,
    chunk_counts,
    N,
    NCHUNK,
    NCHUNK_FULL: tl.constexpr,
    BLOCK_R: tl.constexpr,
    CHUNK: tl.constexpr,
):
    pid = ext.program_id(0)
    row = pid // NCHUNK_FULL
    chunk = pid % NCHUNK_FULL
    cols = tl.arange(0, CHUNK)
    slot = row * NCHUNK + chunk
    keys_v = tl.load(keys + slot * CHUNK + cols)
    mid_v = tl.load(mid + row)
    le = tl.sum((keys_v <= mid_v).to(tl.int32), axis=0)
    tl.store(chunk_counts + row * BLOCK_R + chunk, le)


@libentry()
@triton.jit
def median_update_step_kernel(
    lo,
    hi,
    counts,
    mid_buf,
    TARGET: tl.constexpr,
    KEY_BITS: tl.constexpr,
    FIRST: tl.constexpr,
):
    pid = ext.program_id(0)
    lo_v = tl.load(lo + pid)
    hi_v = tl.load(hi + pid)
    if KEY_BITS == 64:
        mid = lo_v + ((hi_v - lo_v) // 2)
    else:
        mid = ((lo_v.to(tl.int64) + hi_v.to(tl.int64)) // 2).to(tl.uint32)
    if not FIRST:
        le = tl.load(counts + pid)
        go_left = le > TARGET
        active = lo_v < hi_v
        new_hi = tl.where(go_left & active, mid, hi_v)
        new_lo = tl.where(~go_left & active, mid + 1, lo_v)
        tl.store(lo + pid, new_lo)
        tl.store(hi + pid, new_hi)
    tl.store(mid_buf + pid, mid)


@libentry()
@triton.jit
def median_key_info_partial_kernel(
    inp,
    keybuf,
    chunk_mins,
    chunk_maxs,
    chunk_nan,
    N,
    NCHUNK,
    START,
    PARTIAL,
    BLOCK_R: tl.constexpr,
    ROW_STRIDE: tl.constexpr,
    TAIL_BASE: tl.constexpr,
    BLOCK_P: tl.constexpr,
    KEY_BITS: tl.constexpr,
    PREORDERED: tl.constexpr,
):
    pid = ext.program_id(0)
    cols = tl.arange(0, BLOCK_P)
    offsets = START + cols
    mask = cols < PARTIAL
    if PREORDERED:
        keys = tl.load(inp + pid * N + offsets, mask=mask, other=0)
        keys_lo = tl.load(inp + pid * N + offsets, mask=mask, other=0xFFFFFFFFFFFFFFFF)
        keys_hi = tl.load(inp + pid * N + offsets, mask=mask, other=0)
    else:
        dtype = inp.dtype.element_ty
        is_float: tl.constexpr = dtype.is_floating()
        if is_float:
            min_fill = float("-inf")
            max_fill = float("inf")
        else:
            min_fill = get_dtype_min(dtype)
            max_fill = get_dtype_max(dtype)
        vals = tl.load(inp + pid * N + offsets, mask=mask, other=max_fill)
        keys = _median_keys(vals, KEY_BITS)
        vals_lo = tl.load(inp + pid * N + offsets, mask=mask, other=min_fill)
        vals_hi = tl.load(inp + pid * N + offsets, mask=mask, other=max_fill)
        keys_lo = _median_keys(vals_lo, KEY_BITS)
        keys_hi = _median_keys(vals_hi, KEY_BITS)
    tl.store(keybuf + pid * ROW_STRIDE + TAIL_BASE + cols, keys, mask=mask)
    if not PREORDERED and vals.dtype.is_floating():
        nan = mask & _median_is_nan(vals)
        local_first = tl.min(tl.where(nan, cols, BLOCK_P), axis=0)
        pack = tl.where(local_first < BLOCK_P, local_first + START, 2147483647)
        tl.store(chunk_nan + pid * BLOCK_R + NCHUNK - 1, pack)
    else:
        tl.store(chunk_nan + pid * BLOCK_R + NCHUNK - 1, 2147483647)
    lo = tl.min(keys_lo, axis=0)
    hi = tl.max(keys_hi, axis=0)
    tl.store(chunk_mins + pid * BLOCK_R + NCHUNK - 1, lo)
    tl.store(chunk_maxs + pid * BLOCK_R + NCHUNK - 1, hi)


@libentry()
@triton.jit
def median_count_partial_kernel(
    keys,
    mid,
    chunk_counts,
    N,
    NCHUNK,
    PARTIAL,
    BLOCK_R: tl.constexpr,
    ROW_STRIDE: tl.constexpr,
    TAIL_BASE: tl.constexpr,
    BLOCK_P: tl.constexpr,
):
    pid = ext.program_id(0)
    cols = tl.arange(0, BLOCK_P)
    mask = cols < PARTIAL
    keys_v = tl.load(keys + pid * ROW_STRIDE + TAIL_BASE + cols, mask=mask, other=0)
    mid_v = tl.load(mid + pid)
    le = tl.sum((mask & (keys_v <= mid_v)).to(tl.int32), axis=0)
    tl.store(chunk_counts + pid * BLOCK_R + NCHUNK - 1, le)


@libentry()
@triton.jit
def median_select_partial_kernel(
    keybuf,
    sel_keys,
    chunk_first,
    N,
    NCHUNK,
    START,
    PARTIAL,
    BLOCK_R: tl.constexpr,
    ROW_STRIDE: tl.constexpr,
    TAIL_BASE: tl.constexpr,
    BLOCK_P: tl.constexpr,
):
    pid = ext.program_id(0)
    cols = tl.arange(0, BLOCK_P)
    mask = cols < PARTIAL
    sel = tl.load(sel_keys + pid)
    keys_v = tl.load(keybuf + pid * ROW_STRIDE + TAIL_BASE + cols, mask=mask, other=0)
    km = mask & (keys_v == sel)
    first = tl.min(tl.where(km, cols, BLOCK_P), axis=0)
    pack = tl.where(first < BLOCK_P, first + START, 2147483647)
    tl.store(chunk_first + pid * BLOCK_R + NCHUNK - 1, pack)


@libentry()
@triton.jit
def median_row_reduce_kernel(
    chunk_data,
    out,
    NCHUNK,
    OTHER: tl.constexpr,
    BLOCK_N: tl.constexpr,
    MODE: tl.constexpr,
):
    pid = ext.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < NCHUNK
    v = tl.load(chunk_data + pid * BLOCK_N + cols, mask=mask, other=OTHER)
    if MODE == 0:
        r = tl.min(v, axis=0)
    elif MODE == 1:
        r = tl.max(v, axis=0)
    else:
        r = tl.sum(v.to(tl.int32), axis=0)
    tl.store(out + pid, r)


@libentry()
@triton.jit
def median_select_chunk_kernel(
    keybuf,
    sel_keys,
    chunk_first,
    N,
    NCHUNK,
    NCHUNK_FULL: tl.constexpr,
    BLOCK_R: tl.constexpr,
    CHUNK: tl.constexpr,
):
    pid = ext.program_id(0)
    row = pid // NCHUNK_FULL
    chunk = pid % NCHUNK_FULL
    cols = tl.arange(0, CHUNK)
    slot = row * NCHUNK + chunk
    sel = tl.load(sel_keys + row)
    keys_v = tl.load(keybuf + slot * CHUNK + cols)
    km = keys_v == sel
    first = tl.min(tl.where(km, cols, CHUNK), axis=0)
    pack = tl.where(first < CHUNK, first + chunk * CHUNK, 2147483647)
    tl.store(chunk_first + row * BLOCK_R + chunk, pack)


@libentry()
@triton.jit
def median_set_scalar_kernel(buf, idx, val):
    tl.store(buf + idx, val)


@libentry()
@triton.jit
def median_merge_select_chunk_kernel(
    inp,
    chunk_first,
    chunk_nan,
    row_nan_first,
    out_values,
    out_indices,
    N,
    NCHUNK,
    USE_ROW_NAN: tl.constexpr,
    BLOCK_N: tl.constexpr,
    CHUNK: tl.constexpr,
):
    pid = ext.program_id(0)
    cc = tl.arange(0, BLOCK_N)
    mask = cc < NCHUNK
    cf = tl.load(chunk_first + pid * BLOCK_N + cc, mask=mask, other=2147483647)
    cn = tl.load(chunk_nan + pid * BLOCK_N + cc, mask=mask, other=2147483647)
    is_float: tl.constexpr = inp.dtype.element_ty.is_floating()
    has_nan = tl.max((cn < 2147483647).to(tl.int32), axis=0) != 0
    nan_best = tl.min(cn, axis=0)
    if USE_ROW_NAN:
        row_first = tl.load(row_nan_first + pid)
        has_nan = has_nan | (row_first >= 0)
        nan_best = tl.minimum(nan_best, tl.where(row_first >= 0, row_first, 0x7FFFFFFF))
    match_best = tl.min(cf, axis=0)
    best = tl.where(has_nan, nan_best, match_best)
    ridx = tl.minimum(best, N - 1)
    if is_float:
        rval = tl.load(inp + pid * N + ridx, mask=ridx < N, other=0.0)
        rval = tl.where(has_nan, float("nan"), rval)
    else:
        rval = tl.load(inp + pid * N + ridx, mask=ridx < N, other=0)
        rval = tl.where(has_nan, 0, rval)
    tl.store(out_values + pid, rval)
    tl.store(out_indices + pid, ridx.to(tl.int64))


@libentry()
@triton.jit
def median_key_info_kernel(
    inp,
    keybuf,
    mins,
    maxs,
    nan_flags,
    nan_firsts,
    N: tl.constexpr,
    KEY_BITS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    PREORDERED: tl.constexpr,
):
    pid = ext.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    if PREORDERED:
        keys = tl.load(inp + pid * N + cols, mask=mask, other=0)
        vals_lo = tl.load(inp + pid * N + cols, mask=mask, other=0xFFFFFFFFFFFFFFFF)
        vals_hi = tl.load(inp + pid * N + cols, mask=mask, other=0)
        keys_lo = vals_lo
        keys_hi = vals_hi
    else:
        dtype = inp.dtype.element_ty
        is_float: tl.constexpr = dtype.is_floating()
        if is_float:
            min_fill = float("-inf")
            max_fill = float("inf")
        else:
            min_fill = get_dtype_min(dtype)
            max_fill = get_dtype_max(dtype)
        vals = tl.load(inp + pid * N + cols, mask=mask, other=max_fill)
        keys = _median_keys(vals, KEY_BITS)
        vals_lo = tl.load(inp + pid * N + cols, mask=mask, other=min_fill)
        vals_hi = tl.load(inp + pid * N + cols, mask=mask, other=max_fill)
        keys_lo = _median_keys(vals_lo, KEY_BITS)
        keys_hi = _median_keys(vals_hi, KEY_BITS)
    tl.store(keybuf + pid * BLOCK_N + cols, keys, mask=mask)
    if not PREORDERED and vals.dtype.is_floating():
        nan = mask & _median_is_nan(vals)
        has_nan = tl.max(nan.to(tl.int32), axis=0) != 0
        first_nan = tl.min(tl.where(nan, cols, BLOCK_N), axis=0)
        tl.store(nan_flags + pid, has_nan.to(tl.int32))
        tl.store(nan_firsts + pid, first_nan)
    lo = tl.min(keys_lo, axis=0)
    hi = tl.max(keys_hi, axis=0)
    tl.store(mins + pid, lo)
    tl.store(maxs + pid, hi)


@libentry()
@triton.jit
def median_count_le_kernel(
    keys,
    lo,
    hi,
    counts,
    TARGET: tl.constexpr,
    N: tl.constexpr,
    KEY_BITS: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid = ext.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    keys_v = tl.load(keys + pid * BLOCK_N + cols)
    lo_v = tl.load(lo + pid)
    hi_v = tl.load(hi + pid)
    if KEY_BITS == 64:
        mid = lo_v + ((hi_v - lo_v) // 2)
    else:
        mid = ((lo_v.to(tl.int64) + hi_v.to(tl.int64)) // 2).to(tl.uint32)
    le = tl.sum((keys_v <= mid).to(tl.int32), axis=0)
    go_left = le > TARGET
    active = lo_v < hi_v
    new_hi = tl.where(go_left & active, mid, hi_v)
    new_lo = tl.where(~go_left & active, mid + 1, lo_v)
    tl.store(counts + pid, le)
    tl.store(lo + pid, new_lo)
    tl.store(hi + pid, new_hi)


@libentry()
@triton.jit
def median_key_search_kernel(
    inp,
    keybuf,
    sel,
    nan_flags,
    nan_firsts,
    N: tl.constexpr,
    BLOCK_N: tl.constexpr,
    KEY_BITS: tl.constexpr,
    PREORDERED: tl.constexpr,
):
    pid = ext.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    pad = cols >= N
    is_float: tl.constexpr = inp.dtype.element_ty.is_floating()
    if PREORDERED:
        if KEY_BITS == 64:
            keys = tl.load(inp + pid * N + cols, mask=~pad, other=0xFFFFFFFFFFFFFFFF)
        else:
            keys = tl.load(inp + pid * N + cols, mask=~pad, other=0xFFFFFFFF)
    else:
        if is_float:
            vals = tl.load(inp + pid * N + cols, mask=~pad, other=float("inf"))
        else:
            max_fill = get_dtype_max(inp.dtype.element_ty)
            vals = tl.load(inp + pid * N + cols, mask=~pad, other=max_fill)
        keys = _median_keys(vals, KEY_BITS)
    if KEY_BITS == 64:
        keys = tl.where(pad, 0xFFFFFFFFFFFFFFFF, keys)
    else:
        keys = tl.where(pad, 0xFFFFFFFF, keys)
    if (not PREORDERED) and is_float:
        nan = (~pad) & _median_is_nan(vals)
        has_nan = tl.max(nan.to(tl.int32), axis=0) != 0
        first_nan = tl.min(tl.where(nan, cols, BLOCK_N), axis=0)
        tl.store(nan_flags + pid, has_nan.to(tl.int32))
        tl.store(nan_firsts + pid, first_nan)
    lo = tl.min(keys, axis=0)
    hi = tl.max(keys, axis=0)
    target = (N - 1) // 2
    for _ in tl.range(0, KEY_BITS):
        if KEY_BITS == 64:
            mid = lo + ((hi - lo) // 2)
        else:
            mid = ((lo.to(tl.int64) + hi.to(tl.int64)) // 2).to(tl.uint32)
        le = tl.sum((keys <= mid).to(tl.int32), axis=0)
        go_left = le > target
        active = lo < hi
        hi = tl.where(go_left & active, mid, hi)
        lo = tl.where(~go_left & active, mid + 1, lo)
    tl.store(keybuf + pid * BLOCK_N + cols, keys)
    tl.store(sel + pid, lo)


@libentry()
@triton.jit
def median_select_kernel(
    inp,
    keybuf,
    sel_keys,
    nan_flags,
    nan_firsts,
    out_values,
    out_indices,
    N: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid = ext.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    sel = tl.load(sel_keys + pid)
    keys_v = tl.load(keybuf + pid * BLOCK_N + cols, mask=mask, other=0)
    km = keys_v == sel
    first = tl.min(tl.where(km, cols, BLOCK_N), axis=0)
    has_nan = tl.load(nan_flags + pid) != 0
    first_nan = tl.load(nan_firsts + pid)
    ridx = tl.minimum(tl.where(has_nan, first_nan, first), N - 1)
    is_float: tl.constexpr = inp.dtype.element_ty.is_floating()
    if is_float:
        rval = tl.load(inp + pid * N + ridx, mask=ridx < N, other=0.0)
        rval = tl.where(has_nan, float("nan"), rval)
    else:
        rval = tl.load(inp + pid * N + ridx, mask=ridx < N, other=0)
        rval = tl.where(has_nan, 0, rval)
    tl.store(out_values + pid, rval)
    tl.store(out_indices + pid, ridx.to(tl.int64))


@libentry()
@triton.jit
def median_flat_select_kernel(
    inp,
    out_values,
    N: tl.constexpr,
    BLOCK_N: tl.constexpr,
    KEY_BITS: tl.constexpr,
):
    """Single-launch flat median for one contiguous row (32-bit key dtypes)."""
    cols = tl.arange(0, BLOCK_N)
    pad = cols >= N
    is_float: tl.constexpr = inp.dtype.element_ty.is_floating()
    if is_float:
        raw = tl.load(inp + cols, mask=~pad, other=0.0)
        vals = raw.to(tl.float32)
    else:
        raw = tl.load(inp + cols, mask=~pad, other=0)
        if inp.dtype.element_ty.primitive_bitwidth < 32:
            vals = raw.to(tl.int32)
        else:
            vals = raw
    keys = _median_keys(vals, KEY_BITS)
    keys = tl.where(pad, 0xFFFFFFFF, keys)
    if is_float:
        nan = (~pad) & _median_is_nan(vals)
        has_nan = tl.max(nan.to(tl.int32), axis=0) != 0
        first_nan = tl.min(tl.where(nan, cols, BLOCK_N), axis=0)
    lo = tl.min(keys, axis=0)
    hi = tl.max(keys, axis=0)
    target = (N - 1) // 2
    for _ in tl.range(0, KEY_BITS):
        mid = ((lo.to(tl.int64) + hi.to(tl.int64)) // 2).to(tl.uint32)
        le = tl.sum((keys <= mid).to(tl.int32), axis=0)
        go_left = le > target
        active = lo < hi
        hi = tl.where(go_left & active, mid, hi)
        lo = tl.where(~go_left & active, mid + 1, lo)
    match = (~pad) & (keys == lo)
    ridx = tl.min(tl.where(match, cols, BLOCK_N), axis=0)
    if is_float:
        ridx = tl.where(has_nan, first_nan, ridx)
    ridx = tl.minimum(ridx, N - 1)
    rval = tl.load(inp + ridx)
    if is_float:
        rval = tl.where(has_nan, float("nan"), rval)
    tl.store(out_values, rval)


@libentry()
@triton.jit
def median_bool_row_kernel(
    inp,
    out_values,
    out_indices,
    N,
    BLOCK_N: tl.constexpr,
):
    pid = ext.program_id(0)
    offsets = tl.arange(0, BLOCK_N)
    true_count = tl.full((), 0, dtype=tl.int32)
    first_false = tl.full((), 2147483647, dtype=tl.int32)
    first_true = tl.full((), 2147483647, dtype=tl.int32)

    for start in tl.range(0, N, BLOCK_N):
        cols = start + offsets
        mask = cols < N
        vals = tl.load(inp + pid * N + cols, mask=mask, other=False)
        true_count += tl.sum((vals & mask).to(tl.int32), axis=0)
        first_false = tl.minimum(
            first_false,
            tl.min(tl.where(mask & ~vals, cols, 2147483647), axis=0),
        )
        first_true = tl.minimum(
            first_true,
            tl.min(tl.where(mask & vals, cols, 2147483647), axis=0),
        )

    false_count = N - true_count
    rank = (N - 1) // 2
    take_true = rank >= false_count
    median_val = take_true
    median_idx = tl.where(take_true, first_true, first_false)

    tl.store(out_values + pid, median_val)
    tl.store(out_indices + pid, median_idx.to(tl.int64))


def _check_supported_dtype(inp):
    if inp.dtype is torch.complex64 or inp.dtype is torch.complex128:
        raise NotImplementedError('"median_out_impl" not implemented for complex')


def _normalize_dim(dim, ndim):
    if ndim == 0:
        if dim in (0, -1):
            return 0
    elif -ndim <= dim < ndim:
        return dim % ndim
    raise IndexError(
        f"Dimension out of range (expected to be in range of [{-ndim}, {ndim - 1}], but got {dim})"
    )


def _pad_meta(values, fill):
    if len(values) > MAX_NDIM:
        raise NotImplementedError(
            f"median supports input rank <= {MAX_NDIM} on Kunlunxin"
        )
    return tuple(values) + (fill,) * (MAX_NDIM - len(values))


def _empty_flat_result(inp):
    result = torch.empty((), dtype=inp.dtype, device=inp.device)
    if inp.dtype.is_complex:
        result.real.fill_(float("nan"))
        result.imag.fill_(0.0)
        return result
    if inp.dtype.is_floating_point:
        result.fill_(float("nan"))
    elif inp.dtype == torch.bool:
        result.fill_(True)
    elif inp.dtype in (torch.int32, torch.int64):
        result.fill_(torch.iinfo(inp.dtype).min)
    else:
        result.fill_(0)
    return result


def _reduction_rows(inp, dim, M, N):
    # ``movedim(...).contiguous()`` and ``reshape`` on a non-contiguous input
    # take the native XPU strided-copy path.  That path hangs the card with a
    # NOC idle timeout for large 4-byte tensors (e.g. a float32 (144, 8192)
    # reduction over dim 0), so materialise the rows with the Triton copy
    # kernel instead, as ``_median_flat_impl`` already does for non-contiguous
    # input.
    view = inp if dim == inp.ndim - 1 else torch.movedim(inp, dim, -1)
    if view.is_contiguous():
        return view.reshape(M, N)
    staged = torch.empty(view.shape, dtype=inp.dtype, device=inp.device)
    _gems_copy_(staged, view)
    return staged.reshape(M, N)


def _key_bits(dtype):
    if dtype in (torch.float64, torch.int64):
        return 64
    return 32


def _order_keys64(t):
    bits = t.view(torch.int64)
    key = bits ^ (0x8000000000000000 | (bits >> 63))
    return key.to(torch.uint64)


def _median_key_select(rows, N):
    M = rows.shape[0]
    key_bits = _key_bits(rows.dtype)
    block_n = triton.next_power_of_2(N)
    if block_n > KEY_BLOCK_LIMIT:
        return _median_key_select_chunked(rows, N, key_bits)
    if block_n > 16384 and (key_bits == 64 or rows.dtype.is_floating_point):
        # Wide floating rows (block_n == 32768) mis-select in the single-block
        # key kernel on XPU; the chunked path stays correct at these widths.
        return _median_key_select_chunked(rows, N, key_bits)
    block_n = max(64, block_n)
    key_dtype = torch.uint64 if key_bits == 64 else torch.uint32
    keybuf = torch.full(
        (M, block_n),
        -1,
        dtype=torch.int64 if key_bits == 64 else torch.int32,
        device=rows.device,
    ).view(key_dtype)
    sel = torch.empty((M,), dtype=key_dtype, device=rows.device)
    out_values = torch.empty((M,), dtype=rows.dtype, device=rows.device)
    out_indices = torch.empty((M,), dtype=torch.long, device=rows.device)
    nan_flags = torch.empty((M,), dtype=torch.int32, device=rows.device)
    nan_firsts = torch.empty((M,), dtype=torch.int32, device=rows.device)

    preordered = rows.dtype in (torch.float64, torch.int64)
    if rows.dtype == torch.bool:
        work = rows.to(torch.uint8)
    elif rows.dtype == torch.int64:
        sign_bit = torch.tensor(-(1 << 63), dtype=torch.int64, device=rows.device)
        work = (rows.view(torch.int64) ^ sign_bit).view(torch.uint64)
    elif preordered:
        work = _order_keys64(rows)
    elif rows.dtype in (torch.float16, torch.bfloat16):
        work = rows.to(torch.float32)
    elif rows.dtype in (torch.int8, torch.uint8, torch.int16):
        work = rows.to(torch.int32)
    else:
        work = rows
    if preordered and rows.dtype == torch.float64:
        nanf = rows.isnan()
        nan_flags = nanf.any(dim=1).to(torch.int32).contiguous()
        nan_firsts = nanf.to(torch.int64).argmax(dim=1).to(torch.int32).contiguous()
    else:
        nan_flags.zero_()
        nan_firsts.zero_()

    with torch_device_fn.device(work.device):
        median_key_search_kernel[(M,)](
            work,
            keybuf,
            sel,
            nan_flags,
            nan_firsts,
            N,
            block_n,
            key_bits,
            preordered,
            num_warps=4,
            num_stages=1,
            buffer_size_limit=2048,
        )
        median_select_kernel[(M,)](
            rows,
            keybuf,
            sel,
            nan_flags,
            nan_firsts,
            out_values,
            out_indices,
            N,
            block_n,
            num_warps=4,
            num_stages=1,
            buffer_size_limit=2048,
        )
    return out_values, out_indices


def _median_key_select_chunked(rows, N, key_bits):
    """Key-sort select for rows wider than KEY_BLOCK_LIMIT lanes.

    The row is split into full CHUNK-sized slices plus an unpadded tail
    slice; the binary search counts per slice in parallel and per-row
    totals are reduced over the slice counts (host-loop binary search).
    """
    M = rows.shape[0]
    # Float key extraction is only reliable up to 16384 lanes per block on
    # XPU; keep wide floating rows on 16384-lane chunks.
    CHUNK = 16384 if rows.dtype.is_floating_point else KEY_BLOCK_LIMIT
    nfull = N // CHUNK
    partial = N - nfull * CHUNK
    nall = nfull + (1 if partial else 0)
    nchunks = nall
    if nchunks > KEY_BLOCK_LIMIT:
        raise NotImplementedError(f"median reduction width {N} exceeds Kunlunxin limit")
    tail_start = nfull * CHUNK
    key_dtype = torch.uint64 if key_bits == 64 else torch.uint32
    keybuf = torch.full(
        (M * nall, CHUNK),
        -1,
        dtype=torch.int64 if key_bits == 64 else torch.int32,
        device=rows.device,
    ).view(key_dtype)
    reduce_block = triton.next_power_of_2(nall)
    chunk_mins = torch.empty((M * reduce_block,), dtype=key_dtype, device=rows.device)
    chunk_maxs = torch.empty((M * reduce_block,), dtype=key_dtype, device=rows.device)
    chunk_nan = torch.full(
        (M * reduce_block,), 2147483647, dtype=torch.int32, device=rows.device
    )
    chunk_counts = torch.empty(
        (M * reduce_block,), dtype=torch.int32, device=rows.device
    )
    counts = torch.empty((M,), dtype=torch.int32, device=rows.device)
    row_nan_first = torch.full((M,), -1, dtype=torch.int32, device=rows.device)
    lo = torch.empty((M,), dtype=key_dtype, device=rows.device)
    hi = torch.empty((M,), dtype=key_dtype, device=rows.device)
    mid = torch.empty((M,), dtype=key_dtype, device=rows.device)

    preordered = rows.dtype in (torch.float64, torch.int64)
    if rows.dtype == torch.bool:
        work = rows.to(torch.uint8)
    elif rows.dtype == torch.int64:
        sign_bit = torch.tensor(-(1 << 63), dtype=torch.int64, device=rows.device)
        work = (rows.view(torch.int64) ^ sign_bit).view(torch.uint64)
    elif preordered:
        work = _order_keys64(rows)
    elif rows.dtype in (torch.float16, torch.bfloat16):
        work = rows.to(torch.float32)
    elif (
        rows.dtype == torch.int8
        or rows.dtype == torch.uint8
        or rows.dtype == torch.int16
    ):
        work = rows.to(torch.int32)
    else:
        work = rows
    if preordered and rows.dtype == torch.float64:
        nanf = rows.isnan()
        nan_firsts = nanf.to(torch.int64).argmax(dim=1)
        row_nan_first = torch.where(
            nanf.any(dim=1),
            nan_firsts.to(torch.int32),
            torch.full((M,), -1, dtype=torch.int32, device=rows.device),
        )

    tail_blk = triton.next_power_of_2(partial) if partial else 1
    row_stride = nall * CHUNK
    tail_base = (nall - 1) * CHUNK
    with torch_device_fn.device(work.device):
        nan_kw = dict(num_warps=4, num_stages=1, buffer_size_limit=2048)
        if nfull:
            median_key_info_chunk_kernel[(M * nfull,)](
                work,
                keybuf,
                chunk_mins,
                chunk_maxs,
                chunk_nan,
                N,
                nchunks,
                nfull,
                reduce_block,
                CHUNK,
                key_bits,
                preordered,
                **nan_kw,
            )
        if partial:
            median_key_info_partial_kernel[(M,)](
                work,
                keybuf,
                chunk_mins,
                chunk_maxs,
                chunk_nan,
                N,
                nchunks,
                tail_start,
                partial,
                reduce_block,
                row_stride,
                tail_base,
                tail_blk,
                key_bits,
                preordered,
                **nan_kw,
            )
        # ``-1`` is the uint64 all-ones sentinel.  Passing ``2**64 - 1`` as a
        # constexpr makes the XPU launcher emit an unsigned literal that fails
        # to narrow to ``int64_t`` in the generated C (median of int64 rows
        # wider than 16384 could not compile); ``-1`` lowers to the same bits.
        max_key = -1 if key_bits == 64 else (1 << key_bits) - 1
        median_row_reduce_kernel[(M,)](
            chunk_mins, lo, nchunks, max_key, reduce_block, 0, **nan_kw
        )
        median_row_reduce_kernel[(M,)](
            chunk_maxs, hi, nchunks, 0, reduce_block, 1, **nan_kw
        )
        target = (N - 1) // 2

        def _u32_of(t, i):
            if key_bits == 64:
                return int(t.view(torch.int64)[i].item()) & 0xFFFFFFFFFFFFFFFF
            return int(
                np.asarray(np.float32(t.view(torch.float32)[i].item())).view(np.uint32)
            )

        lo_h = [_u32_of(lo, r) for r in range(M)]
        hi_h = [_u32_of(hi, r) for r in range(M)]
        for _ in range(key_bits + 6):
            mid_h = [(lo + hi) // 2 for lo, hi in zip(lo_h, hi_h)]
            if key_bits == 64:
                mid_h = [m & 0xFFFFFFFFFFFFFFFF for m in mid_h]
            for r in range(M):
                median_set_scalar_kernel[(1,)](mid, r, mid_h[r], **nan_kw)
            if nfull:
                median_count_chunk_kernel[(M * nfull,)](
                    keybuf,
                    mid,
                    chunk_counts,
                    N,
                    nchunks,
                    nfull,
                    reduce_block,
                    CHUNK,
                    **nan_kw,
                )
            if partial:
                median_count_partial_kernel[(M,)](
                    keybuf,
                    mid,
                    chunk_counts,
                    N,
                    nchunks,
                    partial,
                    reduce_block,
                    row_stride,
                    tail_base,
                    tail_blk,
                    **nan_kw,
                )
            median_row_reduce_kernel[(M,)](
                chunk_counts, counts, nchunks, 0, reduce_block, 2, **nan_kw
            )
            for r in range(M):
                if int(counts[r].item()) > target:
                    hi_h[r] = mid_h[r]
                else:
                    lo_h[r] = mid_h[r] + 1
        sel_keys = lo
        for r in range(M):
            median_set_scalar_kernel[(1,)](sel_keys, r, lo_h[r], **nan_kw)
        out_values = torch.empty((M,), dtype=rows.dtype, device=rows.device)
        out_indices = torch.empty((M,), dtype=torch.long, device=rows.device)
        chunk_first = torch.empty(
            (M * reduce_block,), dtype=torch.int32, device=rows.device
        )
        if nfull:
            median_select_chunk_kernel[(M * nfull,)](
                keybuf,
                sel_keys,
                chunk_first,
                N,
                nchunks,
                nfull,
                reduce_block,
                CHUNK,
                **nan_kw,
            )
        if partial:
            median_select_partial_kernel[(M,)](
                keybuf,
                sel_keys,
                chunk_first,
                N,
                nchunks,
                tail_start,
                partial,
                reduce_block,
                row_stride,
                tail_base,
                tail_blk,
                **nan_kw,
            )
        use_row_nan = rows.dtype == torch.float64
        median_merge_select_chunk_kernel[(M,)](
            rows,
            chunk_first,
            chunk_nan,
            row_nan_first,
            out_values,
            out_indices,
            N,
            nchunks,
            use_row_nan,
            reduce_block,
            CHUNK,
            **nan_kw,
        )
    return out_values, out_indices


_MEDIAN_BWD_SINGLE_PROGRAM = 4096
_MEDIAN_BWD_BLOCK = 2048
_MEDIAN_BWD_LAUNCH_CACHE = {}


@triton.jit
def _median_bwd_store(out, offsets, valid, grad, count, match):
    """Store ``grad / count`` at the matching positions.

    16-bit inputs are scaled in fp32; wider types keep their own precision so
    an fp64 backward is not rounded through fp32.
    """
    if grad.dtype.primitive_bitwidth < 32:
        scale = grad.to(tl.float32) / count.to(tl.float32)
        value = (scale * match.to(tl.float32)).to(out.dtype.element_ty)
    else:
        scale = grad / count.to(grad.dtype)
        value = (scale * match.to(grad.dtype)).to(out.dtype.element_ty)
    tl.store(out + offsets, value, mask=valid)


@libentry()
@triton.jit
def median_bwd_small_kernel(
    inp,
    grad_output,
    value,
    out,
    n_elements,
    BLOCK: tl.constexpr,
):
    """One-program global-median backward: split ``grad`` over the matches."""
    offsets = tl.arange(0, BLOCK)
    valid = offsets < n_elements
    grad = tl.load(grad_output)
    median_value = tl.load(value)
    data = tl.load(inp + offsets, mask=valid, other=0.0)
    nan_value = median_value != median_value
    match = valid & ((data == median_value) | ((data != data) & nan_value))
    count = tl.sum(match.to(tl.int32), axis=0)
    _median_bwd_store(out, offsets, valid, grad, count, match)


@libentry()
@triton.jit
def median_bwd_count_kernel(
    inp,
    value,
    parts,
    n_elements,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offsets = pid * BLOCK + tl.arange(0, BLOCK)
    valid = offsets < n_elements
    data = tl.load(inp + offsets, mask=valid, other=0.0)
    median_value = tl.load(value)
    nan_value = median_value != median_value
    match = valid & ((data == median_value) | ((data != data) & nan_value))
    # XPU atomics are not reliable here, so each program records its own
    # partial count and a separate program reduces the partial array.
    tl.store(parts + pid, tl.sum(match.to(tl.int32), axis=0))


@libentry()
@triton.jit
def median_bwd_reduce_parts_kernel(
    parts,
    total,
    n_parts,
    BLOCK: tl.constexpr,
):
    acc = tl.zeros((), dtype=tl.int32)
    for start in range(0, n_parts, BLOCK):
        offsets = start + tl.arange(0, BLOCK)
        acc += tl.sum(tl.load(parts + offsets, mask=offsets < n_parts, other=0), axis=0)
    tl.store(total, acc)


@libentry()
@triton.jit
def median_bwd_write_kernel(
    inp,
    grad_output,
    value,
    total_ptr,
    out,
    n_elements,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = offsets < n_elements
    data = tl.load(inp + offsets, mask=valid, other=0.0)
    median_value = tl.load(value)
    nan_value = median_value != median_value
    match = valid & ((data == median_value) | ((data != data) & nan_value))
    grad = tl.load(grad_output)
    total = tl.load(total_ptr)
    _median_bwd_store(out, offsets, valid, grad, total, match)


@libentry()
@triton.jit
def median_dim_bwd_row_kernel(
    grad_values,
    indices,
    out,
    reduction_size,
    n_rows,
    BLOCK: tl.constexpr,
):
    """Scatter fast path for a reduction over the last dim (inner_size == 1).

    Every row stores exactly one element, so a block of rows can be handled by
    one program without the per-row programs that dominate launch time.
    """
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = offsets < n_rows
    selected = tl.load(indices + offsets, mask=valid, other=0)
    grad = tl.load(grad_values + offsets, mask=valid, other=0.0)
    dst = offsets.to(tl.int64) * reduction_size + selected
    tl.store(out + dst, grad, mask=valid)


@libentry()
@triton.jit
def median_dim_bwd_scatter_kernel(
    grad_values,
    indices,
    out,
    reduction_size,
    inner_size,
    n_inner_blocks,
    BLOCK: tl.constexpr,
):
    """``value_selecting_reduction_backward`` for the saved median index.

    ``out`` is pre-zeroed, so each program only stores the elements the
    forward selected.  ``outer``/block are derived from the one-dimensional
    program id, which keeps the element addressing affine (no per-element
    div/mod) and avoids program_id(1).
    """
    pid = tl.program_id(0)
    outer = pid // n_inner_blocks
    block = pid % n_inner_blocks
    offsets = block * BLOCK + tl.arange(0, BLOCK)
    valid = offsets < inner_size
    src = outer * inner_size + offsets
    selected = tl.load(indices + src, mask=valid, other=0)
    grad = tl.load(grad_values + src, mask=valid, other=0.0)
    dst = outer * (reduction_size * inner_size) + selected * inner_size + offsets
    tl.store(out + dst, grad, mask=valid)


def _median_bwd_launch_config(n_elements):
    config = _MEDIAN_BWD_LAUNCH_CACHE.get(n_elements)
    if config is None:
        block = triton.next_power_of_2(n_elements)
        config = (block, min(32, max(1, block // 128)))
        _MEDIAN_BWD_LAUNCH_CACHE[n_elements] = config
    return config


def _median_flat_backward(grad_output, flat, value):
    n_elements = flat.numel()
    grad_input = torch.empty_like(flat)
    if n_elements == 0:
        return grad_input
    with torch_device_fn.device(flat.device):
        if n_elements <= _MEDIAN_BWD_SINGLE_PROGRAM:
            block, num_warps = _median_bwd_launch_config(n_elements)
            median_bwd_small_kernel[(1,)](
                flat,
                grad_output,
                value,
                grad_input,
                n_elements,
                BLOCK=block,
                num_warps=num_warps,
            )
        else:
            n_parts = triton.cdiv(n_elements, _MEDIAN_BWD_BLOCK)
            parts = torch.empty(n_parts, dtype=torch.int32, device=flat.device)
            total = torch.empty((), dtype=torch.int32, device=flat.device)
            grid = (n_parts,)
            median_bwd_count_kernel[grid](
                flat,
                value,
                parts,
                n_elements,
                BLOCK=_MEDIAN_BWD_BLOCK,
                num_warps=4,
            )
            median_bwd_reduce_parts_kernel[(1,)](
                parts,
                total,
                n_parts,
                BLOCK=1024,
                num_warps=4,
            )
            median_bwd_write_kernel[grid](
                flat,
                grad_output,
                value,
                total,
                grad_input,
                n_elements,
                BLOCK=_MEDIAN_BWD_BLOCK,
                num_warps=4,
            )
    return grad_input


def _median_dim_backward(grad_values, indices, input_shape, reduction_size, inner_size):
    if len(input_shape) == 0:
        # 0-dim input: mean/median over dim 0 is the identity
        return grad_values.clone()
    grad_input = torch.zeros(
        input_shape, dtype=grad_values.dtype, device=grad_values.device
    )
    if grad_input.numel() == 0:
        return grad_input
    grad_values = _stage_flat(grad_values)
    indices = _stage_flat(indices)
    with torch_device_fn.device(grad_values.device):
        if inner_size == 1:
            # One store per row: a per-row grid costs more in CTA launch than
            # the stores themselves for the common (M, N) dim=1 reduction.
            n_rows = indices.numel()
            block = 1024
            median_dim_bwd_row_kernel[(triton.cdiv(n_rows, block),)](
                grad_values,
                indices,
                grad_input,
                reduction_size,
                n_rows,
                BLOCK=block,
                num_warps=4,
            )
            return grad_input
        outer_count = indices.numel() // inner_size
        block = max(32, min(256, triton.next_power_of_2(inner_size)))
        n_inner_blocks = triton.cdiv(inner_size, block)
        median_dim_bwd_scatter_kernel[(outer_count * n_inner_blocks,)](
            grad_values,
            indices,
            grad_input,
            reduction_size,
            inner_size,
            n_inner_blocks,
            BLOCK=block,
            num_warps=min(8, max(1, block // 32)),
        )
    return grad_input


def _stage_flat(t):
    if not t.is_contiguous():
        staged = torch.empty(t.shape, dtype=t.dtype, device=t.device)
        _gems_copy_(staged, t)
        t = staged
    return t.view(-1)


def _median_flat_for_backward(inp):
    flat = inp.reshape(-1)
    if not flat.is_contiguous():
        staged = torch.empty(flat.shape, dtype=flat.dtype, device=flat.device)
        _gems_copy_(staged, flat)
        flat = staged
    return flat


class _Median(torch.autograd.Function):
    """Autograd entry for the global reduction ``median``.

    ATen distributes the incoming scalar gradient over every element equal to
    the median (``evenly_distribute_backward``); NaN elements match a NaN
    median.
    """

    @staticmethod
    def forward(ctx, inp):
        logger.debug("GEMS_KUNLUNXIN MEDIAN_FORWARD")
        flat = _median_flat_for_backward(inp)
        value = _median_flat_impl(flat)
        ctx.input_shape = tuple(inp.shape)
        ctx.save_for_backward(flat, value)
        return value

    @staticmethod
    def backward(ctx, grad_output):
        logger.debug("GEMS_KUNLUNXIN MEDIAN_BACKWARD")
        flat, value = ctx.saved_tensors
        if torch.is_grad_enabled() and grad_output.requires_grad:
            weights = _median_flat_backward(torch.ones_like(grad_output), flat, value)
            return weights.reshape(ctx.input_shape) * grad_output
        grad_input = _median_flat_backward(grad_output, flat, value)
        return grad_input.reshape(ctx.input_shape)


class _MedianDim(torch.autograd.Function):
    """Autograd entry for ``median(input, dim, keepdim)``.

    ``indices`` carries no gradient; the gradient of ``values`` is scattered
    back to the element each saved index selected.
    """

    @staticmethod
    def forward(ctx, inp, dim, keepdim):
        logger.debug("GEMS_KUNLUNXIN MEDIAN_DIM_FORWARD")
        values, indices = _median_dim_impl(inp, dim, keepdim)
        ctx.input_shape = tuple(inp.shape)
        ctx.reduction_size = inp.shape[dim] if inp.ndim else 0
        ctx.inner_size = math.prod(inp.shape[dim + 1 :]) if inp.ndim else 1
        ctx.axis = dim
        ctx.mark_non_differentiable(indices)
        ctx.save_for_backward(indices)
        return values, indices

    @staticmethod
    def backward(ctx, grad_values, grad_indices):
        logger.debug("GEMS_KUNLUNXIN MEDIAN_DIM_BACKWARD")
        (indices,) = ctx.saved_tensors
        higher = torch.is_grad_enabled() and grad_values.requires_grad
        grad_input = _median_dim_backward(
            torch.ones_like(grad_values) if higher else grad_values,
            indices,
            ctx.input_shape,
            ctx.reduction_size,
            ctx.inner_size,
        )
        if higher:
            if grad_values.ndim < len(ctx.input_shape):
                grad_values = grad_values.unsqueeze(ctx.axis)
            grad_input = grad_input * grad_values
        return grad_input, None, None


def _median_dim_impl(inp, dim, keepdim, out=None):
    dim = _normalize_dim(dim, inp.ndim)

    if inp.ndim == 0:
        if out is None:
            values = inp.clone()
            indices = torch.zeros((), dtype=torch.long, device=inp.device)
        else:
            values, indices = out
            values.copy_(inp)
            indices.zero_()
        return MedianResult(values=values, indices=indices)

    shape = list(inp.shape)
    N = shape[dim]
    out_shape = shape[:dim] + shape[dim + 1 :]
    M = math.prod(out_shape)

    keepdim_shape = shape.copy()
    keepdim_shape[dim] = 1
    output_shape = keepdim_shape if keepdim else out_shape

    if N == 0:
        if M != 0:
            raise IndexError(
                f"median(): Expected reduction dim {dim} to have non-zero size."
            )
        if out is None:
            values = torch.empty(output_shape, dtype=inp.dtype, device=inp.device)
            indices = torch.empty(output_shape, dtype=torch.long, device=inp.device)
        else:
            values, indices = out
        return MedianResult(values=values, indices=indices)

    if out is None:
        # The select kernels emit flat (M,) rows, so stage in keepdim layout
        # and squeeze afterwards when keepdim=False.
        values = torch.empty(keepdim_shape, dtype=inp.dtype, device=inp.device)
        indices = torch.empty(keepdim_shape, dtype=torch.long, device=inp.device)
    else:
        values, indices = out
        if tuple(values.shape) != tuple(output_shape):
            values = values.resize_(output_shape)
        if tuple(indices.shape) != tuple(output_shape):
            indices = indices.resize_(output_shape)

    if M == 0:
        if out is None and not keepdim:
            values = torch.squeeze(values, dim)
            indices = torch.squeeze(indices, dim)
        return MedianResult(values=values, indices=indices)

    with torch_device_fn.device(inp.device):
        rows = _reduction_rows(inp, dim, M, N)
        out_values, out_indices = _median_key_select(rows, N)
        # The select kernels emit flat (M,) rows; reshape to the destination
        # buffer shape before the Triton copy so keepdim outputs (e.g. (9, 1))
        # do not rely on right-aligned broadcasting, which aten._copy_from
        # rejects.  The buffer is keepdim_shape when out is None and
        # output_shape otherwise, so reshape to values.shape in both cases.
        _gems_copy_(values, out_values.reshape(values.shape))
        _gems_copy_(indices, out_indices.reshape(indices.shape))

    if out is None and not keepdim:
        values = torch.squeeze(values, dim)
        indices = torch.squeeze(indices, dim)

    return MedianResult(values=values, indices=indices)


def _write_flat_out(out, result):
    """Write the 0-d scalar result into ``out`` following the ``.out`` contract.

    The reduction kernels produce a ``(1,)`` vector before it is squeezed, so a
    direct ``_copy_from`` into a 0-d ``out`` fails with "expand ... to size=[]".
    Materialise the scalar first and use the Triton copy instead.  Like ATen,
    resize ``out`` when its shape does not match the required output shape.
    """
    if tuple(out.shape) != tuple(result.shape):
        out.resize_as_(result)
    _gems_copy_(out, result)
    return out


_FAST_FLAT_DTYPES = (
    torch.float16,
    torch.bfloat16,
    torch.float32,
    torch.int8,
    torch.uint8,
    torch.int16,
    torch.int32,
)
_FAST_FLAT_MAX_N = 4096


def _median_flat_fast(flat, n, out):
    block_n = max(64, triton.next_power_of_2(n))
    if out is None:
        values = torch.empty((), dtype=flat.dtype, device=flat.device)
    else:
        values = out
        if tuple(values.shape) != ():
            values.resize_(())
    with torch_device_fn.device(flat.device):
        median_flat_select_kernel[(1,)](
            flat,
            values,
            n,
            block_n,
            32,
            num_warps=4,
            num_stages=1,
            buffer_size_limit=2048,
        )
    return values


def _median_flat_impl(inp, out=None):
    if inp.numel() == 0:
        result = _empty_flat_result(inp)
        if out is not None:
            return _write_flat_out(out, result)
        return result

    n = inp.numel()
    if inp.is_contiguous():
        flat = inp
    else:
        flat = inp.reshape(-1)
        if not flat.is_contiguous():
            # ``reshape`` may return a strided view (e.g. a ``[:, ::2]`` slice is
            # flattenable with stride 2).  The select kernels assume unit-stride
            # rows, so they would read the raw storage instead of the logical row.
            # Stage the values into a contiguous buffer with the Triton copy.
            staged = torch.empty(flat.shape, dtype=flat.dtype, device=flat.device)
            _gems_copy_(staged, flat)
            flat = staged
    if inp.dtype in _FAST_FLAT_DTYPES and n <= _FAST_FLAT_MAX_N:
        return _median_flat_fast(flat, n, out)
    result = _median_dim_impl(flat.reshape(-1), 0, False).values
    if out is None:
        return result
    return _write_flat_out(out, result)


def median(inp):
    logger.debug("GEMS_KUNLUNXIN MEDIAN")
    if inp.numel() != 0:
        _check_supported_dtype(inp)
    if torch.is_grad_enabled() and inp.requires_grad:
        return _Median.apply(inp)
    return _median_flat_impl(inp)


def median_out(inp, *, out):
    logger.debug("GEMS_KUNLUNXIN MEDIAN_OUT")
    if inp.numel() != 0:
        _check_supported_dtype(inp)
    if out.dtype != inp.dtype:
        raise RuntimeError(
            f"median(): Expected out tensor to have dtype {inp.dtype}, but got {out.dtype}"
        )
    if out.device != inp.device:
        raise RuntimeError(
            "median(): Expected out tensor to be on the same device as the input"
        )
    return _median_flat_impl(inp, out=out)


def _resolve_dim_name(inp, dim):
    if isinstance(dim, str):
        try:
            return inp.names.index(dim), True
        except ValueError:
            raise RuntimeError(f"median(): dim '{dim}' not found in input names")
    return dim, False


def median_dim(inp, dim=-1, keepdim=False):
    logger.debug("GEMS_KUNLUNXIN MEDIAN_DIM")
    # An empty result has no element to reduce, so the dtype restriction that
    # makes complex median unsupported does not apply here.  `median` and
    # `median_out` below already guard the check this way.
    if inp.numel() != 0:
        _check_supported_dtype(inp)
    dim_res, dim_was_name = _resolve_dim_name(inp, dim)
    if torch.is_grad_enabled() and inp.requires_grad:
        canonical_dim = _normalize_dim(dim_res, inp.ndim)
        values, indices = _MedianDim.apply(
            inp.rename(None) if dim_was_name else inp, canonical_dim, keepdim
        )
        if dim_was_name:
            names = list(inp.names)
            if keepdim:
                out_names = tuple(names)
            else:
                out_names = tuple(names[:canonical_dim] + names[canonical_dim + 1 :])
            values = values.rename(*out_names)
            indices = indices.rename(*out_names)
        return MedianResult(values=values, indices=indices)
    if dim_was_name:
        names = list(inp.names)
        result = _median_dim_impl(inp.rename(None), dim_res, keepdim)
        if keepdim:
            out_names = tuple(names)
        else:
            out_names = tuple(names[:dim_res] + names[dim_res + 1 :])
        result = MedianResult(
            values=result.values.rename(*out_names),
            indices=result.indices.rename(*out_names),
        )
        return result
    return _median_dim_impl(inp, dim_res, keepdim)


def median_dim_values(inp, dim=-1, keepdim=False, *, values, indices):
    logger.debug("GEMS_KUNLUNXIN MEDIAN_DIM_VALUES")
    # Same empty-result exemption as `median_dim` above.
    if inp.numel() != 0:
        _check_supported_dtype(inp)
    if values.dtype != inp.dtype:
        raise RuntimeError(
            f"median(): Expected 'values' tensor to have dtype {inp.dtype}, but got {values.dtype}"
        )
    if indices.dtype != torch.long:
        raise RuntimeError(
            f"median(): Expected 'indices' tensor to have dtype torch.int64, but got {indices.dtype}"
        )
    if values.device != inp.device or indices.device != inp.device:
        raise RuntimeError(
            "median(): Expected 'values' and 'indices' tensors to be on the same device as the input"
        )
    dim_res, _ = _resolve_dim_name(inp, dim)
    return _median_dim_impl(inp, dim_res, keepdim, out=(values, indices))
