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
from functools import lru_cache

import torch
import triton
import triton.experimental.tle as tle
import triton.language as tl
from triton.experimental.tle.language.dsa.ascend import custom_ops  # noqa: F401
from triton.runtime.driver import driver

from flag_gems.ops.median import (
    MedianResult,
    _anonymous,
    _canonical_dim,
    _has_names,
    _kept_names,
    _median_dim_backward,
    _name_to_dim,
    _raise_dim_dtype,
)
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)

_SORT_DTYPES = (
    torch.float16,
    torch.bfloat16,
    torch.float32,
    torch.int8,
    torch.uint8,
    torch.int16,
    torch.int32,
)
_SORT_MAX_LASTDIM_N = 4096
_SORT_MAX_STRIDED_N = 2048


@lru_cache(maxsize=8)
def _num_vector_cores(device_idx: int) -> int:
    props = driver.active.utils.get_device_properties(device_idx)
    return max(1, int(props.get("num_vectorcore") or props.get("num_aicore") or 1))


@triton.jit
def _mrg4(s, step: tl.constexpr, rep: tl.constexpr, out):
    s2: tl.constexpr = 2 * step
    s3: tl.constexpr = 3 * step
    return tle.dsa.ascend.raw(
        "mrgsort", s, 0, step, s2, s3, step, step, step, step, False, 15, rep, out=out
    )


@triton.jit
def _mrg2(s, off, half: tl.constexpr, out):
    return tle.dsa.ascend.raw(
        "mrgsort", s, off, off + half, 0, 0, half, half, 0, 0, False, 3, 1, out=out
    )


@triton.jit
def _decode_key_f32(key_f, sign_bit):
    return (key_f.to(tl.int32, bitcast=True) ^ sign_bit).to(tl.float32, bitcast=True)


@triton.jit
def _hw_sort_proposals(
    flat_in,
    idx_init,
    out_a,
    out_b,
    BATCH: tl.constexpr,
    BLOCK_N: tl.constexpr,
    DO_FINAL_2WAY: tl.constexpr,
):
    """Hardware sort32 + 4-way mrgsort cascade (buffers passed as tl.tensor)."""
    s = tle.dsa.ascend.raw(
        "sort32", flat_in, idx_init, BATCH * (BLOCK_N // 32), out=out_a
    )
    if BLOCK_N == 64:
        if DO_FINAL_2WAY:
            s = _mrg2(s, 0, 32, out_b)
    elif BLOCK_N >= 128:
        s = _mrg4(s, 32, BATCH * (BLOCK_N // 128), out_b)
        if BLOCK_N == 256:
            if DO_FINAL_2WAY:
                s = _mrg2(s, 0, 128, out_a)
        elif BLOCK_N >= 512:
            s = _mrg4(s, 128, BATCH * (BLOCK_N // 512), out_a)
            if BLOCK_N == 1024:
                if DO_FINAL_2WAY:
                    s = _mrg2(s, 0, 512, out_b)
            elif BLOCK_N >= 2048:
                s = _mrg4(s, 512, BATCH * (BLOCK_N // 2048), out_b)
                if BLOCK_N == 4096 and DO_FINAL_2WAY:
                    s = _mrg2(s, 0, 2048, out_a)
    return s


@triton.jit
def _int32_lo16_pass(
    row_raw,
    row_hi,
    med_hi,
    eq_mask,
    valid_n,
    offs_n,
    N,
    rank,
    idx_row,
    sign_bit,
    pad_bits,
    out_a,
    out_b,
    BLOCK_N: tl.constexpr,
):
    """Second-pass lo16 hardware sort when multiple elements share med_hi."""
    rem_rank = rank - tl.sum((valid_n & (row_hi < med_hi)).to(tl.int32), axis=0)
    lbits = (row_raw & 0xFFFF).to(tl.float32).to(tl.int32, bitcast=True)
    lkey_f = tl.where(eq_mask, lbits ^ sign_bit, pad_bits).to(tl.float32, bitcast=True)
    s2 = _hw_sort_proposals(lkey_f, idx_row, out_a, out_b, 1, BLOCK_N, True)
    med_lo = _decode_key_f32(tle.dsa.extract_element(s2, [2 * rem_rank]), sign_bit).to(
        tl.int32
    )
    out_val = (med_hi << 16) | med_lo
    out_idx = tl.min(tl.where(valid_n & (row_raw == out_val), offs_n, N), axis=0)
    return out_val, out_idx


@triton.jit
def _stream_order_key_i64(raw, valid, DTYPE_KIND: tl.constexpr):
    """Map loaded chunk to monotonic signed int64 keys and NaN mask."""
    i64_max = tl.full((), 9223372036854775807, dtype=tl.int64)
    f64_inf_bits = tl.full((), 9218868437227405312, dtype=tl.int64)
    if DTYPE_KIND == 0:
        d = raw.to(tl.float32)
        nm = valid & (d != d)
        bits = d.to(tl.int32, bitcast=True)
        bits = tl.where((bits & 0x7FFFFFFF) == 0, 0, bits)
        return (bits ^ ((bits >> 31) & 0x7FFFFFFF)).to(tl.int64), nm
    if DTYPE_KIND == 1:
        r64 = raw.to(tl.int64)
        mag = r64 & i64_max
        nm = valid & (mag > f64_inf_bits)
        canon = tl.where(mag == 0, 0, r64)
        return canon ^ ((canon >> 63) & i64_max), nm
    return raw.to(tl.int64), valid & False


@libentry()
@triton.jit(do_not_specialize=["M", "N"])
def _median_lastdim_tle_kernel(
    x_ptr,
    val_ptr,
    idx_ptr,
    M,
    N,
    BLOCK_N: tl.constexpr,
    IS_FLOAT: tl.constexpr,
    IS_INT32: tl.constexpr,
):
    """Dynamic last-dim median kernel using TLE hardware sort32 + mrgsort in UB."""
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    offs_n = tl.arange(0, BLOCK_N)
    valid_n = offs_n < N
    rank = (N - 1) // 2
    rank_slot = 2 * rank
    prev_slot = 2 * tl.maximum(rank - 1, 0)
    next_slot = 2 * tl.minimum(rank + 1, N - 1)
    sign_bit = tl.full((), -2147483648, dtype=tl.int32)
    # IEEE-754 -inf (0xFF800000): sorts after all finite negated keys in descending sort.
    pad_bits = tl.full((), -0x00800000, dtype=tl.int32)
    idx_init = offs_n.to(tl.uint32)
    buf_a = tle.dsa.alloc(
        [2 * BLOCK_N], dtype=tl.float32, mem_addr_space=tle.dsa.ascend.UB
    )
    buf_b = tle.dsa.alloc(
        [2 * BLOCK_N], dtype=tl.float32, mem_addr_space=tle.dsa.ascend.UB
    )

    for row in range(pid, M, nprog):
        base = x_ptr + row.to(tl.int64) * N
        raw = tl.load(base + offs_n, mask=valid_n, other=0)

        if IS_INT32:
            hi16 = raw >> 16
            hbits = hi16.to(tl.float32).to(tl.int32, bitcast=True)
            key_f = tl.where(valid_n, hbits ^ sign_bit, pad_bits).to(
                tl.float32, bitcast=True
            )
            s = _hw_sort_proposals(
                key_f,
                idx_init,
                tle.dsa.to_tensor(buf_a),
                tle.dsa.to_tensor(buf_b),
                1,
                BLOCK_N,
                True,
            )
            med_hi = _decode_key_f32(
                tle.dsa.extract_element(s, [rank_slot]), sign_bit
            ).to(tl.int32)
            eq_mask = valid_n & (hi16 == med_hi)
            if tl.sum(eq_mask.to(tl.int32), axis=0) == 1:
                out_idx = tl.min(tl.where(eq_mask, offs_n, N), axis=0)
                out_val = tl.load(base + out_idx)
            else:
                out_val, out_idx = _int32_lo16_pass(
                    raw,
                    hi16,
                    med_hi,
                    eq_mask,
                    valid_n,
                    offs_n,
                    N,
                    rank,
                    idx_init,
                    sign_bit,
                    pad_bits,
                    tle.dsa.to_tensor(buf_a),
                    tle.dsa.to_tensor(buf_b),
                    BLOCK_N,
                )
        else:
            data = raw.to(tl.float32)
            bits = data.to(tl.int32, bitcast=True)
            has_nan = False
            if IS_FLOAT:
                has_nan = (
                    tl.max(tl.where(valid_n, bits & 0x7FFFFFFF, 0), axis=0) > 0x7F800000
                )
            if IS_FLOAT and has_nan:
                out_idx = tl.min(tl.where(valid_n & (data != data), offs_n, N), axis=0)
                out_val = tl.load(base + out_idx)
            else:
                key_f = tl.where(valid_n, bits ^ sign_bit, pad_bits).to(
                    tl.float32, bitcast=True
                )
                s = _hw_sort_proposals(
                    key_f,
                    idx_init,
                    tle.dsa.to_tensor(buf_a),
                    tle.dsa.to_tensor(buf_b),
                    1,
                    BLOCK_N,
                    True,
                )
                med_key = tle.dsa.extract_element(s, [rank_slot])
                out_idx = tle.dsa.extract_element(s, [rank_slot + 1]).to(
                    tl.int32, bitcast=True
                )
                med_f = _decode_key_f32(med_key, sign_bit)
                prev_key = tle.dsa.extract_element(s, [prev_slot])
                next_key = tle.dsa.extract_element(s, [next_slot])
                has_tie = (
                    (out_idx >= N)
                    or ((rank > 0) and (prev_key == med_key))
                    or ((rank + 1 < N) and (next_key == med_key))
                )
                if has_tie:
                    out_idx = tl.min(
                        tl.where(valid_n & (data == med_f), offs_n, N), axis=0
                    )
                if IS_FLOAT and (med_f == 0.0):
                    out_val = tl.load(base + out_idx)
                else:
                    out_val = med_f.to(val_ptr.dtype.element_ty)
        tl.store(val_ptr + row, out_val)
        tl.store(idx_ptr + row, out_idx.to(tl.int64))


@libentry()
@triton.jit(do_not_specialize=["outer", "N", "inner"])
def _median_strided_tle_kernel(
    x_ptr,
    val_ptr,
    idx_ptr,
    outer,
    N,
    inner,
    BLOCK_I: tl.constexpr,
    SUB_B: tl.constexpr,
    BLOCK_N: tl.constexpr,
    IS_FLOAT: tl.constexpr,
    IS_INT32: tl.constexpr,
    IS_BYTE: tl.constexpr,
):
    """Dynamic strided (inner > 1) median kernel with coalesced loads, UB transpose,
    batched hardware sort32 + mrgsort, and coalesced vector stores."""
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    tiles_i = tl.cdiv(inner, BLOCK_I)
    total_tiles = outer * tiles_i
    offs_i = tl.arange(0, BLOCK_I)
    offs_n = tl.arange(0, BLOCK_N)
    valid_n = offs_n < N
    rank = (N - 1) // 2
    rank_slot = 2 * rank
    sign_bit = tl.full((), -2147483648, dtype=tl.int32)
    pad_bits = tl.full((), -0x00800000, dtype=tl.int32)

    if (BLOCK_N == 32) and (not IS_INT32):
        idx_init = (tl.arange(0, BLOCK_I * 32) & 31).to(tl.uint32)
        buf_a = tle.dsa.alloc(
            [BLOCK_I * 64], dtype=tl.float32, mem_addr_space=tle.dsa.ascend.UB
        )
        val_mask = tl.arange(0, 64)[None, :] == rank_slot
        for tid in range(pid, total_tiles, nprog):
            o = tid // tiles_i
            ti = tid % tiles_i
            i_idx = ti * BLOCK_I + offs_i
            valid_i = i_idx < inner
            base_o = x_ptr + o.to(tl.int64) * N * inner
            mask_2d = valid_n[:, None] & valid_i[None, :]
            data_2d = tl.load(
                base_o + offs_n[:, None].to(tl.int64) * inner + i_idx[None, :],
                mask=mask_2d,
                other=0,
            ).to(tl.float32)
            data_t = tl.trans(data_2d)
            valid_t = valid_i[:, None] & valid_n[None, :]
            bits = data_t.to(tl.int32, bitcast=True)
            any_nan = False
            if IS_FLOAT:
                any_nan = (
                    tl.max(
                        tl.reshape(
                            tl.where(valid_t, bits & 0x7FFFFFFF, 0), (BLOCK_I * 32,)
                        ),
                        axis=0,
                    )
                    > 0x7F800000
                )
                if any_nan:
                    bits = tl.where(valid_t & (data_t != data_t), 0x7F800000, bits)
            key_f = tl.where(valid_t, bits ^ sign_bit, pad_bits).to(
                tl.float32, bitcast=True
            )
            s = tle.dsa.ascend.raw(
                "sort32",
                tl.reshape(key_f, (BLOCK_I * 32,)),
                idx_init,
                BLOCK_I,
                out=tle.dsa.to_tensor(buf_a),
            )
            med_key = tl.sum(
                tl.where(val_mask, tl.reshape(s, (BLOCK_I, 64)), 0.0), axis=1
            )
            med_f = _decode_key_f32(med_key, sign_bit)
            out_idx = tl.min(
                tl.where(mask_2d & (data_2d == med_f[None, :]), offs_n[:, None], N),
                axis=0,
            )
            out_val = med_f.to(val_ptr.dtype.element_ty)
            if IS_FLOAT:
                need_reload = med_f == 0.0
                if any_nan:
                    nan_2d = mask_2d & (data_2d != data_2d)
                    first_nan = tl.min(tl.where(nan_2d, offs_n[:, None], N), axis=0)
                    has_nan = first_nan < N
                    out_idx = tl.where(has_nan, first_nan, out_idx)
                    need_reload = need_reload | has_nan
                if tl.max(need_reload.to(tl.int32), axis=0) != 0:
                    rval = tl.load(
                        base_o + out_idx.to(tl.int64) * inner + i_idx,
                        mask=valid_i & need_reload,
                        other=0.0,
                    )
                    out_val = tl.where(need_reload, rval, out_val)
            out_off = o.to(tl.int64) * inner + i_idx
            tl.store(val_ptr + out_off, out_val, mask=valid_i)
            tl.store(idx_ptr + out_off, out_idx.to(tl.int64), mask=valid_i)
        return

    NEED_2WAY: tl.constexpr = (BLOCK_N == 64) or (BLOCK_N == 256) or (BLOCK_N == 1024)
    prev_slot = 2 * tl.maximum(rank - 1, 0)
    next_slot = 2 * tl.minimum(rank + 1, N - 1)
    idx_init = (tl.arange(0, SUB_B * BLOCK_N) & (BLOCK_N - 1)).to(tl.uint32)
    idx_row = offs_n.to(tl.uint32)
    buf_a = tle.dsa.alloc(
        [SUB_B * 2 * BLOCK_N], dtype=tl.float32, mem_addr_space=tle.dsa.ascend.UB
    )
    buf_b = tle.dsa.alloc(
        [SUB_B * 2 * BLOCK_N], dtype=tl.float32, mem_addr_space=tle.dsa.ascend.UB
    )
    if NEED_2WAY or IS_INT32:
        buf_one = tle.dsa.alloc(
            [2 * BLOCK_N], dtype=tl.float32, mem_addr_space=tle.dsa.ascend.UB
        )
    if IS_INT32:
        buf_one_b = tle.dsa.alloc(
            [2 * BLOCK_N], dtype=tl.float32, mem_addr_space=tle.dsa.ascend.UB
        )

    for tid in range(pid, total_tiles, nprog):
        o = tid // tiles_i
        ti = tid % tiles_i
        i_idx = ti * BLOCK_I + offs_i
        valid_i = i_idx < inner
        base_o = x_ptr + o.to(tl.int64) * N * inner
        raw_2d = tl.load(
            base_o + offs_n[:, None].to(tl.int64) * inner + i_idx[None, :],
            mask=valid_n[:, None] & valid_i[None, :],
            other=0,
        )
        # Ascend hardware transpose and vsel require >=16-bit elements; widen 1-byte ints.
        raw_t = tl.trans(raw_2d.to(tl.float32)) if IS_BYTE else tl.trans(raw_2d)
        out_v = tl.zeros(
            (BLOCK_I,), dtype=tl.int32 if IS_BYTE else val_ptr.dtype.element_ty
        )
        out_i = tl.zeros((BLOCK_I,), dtype=tl.int64)
        i_end = tl.minimum(BLOCK_I, inner - ti * BLOCK_I)

        for sub in range(0, i_end, SUB_B):
            sub_raw = tle.dsa.extract_slice(raw_t, [sub, 0], [SUB_B, BLOCK_N], [1, 1])
            sub_end = tl.minimum(SUB_B, i_end - sub)

            if IS_INT32:
                hbits = (sub_raw >> 16).to(tl.float32).to(tl.int32, bitcast=True)
                hkey_f = tl.where(valid_n[None, :], hbits ^ sign_bit, pad_bits).to(
                    tl.float32, bitcast=True
                )
                s = _hw_sort_proposals(
                    tl.reshape(hkey_f, (SUB_B * BLOCK_N,)),
                    idx_init,
                    tle.dsa.to_tensor(buf_a),
                    tle.dsa.to_tensor(buf_b),
                    SUB_B,
                    BLOCK_N,
                    False,
                )
                for b in range(sub_end):
                    if NEED_2WAY:
                        rs = _mrg2(
                            s, b * BLOCK_N, BLOCK_N // 2, tle.dsa.to_tensor(buf_one)
                        )
                        med_hi_key = tle.dsa.extract_element(rs, [rank_slot])
                    else:
                        med_hi_key = tle.dsa.extract_element(
                            s, [b * (2 * BLOCK_N) + rank_slot]
                        )
                    med_hi = _decode_key_f32(med_hi_key, sign_bit).to(tl.int32)
                    row_raw = tl.reshape(
                        tle.dsa.extract_slice(sub_raw, [b, 0], [1, BLOCK_N], [1, 1]),
                        (BLOCK_N,),
                    )
                    row_hi = row_raw >> 16
                    eq_mask = valid_n & (row_hi == med_hi)
                    if tl.sum(eq_mask.to(tl.int32), axis=0) == 1:
                        idx_b = tl.min(tl.where(eq_mask, offs_n, N), axis=0)
                        val_b = tl.load(
                            base_o
                            + idx_b.to(tl.int64) * inner
                            + (ti * BLOCK_I + sub + b)
                        )
                    else:
                        val_b, idx_b = _int32_lo16_pass(
                            row_raw,
                            row_hi,
                            med_hi,
                            eq_mask,
                            valid_n,
                            offs_n,
                            N,
                            rank,
                            idx_row,
                            sign_bit,
                            pad_bits,
                            tle.dsa.to_tensor(buf_one),
                            tle.dsa.to_tensor(buf_one_b),
                            BLOCK_N,
                        )
                    lane_mask = offs_i == (sub + b)
                    out_v = tl.where(lane_mask, val_b, out_v)
                    out_i = tl.where(lane_mask, idx_b.to(tl.int64), out_i)
            else:
                data_s = sub_raw if IS_BYTE else sub_raw.to(tl.float32)
                # Materialize bits in UB to decouple fp32 extract_slice on CANN 9.1.
                bits = tl.where(valid_n[None, :], data_s.to(tl.int32, bitcast=True), 0)
                any_nan_s = False
                if IS_FLOAT:
                    any_nan_s = (
                        tl.max(
                            tl.reshape(bits & 0x7FFFFFFF, (SUB_B * BLOCK_N,)), axis=0
                        )
                        > 0x7F800000
                    )
                    if any_nan_s:
                        bits = tl.where(
                            valid_n[None, :] & (data_s != data_s), 0x7F800000, bits
                        )
                key_f = tl.where(valid_n[None, :], bits ^ sign_bit, pad_bits).to(
                    tl.float32, bitcast=True
                )
                s = _hw_sort_proposals(
                    tl.reshape(key_f, (SUB_B * BLOCK_N,)),
                    idx_init,
                    tle.dsa.to_tensor(buf_a),
                    tle.dsa.to_tensor(buf_b),
                    SUB_B,
                    BLOCK_N,
                    False,
                )
                for b in range(sub_end):
                    if NEED_2WAY:
                        src = _mrg2(
                            s, b * BLOCK_N, BLOCK_N // 2, tle.dsa.to_tensor(buf_one)
                        )
                        roff = 0
                    else:
                        src = s
                        roff = b * (2 * BLOCK_N)
                    med_key = tle.dsa.extract_element(src, [roff + rank_slot])
                    idx_b = tle.dsa.extract_element(src, [roff + rank_slot + 1]).to(
                        tl.int32, bitcast=True
                    )
                    prev_key = tle.dsa.extract_element(src, [roff + prev_slot])
                    next_key = tle.dsa.extract_element(src, [roff + next_slot])
                    med_f = _decode_key_f32(med_key, sign_bit)
                    lane_nan = False
                    if IS_FLOAT and any_nan_s:
                        row_d = tl.reshape(
                            tle.dsa.extract_slice(data_s, [b, 0], [1, BLOCK_N], [1, 1]),
                            (BLOCK_N,),
                        )
                        first_nan_b = tl.min(
                            tl.where(valid_n & (row_d != row_d), offs_n, N), axis=0
                        )
                        lane_nan = first_nan_b < N
                        if lane_nan:
                            idx_b = first_nan_b
                    if not lane_nan:
                        has_tie = (
                            (idx_b >= N)
                            or ((rank > 0) and (prev_key == med_key))
                            or ((rank + 1 < N) and (next_key == med_key))
                        )
                        if has_tie:
                            row_d = tl.reshape(
                                tle.dsa.extract_slice(
                                    data_s, [b, 0], [1, BLOCK_N], [1, 1]
                                ),
                                (BLOCK_N,),
                            )
                            idx_b = tl.min(
                                tl.where(valid_n & (row_d == med_f), offs_n, N), axis=0
                            )
                    if IS_FLOAT and (lane_nan or (med_f == 0.0)):
                        val_b = tl.load(
                            base_o
                            + idx_b.to(tl.int64) * inner
                            + (ti * BLOCK_I + sub + b)
                        )
                    elif IS_BYTE:
                        val_b = med_f.to(tl.int32)
                    else:
                        val_b = med_f.to(val_ptr.dtype.element_ty)
                    lane_mask = offs_i == (sub + b)
                    out_v = tl.where(lane_mask, val_b, out_v)
                    out_i = tl.where(lane_mask, idx_b.to(tl.int64), out_i)
        out_off = o.to(tl.int64) * inner + i_idx
        tl.store(
            val_ptr + out_off,
            out_v.to(val_ptr.dtype.element_ty) if IS_BYTE else out_v,
            mask=valid_i,
        )
        tl.store(idx_ptr + out_off, out_i, mask=valid_i)


@libentry()
@triton.jit(do_not_specialize=["M", "N"])
def _median_stream_select_tle_kernel(
    x_ptr,
    val_ptr,
    idx_ptr,
    M,
    N,
    TILE_N: tl.constexpr,
    DTYPE_KIND: tl.constexpr,
    SEARCH_BITS: tl.constexpr,
):
    """Streaming TLE selection kernel for arbitrary large N (>4096), bool, and 64-bit dtypes.

    DTYPE_KIND: 0=fp16/bf16/fp32, 1=fp64(int64 view), 2=integers, 3=bool.
    """
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    offs = tl.arange(0, TILE_N).to(tl.int64)
    nchunks = tl.cdiv(N, TILE_N)
    rank = (N - 1) // 2
    n_i64 = N.to(tl.int64)
    i64_max = tl.full((), 9223372036854775807, dtype=tl.int64)
    i64_min = tl.full((), -9223372036854775808, dtype=tl.int64)

    for row in range(pid, M, nprog):
        base = x_ptr + row.to(tl.int64) * N
        if DTYPE_KIND == 3:
            false_cnt = tl.full((), 0, dtype=tl.int64)
            first_false = n_i64
            first_true = n_i64
            for c in tle.dsa.pipeline(0, nchunks, 1, num_stages=2):
                cols = c.to(tl.int64) * TILE_N + offs
                valid = cols < n_i64
                d = tl.load(base + cols, mask=valid, other=False) != 0
                fm = valid & (~d)
                tm = valid & d
                false_cnt += tl.sum(fm.to(tl.int32), axis=0).to(tl.int64)
                first_false = tl.minimum(
                    first_false, tl.min(tl.where(fm, cols, n_i64), axis=0)
                )
                first_true = tl.minimum(
                    first_true, tl.min(tl.where(tm, cols, n_i64), axis=0)
                )
            med_val = rank.to(tl.int64) >= false_cnt
            tl.store(val_ptr + row, med_val)
            tl.store(idx_ptr + row, tl.where(med_val, first_true, first_false))
        else:
            first_nan = n_i64
            lo = i64_max
            hi = i64_min
            for c in tle.dsa.pipeline(0, nchunks, 1, num_stages=2):
                cols = c.to(tl.int64) * TILE_N + offs
                valid = cols < n_i64
                raw = tl.load(base + cols, mask=valid, other=0)
                keys, nm = _stream_order_key_i64(raw, valid, DTYPE_KIND)
                if DTYPE_KIND <= 1:
                    first_nan = tl.minimum(
                        first_nan, tl.min(tl.where(nm, cols, n_i64), axis=0)
                    )
                fin = valid & (~nm) if DTYPE_KIND <= 1 else valid
                lo = tl.minimum(lo, tl.min(tl.where(fin, keys, i64_max), axis=0))
                hi = tl.maximum(hi, tl.max(tl.where(fin, keys, i64_min), axis=0))
            if (DTYPE_KIND <= 1) and (first_nan < n_i64):
                out_idx = first_nan
            else:
                for _step in range(SEARCH_BITS):
                    if lo < hi:
                        mid = (lo >> 1) + (hi >> 1) + (lo & hi & 1)
                        le_cnt = tl.full((), 0, dtype=tl.int64)
                        max_le = lo
                        min_gt = hi
                        for c in tle.dsa.pipeline(0, nchunks, 1, num_stages=2):
                            cols = c.to(tl.int64) * TILE_N + offs
                            valid = cols < n_i64
                            raw = tl.load(base + cols, mask=valid, other=0)
                            keys, _nm = _stream_order_key_i64(raw, valid, DTYPE_KIND)
                            le_m = valid & (keys <= mid)
                            gt_m = valid & (keys > mid)
                            le_cnt += tl.sum(le_m.to(tl.int32), axis=0).to(tl.int64)
                            max_le = tl.maximum(
                                max_le, tl.max(tl.where(le_m, keys, lo), axis=0)
                            )
                            min_gt = tl.minimum(
                                min_gt, tl.min(tl.where(gt_m, keys, hi), axis=0)
                            )
                        if le_cnt > rank:
                            hi = max_le
                        else:
                            lo = min_gt
                out_idx = n_i64
                for c in tle.dsa.pipeline(0, nchunks, 1, num_stages=2):
                    cols = c.to(tl.int64) * TILE_N + offs
                    valid = cols < n_i64
                    raw = tl.load(base + cols, mask=valid, other=0)
                    keys, _nm = _stream_order_key_i64(raw, valid, DTYPE_KIND)
                    out_idx = tl.minimum(
                        out_idx,
                        tl.min(tl.where(valid & (keys == lo), cols, n_i64), axis=0),
                    )
            tl.store(val_ptr + row, tl.load(base + out_idx))
            tl.store(idx_ptr + row, out_idx)


def _strided_tile_config(block_n: int, elem_bytes: int, is_int32: bool):
    """Choose UB-safe (BLOCK_I, SUB_B) from continuous hardware byte capacity."""
    if block_n == 32 and not is_int32:
        return 64, 64
    eff_bytes = 4 if elem_bytes == 1 else elem_bytes
    if block_n <= 256:
        return (32 if eff_bytes <= 2 else 16), 8
    if block_n == 512:
        return (32 if eff_bytes <= 2 else 16), 4
    if block_n == 1024:
        return (16 if eff_bytes <= 2 else 8), (2 if not is_int32 else 1)
    return (8 if eff_bytes <= 2 else 4), 1


def _run_lastdim_sort(rows, output_shape):
    width = rows.shape[-1]
    num_rows = rows.numel() // width
    dtype, device = rows.dtype, rows.device
    values = torch.empty(output_shape, dtype=dtype, device=device)
    indices = torch.empty(output_shape, dtype=torch.int64, device=device)
    with torch_device_fn.device(device):
        _median_lastdim_tle_kernel[
            (min(num_rows, _num_vector_cores(device.index or 0)),)
        ](
            rows.reshape(num_rows, width),
            values.reshape(num_rows),
            indices.reshape(num_rows),
            num_rows,
            width,
            BLOCK_N=max(32, triton.next_power_of_2(width)),
            IS_FLOAT=dtype.is_floating_point,
            IS_INT32=dtype == torch.int32,
        )
    return values, indices


def _run_stream_select(rows, output_shape):
    width = rows.shape[-1]
    num_rows = rows.numel() // width
    dtype, device = rows.dtype, rows.device
    values = torch.empty(output_shape, dtype=dtype, device=device)
    indices = torch.empty(output_shape, dtype=torch.int64, device=device)
    src_arg, val_arg = rows.reshape(num_rows, width), values.reshape(num_rows)
    if dtype == torch.bool:
        dtype_kind, tile_n, search_bits = 3, 4096, 1
    elif dtype == torch.float64:
        dtype_kind, tile_n, search_bits = 1, 2048, 64
        src_arg, val_arg = src_arg.view(torch.int64), val_arg.view(torch.int64)
    elif dtype in (torch.float16, torch.bfloat16, torch.float32):
        dtype_kind, tile_n, search_bits = 0, 2048, 32
    else:
        dtype_kind, tile_n, search_bits = 2, 2048, dtype.itemsize * 8
    with torch_device_fn.device(device):
        _median_stream_select_tle_kernel[
            (min(num_rows, _num_vector_cores(device.index or 0)),)
        ](
            src_arg,
            val_arg,
            indices.reshape(num_rows),
            num_rows,
            width,
            TILE_N=tile_n,
            DTYPE_KIND=dtype_kind,
            SEARCH_BITS=search_bits,
        )
    return values, indices


def _run_movedim(work, dim, keepdim, runner):
    rows = torch.movedim(work, dim, -1).contiguous()
    values, indices = runner(rows, rows.shape[:-1])
    if keepdim:
        values = torch.movedim(values.unsqueeze(-1), -1, dim)
        indices = torch.movedim(indices.unsqueeze(-1), -1, dim)
    return values, indices


class _AscendMedianDim(torch.autograd.Function):
    """Autograd entry for Ascend ``median_dim``."""

    @staticmethod
    def forward(ctx, inp, dim, keepdim):
        values, indices = median_dim(inp.detach(), dim, keepdim)
        ctx.input_shape = tuple(inp.shape)
        ctx.reduction_size = inp.shape[dim] if inp.ndim else 0
        ctx.inner_size = math.prod(inp.shape[dim + 1 :]) if inp.ndim else 1
        ctx.mark_non_differentiable(indices)
        ctx.save_for_backward(indices)
        return values, indices

    @staticmethod
    def backward(ctx, grad_values, grad_indices):
        (indices,) = ctx.saved_tensors
        grad_input = _median_dim_backward(
            grad_values, indices, ctx.input_shape, ctx.reduction_size, ctx.inner_size
        )
        return grad_input, None, None


def median_dim(inp, dim=0, keepdim=False):
    """Ascend Triton-TLE implementation of ``torch.median(input, dim, keepdim)``."""
    logger.debug("GEMS_ASCEND MEDIAN_DIM")

    if isinstance(dim, str):
        dim = _name_to_dim(inp, dim)
    dim = _canonical_dim(inp.ndim, dim)

    if torch.is_grad_enabled() and inp.requires_grad:
        values, indices = _AscendMedianDim.apply(inp, dim, keepdim)
        return MedianResult(values, indices)

    names = inp.names if _has_names(inp) else None
    work = _anonymous(inp)
    if work.ndim == 0:
        if work.dtype.is_complex:
            _raise_dim_dtype(work.dtype)
        return MedianResult(
            values=work.clone(),
            indices=torch.zeros((), dtype=torch.int64, device=work.device),
        )
    if work.shape[dim] == 0:
        raise IndexError(
            f"median(): Expected reduction dim {dim} to have non-zero size."
        )

    output_shape = list(work.shape)
    if keepdim:
        output_shape[dim] = 1
    else:
        del output_shape[dim]
    output_names = _kept_names(names, dim, keepdim)

    if work.numel() == 0:
        values = torch.empty(output_shape, dtype=work.dtype, device=work.device)
        indices = torch.empty(output_shape, dtype=torch.int64, device=work.device)
    else:
        if work.dtype.is_complex:
            _raise_dim_dtype(work.dtype)
        if not work.is_contiguous():
            work = work.contiguous()

        reduction_size = work.shape[dim]
        outer = math.prod(work.shape[:dim])
        inner = math.prod(work.shape[dim + 1 :])
        dtype, device = work.dtype, work.device
        use_hw_sort = dtype in _SORT_DTYPES
        max_lastdim_n = 2048 if dtype == torch.int32 else _SORT_MAX_LASTDIM_N

        if use_hw_sort and inner == 1 and reduction_size <= max_lastdim_n:
            # A trailing unit dimension still leaves the reduction axis away
            # from the physical last dimension.  Flatten outer/reduction so
            # the last-dimension kernels see the true reduction width.
            values, indices = _run_lastdim_sort(
                work.reshape(outer, reduction_size), output_shape
            )
        elif use_hw_sort and inner > 1 and reduction_size <= _SORT_MAX_STRIDED_N:
            block_n = max(32, triton.next_power_of_2(reduction_size))
            is_int32 = dtype == torch.int32
            block_i, sub_b = _strided_tile_config(block_n, dtype.itemsize, is_int32)
            values = torch.empty(output_shape, dtype=dtype, device=device)
            indices = torch.empty(output_shape, dtype=torch.int64, device=device)
            total_tiles = outer * triton.cdiv(inner, block_i)
            ncores = _num_vector_cores(device.index or 0)
            with torch_device_fn.device(device):
                _median_strided_tle_kernel[(min(total_tiles, ncores),)](
                    work.reshape(-1),
                    values.reshape(-1),
                    indices.reshape(-1),
                    outer,
                    reduction_size,
                    inner,
                    BLOCK_I=block_i,
                    SUB_B=sub_b,
                    BLOCK_N=block_n,
                    IS_FLOAT=dtype.is_floating_point,
                    IS_INT32=is_int32,
                    IS_BYTE=dtype.itemsize == 1,
                )
        elif use_hw_sort and reduction_size <= max_lastdim_n:
            values, indices = _run_movedim(work, dim, keepdim, _run_lastdim_sort)
        elif inner == 1:
            values, indices = _run_stream_select(
                work.reshape(outer, reduction_size), output_shape
            )
        else:
            values, indices = _run_movedim(work, dim, keepdim, _run_stream_select)

    if output_names is not None:
        values = values.refine_names(*output_names)
        indices = indices.refine_names(*output_names)

    return MedianResult(values=values, indices=indices)
