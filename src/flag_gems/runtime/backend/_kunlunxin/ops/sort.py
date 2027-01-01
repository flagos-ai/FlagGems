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
import os

import torch
import triton
import triton.language as tl

from flag_gems.ops.sort import index_autograd
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

from .topk import _get_finfo_val, _get_iinfo_val, argsort

logger = logging.getLogger(__name__)


def unwrap_if_constexpr(o):
    return o.value if isinstance(o, tl.constexpr) else o


@tl.constexpr
def get_int_t(num_bits: tl.constexpr, signed: tl.constexpr) -> tl.dtype:
    num_bits = unwrap_if_constexpr(num_bits)
    signed = unwrap_if_constexpr(signed)
    return tl.core.get_int_dtype(num_bits, signed)


@tl.constexpr
def one_zeros(num_bits: tl.constexpr) -> int:
    num_bits = unwrap_if_constexpr(num_bits)
    return 1 << (num_bits - 1)


@tl.constexpr
def zero_ones(num_bits: tl.constexpr) -> int:
    num_bits = unwrap_if_constexpr(num_bits)
    return (1 << (num_bits - 1)) - 1


@triton.jit
def uint_to_uint(x, descending: tl.constexpr = False):
    out = ~x if descending else x
    return out


@triton.jit
def int_to_uint(x, descending: tl.constexpr = False):
    num_bits: tl.constexpr = x.dtype.primitive_bitwidth
    udtype = get_int_t(num_bits, False)
    ux = tl.cast(x, udtype, bitcast=True)
    if descending:
        # 0111111....1
        bit_mask: tl.constexpr = zero_ones(num_bits)
        bit_mask_tensor = tl.full((), value=bit_mask, dtype=udtype)
        out = ux ^ bit_mask_tensor
    else:
        # 1000000...0
        sign_bit_mask: tl.constexpr = one_zeros(num_bits)
        sign_bit_mask_tensor = tl.full((), value=sign_bit_mask, dtype=udtype)
        out = ux ^ sign_bit_mask_tensor
    return out


@triton.jit
def floating_to_uint(x, descending: tl.constexpr = False):
    num_bits: tl.constexpr = x.dtype.primitive_bitwidth
    udtype = get_int_t(num_bits, False)
    ux = x.to(udtype, bitcast=True)

    # torch's sort treats -0.0 and +0.0 as equal, so both must map to the same
    # radix key. Canonicalise the negative-zero bit pattern with a bitwise
    # comparison: a float comparison cannot be used because the backend
    # miscompiles `-0.0 == 0`.
    neg_zero = tl.full((), value=one_zeros(num_bits), dtype=udtype)
    ux = tl.where(ux == neg_zero, tl.full((), value=0, dtype=udtype), ux)

    sign_bit_mask_v: tl.constexpr = one_zeros(num_bits)
    sign_bit_mask = tl.full((), value=sign_bit_mask_v, dtype=udtype)
    rshift_bits = tl.full((), value=num_bits - 1, dtype=udtype)
    all_ones = ~tl.full((), value=0, dtype=udtype)
    mask = tl.where((ux >> rshift_bits) != 0, all_ones, sign_bit_mask)
    if descending:
        out = ux ^ (~mask)
    else:
        out = ux ^ mask
    # All NaNs compare equal in torch's sort and are placed after every number
    # ascending (before every number descending), so they need one extreme key
    # regardless of their sign bit.
    is_nan = x != x
    if descending:
        out = tl.where(is_nan, tl.full((), value=0, dtype=udtype), out)
    else:
        out = tl.where(is_nan, all_ones, out)
    return out.to(udtype, bitcast=True)


@triton.jit
def convert_to_uint_preverse_order(x: tl.tensor, descending: tl.constexpr = False):
    if x.dtype.is_floating():
        if x.dtype == tl.bfloat16:
            x = x.to(tl.float32)
        out = floating_to_uint(x, descending)
    elif x.dtype.is_int_signed():
        out = int_to_uint(x, descending)
    elif x.dtype.is_int_unsigned():
        out = uint_to_uint(x, descending)
    return out


@triton.jit
def count_kernel(
    x_ptr,
    counts_ptr,  # Output: [M, R_PAD] int32, bin-major: bin * GRID_N + block
    M,
    N,
    bit_offset,
    num_bins: tl.constexpr,
    BLOCK_N: tl.constexpr,
    descending: tl.constexpr,
    GRID_N: tl.constexpr,
    R_PAD: tl.constexpr,
):

    pid = tl.program_id(0)

    row_idx = pid // GRID_N
    block_idx = pid % GRID_N

    row_start = row_idx * N
    n_offset = block_idx * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = n_offset < N

    # Masked loads on XPU can still issue the tail address.  Clamp inactive
    # lanes to the last real element and use the mask only for the histogram
    # predicate.
    n_offset_safe = tl.minimum(n_offset, N - 1)
    val = tl.load(x_ptr + row_start + n_offset_safe)
    val_u = convert_to_uint_preverse_order(val, descending)

    bfe_mask = num_bins - 1
    key = (val_u >> bit_offset) & bfe_mask

    counts_row = counts_ptr + row_idx * R_PAD + block_idx
    for i in range(num_bins):
        bin_mask = (key == i) & mask
        count = tl.sum(bin_mask.to(tl.int32))
        tl.store(counts_row + i * GRID_N, count)


@libentry()
@triton.jit
def bin_prefix_kernel(
    counts_ptr,  # [M, R_PAD] int32 (bin-major histogram)
    offsets_ptr,  # [M, R_PAD] int32 (exclusive prefix sums)
    R: tl.constexpr,  # num_bins * GRID_N valid entries per row
    R_PAD: tl.constexpr,  # padded row pitch, multiple of TILE
    TILE: tl.constexpr,
):
    row = tl.program_id(0)
    base = row * R_PAD
    carry = tl.zeros([TILE], tl.int32)
    for start in range(0, R_PAD, TILE):
        offs = start + tl.arange(0, TILE)
        v = tl.load(counts_ptr + base + offs)
        v = tl.where(offs < R, v, 0)
        inclusive = tl.cumsum(v, axis=0)
        tl.store(offsets_ptr + base + offs, inclusive - v + carry)
        carry += tl.sum(v, axis=0)


@triton.jit
def scatter_kernel(
    x_ptr,
    x_out_ptr,
    idx_in_ptr,
    idx_out_ptr,
    global_offsets_ptr,
    M,
    N,
    bit_offset,
    num_bins: tl.constexpr,
    BLOCK_N: tl.constexpr,
    descending: tl.constexpr,
    GRID_N: tl.constexpr,
    R_PAD: tl.constexpr,
):
    pid = tl.program_id(0)
    row_idx = pid // GRID_N
    block_idx = pid % GRID_N

    row_start = row_idx * N
    n_offset = block_idx * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = n_offset < N

    n_offset_safe = tl.minimum(n_offset, N - 1)
    val = tl.load(x_ptr + row_start + n_offset_safe)
    val_u = convert_to_uint_preverse_order(val, descending)

    idx = tl.load(idx_in_ptr + row_start + n_offset_safe)

    bfe_mask = num_bins - 1
    key = (val_u >> bit_offset) & bfe_mask

    lane = tl.arange(0, BLOCK_N)
    dest_idx = (lane - BLOCK_N).to(tl.int64)

    offsets_row = global_offsets_ptr + row_idx * R_PAD + block_idx
    for i in range(num_bins):
        bin_mask = (key == i) & mask
        local_rank = tl.cumsum(tl.where(bin_mask, 1, 0), axis=0) - 1

        global_start = tl.load(offsets_row + i * GRID_N)

        dest_idx = tl.where(
            bin_mask,
            (row_start + global_start + local_rank).to(tl.int64),
            dest_idx,
        )

    tl.store(x_out_ptr + dest_idx, val)
    tl.store(idx_out_ptr + dest_idx, idx)


@libentry()
@triton.jit
def init_sort_buffers_kernel(
    source, values, indices, total, N, BLOCK_SIZE: tl.constexpr
):
    offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < total
    tl.store(values + offsets, tl.load(source + offsets, mask=mask), mask=mask)
    tl.store(indices + offsets, offsets % N, mask=mask)


def radix_sort_low_mem(arr, k_bits=4, descending=False):
    original_shape = arr.shape
    N = arr.shape[-1]
    arr = arr.reshape(-1, N)
    M = arr.shape[0]

    _env_block_n = os.environ.get("GEMS_XPU_RADIX_BLOCK_N")
    if _env_block_n:
        BLOCK_N = int(_env_block_n)
    else:
        BLOCK_N = min(4096, max(64, triton.next_power_of_2(N)))
    grid_n = triton.cdiv(N, BLOCK_N)
    grid = (M * grid_n,)

    _HEAD_PAD = BLOCK_N
    _TAIL_PAD = 256
    _keepalive = []

    def _padded(dtype):
        buf = torch.empty(_HEAD_PAD + M * N + _TAIL_PAD, device=arr.device, dtype=dtype)
        _keepalive.append(buf)
        return buf[_HEAD_PAD : _HEAD_PAD + M * N].view(M, N)

    arr_in = _padded(arr.dtype)
    arr_out = _padded(arr.dtype)
    idx_in = _padded(torch.int64)
    idx_out = _padded(torch.int64)

    index_block = 256
    with torch_device_fn.device(arr.device):
        init_sort_buffers_kernel[(triton.cdiv(M * N, index_block),)](
            arr, arr_in, idx_in, M * N, N, BLOCK_SIZE=index_block
        )

    dtype = arr.dtype
    num_bits = 1
    if dtype == torch.bool:
        pass
    elif dtype == torch.bfloat16:
        num_bits = 4 * 8
    else:
        num_bits = arr.element_size() * 8
    num_passes = (num_bits + k_bits - 1) // k_bits
    num_bins = 2**k_bits

    r = num_bins * grid_n
    tile_r = max(64, min(4096, triton.next_power_of_2(r)))
    r_pad = triton.cdiv(r, tile_r) * tile_r

    with torch_device_fn.device(arr.device):
        counts = torch.empty(M * r_pad, device=arr.device, dtype=torch.int32)
        global_offsets = torch.empty(M * r_pad, device=arr.device, dtype=torch.int32)

        for p in range(num_passes):
            bit_offset = p * k_bits
            count_kernel[grid](
                arr_in,
                counts,
                M,
                N,
                bit_offset,
                num_bins,
                BLOCK_N,
                descending,
                GRID_N=grid_n,
                R_PAD=r_pad,
            )

            bin_prefix_kernel[(M,)](
                counts,
                global_offsets,
                R=r,
                R_PAD=r_pad,
                TILE=tile_r,
            )

            scatter_kernel[grid](
                arr_in,
                arr_out,
                idx_in,
                idx_out,
                global_offsets,
                M,
                N,
                bit_offset,
                num_bins,
                BLOCK_N,
                descending,
                GRID_N=grid_n,
                R_PAD=r_pad,
            )

            arr_in, arr_out = arr_out, arr_in
            idx_in, idx_out = idx_out, idx_in

    return arr_in.reshape(original_shape), idx_in.reshape(original_shape)


def _check_dim(dim, ndim):
    """Reject out-of-range dims exactly like torch (also for 0-d inputs)."""
    if dim < -max(ndim, 1) or dim >= max(ndim, 1):
        raise IndexError(
            f"Dimension out of range (expected to be in range of "
            f"[{-max(ndim, 1)}, {max(ndim, 1) - 1}], but got {dim})"
        )


# ---------------------------------------------------------------------------
# Packed radix path: one data-dependent (gather) store per element per pass.
#
# NOTE(kunlunxin): the value+index chain above issues TWO data-dependent stores
# per element per pass (value + int64 index), and a data-dependent (gather)
# store is the most expensive operation on this backend: each one serialises a
# DMA behind llvm_xpu.mfence.  Packing (transformed key, column) into a single
# 64-bit word cuts the scatter to ONE gather store per element per pass, and
# the low 32 bits holding the column make (key, column) the stable order, so
# no separate stable-index bookkeeping is needed.
#
# Layout: packed = (uint64(key_u32) << 32) | uint64(column).  The radix digits
# are read from the high half only (`32 + key_base + p * k_bits`), so the
# column bits never take part in the ordering but are carried along for free.
# Key width per dtype (key_base, key_bits):
#   fp16 / int16 : (0, 16)  - transform yields a 16-bit key
#   bf16         : (16, 16) - widened to fp32 in-kernel, low 16 mantissa bits
#                             are always zero, so only bits 16..31 carry data
#   fp32 / int32 : (0, 32)
# ---------------------------------------------------------------------------


@triton.jit
def _u32_to_f32(u32, descending: tl.constexpr):
    sign = u32 >> 31
    if descending:
        bits = tl.where((sign == 1), u32, u32 ^ tl.full((), 0x7FFFFFFF, tl.uint32))
    else:
        bits = tl.where((sign == 1), u32 ^ tl.full((), 0x80000000, tl.uint32), ~u32)
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def _u16_to_f16(u16, descending: tl.constexpr):
    sign = u16 >> 15
    if descending:
        bits = tl.where((sign == 1), u16, u16 ^ tl.full((), 0x7FFF, tl.uint16))
    else:
        bits = tl.where((sign == 1), u16 ^ tl.full((), 0x8000, tl.uint16), ~u16)
    return bits.to(tl.float16, bitcast=True)


_SRC_CODE = {
    torch.float32: 0,
    torch.bfloat16: 1,
    torch.float16: 2,
    torch.int32: 3,
    torch.int16: 4,
    torch.bool: 5,
}

_KEY_LAYOUT = {
    torch.float32: (0, 32),
    torch.bfloat16: (16, 16),
    torch.float16: (0, 16),
    torch.int32: (0, 32),
    torch.int16: (0, 16),
}


@triton.jit
def uint_to_value(u: tl.tensor, src_code: tl.constexpr, descending: tl.constexpr):
    if src_code == 0:
        return _u32_to_f32(u, descending)
    elif src_code == 1:
        return _u32_to_f32(u, descending).to(tl.bfloat16)
    elif src_code == 2:
        return _u16_to_f16((u & 0xFFFF).to(tl.uint16), descending)
    elif src_code == 3:
        if descending:
            bits = u ^ tl.full((), 0x7FFFFFFF, tl.uint32)
        else:
            bits = u ^ tl.full((), 0x80000000, tl.uint32)
        return bits.to(tl.int32, bitcast=True)
    elif src_code == 4:
        u16 = (u & 0xFFFF).to(tl.uint16)
        if descending:
            bits = u16 ^ tl.full((), 0x7FFF, tl.uint16)
        else:
            bits = u16 ^ tl.full((), 0x8000, tl.uint16)
        return bits.to(tl.int16, bitcast=True)
    else:
        return (u & 1).to(tl.int1)


@triton.jit
def _pack_key_value(raw16_ptr, val, val_u, idx, col, src_code: tl.constexpr):
    col_u = col.to(tl.uint64)
    if src_code == 1:
        # bf16: radix reads bits 48..63.  Keep the original bf16 bits in
        # bits 32..47 (unused by the radix digits) so unpack can restore
        # -0.0 signs and NaN payloads without reloading the source.  The raw
        # bits are loaded through an int16 view because Triton's bf16 type
        # cannot be bitcast to a 16-bit integer directly.
        orig = tl.load(raw16_ptr + idx).to(tl.uint64) & 0xFFFF
        key16 = (val_u >> 16).to(tl.uint64)
        return (key16 << 48) | (orig << 32) | col_u
    elif src_code == 2:
        # fp16: radix reads bits 32..47.  Store the original bits in 48..63,
        # which the radix passes never inspect.
        orig = val.to(tl.uint16, bitcast=True).to(tl.uint64)
        key16 = val_u.to(tl.uint64) & 0xFFFF
        return (orig << 48) | (key16 << 32) | col_u
    else:
        return (val_u.to(tl.uint32).to(tl.uint64) << 32) | col_u


@triton.jit
def build_packed_kernel(
    arr_ptr,
    raw16_ptr,
    packed_ptr,
    M,
    N,
    TRASH,
    BLOCK_N: tl.constexpr,
    descending: tl.constexpr,
    GRID_N: tl.constexpr,
    EVEN: tl.constexpr,
    src_code: tl.constexpr,
):
    pid = tl.program_id(0)
    row_idx = pid // GRID_N
    block_idx = pid % GRID_N
    row_start = row_idx * N
    n_offset = block_idx * BLOCK_N + tl.arange(0, BLOCK_N)
    if EVEN:
        # NOTE(kunlunxin): `tl.minimum(n_offset, N - 1)` (needed only for a
        # partial tail block) makes the offset analysis give up on the affine
        # range and issues one DMA per lane: measured 2.06 ns/element for this
        # kernel vs 0.05 ns/element with the plain affine index (40x).  So the
        # whole radix chain is specialised on `N % BLOCK_N == 0`.
        elem = row_start + n_offset
        val = tl.load(arr_ptr + elem)
        val_u = convert_to_uint_preverse_order(val, descending)
        packed = _pack_key_value(raw16_ptr, val, val_u, elem, n_offset, src_code)
        tl.store(packed_ptr + elem, packed)
    else:
        n_safe = tl.minimum(n_offset, N - 1)
        elem = row_start + n_safe
        val = tl.load(arr_ptr + elem)
        val_u = convert_to_uint_preverse_order(val, descending)
        packed = _pack_key_value(raw16_ptr, val, val_u, elem, n_safe, src_code)
        # NOTE(kunlunxin): store with the *clamped* index and no mask.  A masked
        # (or `tl.where`-redirected) store over a piecewise-affine index vector is
        # coalesced into one block DMA here, which drops the redirect and lets the
        # tail lanes of row r stomp slot 0 of row r + 1.  Clamping is idempotent:
        # every tail lane writes the value of element N - 1, exactly like the
        # active lane that owns that slot.
        elem_safe = row_start + n_safe
        tl.store(packed_ptr + elem_safe, packed)


@triton.jit
def count_packed_kernel(
    p_ptr,
    counts_ptr,
    M,
    N,
    bit_offset,
    num_bins: tl.constexpr,
    BLOCK_N: tl.constexpr,
    GRID_N: tl.constexpr,
    R_PAD: tl.constexpr,
    EVEN: tl.constexpr,
):
    pid = tl.program_id(0)
    row_idx = pid // GRID_N
    block_idx = pid % GRID_N
    row_start = row_idx * N
    n_offset = block_idx * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = n_offset < N
    if EVEN:
        packed = tl.load(p_ptr + row_start + n_offset)
    else:
        packed = tl.load(p_ptr + row_start + tl.minimum(n_offset, N - 1))
    packed_u = packed.to(tl.uint64, bitcast=True)
    key = ((packed_u >> bit_offset) & (num_bins - 1)).to(tl.int32)
    if not EVEN:
        key = tl.where(mask, key, 0)
    counts_row = counts_ptr + row_idx * R_PAD + block_idx
    for i in range(num_bins):
        if EVEN:
            count = tl.sum((key == i).to(tl.int32))
        else:
            count = tl.sum(((key == i) & mask).to(tl.int32))
        tl.store(counts_row + i * GRID_N, count)


@triton.jit
def scatter_packed_kernel(
    p_ptr,
    p_out_ptr,
    global_offsets_ptr,
    M,
    N,
    TRASH,
    bit_offset,
    num_bins: tl.constexpr,
    BLOCK_N: tl.constexpr,
    GRID_N: tl.constexpr,
    R_PAD: tl.constexpr,
    EVEN: tl.constexpr,
):
    pid = tl.program_id(0)
    row_idx = pid // GRID_N
    block_idx = pid % GRID_N
    row_start = row_idx * N
    n_offset = block_idx * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = n_offset < N
    if EVEN:
        packed = tl.load(p_ptr + row_start + n_offset)
    else:
        packed = tl.load(p_ptr + row_start + tl.minimum(n_offset, N - 1))
    packed_u = packed.to(tl.uint64, bitcast=True)
    key = ((packed_u >> bit_offset) & (num_bins - 1)).to(tl.int32)
    if not EVEN:
        key = tl.where(mask, key, 0)

    # num_bins/4 uint64 words, each holding four 16-bit per-bin counters, so the
    # per-bin rank scan costs num_bins/4 scans instead of num_bins.
    w = key >> 2
    f = key & 3
    if EVEN:
        one = tl.full((), 1, tl.uint64) << (16 * f)
    else:
        one = tl.where(mask, tl.full((), 1, tl.uint64) << (16 * f), 0)
    s = tl.zeros((BLOCK_N,), tl.uint64)
    if num_bins >= 4:
        s = tl.where(w == 0, tl.cumsum(tl.where(w == 0, one, 0), axis=0), s)
        s = tl.where(w == 1, tl.cumsum(tl.where(w == 1, one, 0), axis=0), s)
        s = tl.where(w == 2, tl.cumsum(tl.where(w == 2, one, 0), axis=0), s)
        s = tl.where(w == 3, tl.cumsum(tl.where(w == 3, one, 0), axis=0), s)
    rank_incl = ((s >> (16 * f)) & 0xFFFF).to(tl.int32)

    offsets_row = global_offsets_ptr + row_idx * R_PAD + block_idx
    global_start = tl.load(offsets_row + key * GRID_N)
    if EVEN:
        # No `tl.where` redirect here: every lane is active, so the destination
        # stays a single per-lane DMA and is never mistaken for a block DMA.
        local_rank = rank_incl - 1
        dest = (row_start + global_start + local_rank).to(tl.int64)
    else:
        local_rank = tl.where(mask, rank_incl - 1, 0)
        dest = tl.where(
            mask,
            (row_start + global_start + local_rank).to(tl.int64),
            (TRASH + tl.arange(0, BLOCK_N)).to(tl.int64),
        )
    tl.store(p_out_ptr + dest, packed)


@triton.jit
def fused_pass_kernel(
    p_ptr,
    p_out_ptr,
    M,
    N,
    TRASH,
    bit_offset,
    num_bins: tl.constexpr,
    BLOCK_N: tl.constexpr,
    EVEN: tl.constexpr,
):
    """Whole-row (single block) pass: histogram + rank + scatter in one kernel."""
    pid = tl.program_id(0)
    row_start = pid * N
    n_offset = tl.arange(0, BLOCK_N)
    mask = n_offset < N
    if EVEN:
        packed = tl.load(p_ptr + row_start + n_offset)
    else:
        packed = tl.load(p_ptr + row_start + tl.minimum(n_offset, N - 1))
    packed_u = packed.to(tl.uint64, bitcast=True)
    key = ((packed_u >> bit_offset) & (num_bins - 1)).to(tl.int32)
    if not EVEN:
        key = tl.where(mask, key, 0)

    # num_bins/4 uint64 words hold four 16-bit per-bin counters each: the
    # histogram costs num_bins/4 sums and the per-bin rank scan num_bins/4
    # scans instead of num_bins of each.
    w = key >> 2
    f = key & 3
    if EVEN:
        one = tl.full((), 1, tl.uint64) << (16 * f)
    else:
        one = tl.where(mask, tl.full((), 1, tl.uint64) << (16 * f), 0)
    m0 = tl.where(w == 0, one, 0)
    m1 = tl.where(w == 1, one, 0)
    m2 = tl.where(w == 2, one, 0)
    m3 = tl.where(w == 3, one, 0)
    h0 = tl.sum(m0, axis=0)
    h1 = tl.sum(m1, axis=0)
    h2 = tl.sum(m2, axis=0)
    h3 = tl.sum(m3, axis=0)
    s0 = tl.cumsum(m0, axis=0)
    s1 = tl.cumsum(m1, axis=0)
    s2 = tl.cumsum(m2, axis=0)
    s3 = tl.cumsum(m3, axis=0)
    s = tl.where(w == 0, s0, tl.where(w == 1, s1, tl.where(w == 2, s2, s3)))
    rank_incl = ((s >> (16 * f)) & 0xFFFF).to(tl.int32)
    if EVEN:
        local_rank = rank_incl - 1
    else:
        local_rank = tl.where(mask, rank_incl - 1, 0)

    dest = (TRASH + tl.arange(0, BLOCK_N)).to(tl.int64)
    acc = tl.zeros((), tl.int64)
    for b in range(num_bins):
        if b < 4:
            h = h0
            bf = b
        elif b < 8:
            h = h1
            bf = b - 4
        elif b < 12:
            h = h2
            bf = b - 8
        else:
            h = h3
            bf = b - 12
        cbb = ((h >> (16 * bf)) & 0xFFFF).to(tl.int64)
        dest = tl.where(
            key == b,
            (row_start + acc + local_rank).to(tl.int64),
            dest,
        )
        acc += cbb
    if not EVEN:
        dest = tl.where(mask, dest, (TRASH + tl.arange(0, BLOCK_N)).to(tl.int64))
    tl.store(p_out_ptr + dest, packed)


@triton.jit
def unpack_packed_kernel(
    p32_ptr,
    arr_ptr,
    value_ptr,
    idx_ptr,
    M,
    N,
    TRASH,
    BLOCK_N: tl.constexpr,
    GRID_N: tl.constexpr,
    src_code: tl.constexpr,
    descending: tl.constexpr,
    EVEN: tl.constexpr,
):
    pid = tl.program_id(0)
    row_idx = pid // GRID_N
    block_idx = pid % GRID_N
    row_start = row_idx * N
    n_offset = block_idx * BLOCK_N + tl.arange(0, BLOCK_N)
    # Read the packed 64-bit words as 32-bit halves: the low half holds the
    # original column and the high half the transformed key (plus, for 16-bit
    # floats, the original element bits).  This also avoids a 64-bit shift in
    # the unpack stage, which the XPU compiler mis-types for blocks >= 256.
    if EVEN:
        elem = row_start + n_offset
        dest = elem.to(tl.int64)
    else:
        elem = row_start + tl.minimum(n_offset, N - 1)
        dest = elem.to(tl.int64)
    word = elem * 2
    col = tl.load(p32_ptr + word).to(tl.int64)
    high = tl.load(p32_ptr + word + 1).to(tl.uint32, bitcast=True)
    tl.store(idx_ptr + dest, col)
    if src_code == 1:
        # bf16: original bits live in bits 32..47 of the packed word and are
        # written through the int16 view of the value buffer.
        tl.store(value_ptr + dest, (high & 0xFFFF).to(tl.int16))
    elif src_code == 2:
        # fp16: original bits live in bits 48..63 of the packed word.
        value = ((high >> 16) & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True)
        tl.store(value_ptr + dest, value)
    else:
        value = uint_to_value(high, src_code, descending)
        if src_code == 0:
            # fp32: floating_to_uint maps -0.0 onto +0.0 and collapses every
            # NaN onto a single extreme key, so the key alone cannot rebuild
            # the original bit pattern.  Reload those elements from the source
            # row so values stay bit-identical to torch.sort's gather
            # semantics; ordinary elements keep using key reconstruction.
            if descending:
                zero_key: tl.constexpr = 0x7FFFFFFF
                nan_key: tl.constexpr = 0
            else:
                zero_key: tl.constexpr = 0x80000000
                nan_key: tl.constexpr = 0xFFFFFFFF
            zero_key_t = tl.full((), value=zero_key, dtype=tl.uint32)
            nan_key_t = tl.full((), value=nan_key, dtype=tl.uint32)
            is_special = (high == zero_key_t) | (high == nan_key_t)
            original = tl.load(arr_ptr + row_start + col, mask=is_special, other=value)
            value = tl.where(is_special, original, value)
        tl.store(value_ptr + dest, value)


def radix_sort_packed(arr, k_bits=4, descending=False, key_base=0, key_bits=32):
    original_shape = arr.shape
    N = arr.shape[-1]
    arr = arr.reshape(-1, N)
    M = arr.shape[0]

    _env_block_n = os.environ.get("GEMS_XPU_RADIX_BLOCK_N")
    if _env_block_n:
        BLOCK_N = int(_env_block_n)
    else:
        BLOCK_N = min(4096, max(64, triton.next_power_of_2(N)))
    grid_n = triton.cdiv(N, BLOCK_N)
    grid = (M * grid_n,)
    trash = M * N
    # Every kernel in the chain clamps the index to N - 1 so that a partial
    # tail block stays in bounds, but that clamp defeats the affine-offset
    # analysis and costs 40-70x on the pure streaming kernels (see the note in
    # build_packed_kernel).  When N is a whole number of blocks there is no
    # tail at all, so compile the unmasked/affine variant instead.
    even = (N % BLOCK_N) == 0

    num_passes = triton.cdiv(key_bits, k_bits)
    num_bins = 2**k_bits

    _HEAD_PAD = BLOCK_N
    _TAIL_PAD = BLOCK_N
    _keepalive = []

    def _padded(dtype):
        buf = torch.empty(_HEAD_PAD + M * N + _TAIL_PAD, device=arr.device, dtype=dtype)
        _keepalive.append(buf)
        return buf[_HEAD_PAD : _HEAD_PAD + M * N].view(M, N)

    packed_in = _padded(torch.int64)
    packed_out = _padded(torch.int64)
    values = _padded(arr.dtype)
    indices = _padded(torch.int64)
    src_code = _SRC_CODE[arr.dtype]
    # bf16 carries its raw bits through the packed word via an int16 view
    # (metadata-only) so unpack can restore -0.0 and NaN payloads exactly.
    is_bf16 = src_code == 1
    raw16 = arr.view(torch.int16) if is_bf16 else arr
    value_store = values.view(torch.int16) if is_bf16 else values

    with torch_device_fn.device(arr.device):
        build_packed_kernel[grid](
            arr,
            raw16,
            packed_in,
            M,
            N,
            trash,
            BLOCK_N,
            descending,
            GRID_N=grid_n,
            EVEN=even,
            src_code=src_code,
        )
        if grid_n == 1:
            for p in range(num_passes):
                fused_pass_kernel[(M,)](
                    packed_in,
                    packed_out,
                    M,
                    N,
                    trash,
                    32 + key_base + p * k_bits,
                    num_bins,
                    BLOCK_N,
                    EVEN=even,
                )
                packed_in, packed_out = packed_out, packed_in
        else:
            r = num_bins * grid_n
            tile_r = max(64, min(4096, triton.next_power_of_2(r)))
            r_pad = triton.cdiv(r, tile_r) * tile_r
            counts = torch.empty(M * r_pad, device=arr.device, dtype=torch.int32)
            global_offsets = torch.empty(
                M * r_pad, device=arr.device, dtype=torch.int32
            )
            for p in range(num_passes):
                bit_offset = 32 + key_base + p * k_bits
                count_packed_kernel[grid](
                    packed_in,
                    counts,
                    M,
                    N,
                    bit_offset,
                    num_bins,
                    BLOCK_N,
                    GRID_N=grid_n,
                    R_PAD=r_pad,
                    EVEN=even,
                )
                bin_prefix_kernel[(M,)](
                    counts,
                    global_offsets,
                    R=r,
                    R_PAD=r_pad,
                    TILE=tile_r,
                )
                scatter_packed_kernel[grid](
                    packed_in,
                    packed_out,
                    global_offsets,
                    M,
                    N,
                    trash,
                    bit_offset,
                    num_bins,
                    BLOCK_N,
                    GRID_N=grid_n,
                    R_PAD=r_pad,
                    EVEN=even,
                )
                packed_in, packed_out = packed_out, packed_in

        unpack_packed_kernel[grid](
            packed_in.view(torch.int32),
            arr,
            value_store,
            indices,
            M,
            N,
            trash,
            BLOCK_N,
            GRID_N=grid_n,
            src_code=src_code,
            descending=descending,
            EVEN=even,
        )

    return values.reshape(original_shape), indices.reshape(original_shape)


def _permute_copy_to_last(inp, dim):
    """Materialize a dim-last view as a contiguous tensor.

    The pointwise StridedBuffer copy mis-copies multi-row transposes such as
    (1025, 3) -> (3, 1025) (row 1+ read from the wrong offsets), so use the
    contiguous() copy path for every dtype.
    """
    order = [i for i in range(inp.ndim) if i != dim] + [dim]
    return inp.permute(order).contiguous(), order


def _permute_copy_from_last(inp, out_shape, order):
    """Copy a dim-last result into the original contiguous dimension order."""
    inv_order = [order.index(i) for i in range(len(order))]
    return inp.permute(inv_order).contiguous()


@libentry()
@triton.jit()
def sort_kernel(
    in_ptr,
    out_ptr,
    out_index_ptr,
    N: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    DESCENDING: tl.constexpr,
    IS_FLOAT: tl.constexpr,
):
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N
    offset = tl.program_id(0) * N + cols
    in_ptr += offset
    out_ptr += offset
    out_index_ptr += offset

    if IS_FLOAT:
        mask_val = _get_finfo_val(in_ptr.dtype.element_ty, return_max=not DESCENDING)
        in_val = tl.load(in_ptr, mask=mask, other=mask_val)
        in_val = tl.where(in_val.dtype.is_fp64(), in_val, in_val.to(tl.float32))
    else:
        mask_val = _get_iinfo_val(in_ptr.dtype.element_ty, return_max=not DESCENDING)
        in_val = tl.load(in_ptr, mask=mask, other=mask_val).to(tl.int32)
    index_val = tl.arange(0, BLOCK_SIZE)

    sorted_in_val, sorted_index_val = argsort(
        in_val, index_val, 0, descending=DESCENDING
    )
    tl.store(out_ptr, sorted_in_val, mask=mask)
    tl.store(out_index_ptr, sorted_index_val, mask=mask)


def sort(inp, dim=-1, descending=False):
    logger.debug("GEMS_KUNLUNXIN SORT")
    return sort_stable(inp, stable=True, dim=dim, descending=descending)


sort.attaches_autograd = True


def sort_stable(inp, *, stable, dim=-1, descending=False):
    logger.debug("GEMS_KUNLUNXIN SORT_STABLE")
    return index_autograd(
        "sort",
        _sort_stable_forward,
        [inp],
        {"stable": bool(stable), "dim": dim, "descending": descending},
    )


sort_stable.attaches_autograd = True


def _sort_stable_forward(inp, *, stable, dim=-1, descending=False):
    # We only implement stable radix sort here
    _ = stable
    _check_dim(dim, inp.ndim)
    if inp.ndim == 0:
        return inp.clone(), torch.zeros(inp.shape, dtype=torch.int64, device=inp.device)
    sort_elem_cnt = inp.shape[dim]
    if sort_elem_cnt == 0 or inp.numel() == 0 or sort_elem_cnt == 1:
        # Return fresh, non-aliasing outputs: torch.sort never aliases its
        # input, and IndexBackwardFunction's output must not share storage with
        # an input that may be mutated in-place after the forward pass.  The
        # indices are contiguous zeros because every element sorts to slot 0.
        return inp.clone(), torch.zeros(inp.shape, dtype=torch.int64, device=inp.device)

    if dim < 0:
        dim = dim + inp.ndim
    original_shape = inp.shape
    if dim != inp.ndim - 1:
        inp, order = _permute_copy_to_last(inp, dim)
    else:
        order = list(range(inp.ndim))
        inp = inp.contiguous()

    dtype = inp.dtype
    num_bits_per_pass = 1 if dtype == torch.bool else 4
    if dtype in _KEY_LAYOUT:
        key_base, key_bits = _KEY_LAYOUT[dtype]
        out, out_index = radix_sort_packed(
            inp, num_bits_per_pass, descending, key_base, key_bits
        )
    else:
        out, out_index = radix_sort_low_mem(inp, num_bits_per_pass, descending)

    if dim != len(order) - 1:
        out = _permute_copy_from_last(out, original_shape, order)
        out_index = _permute_copy_from_last(out_index, original_shape, order)
    return out, out_index
