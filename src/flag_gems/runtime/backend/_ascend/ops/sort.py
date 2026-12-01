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

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)
_MAX_RADIX_PROGS = 4096


@tl.constexpr
def _get_int_t(num_bits: tl.constexpr, signed: tl.constexpr) -> tl.dtype:
    nb = num_bits.value if isinstance(num_bits, tl.constexpr) else num_bits
    sg = signed.value if isinstance(signed, tl.constexpr) else signed
    return tl.core.get_int_dtype(nb, sg)


@tl.constexpr
def _sign_mask_val(num_bits: tl.constexpr) -> int:
    nb = num_bits.value if isinstance(num_bits, tl.constexpr) else num_bits
    return 1 << (nb - 1)


@tl.constexpr
def _low_mask_val(num_bits: tl.constexpr) -> int:
    nb = num_bits.value if isinstance(num_bits, tl.constexpr) else num_bits
    return (1 << (nb - 1)) - 1


@triton.jit
def _convert_to_uint(x, descending: tl.constexpr = False):
    if x.dtype.is_floating():
        num_bits: tl.constexpr = x.dtype.primitive_bitwidth
        sdtype = _get_int_t(num_bits, True)
        udtype = _get_int_t(num_bits, False)
        sx = x.to(sdtype, bitcast=True)
        ux = x.to(udtype, bitcast=True)
        sign_bit = tl.full((), value=_sign_mask_val(num_bits), dtype=udtype)
        rshift = tl.full((), value=num_bits - 1, dtype=sdtype)
        mask = sign_bit | (sx >> rshift).to(udtype, bitcast=True)
        return ux ^ (~mask) if descending else ux ^ mask
    elif x.dtype.is_int_signed():
        num_bits: tl.constexpr = x.dtype.primitive_bitwidth
        udtype = _get_int_t(num_bits, False)
        ux = tl.cast(x, udtype, bitcast=True)
        if descending:
            bmask = tl.full((), value=_low_mask_val(num_bits), dtype=udtype)
            return ux ^ bmask
        else:
            smask = tl.full((), value=_sign_mask_val(num_bits), dtype=udtype)
            return ux ^ smask
    else:
        return ~x if descending else x


@libentry()
@triton.jit(
    do_not_specialize=["bit_offset", "M", "N", "grid_n", "total_tiles", "n_progs"]
)
def _radix_block_hist_kernel(
    arr_ptr,
    block_hist_ptr,
    bit_offset,
    M,
    N,
    grid_n,
    total_tiles,
    n_progs,
    TILE_N: tl.constexpr,
    DESCENDING: tl.constexpr,
):
    pid = tl.program_id(0)
    n_i64 = tl.zeros([], dtype=tl.int64) + N
    grid_n_i64 = tl.zeros([], dtype=tl.int64) + grid_n
    for tile_id in range(pid, total_tiles, n_progs):
        pid_m = tile_id // grid_n
        pid_n = tile_id % grid_n
        m_i64 = pid_m.to(tl.int64)
        n_off = pid_n.to(tl.int64) * TILE_N + tl.arange(0, TILE_N).to(tl.int64)
        mask = n_off < n_i64
        arr = tl.load(arr_ptr + m_i64 * n_i64 + n_off, mask=mask)
        arr_u = _convert_to_uint(arr, DESCENDING)
        shift = tl.zeros([], dtype=arr_u.dtype) + bit_offset
        mask15 = tl.full((), 15, dtype=arr_u.dtype)
        key = ((arr_u >> shift) & mask15).to(tl.int32)
        hist_base = m_i64 * (16 * grid_n_i64) + pid_n.to(tl.int64)
        for b in range(16):
            m_b = mask & (key == b)
            cnt = tl.sum(m_b.to(tl.int32), axis=0)
            tl.store(block_hist_ptr + hist_base + b * grid_n_i64, cnt)


@libentry()
@triton.jit(do_not_specialize=["M", "K", "n_progs"])
def _radix_exclusive_prefix_sum_kernel(
    hist_ptr,
    ex_offsets_ptr,
    M,
    K,
    n_progs,
    TILE_K: tl.constexpr,
):
    pid = tl.program_id(0)
    k_i64 = tl.zeros([], dtype=tl.int64) + K
    for row in range(pid, M, n_progs):
        row_base = row.to(tl.int64) * k_i64
        running = tl.zeros([], dtype=tl.int64)
        for start in range(0, K, TILE_K):
            offs = start.to(tl.int64) + tl.arange(0, TILE_K).to(tl.int64)
            mask = offs < k_i64
            vals = tl.load(hist_ptr + row_base + offs, mask=mask, other=0).to(tl.int64)
            inc = tl.cumsum(vals, axis=0)
            exc = running + inc - vals
            tl.store(ex_offsets_ptr + row_base + offs, exc, mask=mask)
            running += tl.sum(vals, axis=0)


@libentry()
@triton.jit(
    do_not_specialize=["bit_offset", "M", "N", "grid_n", "total_tiles", "n_progs"]
)
def _radix_block_scatter_kernel(
    arr_in_ptr,
    idx_in_ptr,
    arr_out_ptr,
    idx_out_ptr,
    ex_offsets_ptr,
    bit_offset,
    M,
    N,
    grid_n,
    total_tiles,
    n_progs,
    TILE_N: tl.constexpr,
    DESCENDING: tl.constexpr,
):
    pid = tl.program_id(0)
    n_i64 = tl.zeros([], dtype=tl.int64) + N
    grid_n_i64 = tl.zeros([], dtype=tl.int64) + grid_n
    for tile_id in range(pid, total_tiles, n_progs):
        pid_m = tile_id // grid_n
        pid_n = tile_id % grid_n
        m_i64 = pid_m.to(tl.int64)
        n_off = pid_n.to(tl.int64) * TILE_N + tl.arange(0, TILE_N).to(tl.int64)
        mask = n_off < n_i64
        src_off = m_i64 * n_i64 + n_off
        arr = tl.load(arr_in_ptr + src_off, mask=mask)
        idx = tl.load(idx_in_ptr + src_off, mask=mask)
        arr_u = _convert_to_uint(arr, DESCENDING)
        shift = tl.zeros([], dtype=arr_u.dtype) + bit_offset
        mask15 = tl.full((), 15, dtype=arr_u.dtype)
        key = ((arr_u >> shift) & mask15).to(tl.int32)
        off_base = m_i64 * (16 * grid_n_i64) + pid_n.to(tl.int64)
        row_out_base = m_i64 * n_i64
        for b in range(16):
            m_b = mask & (key == b)
            base = tl.load(ex_offsets_ptr + off_base + b * grid_n_i64).to(tl.int64)
            local_rank = tl.cumsum(m_b.to(tl.int32), axis=0) - 1
            safe_pos = tl.where(m_b, base + local_rank.to(tl.int64), 0)
            dst = row_out_base + safe_pos
            tl.store(arr_out_ptr + dst, arr, mask=m_b)
            tl.store(idx_out_ptr + dst, idx, mask=m_b)


def _radix_sort_ascend(arr: torch.Tensor, descending: bool = False):
    orig_shape = arr.shape
    n = orig_shape[-1]
    if n == 0:
        return arr.clone(), torch.empty(
            orig_shape, dtype=torch.int64, device=arr.device
        )
    if n == 1:
        return arr.clone(), torch.zeros(
            orig_shape, dtype=torch.int64, device=arr.device
        )

    orig_dtype = arr.dtype
    work_in = arr.to(torch.uint8) if orig_dtype == torch.bool else arr.clone()
    num_bits = 1 if orig_dtype == torch.bool else (work_in.element_size() * 8)
    n_passes = 1 if orig_dtype == torch.bool else ((num_bits + 3) // 4)

    m = work_in.numel() // n
    if m == 0:
        return arr.clone(), torch.empty(
            orig_shape, dtype=torch.int64, device=arr.device
        )

    tile_n = 256
    grid_n = triton.cdiv(n, tile_n)
    total_tiles = m * grid_n
    n_progs = min(total_tiles, _MAX_RADIX_PROGS)

    with torch_device_fn.device(arr.device):
        idx_in = (
            torch.arange(0, n, dtype=torch.int64, device=arr.device)
            .broadcast_to(orig_shape)
            .contiguous()
        )
        work_out = torch.empty_like(work_in)
        idx_out = torch.empty_like(idx_in)
        block_hist = torch.empty((m, 16, grid_n), device=arr.device, dtype=torch.int32)
        ex_offsets = torch.empty((m, 16, grid_n), device=arr.device, dtype=torch.int64)
        k_bins = 16 * grid_n
        prefix_progs = min(m, _MAX_RADIX_PROGS)

        for p_idx in range(n_passes):
            bit_offset = p_idx * 4
            _radix_block_hist_kernel[(n_progs,)](
                work_in,
                block_hist,
                bit_offset,
                m,
                n,
                grid_n,
                total_tiles,
                n_progs,
                TILE_N=tile_n,
                DESCENDING=descending,
            )
            _radix_exclusive_prefix_sum_kernel[(prefix_progs,)](
                block_hist,
                ex_offsets,
                m,
                k_bins,
                prefix_progs,
                TILE_K=256,
            )
            _radix_block_scatter_kernel[(n_progs,)](
                work_in,
                idx_in,
                work_out,
                idx_out,
                ex_offsets,
                bit_offset,
                m,
                n,
                grid_n,
                total_tiles,
                n_progs,
                TILE_N=tile_n,
                DESCENDING=descending,
            )
            torch_device_fn.current_stream().synchronize()
            work_in, work_out = work_out, work_in
            idx_in, idx_out = idx_out, idx_in

        if orig_dtype == torch.bool:
            work_in = work_in.to(torch.bool)
    return work_in, idx_in


def sort_stable(inp, *, stable=False, dim=-1, descending=False):
    logger.debug("GEMS_ASCEND SORT_STABLE")
    _ = stable
    if inp.ndim == 0:
        return inp.clone(), torch.zeros((), dtype=torch.int64, device=inp.device)
    if dim < 0:
        dim = dim + inp.ndim
    sort_elem_cnt = inp.shape[dim]
    if sort_elem_cnt == 0:
        return inp.clone(), torch.empty(inp.shape, dtype=torch.int64, device=inp.device)
    if sort_elem_cnt == 1:
        return inp.clone(), torch.zeros(inp.shape, dtype=torch.int64, device=inp.device)

    moved = False
    if dim != inp.ndim - 1:
        work = torch.movedim(inp, dim, -1).contiguous()
        moved = True
    else:
        work = inp.contiguous()

    out, out_index = _radix_sort_ascend(work, descending=descending)
    if moved:
        out = torch.movedim(out, -1, dim).contiguous()
        out_index = torch.movedim(out_index, -1, dim).contiguous()
    return out, out_index


def sort(inp, dim=-1, descending=False):
    logger.debug("GEMS_ASCEND SORT")
    return sort_stable(inp, stable=False, dim=dim, descending=descending)
