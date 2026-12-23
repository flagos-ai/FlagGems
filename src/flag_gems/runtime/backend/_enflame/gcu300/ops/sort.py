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
from triton.language.core import _unwrap_if_constexpr

from flag_gems.ops.sort import index_autograd
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

from ..utils.config_utils import MAX_GRID_DIM
from .topk import _get_finfo_val, _get_iinfo_val, argsort

logger = logging.getLogger(__name__)


@tl.constexpr
def get_int_t(num_bits: tl.constexpr, signed: tl.constexpr) -> tl.dtype:
    num_bits = _unwrap_if_constexpr(num_bits)
    signed = _unwrap_if_constexpr(signed)
    return tl.core.get_int_dtype(num_bits, signed)


@tl.constexpr
def one_zeros(num_bits: tl.constexpr) -> int:
    num_bits = _unwrap_if_constexpr(num_bits)
    return 1 << (num_bits - 1)


@tl.constexpr
def zero_ones(num_bits: tl.constexpr) -> int:
    num_bits = _unwrap_if_constexpr(num_bits)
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
        out = ux ^ bit_mask
    else:
        # 1000000...0
        sign_bit_mask: tl.constexpr = one_zeros(num_bits)
        out = ux ^ sign_bit_mask
    return out


@triton.jit
def floating_to_uint(x, descending: tl.constexpr = False):
    num_bits: tl.constexpr = x.dtype.primitive_bitwidth
    sdtype = get_int_t(num_bits, True)
    udtype = get_int_t(num_bits, False)
    sx = x.to(sdtype, bitcast=True)
    ux = x.to(udtype, bitcast=True)

    sign_bit_mask: tl.constexpr = one_zeros(num_bits)
    # mind the dtype, right_shift for signed is arithmetic right shift
    mask = sign_bit_mask | (sx >> (num_bits - 1)).to(udtype, bitcast=True)
    # 1000000000...0 for positive
    # 1111111111...1 for negative
    if descending:
        out = ux ^ (~mask)
    else:
        out = ux ^ mask
    return out.to(udtype, bitcast=True)


@triton.jit
def convert_to_uint_preverse_order(x: tl.tensor, descending: tl.constexpr = False):
    if x.dtype.is_floating():
        out = floating_to_uint(x, descending)
    elif x.dtype.is_int_signed():
        out = int_to_uint(x, descending)
    elif x.dtype.is_int_unsigned():
        out = uint_to_uint(x, descending)
    return out


@triton.jit
def add_global_hist_kernel(
    arr_ptr,
    out_ptr,
    grid_n,
    m,
    num_ctas,
    num_passes: tl.constexpr,
    num_bins: tl.constexpr,
):
    pid = tl.program_id(0)

    index = tl.arange(0, num_passes) * num_bins
    passes_index = index[:, None]

    index = tl.arange(0, num_bins)
    bins_index = index[None, :]

    # Loop over all m rows assigned to this CTA
    for pid_m in range(pid, m, num_ctas):
        acc = tl.zeros((num_passes, num_bins), dtype=tl.int32)

        start = pid_m * (num_passes * num_bins)
        for p in range(0, grid_n):
            p_start = p * (m * num_passes * num_bins) + start
            p_offset = p_start + passes_index + bins_index

            arr = tl.load(arr_ptr + p_offset)
            acc += arr

        tl.store(out_ptr + start + passes_index + bins_index, acc)


@triton.jit
def compute_global_hist_kernel_all_cta(
    arr_ptr,
    out_ptr,
    num_passes,
    m,
    n,
    total_tasks,
    num_ctas,
    tiles_n_per_cta,
    TILE_N: tl.constexpr,
    TILE_R: tl.constexpr,
    num_bits_per_pass: tl.constexpr,
    descending: tl.constexpr,
):
    pid = tl.program_id(0)

    r: tl.constexpr = 2**num_bits_per_pass
    bfe_mask: tl.constexpr = (1 << num_bits_per_pass) - 1  # a.k.a. 2 ** k_bits - 1
    CTA_TILE_N: tl.constexpr = TILE_N * tiles_n_per_cta

    # Loop over all tasks assigned to this CTA
    for task_id in range(pid, total_tasks, num_ctas):
        pid_n = task_id // m
        pid_m = task_id % m

        cta_n_start = CTA_TILE_N * pid_n
        cta_n_end = tl.minimum(cta_n_start + CTA_TILE_N, n)

        for p in range(0, num_passes):  # parallel
            bit_offset = p * num_bits_per_pass
            for r_start in range(0, r, TILE_R):  # parallel
                bin_indices = r_start + tl.arange(0, TILE_R)
                acc = tl.zeros((TILE_R, TILE_N), dtype=tl.int32)
                for n_start in range(cta_n_start, cta_n_end, TILE_N):  # sequantial
                    n_offsets = n_start + tl.arange(0, TILE_N)  # (TILE_N, )
                    mask = n_offsets < cta_n_end
                    arr = tl.load(arr_ptr + pid_m * n + n_offsets, mask=mask)
                    arr = convert_to_uint_preverse_order(arr, descending)
                    key = (arr >> bit_offset) & bfe_mask  # (TILE_N, )
                    matches = tl.where(
                        mask, (bin_indices[:, None] == key), False
                    )  # (TILE_R, TILE_N)
                    acc += matches
                local_sum = tl.sum(acc, axis=1)

                tl.store(
                    out_ptr
                    + pid_n * (m * num_passes * r)
                    + pid_m * (num_passes * r)
                    + (p * r)
                    + bin_indices,
                    local_sum,
                )


@triton.jit
def sweep(
    arr_ptr,
    associate_arr_ptr,  # inputs: (key & value)
    out_ptr,
    associate_out_ptr,  # outputs: (key & value)
    excumsum_bins_ptr,
    status_ptr,  # aux input and status
    n_passes,
    pass_id,
    bit_offset,
    m,
    N,
    OUT_N,
    total_m_tasks,
    TILE_N: tl.constexpr,
    TILE_R: tl.constexpr,
    k_bits: tl.constexpr,
    descending: tl.constexpr,
):
    # r: num_bins = 2 ** k_bits
    # OUT_N: grid_n = cdiv(N, TILE_N)

    # arr_ptr: (m, N)
    # out_ptr: (m, N)
    # excumsum_bins_ptr: (m, n_passes, r)
    # status_ptr: (m, r, OUT_N)

    # grid: (grid_n, grid_r, grid_m)
    # dim0 = N tiles (1:1, no virtualization — required by decoupled lookback)
    # dim1 = bin groups
    # dim2 = m batches (virtualized via loop)

    pid_n = tl.program_id(0)
    pid_r = tl.program_id(1)

    # bit masks
    aggregate_mask: tl.constexpr = 1 << 30
    inclusive_prefix_mask: tl.constexpr = 1 << 31
    v_mask: tl.constexpr = (1 << 30) - 1
    bfe_mask: tl.constexpr = (1 << k_bits) - 1  # a.k.a. 2 ** k_bits - 1

    r: tl.constexpr = 2**k_bits
    cta_r_start = pid_r * TILE_R
    cta_r_end = tl.minimum(cta_r_start + TILE_R, r)

    pid_m_base = tl.program_id(2)
    num_programs_m = tl.num_programs(2)

    for pid_m in range(pid_m_base, total_m_tasks, num_programs_m):
        # cumsum for a bin_index
        n_offsets = pid_n * TILE_N + tl.arange(0, TILE_N)  # (TILE_N, )
        mask = n_offsets < N
        arr = tl.load(arr_ptr + pid_m * N + n_offsets, mask=mask)
        arr_u = convert_to_uint_preverse_order(arr, descending)
        key = (arr_u >> bit_offset) & bfe_mask  # (TILE_N, )

        for bin_index in range(cta_r_start, cta_r_end):
            matches = tl.where(mask, key == bin_index, False)  # (TILE_N, ) bool
            # CAUTION: tl.sum in triton 3.2 does not promote type
            local_sum = tl.sum(matches.to(tl.uint32), axis=0)
            pack0 = aggregate_mask | local_sum
            status_offset = pid_m * (r * OUT_N) + bin_index * OUT_N + pid_n
            tl.store(status_ptr + status_offset, pack0, cache_modifier=".cg")

            # decoupled lookback
            exclusive_prefix = tl.zeros((), dtype=tl.uint32)
            i_lookback = pid_n - 1
            while i_lookback >= 0:
                flag_offset_i = pid_m * (r * OUT_N) + bin_index * OUT_N + i_lookback
                pack1 = tl.load(status_ptr + flag_offset_i, volatile=True)
                while pack1 == 0:
                    pack1 = tl.load(status_ptr + flag_offset_i, volatile=True)
                exclusive_prefix += pack1 & v_mask
                if (pack1 & aggregate_mask) == aggregate_mask:
                    i_lookback -= 1
                else:
                    i_lookback = -1
            pack2 = inclusive_prefix_mask | (exclusive_prefix + local_sum)
            tl.store(status_ptr + status_offset, pack2, cache_modifier=".cg")

            # Keep cumsum/index math in int32 — uint32 cumsum + ptr arith inserts
            # illegal arith.extui on GCU300.
            local_ex_cumsum = tl.cumsum(matches.to(tl.int32), axis=0) - matches.to(
                tl.int32
            )  # (TILE_N, )
            ex_cumsum_in_bin = (
                exclusive_prefix.to(tl.int32) + local_ex_cumsum
            )  # global ex_cumsum_in_bin (TILE_N, )

            # ex_cumsum_bins (m, n_passes, r)
            ex_cumsum_bins = tl.load(
                excumsum_bins_ptr + pid_m * (n_passes * r) + pass_id * r + bin_index
            ).to(
                tl.int32
            )  # scalar
            pos = ex_cumsum_bins + ex_cumsum_in_bin  # (TILE_N, )

            # scatter
            tl.store(out_ptr + pid_m * N + pos, arr, mask=matches)
            if associate_arr_ptr is not None:
                associate_arr = tl.load(
                    associate_arr_ptr + pid_m * N + n_offsets, mask=mask
                )
                tl.store(
                    associate_out_ptr + pid_m * N + pos, associate_arr, mask=matches
                )


def radix_sort(arr, k_bits=8, descending=False):
    n = arr.shape[-1]
    m = arr.numel() // n
    assert n < (1 << 30), "we have not implemented 2**30 per launch"

    dtype = arr.dtype

    num_bits = 1 if dtype == torch.bool else (arr.itemsize * 8)

    TILE_N = 1024
    tiles_n_per_cta = 8

    CTA_TILE_N = tiles_n_per_cta * TILE_N

    num_bins = 2**k_bits

    n_passes = triton.cdiv(num_bits, k_bits)

    TILE_R = 16

    grid_n = triton.cdiv(n, CTA_TILE_N)
    total_tasks = m * grid_n
    num_ctas_hist_all = min(total_tasks, MAX_GRID_DIM)
    grid_for_global_hist_all_cta = (num_ctas_hist_all, 1, 1)

    with torch_device_fn.device(arr.device):
        global_hist_all_cta = torch.zeros(
            (m * grid_n, n_passes, num_bins), device=arr.device, dtype=torch.int32
        )
        compute_global_hist_kernel_all_cta[grid_for_global_hist_all_cta](
            arr,
            global_hist_all_cta,
            n_passes,
            m,
            n,
            total_tasks,
            num_ctas_hist_all,
            tiles_n_per_cta,
            TILE_N,
            TILE_R,
            k_bits,
            descending,
        )

        num_ctas_hist = min(m, MAX_GRID_DIM)
        grid_for_global_hist = (num_ctas_hist, 1, 1)
        global_hist = torch.zeros(
            (m, n_passes, num_bins), device=arr.device, dtype=torch.int32
        )
        add_global_hist_kernel[grid_for_global_hist](
            global_hist_all_cta,
            global_hist,
            grid_n,
            m,
            num_ctas_hist,
            n_passes,
            num_bins,
        )

        # GCU aten cumsum with INT64 enabled promotes int32 -> Long and then
        # rejects mismatched out dtype; pin dtype=int32. Sweep loads as tl.int32.
        ex_cumsum_bins = torch.cumsum(global_hist, -1, dtype=torch.int32) - global_hist

        # sort
        arr_in = torch.clone(arr)
        indices_in = (
            torch.arange(0, n, dtype=torch.int32, device=arr_in.device)
            .broadcast_to(arr.shape)
            .contiguous()
        )
        arr_out = torch.empty_like(arr)
        indices_out = torch.empty_like(indices_in)

        TILE_R = 8
        grid_r = triton.cdiv(num_bins, TILE_R)
        TILE_N = 2048
        grid_n = triton.cdiv(n, TILE_N)
        # TILE_N must be a power of 2 and stay within triton's maximum tensor
        # numel (2 ** 20). The old loop grew TILE_N unboundedly, which broke
        # compilation for very large n (e.g. isin sorting a 2 ** 28-element
        # array pushed TILE_N to 2 ** 21 > 2 ** 20). GCU supports grid.x up to
        # 65535, so once TILE_N hits the cap, grid_n may exceed MAX_GRID_DIM.
        TILE_N_MAX = 1 << 16
        while grid_n > MAX_GRID_DIM and TILE_N < TILE_N_MAX:
            TILE_N *= 2
            grid_n = triton.cdiv(n, TILE_N)
        grid_m = min(m, MAX_GRID_DIM)
        grid_for_sweep = (grid_n, grid_r, grid_m)

        status = torch.empty(
            (m, num_bins, grid_n), device=arr.device, dtype=torch.uint32
        )

        for i in range(0, n_passes):
            bit_offset = i * k_bits
            status.zero_()
            sweep[grid_for_sweep](
                arr_in,
                indices_in,
                arr_out,
                indices_out,
                ex_cumsum_bins,
                status,
                n_passes,
                i,
                bit_offset,
                m,
                n,
                grid_n,
                m,
                TILE_N,
                TILE_R,
                k_bits,
                descending,
            )
            # print(f"< sorted last {bit_offset + k_bits:>2d} bits: {arr_out}")
            arr_in, arr_out = arr_out, arr_in
            indices_in, indices_out = indices_out, indices_in

    return arr_in, indices_in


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
    else:
        mask_val = _get_iinfo_val(in_ptr.dtype.element_ty, return_max=not DESCENDING)
        in_val = tl.load(in_ptr, mask=mask, other=mask_val)

    index_val = tl.arange(0, BLOCK_SIZE)

    sorted_in_val, sorted_index_val = argsort(
        in_val, index_val, 0, descending=DESCENDING
    )
    tl.store(out_ptr, sorted_in_val, mask=mask)
    tl.store(out_index_ptr, sorted_index_val, mask=mask)


def sort(inp, dim=-1, descending=False):
    # We only implement stable radix sort here
    logger.debug("GEMS_ENFLAME_GCU300 SORT")
    return index_autograd(
        "sort", _sort_forward_impl, [inp], {"dim": dim, "descending": descending}
    )


def sort_stable(inp, *, stable, dim=-1, descending=False):
    logger.debug("GEMS_ENFLAME_GCU300 SORT_STABLE")
    return index_autograd(
        "sort",
        _sort_stable_forward_impl,
        [inp],
        {"dim": dim, "descending": descending, "stable": stable},
    )


def _sort_forward_impl(inp, dim=-1, descending=False):
    return _sort_stable_forward_impl(
        inp, stable=False, dim=dim, descending=descending
    )


def _sort_stable_forward_impl(inp, *, stable, dim=-1, descending=False):

    _ = stable
    sort_elem_cnt = inp.shape[dim]
    if sort_elem_cnt == 1:
        return inp, torch.zeros_like(inp, dtype=torch.int64)

    if dim < 0:
        dim = dim + inp.ndim
    if dim != inp.ndim - 1:
        inp = torch.movedim(inp, dim, -1).contiguous()
    else:
        inp = inp.contiguous()

    dtype = inp.dtype

    num_bits_per_pass = 1 if dtype == torch.bool else 4
    out, out_index = radix_sort(inp, num_bits_per_pass, descending)

    if dim != inp.ndim - 1:
        out = torch.movedim(out, -1, dim)
        out_index = torch.movedim(out_index, -1, dim)
    return out, out_index.to(torch.int64)
