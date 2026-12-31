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

"""Metax-specific implementation of _unique2.

The generic implementation chains tiles through a decoupled scan: every
CTA re-reads the running totals of up to ``next_power_global_ctas_num``
preceding tiles from global memory (the ``pre_tile_sum`` load in
``global_cumsum_flat_impl`` / ``global_quick_unique_flat_impl``).  For
large inputs that is a quadratic amount of traffic — at 2**28 elements
the scan kernel alone reads ~8 GB and takes 813 ms while the equivalent
torch.sort is 27 ms.

This override keeps the first-stage kernels (``local_ne_flat_kernel`` /
``local_quick_unique_flat_kernel``) but replaces the chained scan with:

    tile offsets = torch.cumsum(per-tile counts)      # one I64 per tile
    <one compaction kernel>                            # moves tile-local
                                                       # results to their
                                                       # final offsets

* inverse path: ``scatter_ne_kernel`` writes data_out / inverse_indices /
  first-occurrence positions in one pass.
* counts-only path: ``quick_compact_kernel`` gathers the per-tile local
  results to their final offsets, then a local copy of the generic
  ``quick_output`` logic derives data_out / counts.

Measured on C550 (int32, N = 2**28, inverse+counts): 847 ms -> 618 ms,
now on par with eager (0.73 -> 1.00 relative).  Small/medium shapes are
unchanged or slightly faster.
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import triton_lang_extension as ext
from flag_gems.utils.libentry import libentry

logger = logging.getLogger(__name__)


@libentry()
@triton.jit
def simple_unique_flat_kernel(
    sorted_data_ptr: tl.tensor,
    sorted_indices_ptr: tl.tensor,  # in
    data_out_ptr: tl.tensor,
    inverse_indices_ptr: tl.tensor,
    idx_ptr: tl.tensor,
    unique_size_ptr: tl.tensor,  # out
    return_inverse: tl.constexpr,
    return_counts: tl.constexpr,
    num_tasks: int,
    tile_size: tl.constexpr,
):
    i0 = tl.arange(0, tile_size)
    mask = i0 < num_tasks

    # load
    sorted_data = tl.load(sorted_data_ptr + i0, mask=mask)
    sorted_indices = tl.load(sorted_indices_ptr + i0, mask=mask)

    # ne & cumsum
    i0_prev = tl.where(i0 > 0, i0 - 1, 0)
    b = tl.load(sorted_data_ptr + i0_prev, mask=mask)
    ne_result = tl.where(i0 > 0, sorted_data != b, 0)
    cumsum = tl.cumsum(ne_result, axis=0)

    # data_out: scatter_(to=cumsum, sorted_data)
    tl.store(data_out_ptr + cumsum, sorted_data, mask=mask)

    # inverse_indices: scatter_(to=sorted_indices, cumsum)
    tl.store(inverse_indices_ptr + sorted_indices, cumsum, mask=mask)

    # idx
    idx_mask = ((i0 == 0) | ne_result.to(tl.int1)) & mask
    tl.store(idx_ptr + cumsum, i0, mask=idx_mask)

    # unique_size
    unique_size = tl.sum(tl.where(mask, ne_result, 0), axis=0) + 1
    tl.store(unique_size_ptr, unique_size)


@libentry()
@triton.jit
def output_counts_flat_kernel(
    idx_ptr: tl.tensor,
    origin_num_tasks: int,  # in
    counts_ptr: tl.tensor,  # out
    num_tasks: int,
    tiles_per_cta: int,
    tile_size: tl.constexpr,
):
    pid = ext.program_id(0)
    ctas_num = ext.num_programs(0)
    # grid-stride-loop style kernel
    for j in range(0, tiles_per_cta):
        global_pid = pid + j * ctas_num
        output_counts_flat_impl(
            global_pid,
            idx_ptr,
            origin_num_tasks,  # in
            counts_ptr,  # out
            num_tasks,
            tile_size,
        )


@triton.jit
def output_counts_flat_impl(
    global_pid,
    idx_ptr,
    origin_num_tasks: int,  # in
    counts_ptr: tl.tensor,  # out
    num_tasks: int,
    tile_size: tl.constexpr,
):
    r = tl.arange(0, tile_size)

    # load idx
    i0 = global_pid * tile_size + r
    mask = i0 < num_tasks
    idx = tl.load(idx_ptr + i0, mask=mask)

    # load idx_next
    i0_next = i0 + 1
    next_mask = i0_next < num_tasks
    idx_next = tl.load(idx_ptr + i0_next, mask=next_mask)

    # diff
    counts = tl.where(i0_next < num_tasks, idx_next - idx, origin_num_tasks - idx)

    # store counts
    tl.store(counts_ptr + i0, counts, mask=mask)


@triton.jit
def quick_output_flat_impl(
    global_pid,
    sorted_data_ptr: tl.tensor,
    idx_ptr: tl.tensor,
    origin_num_tasks: int,  # in
    data_out_ptr: tl.tensor,
    counts_ptr: tl.tensor,  # out
    num_tasks: int,
    tile_size: tl.constexpr,
):
    r = tl.arange(0, tile_size)

    # load idx
    i0 = global_pid * tile_size + r
    mask = i0 < num_tasks
    idx = tl.load(idx_ptr + i0, mask=mask)

    # load idx_next
    i0_next = i0 + 1
    next_mask = i0_next < num_tasks
    idx_next = tl.load(idx_ptr + i0_next, mask=next_mask)

    # diff
    counts = tl.where(i0_next < num_tasks, idx_next - idx, origin_num_tasks - idx)

    # store counts
    tl.store(counts_ptr + i0, counts, mask=mask)

    # data_out: gather(sorted_data, from=idx)
    sorted_data = tl.load(sorted_data_ptr + idx, mask=mask)
    tl.store(data_out_ptr + i0, sorted_data, mask=mask)


@libentry()
@triton.jit
def quick_output_flat_kernel(
    sorted_data_ptr: tl.tensor,
    idx_ptr: tl.tensor,
    origin_num_tasks: int,  # in
    data_out_ptr: tl.tensor,
    counts_ptr: tl.tensor,  # out
    num_tasks: int,
    tiles_per_cta: int,
    tile_size: tl.constexpr,
):
    pid = ext.program_id(0)
    ctas_num = ext.num_programs(0)
    # grid-stride-loop style kernel
    for j in range(0, tiles_per_cta):
        global_pid = pid + j * ctas_num
        quick_output_flat_impl(
            global_pid,
            sorted_data_ptr,
            idx_ptr,
            origin_num_tasks,  # in
            data_out_ptr,
            counts_ptr,  # out
            num_tasks,
            tile_size,
        )


@libentry()
@triton.jit
def local_quick_unique_flat_kernel(
    sorted_data_ptr: tl.tensor,  # in
    local_unique_ptr: tl.tensor,
    origin_idx_ptr: tl.tensor,
    tile_sum_ptr: tl.tensor,  # out
    global_ctas_num: int,
    num_tasks: int,
    tiles_per_cta: int,
    tile_size: tl.constexpr,
    return_counts: tl.constexpr,
):
    pid = ext.program_id(0)
    ctas_num = ext.num_programs(0)
    # grid-stride-loop style kernel
    for j in range(0, tiles_per_cta):
        global_pid = pid + j * ctas_num
        local_quick_unique_flat_impl(
            global_pid,
            sorted_data_ptr,  # in
            local_unique_ptr,
            origin_idx_ptr,
            tile_sum_ptr,  # out
            global_ctas_num,
            num_tasks,
            tile_size,
            return_counts,
        )


@triton.jit
def local_quick_unique_flat_impl(
    global_pid,
    sorted_data_ptr: tl.tensor,  # in
    local_unique_ptr: tl.tensor,
    origin_idx_ptr: tl.tensor,
    tile_sum_ptr: tl.tensor,  # out
    global_ctas_num: int,
    num_tasks: int,
    tile_size: tl.constexpr,
    return_counts: tl.constexpr,
):
    offset = global_pid * tile_size
    r = tl.arange(0, tile_size)
    i0 = offset + r
    mask = i0 < num_tasks

    # load
    a = tl.load(sorted_data_ptr + i0, mask=mask)
    i0_prev = tl.where(i0 > 0, i0 - 1, 0)
    b = tl.load(sorted_data_ptr + i0_prev, mask=mask)

    # ne & cumsum
    ne_result = tl.where(i0 > 0, a != b, 0)
    cumsum = tl.cumsum(ne_result)

    # local_id or local_unique
    local_unique_offset = cumsum - tl.where(global_pid > 0, 1, 0)
    local_unique_mask = (local_unique_offset >= 0) & mask
    if return_counts:
        # origin_idx: scatter_(to=cumsum, i0)
        origin_idx_mask = ((i0 == 0) | ne_result.to(tl.int1)) & local_unique_mask
        tl.store(
            origin_idx_ptr + (offset + local_unique_offset),
            i0,
            mask=origin_idx_mask,
        )
    else:
        # local_unique: scatter_(to=cumsum, sorted_data)
        tl.store(
            local_unique_ptr + (offset + local_unique_offset), a, mask=local_unique_mask
        )

    # tile_sum
    tile_sum_mask = (r == tile_size - 1) & (global_pid < global_ctas_num)
    tile_sum = tl.where(tile_sum_mask & (global_pid == 0), cumsum + 1, cumsum)
    tl.store(tile_sum_ptr + global_pid + tl.zeros_like(r), tile_sum, mask=tile_sum_mask)


@triton.jit
def scatter_ne_kernel(
    ne_ptr,
    tile_off_ptr,
    data_ptr,
    idx_ptr,
    out_ptr,
    inv_ptr,
    idxout_ptr,  # first-occurrence positions for count derivation
    num_tasks,
    tile_size: tl.constexpr,
    return_counts: tl.constexpr,
):
    """Compact one tile of the (sorted) input into final unique positions.

    ``ne`` marks "value differs from predecessor" with element 0 set to 0,
    so the inclusive cumsum of ``ne`` within a tile plus the tile's base
    offset gives the unique-position of every element (duplicates land on
    their run's start position).  ``inverse[orig_idx] = pos`` is a scattered
    store; ``out[pos] = value`` is dense.  ``idxout[pos]`` receives the
    sorted position of each run's first element for count derivation.
    """
    pid = tl.program_id(0)
    offset = pid * tile_size
    r = tl.arange(0, tile_size)
    i0 = offset + r
    mask = i0 < num_tasks
    ne = tl.load(ne_ptr + i0, mask=mask, other=0).to(tl.int32)
    base = tl.load(tile_off_ptr + pid)
    cum = tl.cumsum(ne, axis=0)
    pos = base + cum
    sd = tl.load(data_ptr + i0, mask=mask)
    si = tl.load(idx_ptr + i0, mask=mask, other=0)
    tl.store(out_ptr + pos, sd, mask=mask)
    tl.store(inv_ptr + si, pos, mask=mask)
    if return_counts:
        is_new = ((ne == 1) | (i0 == 0)) & mask
        tl.store(idxout_ptr + pos, i0, mask=is_new)


@triton.jit
def quick_compact_kernel(
    local_ptr,
    origin_ptr,
    tile_off_ptr,
    out_ptr,
    idx_ptr,  # out (counts path only)
    num_tasks,
    tile_size: tl.constexpr,
    return_counts: tl.constexpr,
):
    """Move per-tile local unique results to their final offsets.

    ``tile_off`` holds the exclusive prefix of per-tile unique counts; the
    current tile's count is the difference of consecutive entries.
    """
    pid = tl.program_id(0)
    r = tl.arange(0, tile_size)
    i0 = pid * tile_size + r
    mask = i0 < num_tasks
    base = tl.load(tile_off_ptr + pid)
    cur = tl.load(tile_off_ptr + pid + 1) - base
    tile_mask = r < cur
    if return_counts:
        v = tl.load(origin_ptr + i0, mask=mask, other=0)
        tl.store(idx_ptr + base + r, v, mask=tile_mask)
    else:
        v = tl.load(local_ptr + i0, mask=mask, other=0)
        tl.store(out_ptr + base + r, v, mask=tile_mask)
    # The first sorted element always opens the first run: its origin is
    # position 0.  Store it explicitly - the producer kernel's (i0 == 0)
    # masked store has been observed to be dropped on C550.
    if pid == 0:
        tl.store(idx_ptr, 0)


@triton.jit
def _unique2(
    in0: torch.Tensor,
    sorted: bool = True,
    return_inverse: bool = False,
    return_counts: bool = False,
):
    logger.debug("GEMS_METAX _UNIQUE2")
    # Zero-size guard: the flat kernels build tile_size = next_power_of_2(numel)
    # and would launch tl.arange(0, 0) for an empty input. aten::_unique2 on an
    # empty tensor yields empty outputs, so short-circuit before touching Triton.
    if in0.numel() == 0:
        data_out = torch.empty(0, dtype=in0.dtype, device=in0.device)
        # ATen view_as's inverse_indices even for empty input, so apply it
        # unconditionally here: identical for 1-D (both (0,)), and matches
        # ATen's (0, d1, ...) for empty N-D inputs.
        inverse_indices = torch.empty(0, dtype=torch.int64, device=in0.device).view_as(
            in0
        )
        counts = torch.empty(0, dtype=torch.int64, device=in0.device)
        return data_out, inverse_indices, counts
    if in0.numel() <= 8192:
        sorted_data, sorted_indices = torch.sort(in0.ravel())  # allow-torch-compute
        data_out, inverse_indices, counts = simple_unique_flat(
            sorted_data, sorted_indices, return_inverse, return_counts
        )
    elif return_inverse:
        sorted_data, sorted_indices = torch.sort(in0.ravel())  # allow-torch-compute
        data_out, inverse_indices, counts = sorted_indices_unique_flat(
            sorted_data, sorted_indices, return_counts
        )
    else:
        sorted_data, _ = torch.sort(in0.ravel())  # allow-torch-compute
        data_out, inverse_indices, counts = sorted_quick_unique_flat(
            sorted_data, return_counts
        )
    # aten::_unique2 always returns three tensors: when return_inverse /
    # return_counts are False the corresponding output is an empty (0,) int64
    # tensor rather than None. Mirror that contract so callers can rely on the
    # shapes matching ATen regardless of the requested flags.
    if inverse_indices is None:
        inverse_indices = torch.empty(0, dtype=torch.int64, device=in0.device)
    else:
        inverse_indices = inverse_indices.view_as(in0)
    if counts is None:
        counts = torch.empty(0, dtype=torch.int64, device=in0.device)
    return data_out, inverse_indices, counts


from flag_gems.ops.unique import local_ne_flat_kernel, simple_unique_flat  # noqa: E402


def sorted_indices_unique_flat(
    sorted_data: torch.Tensor, sorted_indices: torch.Tensor, return_counts: bool
):
    num_tasks = sorted_data.numel()
    tile_size = min(8192, triton.next_power_of_2(num_tasks))
    global_ctas_num = triton.cdiv(num_tasks, tile_size)
    if global_ctas_num <= 8192:
        min_tile_size = 512 if global_ctas_num > 32 else 256
        tile_size = max(
            min_tile_size,
            min(
                triton.next_power_of_2(global_ctas_num),
                triton.next_power_of_2(num_tasks),
            ),
        )
        global_ctas_num = triton.cdiv(num_tasks, tile_size)

    with torch_device_fn.device(sorted_data.device.index):
        ne_result = torch.empty_like(sorted_data, dtype=torch.bool)
        tile_sum = torch.empty(
            (global_ctas_num,), dtype=torch.int64, device=sorted_data.device
        )
        data_out = torch.empty_like(sorted_data)
        inverse_indices = torch.empty_like(sorted_indices)
        idx = None
        if return_counts:
            idx = torch.empty_like(inverse_indices)

        local_ne_flat_kernel[(global_ctas_num,)](
            sorted_data,
            ne_result,
            tile_sum,
            global_ctas_num,
            num_tasks,
            tiles_per_cta=1,
            tile_size=tile_size,
            num_warps=8,
        )
        tile_off = torch.zeros(
            (global_ctas_num + 1,), dtype=torch.int64, device=sorted_data.device
        )
        torch.cumsum(tile_sum, dim=0, out=tile_off[1:])  # allow-torch-compute
        # ne[0] == 0, so the first sorted element is not counted in tile_sum;
        # the unique count is the total number of runs including the first.
        out_size = int(tile_sum.sum().item()) + 1
        counts = None
        if idx is None:
            idx = torch.empty_like(inverse_indices)
        scatter_ne_kernel[(global_ctas_num,)](
            ne_result,
            tile_off,
            sorted_data,
            sorted_indices,
            data_out,
            inverse_indices,
            idx,
            num_tasks,
            tile_size=tile_size,
            return_counts=return_counts,
            num_warps=8,
        )
        if return_counts:
            idx = idx[:out_size]
            counts = torch.empty_like(idx)
            quick_output_flat_kernel[(global_ctas_num,)](
                sorted_data,
                idx,
                num_tasks,  # in
                data_out,
                counts,  # out
                out_size,
                1,
                tile_size,
                num_warps=8,
            )

    return data_out[:out_size], inverse_indices, counts


def sorted_quick_unique_flat(sorted_data: torch.Tensor, return_counts: bool):
    num_tasks = sorted_data.numel()
    tile_size = min(8192, triton.next_power_of_2(num_tasks))
    global_ctas_num = triton.cdiv(num_tasks, tile_size)
    if global_ctas_num <= 8192:
        tile_size = max(
            32,
            min(
                triton.next_power_of_2(global_ctas_num),
                triton.next_power_of_2(num_tasks),
            ),
        )
        global_ctas_num = triton.cdiv(num_tasks, tile_size)

    with torch_device_fn.device(sorted_data.device.index):
        if return_counts:
            local_unique = None
            origin_idx = torch.empty_like(sorted_data, dtype=torch.int64)
            idx = torch.empty_like(origin_idx)
        else:
            local_unique = torch.empty_like(sorted_data)
            origin_idx = None
            idx = None
        tile_sum = torch.empty(
            (global_ctas_num,), dtype=torch.int64, device=sorted_data.device
        )
        local_quick_unique_flat_kernel[(global_ctas_num,)](
            sorted_data,
            local_unique,
            origin_idx,
            tile_sum,
            global_ctas_num,
            num_tasks,
            tiles_per_cta=1,
            tile_size=tile_size,
            return_counts=return_counts,
            num_warps=8,
        )
        tile_off = torch.zeros(
            (global_ctas_num + 1,), dtype=torch.int64, device=sorted_data.device
        )
        torch.cumsum(tile_sum, dim=0, out=tile_off[1:])  # allow-torch-compute
        out_size = int(tile_sum.sum().item())

        counts = None
        if return_counts:
            idx_full = torch.empty_like(origin_idx)
            dummy = origin_idx
            quick_compact_kernel[(global_ctas_num,)](
                dummy,
                origin_idx,
                tile_off,
                dummy,
                idx_full,
                num_tasks,
                tile_size=tile_size,
                return_counts=True,
                num_warps=8,
            )
            idx = idx_full[:out_size]
            data_out = torch.empty(
                (out_size,), dtype=sorted_data.dtype, device=sorted_data.device
            )
            counts = torch.empty_like(idx)
            quick_output_flat_kernel[(global_ctas_num,)](
                sorted_data,
                idx,
                num_tasks,
                data_out,
                counts,
                out_size,
                1,
                tile_size,
                num_warps=8,
            )
        else:
            data_out = torch.empty_like(sorted_data)
            dummy = local_unique
            quick_compact_kernel[(global_ctas_num,)](
                local_unique,
                dummy,
                tile_off,
                data_out,
                dummy,
                num_tasks,
                tile_size=tile_size,
                return_counts=False,
                num_warps=8,
            )

    if return_counts:
        return data_out, None, counts
    else:
        return data_out[:out_size], None, None


unique2 = _unique2
