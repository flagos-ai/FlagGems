# Copyright 2026, The FlagOS Contributors.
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
#
# Kunlunxin(XPU) override of aten::_rowwise_prune.
#
# The generic implementation copies each kept row with a (M, cdiv(K, BLOCK_K))
# 2-D grid: one short DMA per program.  On XPU3 that is a program-overhead /
# short-DMA wall (e.g. (1024, 65536) fp16 measured 2358 us end to end).  This
# override keeps the same scan math but:
#   * folds the kept-row count into the indices scan so the host gets ``nnz``
#     from one kernel + one ``.item()`` instead of a torch compare+cast+reduce
#     triple-launch (removes 3 kernels and one device sync worth of work);
#   * enqueues the copy into an ``M x K`` staging buffer before the single
#     host read of ``nnz``, so the sync overlaps the copy instead of idling
#     the device in the middle of the op;
#   * copies whole rows with ``min(M, _SCATTER_GRID)`` programs and uses an
#     unmasked exact-divisor copy for power-of-two row widths to stay on the
#     block-DMA path.

import logging
import threading

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn

logger = logging.getLogger(__name__)

# Rows processed per program in the scan kernels; beyond this many rows the
# prefix-sum work is split over multiple programs with a two-level scan.
_BLOCK_M = 16384
# CTA count of the row-copy stage. XPU3 exposes 64 cores; 96 programs measured
# best on the two large benchmark cases (grid work is fanned out over the
# per-command block-DMA engine, not over cores).
_SCATTER_GRID = 96
# Upper bound on the per-copy tile. Larger tiles (>=32768 elements) fail the
# TritonXPULegalize/uni_sram budget; 16384 elements is the measured ceiling for
# 2-byte dtypes. The byte budget is enforced per element size below so fp32
# (4-byte) tiles stay within the same uni_sram footprint.
_MAX_BLOCK_K = 16384
_MAX_TILE_BYTES = 32768
# Integer sentinel written for rows that are dropped by the mask.
_PRUNED_ROW = tl.constexpr(-1)

# Host-side staging for the single device->host read of the kept-row count.
# ``Tensor.item()`` issues a blocking copy (measured 32-39 us here); a pinned
# staging buffer with a non-blocking copy plus an event wait costs ~10 us less
# and reads exactly the same 4 bytes.  Slots are pooled per device and checked
# out under a lock, so concurrent callers never share a staging buffer.
_HOST_COUNT_LOCK = threading.Lock()
_HOST_COUNT_POOL = {}


def _read_kept_count(counts):
    """Return ``int(counts[0])`` after one device->host read of ``counts``."""
    key = counts.device
    with _HOST_COUNT_LOCK:
        pool = _HOST_COUNT_POOL.setdefault(key, [])
        if pool:
            host, done = pool.pop()
        else:
            host = torch.empty(1, dtype=counts.dtype, pin_memory=True)
            done = torch.cuda.Event()
    try:
        host.copy_(counts, non_blocking=True)
        done.record()
        done.synchronize()
        return int(host.item())
    finally:
        with _HOST_COUNT_LOCK:
            _HOST_COUNT_POOL[key].append((host, done))


@triton.jit(do_not_specialize=["M"])
def _rowwise_prune_indices_kernel(
    mask_ptr,
    row_indices_ptr,
    counts_ptr,
    M,
    BLOCK_M: tl.constexpr,
    EVEN: tl.constexpr,
):
    """Compressed row index per row plus the total kept-row count.

    ``row_indices[i]`` is the number of kept rows strictly before row ``i``
    when row ``i`` is kept, and ``-1`` when row ``i`` is pruned. ``counts[0]``
    receives the total number of kept rows (== ``sum(mask)``).
    """
    offsets = tl.arange(0, BLOCK_M)
    if EVEN:
        keep = tl.load(mask_ptr + offsets).to(tl.int1)
    else:
        valid = offsets < M
        keep = tl.load(mask_ptr + offsets, mask=valid, other=0).to(tl.int1)
    keep_int = keep.to(tl.int32)

    # Exclusive prefix sum: number of kept rows before each row.
    prefix = tl.cumsum(keep_int, axis=0) - keep_int
    row_index = tl.where(keep, prefix, _PRUNED_ROW)

    if EVEN:
        tl.store(
            row_indices_ptr + offsets,
            row_index.to(row_indices_ptr.dtype.element_ty),
        )
    else:
        valid = offsets < M
        tl.store(
            row_indices_ptr + offsets,
            row_index.to(row_indices_ptr.dtype.element_ty),
            mask=valid,
        )
    tl.store(counts_ptr, tl.sum(keep_int, axis=0))


@triton.jit(do_not_specialize=["M"])
def _rowwise_prune_block_count_kernel(
    mask_ptr,
    block_counts_ptr,
    M,
    BLOCK_M: tl.constexpr,
):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    valid = offsets < M
    keep = tl.load(mask_ptr + offsets, mask=valid, other=0).to(tl.int32)
    tl.store(block_counts_ptr + pid, tl.sum(keep, axis=0))


@triton.jit(do_not_specialize=["num_blocks"])
def _rowwise_prune_block_prefix_kernel(
    block_counts_ptr,
    block_bases_ptr,
    counts_ptr,
    num_blocks,
    BLOCK_NB: tl.constexpr,
):
    offsets = tl.arange(0, BLOCK_NB)
    valid = offsets < num_blocks
    counts = tl.load(block_counts_ptr + offsets, mask=valid, other=0)
    # Exclusive prefix sum over the per-block counts gives the compressed
    # row index of each block's first kept row.
    bases = tl.cumsum(counts, axis=0) - counts
    tl.store(block_bases_ptr + offsets, bases, mask=valid)
    tl.store(counts_ptr, tl.sum(counts, axis=0))


@triton.jit(do_not_specialize=["M"])
def _rowwise_prune_indices_multi_kernel(
    mask_ptr,
    block_bases_ptr,
    row_indices_ptr,
    M,
    BLOCK_M: tl.constexpr,
):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    valid = offsets < M
    keep = tl.load(mask_ptr + offsets, mask=valid, other=0).to(tl.int1)
    keep_int = keep.to(tl.int32)

    prefix = tl.cumsum(keep_int, axis=0) - keep_int
    base = tl.load(block_bases_ptr + pid)
    row_index = tl.where(keep, prefix + base, _PRUNED_ROW)

    tl.store(
        row_indices_ptr + offsets,
        row_index.to(row_indices_ptr.dtype.element_ty),
        mask=valid,
    )


@triton.jit(do_not_specialize=["M", "K"])
def _rowwise_prune_scatter_kernel(
    weight_ptr,
    row_indices_ptr,
    out_ptr,
    M,
    K,
    BLOCK_K: tl.constexpr,
    GRID: tl.constexpr,
    EVEN: tl.constexpr,
):
    """Copy kept rows of ``weight`` into their compressed position in ``out``.

    One CTA walks a strided set of rows (``row = pid, pid + GRID, ...``) and
    copies each kept row as a sequence of ``BLOCK_K`` tiles. When ``EVEN`` the
    row width is an exact multiple of ``BLOCK_K`` so the copy is issued as
    unmasked block DMA (masked contiguous loads drop out of the fast path).
    """
    pid = tl.program_id(0)
    lane = tl.arange(0, BLOCK_K)
    num_k_tiles = tl.cdiv(K, BLOCK_K)
    for row in range(pid, M, GRID):
        out_row = tl.load(row_indices_ptr + row)
        if out_row >= 0:
            for k_tile in range(0, num_k_tiles):
                k_offsets = k_tile * BLOCK_K + lane
                if EVEN:
                    vals = tl.load(weight_ptr + row * K + k_offsets)
                    tl.store(out_ptr + out_row * K + k_offsets, vals)
                else:
                    k_mask = k_offsets < K
                    vals = tl.load(weight_ptr + row * K + k_offsets, mask=k_mask)
                    tl.store(out_ptr + out_row * K + k_offsets, vals, mask=k_mask)


@triton.jit(do_not_specialize=["M", "K"])
def _rowwise_prune_scatter_packed_kernel(
    weight_ptr,
    mask_words_ptr,
    row_indices_ptr,
    out_ptr,
    M,
    K,
    RPP: tl.constexpr,
    BLOCK_K: tl.constexpr,
    EVEN: tl.constexpr,
):
    """Row copy driven by packed bool-mask words (4 rows per scalar load).

    Each program owns a contiguous chunk of ``RPP`` rows (a multiple of 4).
    A single 32-bit load brings in the keep bits of four rows, replacing four
    scalar ``row_indices`` loads.  The first kept row of a chunk reads its
    compressed destination from ``row_indices`` once; later kept rows in the
    same chunk simply increment the destination row, since compaction maps
    kept rows to consecutive output rows.
    """
    pid = tl.program_id(0)
    start = pid * RPP
    end = tl.minimum(start + RPP, M)
    lane = tl.arange(0, BLOCK_K)
    num_k_tiles = tl.cdiv(K, BLOCK_K)
    out_row = -1
    for g in range(0, (end - start) // 4):
        r = start + g * 4
        word = tl.load(mask_words_ptr + (r >> 2))
        for b in tl.static_range(0, 4):
            if ((word >> (8 * b)) & 0xFF) != 0:
                row = r + b
                if out_row < 0:
                    out_row = tl.load(row_indices_ptr + row).to(tl.int32)
                for t in range(0, num_k_tiles):
                    off = t * BLOCK_K + lane
                    if EVEN:
                        vals = tl.load(weight_ptr + row * K + off)
                        tl.store(out_ptr + out_row * K + off, vals)
                    else:
                        km = off < K
                        vals = tl.load(weight_ptr + row * K + off, mask=km)
                        tl.store(out_ptr + out_row * K + off, vals, mask=km)
                out_row += 1


def _compute_row_indices(mask, M, compressed_indices_dtype):
    row_indices = torch.empty(M, dtype=compressed_indices_dtype, device=mask.device)
    counts = torch.empty(1, dtype=torch.int32, device=mask.device)
    with torch_device_fn.device(mask.device):
        if M <= _BLOCK_M:
            block_m = triton.next_power_of_2(M)
            _rowwise_prune_indices_kernel[(1,)](
                mask,
                row_indices,
                counts,
                M,
                BLOCK_M=block_m,
                EVEN=(M == block_m),
                num_warps=8,
            )
        else:
            num_blocks = triton.cdiv(M, _BLOCK_M)
            block_counts = torch.empty(
                num_blocks, dtype=torch.int32, device=mask.device
            )
            block_bases = torch.empty(num_blocks, dtype=torch.int32, device=mask.device)
            _rowwise_prune_block_count_kernel[(num_blocks,)](
                mask, block_counts, M, BLOCK_M=_BLOCK_M
            )
            _rowwise_prune_block_prefix_kernel[(1,)](
                block_counts,
                block_bases,
                counts,
                num_blocks,
                BLOCK_NB=triton.next_power_of_2(num_blocks),
            )
            _rowwise_prune_indices_multi_kernel[(num_blocks,)](
                mask, block_bases, row_indices, M, BLOCK_M=_BLOCK_M
            )
    return row_indices, counts


def _rowwise_prune_impl(weight, mask, compressed_indices_dtype):
    if weight.dim() != 2:
        raise RuntimeError("'weights' should have 2 dimensions.")
    if mask.dtype != torch.bool:
        raise RuntimeError(f"expected scalar type Bool but found {mask.dtype}")
    if mask.numel() != weight.size(0):
        raise RuntimeError(
            "Number of elements in 'mask' should be equivalent to the number of rows "
            "in 'weights'."
        )
    if compressed_indices_dtype not in (torch.int32, torch.int64):
        raise RuntimeError(
            "compressed_indices_dtype should be either int(int32) or long(int64)."
        )

    weight = weight.contiguous()
    mask = mask.contiguous()

    M, K = weight.shape
    if M == 0:
        return torch.empty(
            (0, K), dtype=weight.dtype, device=weight.device
        ), torch.empty(0, dtype=compressed_indices_dtype, device=weight.device)

    row_indices, counts = _compute_row_indices(mask, M, compressed_indices_dtype)
    # The compressed row count is data dependent, so the host must read it back
    # once.  Rather than blocking on ``counts.item()`` *before* the copy (which
    # idles the device for the duration of the sync), the copy is enqueued
    # straight away into an ``M x K`` staging buffer (its shape is known on the
    # host) and the single host read happens afterwards.  The returned tensor is
    # a view of the first ``nnz`` rows, so no extra copy is performed.
    out_buf = torch.empty((M, K), dtype=weight.dtype, device=weight.device)
    tile_elems = min(_MAX_BLOCK_K, _MAX_TILE_BYTES // weight.element_size())
    grid_x = min(M, _SCATTER_GRID)
    with torch_device_fn.device(weight.device):
        packed_ok = M >= 256 and (M % 4) == 0 and (mask.data_ptr() % 4) == 0
        if packed_ok:
            mask_words = mask.view(torch.int32)
            rpp = (M + grid_x - 1) // grid_x
            rpp = ((rpp + 3) // 4) * 4
            run_grid = (M + rpp - 1) // rpp
            BLOCK_K = min(max(triton.next_power_of_2(K), 16), tile_elems)
            even = (K % BLOCK_K) == 0
            _rowwise_prune_scatter_packed_kernel[(run_grid,)](
                weight,
                mask_words,
                row_indices,
                out_buf,
                M,
                K,
                RPP=rpp,
                BLOCK_K=BLOCK_K,
                EVEN=even,
                num_warps=4,
            )
        else:
            BLOCK_K = min(max(triton.next_power_of_2(K), 16), tile_elems)
            even = (K % BLOCK_K) == 0
            _rowwise_prune_scatter_kernel[(grid_x,)](
                weight,
                row_indices,
                out_buf,
                M,
                K,
                BLOCK_K=BLOCK_K,
                GRID=grid_x,
                EVEN=even,
                num_warps=4,
            )
    # One device->host read of the folded kept-row count; by now both kernels
    # are already in flight, so this sync overlaps the copy.
    nnz = _read_kept_count(counts)
    return out_buf[:nnz], row_indices


def _rowwise_prune(weight, mask, compressed_indices_dtype):
    logger.debug("GEMS_KUNLUNXIN _ROWWISE_PRUNE")
    return _rowwise_prune_impl(weight, mask, compressed_indices_dtype)


def rowwise_prune(weight, mask, compressed_indices_dtype):
    """Public export alias for the operator id ``rowwise_prune`` (ATen ``_rowwise_prune``)."""
    return _rowwise_prune(weight, mask, compressed_indices_dtype)
