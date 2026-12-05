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
import threading
from collections import OrderedDict

import torch
import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor

from flag_gems.ops.bmm_w8a8 import bmm_w8a8 as generic_bmm_w8a8
from flag_gems.ops.bmm_w8a8 import validate_inputs
from flag_gems.runtime import torch_device_fn
from flag_gems.utils.device_info import get_sm_count

logger = logging.getLogger(__name__)

_TMA_ALIGN_BYTES = 16
_INT32_PACK_SIZE = 4
_MAX_WORKSPACE_ENTRIES = 16
_MAX_LAUNCH_CACHE_ENTRIES = 256
_MAX_SPLITK_PARTIAL_ELEMS = 16 * 1024 * 1024
_DP4A_MAX_BATCH_ROWS = 4
_DP4A_MIN_COLS = 256
_DP4A_MIN_REDUCTION = 512
_INT32_MAX = 0x7FFFFFFF
_UINT32_MAX = 0xFFFFFFFF

_CACHE_LOCK = threading.Lock()
_SPLITK_WORKSPACES: OrderedDict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = (
    OrderedDict()
)
_LAUNCH_CACHE: OrderedDict[tuple[object, ...], object] = OrderedDict()
_SM_COUNTS: dict[int, int] = {}


def _get_sm_count(device_index: int) -> int:
    count = _SM_COUNTS.get(device_index)
    if count is None:
        count = get_sm_count()
        _SM_COUNTS[device_index] = count
    return count


def _int_spec(value: int) -> int:
    # Mirror Triton CUDA scalar specialization (== 1, % 16 == 0, and int width).
    width = 0 if value <= _INT32_MAX else (1 if value <= _UINT32_MAX else 2)
    return (value == 1) | (((value & 15) == 0) << 1) | (width << 2)


def _run_cached(
    kernel: triton.JITFunction,
    cache_key: tuple[object, ...],
    grid: tuple[int, int, int],
    args: tuple[object, ...],
    kwargs: dict[str, object],
    tail: tuple[object, ...],
) -> None:
    """Bypass per-call Triton/libentry argument binding after first compilation."""
    with _CACHE_LOCK:
        compiled = _LAUNCH_CACHE.get(cache_key)
    if compiled is not None:
        compiled[grid](*args, *tail)
        return
    compiled = kernel[grid](*args, **kwargs)
    with _CACHE_LOCK:
        _LAUNCH_CACHE[cache_key] = compiled
        while len(_LAUNCH_CACHE) > _MAX_LAUNCH_CACHE_ENTRIES:
            _LAUNCH_CACHE.popitem(last=False)


def _get_splitk_workspace(
    device: torch.device,
    device_index: int,
    partial_elems: int,
    num_tiles: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return per-(device, stream) Split-K partial buffer and zeroed tile locks."""
    stream_id = torch._C._cuda_getCurrentRawStream(device_index)
    cache_key = (device_index, stream_id)
    with _CACHE_LOCK:
        cached = _SPLITK_WORKSPACES.get(cache_key)
    if (
        cached is not None
        and cached[0].numel() >= partial_elems
        and cached[1].numel() >= num_tiles
    ):
        return cached
    new_partial_elems = (
        partial_elems if cached is None else max(partial_elems, cached[0].numel())
    )
    new_num_tiles = num_tiles if cached is None else max(num_tiles, cached[1].numel())
    # Allocate outside _CACHE_LOCK; tile locks self-reset to 0 inside the kernel.
    partial_buffer = torch.empty(new_partial_elems, device=device, dtype=torch.int32)
    tile_locks = torch.zeros(new_num_tiles, device=device, dtype=torch.int32)
    entry = (partial_buffer, tile_locks)
    with _CACHE_LOCK:
        _SPLITK_WORKSPACES[cache_key] = entry
        _SPLITK_WORKSPACES.move_to_end(cache_key)
        while len(_SPLITK_WORKSPACES) > _MAX_WORKSPACE_ENTRIES:
            _SPLITK_WORKSPACES.popitem(last=False)
    return entry


def _is_tma_aligned(
    data_ptr: int,
    elem_bytes: int,
    stride_b: int,
    stride_row: int,
    stride_inner: int,
) -> bool:
    return (
        stride_inner == 1
        and stride_b > 0
        and stride_row > 0
        and (data_ptr & (_TMA_ALIGN_BYTES - 1)) == 0
        and ((stride_b * elem_bytes) & (_TMA_ALIGN_BYTES - 1)) == 0
        and ((stride_row * elem_bytes) & (_TMA_ALIGN_BYTES - 1)) == 0
    )


def _can_use_dp4a_gemv(
    act_ptr: int,
    a_sb: int,
    a_sm: int,
    weight_ptr: int,
    b_sb: int,
    b_sn: int,
    batch: int,
    rows: int,
    cols: int,
    reduction: int,
) -> bool:
    return (
        batch * rows <= _DP4A_MAX_BATCH_ROWS
        and cols >= _DP4A_MIN_COLS
        and reduction >= _DP4A_MIN_REDUCTION
        and (reduction & (_INT32_PACK_SIZE - 1)) == 0
        and (act_ptr & (_INT32_PACK_SIZE - 1)) == 0
        and (weight_ptr & (_INT32_PACK_SIZE - 1)) == 0
        and (a_sb & (_INT32_PACK_SIZE - 1)) == 0
        and (a_sm & (_INT32_PACK_SIZE - 1)) == 0
        and (b_sb & (_INT32_PACK_SIZE - 1)) == 0
        and (b_sn & (_INT32_PACK_SIZE - 1)) == 0
    )


def _select_split_k(
    total_tiles: int,
    k_tiles: int,
    block_m: int,
    block_n: int,
    sm_count: int,
    max_split: int,
) -> int:
    if total_tiles >= sm_count or k_tiles < 2 or max_split <= 1:
        return 1
    tile_elems = block_m * block_n
    best = 1
    for candidate in (2, 4, 8):
        if candidate > max_split or candidate > k_tiles:
            break
        if total_tiles * candidate * tile_elems > _MAX_SPLITK_PARTIAL_ELEMS:
            break
        if total_tiles * candidate <= sm_count + 16:
            best = candidate
    return best


@triton.jit
def _dp4a_s8(weight_packed, act_packed, acc):
    # dp4a fuses 4 signed INT8 MACs per instruction without widening to INT32.
    return tl.inline_asm_elementwise(
        asm="dp4a.s32.s32 $0, $1, $2, $3;",
        constraints="=r,r,r,r",
        args=[weight_packed, act_packed[None, :], acc],
        dtype=tl.int32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _store_scaled_row(
    acc,
    sa_batch,
    out_batch,
    row_idx,
    stride_sam,
    stride_cm,
    stride_cn,
    col_offs,
    col_mask,
    sb,
):
    row_i64 = row_idx.to(tl.int64)
    sa = tl.load(sa_batch + row_i64 * stride_sam).to(tl.float32)
    scaled = (tl.sum(acc, axis=1).to(tl.float32) * sa) * sb
    tl.store(
        out_batch + row_i64 * stride_cm + col_offs.to(tl.int64) * stride_cn,
        scaled,
        mask=col_mask,
    )


@triton.jit
def _store_scaled_tile(
    acc_mn,
    act_scale_ptr,
    weight_scale_ptr,
    out_ptr,
    batch_i64,
    offs_m,
    offs_n,
    rows,
    cols,
    stride_sab,
    stride_sam,
    stride_sbb,
    stride_sbn,
    stride_cb,
    stride_cm,
    stride_cn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row_offs = offs_m + tl.arange(0, BLOCK_M)
    col_offs = offs_n + tl.arange(0, BLOCK_N)
    sa = tl.load(
        act_scale_ptr + batch_i64 * stride_sab + row_offs.to(tl.int64) * stride_sam,
        mask=row_offs < rows,
        other=0.0,
    ).to(tl.float32)
    sb = tl.load(
        weight_scale_ptr + batch_i64 * stride_sbb + col_offs.to(tl.int64) * stride_sbn,
        mask=col_offs < cols,
        other=0.0,
    ).to(tl.float32)
    scaled = (acc_mn.to(tl.float32) * sa[:, None]) * sb[None, :]
    c_ptr = (
        out_ptr
        + batch_i64 * stride_cb
        + row_offs[:, None].to(tl.int64) * stride_cm
        + col_offs[None, :].to(tl.int64) * stride_cn
    )
    tl.store(
        c_ptr,
        scaled,
        mask=(row_offs[:, None] < rows) & (col_offs[None, :] < cols),
    )


@triton.jit
def bmm_w8a8_dp4a_kernel(
    act_i32_ptr,
    weight_i32_ptr,
    act_scale_ptr,
    weight_scale_ptr,
    out_ptr,
    rows,
    cols,
    reduction_i32,
    stride_ab,
    stride_am,
    stride_bb,
    stride_bn,
    stride_sab,
    stride_sam,
    stride_sbb,
    stride_sbn,
    stride_cb,
    stride_cm,
    stride_cn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K32: tl.constexpr,
    EVEN_K: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    batch = tl.program_id(2).to(tl.int64)
    col_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    k_offs = tl.arange(0, BLOCK_K32)
    col_mask = col_offs < cols
    row_base = pid_m * BLOCK_M
    num_k = tl.cdiv(reduction_i32, BLOCK_K32)

    weight_ptr = (
        weight_i32_ptr
        + batch * stride_bb
        + col_offs[:, None].to(tl.int64) * stride_bn
        + k_offs[None, :]
    )
    act_batch = act_i32_ptr + batch * stride_ab
    sa_batch = act_scale_ptr + batch * stride_sab
    out_batch = out_ptr + batch * stride_cb
    sb = tl.load(
        weight_scale_ptr + batch * stride_sbb + col_offs.to(tl.int64) * stride_sbn,
        mask=col_mask,
        other=0.0,
    ).to(tl.float32)

    if BLOCK_M == 1:
        acc0 = tl.zeros((BLOCK_N, BLOCK_K32), dtype=tl.int32)
        a_ptr0 = act_batch + row_base.to(tl.int64) * stride_am + k_offs
        for ki in range(0, num_k):
            if EVEN_K:
                b_val = tl.load(weight_ptr, mask=col_mask[:, None], other=0)
                a_val0 = tl.load(a_ptr0)
            else:
                k_mask = (ki * BLOCK_K32 + k_offs) < reduction_i32
                b_val = tl.load(
                    weight_ptr, mask=col_mask[:, None] & k_mask[None, :], other=0
                )
                a_val0 = tl.load(a_ptr0, mask=k_mask, other=0)
            acc0 = _dp4a_s8(b_val, a_val0, acc0)
            a_ptr0 += BLOCK_K32
            weight_ptr += BLOCK_K32
        _store_scaled_row(
            acc0,
            sa_batch,
            out_batch,
            row_base,
            stride_sam,
            stride_cm,
            stride_cn,
            col_offs,
            col_mask,
            sb,
        )
    else:
        acc0 = tl.zeros((BLOCK_N, BLOCK_K32), dtype=tl.int32)
        acc1 = tl.zeros((BLOCK_N, BLOCK_K32), dtype=tl.int32)
        valid1 = (row_base + 1) < rows
        a_ptr0 = act_batch + row_base.to(tl.int64) * stride_am + k_offs
        a_ptr1 = act_batch + (row_base + 1).to(tl.int64) * stride_am + k_offs
        for ki in range(0, num_k):
            if EVEN_K:
                b_val = tl.load(weight_ptr, mask=col_mask[:, None], other=0)
                a_val0 = tl.load(a_ptr0)
                a_val1 = tl.load(a_ptr1, mask=valid1, other=0)
            else:
                k_mask = (ki * BLOCK_K32 + k_offs) < reduction_i32
                b_val = tl.load(
                    weight_ptr, mask=col_mask[:, None] & k_mask[None, :], other=0
                )
                a_val0 = tl.load(a_ptr0, mask=k_mask, other=0)
                a_val1 = tl.load(a_ptr1, mask=k_mask & valid1, other=0)
            acc0 = _dp4a_s8(b_val, a_val0, acc0)
            acc1 = _dp4a_s8(b_val, a_val1, acc1)
            a_ptr0 += BLOCK_K32
            a_ptr1 += BLOCK_K32
            weight_ptr += BLOCK_K32
        _store_scaled_row(
            acc0,
            sa_batch,
            out_batch,
            row_base,
            stride_sam,
            stride_cm,
            stride_cn,
            col_offs,
            col_mask,
            sb,
        )
        if valid1:
            _store_scaled_row(
                acc1,
                sa_batch,
                out_batch,
                row_base + 1,
                stride_sam,
                stride_cm,
                stride_cn,
                col_offs,
                col_mask,
                sb,
            )


@triton.jit
def bmm_w8a8_tma_kernel(
    act_desc,
    weight_desc,
    act_scale_ptr,
    weight_scale_ptr,
    out_ptr,
    partial_ptr,
    locks_ptr,
    rows,
    cols,
    reduction,
    stride_sab,
    stride_sam,
    stride_sbb,
    stride_sbn,
    stride_cb,
    stride_cm,
    stride_cn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    N_FIRST: tl.constexpr,
    SWAP_AB: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    pid_mn = tl.program_id(0)
    pid_k = tl.program_id(1)
    batch = tl.program_id(2)
    batch_i64 = batch.to(tl.int64)
    num_m = tl.cdiv(rows, BLOCK_M)
    num_n = tl.cdiv(cols, BLOCK_N)
    if N_FIRST:
        pid_n = pid_mn // num_m
        pid_m = pid_mn % num_m
    elif GROUP_M > 1:
        group_span = GROUP_M * num_n
        group_id = pid_mn // group_span
        first_m = group_id * GROUP_M
        group_rows = tl.minimum(num_m - first_m, GROUP_M)
        pid_m = first_m + (pid_mn % group_rows)
        pid_n = (pid_mn % group_span) // group_rows
    else:
        pid_m = pid_mn // num_n
        pid_n = pid_mn % num_n

    offs_m = pid_m * BLOCK_M
    offs_n = pid_n * BLOCK_N
    acc = tl.zeros(
        (BLOCK_N, BLOCK_M) if SWAP_AB else (BLOCK_M, BLOCK_N), dtype=tl.int32
    )

    if SPLIT_K == 1:
        for k in tl.range(0, reduction, BLOCK_K):
            a_tile = act_desc.load([batch, offs_m, k]).reshape(BLOCK_M, BLOCK_K)
            b_tile = weight_desc.load([batch, offs_n, k]).reshape(BLOCK_N, BLOCK_K)
            if SWAP_AB:
                # Swap operands when M <= 32 so LHS has >= 64 rows for Hopper WGMMA.
                acc = tl.dot(b_tile, tl.trans(a_tile), acc, out_dtype=tl.int32)
            else:
                acc = tl.dot(a_tile, tl.trans(b_tile), acc, out_dtype=tl.int32)
        acc_mn = tl.trans(acc) if SWAP_AB else acc
        _store_scaled_tile(
            acc_mn,
            act_scale_ptr,
            weight_scale_ptr,
            out_ptr,
            batch_i64,
            offs_m,
            offs_n,
            rows,
            cols,
            stride_sab,
            stride_sam,
            stride_sbb,
            stride_sbn,
            stride_cb,
            stride_cm,
            stride_cn,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
        )
    else:
        total_k_tiles = tl.cdiv(reduction, BLOCK_K)
        tiles_per_split = tl.cdiv(total_k_tiles, SPLIT_K)
        k_start = pid_k * tiles_per_split
        k_end = tl.minimum(k_start + tiles_per_split, total_k_tiles)
        for ki in tl.range(k_start, k_end):
            k = ki * BLOCK_K
            a_tile = act_desc.load([batch, offs_m, k]).reshape(BLOCK_M, BLOCK_K)
            b_tile = weight_desc.load([batch, offs_n, k]).reshape(BLOCK_N, BLOCK_K)
            if SWAP_AB:
                acc = tl.dot(b_tile, tl.trans(a_tile), acc, out_dtype=tl.int32)
            else:
                acc = tl.dot(a_tile, tl.trans(b_tile), acc, out_dtype=tl.int32)
        acc_mn = tl.trans(acc) if SWAP_AB else acc
        tile_id = batch_i64 * (num_m * num_n) + pid_mn
        tile_stride = BLOCK_M * BLOCK_N
        tile_offs = (
            tl.arange(0, BLOCK_M)[:, None] * BLOCK_N + tl.arange(0, BLOCK_N)[None, :]
        )
        slot_base = partial_ptr + tile_id * SPLIT_K * tile_stride
        # Bypass L1 (.cg) so the winning CTA reads fresh partial sums across graph replays.
        tl.store(
            slot_base + pid_k.to(tl.int64) * tile_stride + tile_offs,
            acc_mn,
            cache_modifier=".cg",
        )
        # Ensure all CTA lanes finish partial stores before thread 0 signals arrival.
        tl.debug_barrier()
        arrived = tl.atomic_add(locks_ptr + tile_id, 1, sem="acq_rel", scope="gpu")
        if arrived == SPLIT_K - 1:
            total = tl.load(slot_base + tile_offs, cache_modifier=".cg")
            for slot in tl.static_range(1, SPLIT_K):
                total += tl.load(
                    slot_base + slot * tile_stride + tile_offs, cache_modifier=".cg"
                )
            tl.store(locks_ptr + tile_id, 0, cache_modifier=".cg")
            _store_scaled_tile(
                total,
                act_scale_ptr,
                weight_scale_ptr,
                out_ptr,
                batch_i64,
                offs_m,
                offs_n,
                rows,
                cols,
                stride_sab,
                stride_sam,
                stride_sbb,
                stride_sbn,
                stride_cb,
                stride_cm,
                stride_cn,
                BLOCK_M=BLOCK_M,
                BLOCK_N=BLOCK_N,
            )


@triton.jit
def bmm_w8a8_tma_cstore_kernel(
    act_desc,
    weight_desc,
    out_desc,
    act_scale_ptr,
    weight_scale_ptr,
    rows,
    cols,
    reduction,
    stride_sab,
    stride_sam,
    stride_sbb,
    stride_sbn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    OUT_DTYPE: tl.constexpr,
):
    pid = tl.program_id(0)
    batch = tl.program_id(1)
    batch_i64 = batch.to(tl.int64)
    num_m = tl.cdiv(rows, BLOCK_M)
    num_n = tl.cdiv(cols, BLOCK_N)
    group_span = GROUP_M * num_n
    group_id = pid // group_span
    first_m = group_id * GROUP_M
    group_rows = tl.minimum(num_m - first_m, GROUP_M)
    pid_m = first_m + (pid % group_rows)
    pid_n = (pid % group_span) // group_rows

    offs_m = pid_m * BLOCK_M
    offs_n = pid_n * BLOCK_N
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.int32)
    for k in tl.range(0, reduction, BLOCK_K):
        a_tile = act_desc.load([batch, offs_m, k]).reshape(BLOCK_M, BLOCK_K)
        b_tile = weight_desc.load([batch, offs_n, k]).reshape(BLOCK_N, BLOCK_K)
        acc = tl.dot(a_tile, tl.trans(b_tile), acc, out_dtype=tl.int32)

    row_offs = offs_m + tl.arange(0, BLOCK_M)
    col_offs = offs_n + tl.arange(0, BLOCK_N)
    sa = tl.load(
        act_scale_ptr + batch_i64 * stride_sab + row_offs.to(tl.int64) * stride_sam,
        mask=row_offs < rows,
        other=0.0,
    ).to(tl.float32)
    sb = tl.load(
        weight_scale_ptr + batch_i64 * stride_sbb + col_offs.to(tl.int64) * stride_sbn,
        mask=col_offs < cols,
        other=0.0,
    ).to(tl.float32)
    scaled = ((acc.to(tl.float32) * sa[:, None]) * sb[None, :]).to(OUT_DTYPE)
    out_desc.store([batch, offs_m, offs_n], scaled.reshape(1, BLOCK_M, BLOCK_N))


@triton.jit
def bmm_w8a8_nt_tail_kernel(
    act_ptr,
    weight_ptr,
    act_scale_ptr,
    weight_scale_ptr,
    out_ptr,
    rows,
    cols,
    reduction,
    stride_ab,
    stride_am,
    stride_bb,
    stride_bn,
    stride_sab,
    stride_sam,
    stride_sbb,
    stride_sbn,
    stride_cb,
    stride_cm,
    stride_cn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    batch_i64 = tl.program_id(1).to(tl.int64)
    num_n = tl.cdiv(cols, BLOCK_N)
    pid_m = pid // num_n
    pid_n = pid % num_n
    offs_m = pid_m * BLOCK_M
    offs_n = pid_n * BLOCK_N
    row_offs = offs_m + tl.arange(0, BLOCK_M)
    col_offs = offs_n + tl.arange(0, BLOCK_N)
    k_offs = tl.arange(0, BLOCK_K)
    row_mask = row_offs[:, None] < rows
    col_mask = col_offs[:, None] < cols
    a_tile_ptr = (
        act_ptr
        + batch_i64 * stride_ab
        + row_offs[:, None].to(tl.int64) * stride_am
        + k_offs[None, :]
    )
    b_tile_ptr = (
        weight_ptr
        + batch_i64 * stride_bb
        + col_offs[:, None].to(tl.int64) * stride_bn
        + k_offs[None, :]
    )
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.int32)
    for k0 in range(0, reduction, BLOCK_K):
        k_mask = (k0 + k_offs[None, :]) < reduction
        a_val = tl.load(a_tile_ptr, mask=row_mask & k_mask, other=0)
        b_val = tl.load(b_tile_ptr, mask=col_mask & k_mask, other=0)
        acc = tl.dot(a_val, tl.trans(b_val), acc, out_dtype=tl.int32)
        a_tile_ptr += BLOCK_K
        b_tile_ptr += BLOCK_K
    _store_scaled_tile(
        acc,
        act_scale_ptr,
        weight_scale_ptr,
        out_ptr,
        batch_i64,
        offs_m,
        offs_n,
        rows,
        cols,
        stride_sab,
        stride_sam,
        stride_sbb,
        stride_sbn,
        stride_cb,
        stride_cm,
        stride_cn,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
    )


def _launch_dp4a_gemv(
    device_index: int,
    activation: torch.Tensor,
    weight: torch.Tensor,
    activation_scale: torch.Tensor,
    weight_scale: torch.Tensor,
    out: torch.Tensor,
    batch: int,
    rows: int,
    cols: int,
    reduction: int,
    sa_sb: int,
    sa_sm: int,
    sb_sb: int,
    sb_sn: int,
    out_sb: int,
    out_sm: int,
    out_sn: int,
) -> None:
    act_i32 = activation.view(torch.int32)
    weight_i32 = weight.transpose(1, 2).view(torch.int32)
    a_sb, a_sm, _ = act_i32.stride()
    b_sb, b_sn, _ = weight_i32.stride()
    reduction_i32 = reduction // _INT32_PACK_SIZE
    block_m, block_n = (1, 2) if rows == 1 else (2, 4)
    block_k32 = 256 if reduction_i32 >= 256 else 128
    even_k = reduction_i32 % block_k32 == 0
    grid = (triton.cdiv(cols, block_n), triton.cdiv(rows, block_m), batch)
    ptr_mask = (
        ((act_i32.data_ptr() & 15) == 0)
        | (((weight_i32.data_ptr() & 15) == 0) << 1)
        | (((activation_scale.data_ptr() & 15) == 0) << 2)
        | (((weight_scale.data_ptr() & 15) == 0) << 3)
        | (((out.data_ptr() & 15) == 0) << 4)
    )
    cache_key = (
        0,
        device_index,
        out.dtype,
        activation_scale.dtype,
        weight_scale.dtype,
        ptr_mask,
        _int_spec(rows),
        _int_spec(cols),
        _int_spec(reduction_i32),
        _int_spec(a_sb),
        _int_spec(a_sm),
        _int_spec(b_sb),
        _int_spec(b_sn),
        _int_spec(sa_sb),
        _int_spec(sa_sm),
        _int_spec(sb_sb),
        _int_spec(sb_sn),
        _int_spec(out_sb),
        _int_spec(out_sm),
        _int_spec(out_sn),
        block_m,
        block_n,
        block_k32,
        even_k,
    )
    args = (
        act_i32,
        weight_i32,
        activation_scale,
        weight_scale,
        out,
        rows,
        cols,
        reduction_i32,
        a_sb,
        a_sm,
        b_sb,
        b_sn,
        sa_sb,
        sa_sm,
        sb_sb,
        sb_sn,
        out_sb,
        out_sm,
        out_sn,
    )
    tail = (block_m, block_n, block_k32, even_k)
    kwargs = {
        "BLOCK_M": block_m,
        "BLOCK_N": block_n,
        "BLOCK_K32": block_k32,
        "EVEN_K": even_k,
        "num_warps": 4,
        "num_stages": 3,
    }
    _run_cached(bmm_w8a8_dp4a_kernel, cache_key, grid, args, kwargs, tail)


def _select_tma_config(
    batch: int,
    rows: int,
    cols: int,
    reduction: int,
    sm_count: int,
    allow_tma_store: bool,
) -> tuple[bool, int, int, int, int, bool, bool, int, int, int]:
    """Return (use_cstore, bm, bn, bk, group_m, n_first, swap_ab, max_split, warps, stages)."""
    if (
        allow_tma_store
        and 128 <= reduction <= 256
        and rows >= 256
        and cols >= 1024
        and batch * triton.cdiv(rows, 64) * triton.cdiv(cols, 256) >= sm_count
    ):
        # Short-K wide-N shapes are epilogue-bound; 1 warpgroup 64x256 doubles occupancy.
        return (True, 64, 256, 128, 8, False, False, 1, 4, 2)

    large_tiles = batch * triton.cdiv(rows, 128) * triton.cdiv(cols, 256)
    if rows >= 256 and cols >= 256 and (rows > 2048 or large_tiles >= sm_count):
        stages = 4 if (reduction >= 2048 and rows <= 8192) else 3
        return (allow_tma_store, 128, 256, 128, 8, False, False, 1, 8, stages)

    block_k = 256 if reduction >= 512 else (128 if reduction >= 128 else 64)
    if rows <= 32 and cols >= 64:
        stages = 3 if block_k == 256 else 4
        return (False, 16, 64, block_k, 4, False, True, 4, 4, stages)
    if rows <= 64:
        return (False, 64, 16, block_k, 4, True, False, 2, 4, 4)
    if rows <= 128:
        return (False, 64, 32, block_k, 4, True, False, 2, 4, 4)
    if rows <= 256:
        return (False, 64, 32, block_k, 4, True, False, 1, 4, 4)
    if rows <= 512:
        stages = 4 if block_k == 256 else 5
        return (False, 64, 64, block_k, 4, True, False, 1, 4, stages)
    return (False, 64, 128, min(block_k, 128), 8, False, False, 1, 4, 4)


def _launch_tma_gemm(
    device_index: int,
    activation: torch.Tensor,
    a_stride: tuple[int, int, int],
    weight: torch.Tensor,
    b_sb: int,
    b_sn: int,
    activation_scale: torch.Tensor,
    weight_scale: torch.Tensor,
    out: torch.Tensor,
    out_dtype: torch.dtype,
    batch: int,
    rows: int,
    cols: int,
    reduction: int,
    sa_sb: int,
    sa_sm: int,
    sb_sb: int,
    sb_sn: int,
    out_sb: int,
    out_sm: int,
    out_sn: int,
) -> None:
    sm_count = _get_sm_count(device_index)
    allow_tma_store = (
        rows >= 256
        and cols >= 256
        and out_dtype in (torch.bfloat16, torch.float16)
        and _is_tma_aligned(out.data_ptr(), 2, out_sb, out_sm, out_sn)
    )
    (
        use_cstore,
        block_m,
        block_n,
        block_k,
        group_m,
        n_first,
        swap_ab,
        max_split,
        warps,
        stages,
    ) = _select_tma_config(batch, rows, cols, reduction, sm_count, allow_tma_store)

    act_desc = TensorDescriptor(
        activation, (batch, rows, reduction), a_stride, (1, block_m, block_k)
    )
    weight_desc = TensorDescriptor(
        weight, (batch, cols, reduction), (b_sb, b_sn, 1), (1, block_n, block_k)
    )
    num_tiles_batch = triton.cdiv(rows, block_m) * triton.cdiv(cols, block_n)
    desc_spec = (
        batch == 1,
        _int_spec(a_stride[0]),
        _int_spec(a_stride[1]),
        _int_spec(b_sb),
        _int_spec(b_sn),
    )

    if use_cstore:
        out_desc = TensorDescriptor(
            out, (batch, rows, cols), (out_sb, out_sm, out_sn), (1, block_m, block_n)
        )
        tl_out_dtype = tl.bfloat16 if out_dtype == torch.bfloat16 else tl.float16
        ptr_mask = ((activation_scale.data_ptr() & 15) == 0) | (
            ((weight_scale.data_ptr() & 15) == 0) << 1
        )
        cache_key = (
            2,
            device_index,
            out_dtype,
            activation_scale.dtype,
            weight_scale.dtype,
            ptr_mask,
            desc_spec,
            _int_spec(rows),
            _int_spec(cols),
            _int_spec(reduction),
            _int_spec(sa_sb),
            _int_spec(sa_sm),
            _int_spec(sb_sb),
            _int_spec(sb_sn),
            _int_spec(out_sb),
            _int_spec(out_sm),
            block_m,
            block_n,
            block_k,
            group_m,
            warps,
            stages,
        )
        args = (
            act_desc,
            weight_desc,
            out_desc,
            activation_scale,
            weight_scale,
            rows,
            cols,
            reduction,
            sa_sb,
            sa_sm,
            sb_sb,
            sb_sn,
        )
        tail = (block_m, block_n, block_k, group_m, tl_out_dtype)
        kwargs = {
            "BLOCK_M": block_m,
            "BLOCK_N": block_n,
            "BLOCK_K": block_k,
            "GROUP_M": group_m,
            "OUT_DTYPE": tl_out_dtype,
            "num_warps": warps,
            "num_stages": stages,
        }
        _run_cached(
            bmm_w8a8_tma_cstore_kernel,
            cache_key,
            (num_tiles_batch, batch, 1),
            args,
            kwargs,
            tail,
        )
        return

    total_tiles = batch * num_tiles_batch
    split_k = _select_split_k(
        total_tiles,
        triton.cdiv(reduction, block_k),
        block_m,
        block_n,
        sm_count,
        max_split,
    )
    if split_k > 1:
        partial_elems = total_tiles * split_k * block_m * block_n
        partial_ptr, locks_ptr = _get_splitk_workspace(
            activation.device, device_index, partial_elems, total_tiles
        )
    else:
        partial_ptr, locks_ptr = out, out
    ptr_mask = (
        ((activation_scale.data_ptr() & 15) == 0)
        | (((weight_scale.data_ptr() & 15) == 0) << 1)
        | (((out.data_ptr() & 15) == 0) << 2)
        | (((partial_ptr.data_ptr() & 15) == 0) << 3)
        | (((locks_ptr.data_ptr() & 15) == 0) << 4)
    )
    cache_key = (
        1,
        device_index,
        out_dtype,
        activation_scale.dtype,
        weight_scale.dtype,
        ptr_mask,
        desc_spec,
        _int_spec(rows),
        _int_spec(cols),
        _int_spec(reduction),
        _int_spec(sa_sb),
        _int_spec(sa_sm),
        _int_spec(sb_sb),
        _int_spec(sb_sn),
        _int_spec(out_sb),
        _int_spec(out_sm),
        _int_spec(out_sn),
        block_m,
        block_n,
        block_k,
        group_m,
        n_first,
        swap_ab,
        split_k,
        warps,
        stages,
    )
    args = (
        act_desc,
        weight_desc,
        activation_scale,
        weight_scale,
        out,
        partial_ptr,
        locks_ptr,
        rows,
        cols,
        reduction,
        sa_sb,
        sa_sm,
        sb_sb,
        sb_sn,
        out_sb,
        out_sm,
        out_sn,
    )
    tail = (block_m, block_n, block_k, group_m, n_first, swap_ab, split_k)
    kwargs = {
        "BLOCK_M": block_m,
        "BLOCK_N": block_n,
        "BLOCK_K": block_k,
        "GROUP_M": group_m,
        "N_FIRST": n_first,
        "SWAP_AB": swap_ab,
        "SPLIT_K": split_k,
        "num_warps": warps,
        "num_stages": stages,
    }
    _run_cached(
        bmm_w8a8_tma_kernel,
        cache_key,
        (num_tiles_batch, split_k, batch),
        args,
        kwargs,
        tail,
    )


def _launch_nt_tail(
    device_index: int,
    activation: torch.Tensor,
    a_sb: int,
    a_sm: int,
    weight: torch.Tensor,
    b_sb: int,
    b_sn: int,
    activation_scale: torch.Tensor,
    weight_scale: torch.Tensor,
    out: torch.Tensor,
    batch: int,
    rows: int,
    cols: int,
    reduction: int,
    sa_sb: int,
    sa_sm: int,
    sb_sb: int,
    sb_sn: int,
    out_sb: int,
    out_sm: int,
    out_sn: int,
) -> None:
    if reduction <= 64:
        block_m, block_n, block_k, warps, stages = 32, 32, 64, 2, 1
    elif reduction <= 256:
        block_m, block_n, block_k, warps, stages = 32, 32, 256, 4, 1
    else:
        block_m, block_n, block_k, warps, stages = 64, 64, 128, 4, 4
    grid = (triton.cdiv(rows, block_m) * triton.cdiv(cols, block_n), batch, 1)
    ptr_mask = (
        ((activation.data_ptr() & 15) == 0)
        | (((weight.data_ptr() & 15) == 0) << 1)
        | (((activation_scale.data_ptr() & 15) == 0) << 2)
        | (((weight_scale.data_ptr() & 15) == 0) << 3)
        | (((out.data_ptr() & 15) == 0) << 4)
    )
    cache_key = (
        3,
        device_index,
        out.dtype,
        activation_scale.dtype,
        weight_scale.dtype,
        ptr_mask,
        _int_spec(rows),
        _int_spec(cols),
        _int_spec(reduction),
        _int_spec(a_sb),
        _int_spec(a_sm),
        _int_spec(b_sb),
        _int_spec(b_sn),
        _int_spec(sa_sb),
        _int_spec(sa_sm),
        _int_spec(sb_sb),
        _int_spec(sb_sn),
        _int_spec(out_sb),
        _int_spec(out_sm),
        _int_spec(out_sn),
        block_m,
        block_n,
        block_k,
        warps,
        stages,
    )
    args = (
        activation,
        weight,
        activation_scale,
        weight_scale,
        out,
        rows,
        cols,
        reduction,
        a_sb,
        a_sm,
        b_sb,
        b_sn,
        sa_sb,
        sa_sm,
        sb_sb,
        sb_sn,
        out_sb,
        out_sm,
        out_sn,
    )
    tail = (block_m, block_n, block_k)
    kwargs = {
        "BLOCK_M": block_m,
        "BLOCK_N": block_n,
        "BLOCK_K": block_k,
        "num_warps": warps,
        "num_stages": stages,
    }
    _run_cached(bmm_w8a8_nt_tail_kernel, cache_key, grid, args, kwargs, tail)


def _dispatch_nt(
    device_index: int,
    activation: torch.Tensor,
    a_stride: tuple[int, int, int],
    weight: torch.Tensor,
    b_sb: int,
    b_sn: int,
    activation_scale: torch.Tensor,
    weight_scale: torch.Tensor,
    out: torch.Tensor,
    out_dtype: torch.dtype,
    batch: int,
    rows: int,
    cols: int,
    reduction: int,
) -> None:
    sa_sb = activation_scale.stride(0)
    sa_sm = activation_scale.stride(1)
    sb_sb = weight_scale.stride(0)
    sb_sn = weight_scale.stride(-1)
    out_sb, out_sm, out_sn = out.stride()
    act_ptr = activation.data_ptr()
    weight_ptr = weight.data_ptr()
    a_sb, a_sm, _ = a_stride

    if _can_use_dp4a_gemv(
        act_ptr, a_sb, a_sm, weight_ptr, b_sb, b_sn, batch, rows, cols, reduction
    ):
        _launch_dp4a_gemv(
            device_index,
            activation,
            weight,
            activation_scale,
            weight_scale,
            out,
            batch,
            rows,
            cols,
            reduction,
            sa_sb,
            sa_sm,
            sb_sb,
            sb_sn,
            out_sb,
            out_sm,
            out_sn,
        )
        return

    if (
        reduction >= 64
        and (reduction & (_TMA_ALIGN_BYTES - 1)) == 0
        and _is_tma_aligned(act_ptr, 1, a_sb, a_sm, 1)
        and _is_tma_aligned(weight_ptr, 1, b_sb, b_sn, 1)
    ):
        _launch_tma_gemm(
            device_index,
            activation,
            a_stride,
            weight,
            b_sb,
            b_sn,
            activation_scale,
            weight_scale,
            out,
            out_dtype,
            batch,
            rows,
            cols,
            reduction,
            sa_sb,
            sa_sm,
            sb_sb,
            sb_sn,
            out_sb,
            out_sm,
            out_sn,
        )
        return

    _launch_nt_tail(
        device_index,
        activation,
        a_sb,
        a_sm,
        weight,
        b_sb,
        b_sn,
        activation_scale,
        weight_scale,
        out,
        batch,
        rows,
        cols,
        reduction,
        sa_sb,
        sa_sm,
        sb_sb,
        sb_sn,
        out_sb,
        out_sm,
        out_sn,
    )


def bmm_w8a8(
    activation: torch.Tensor,
    weight: torch.Tensor,
    activation_scale: torch.Tensor,
    weight_scale: torch.Tensor,
    out_dtype: torch.dtype = torch.bfloat16,
    out: torch.Tensor | None = None,
    *,
    block_size: tuple[int, int, int] = (128, 128, 128),
    config: tuple[int, int, int, int, int, int] | None = None,
) -> torch.Tensor:
    """Hopper-optimized channel-wise signed INT8 batched matrix multiplication.

    Computes ``out[b] = (activation[b] @ weight[b]) * activation_scale[b] * weight_scale[b]``
    with exact INT32 accumulation and FP32 scaling before casting to ``out_dtype``.
    ``block_size`` is accepted for API compatibility with the generic entry point.
    """
    logger.debug("GEMS NVIDIA HOPPER BMM_W8A8")
    if config is not None:
        return generic_bmm_w8a8(
            activation,
            weight,
            activation_scale,
            weight_scale,
            out_dtype,
            out,
            block_size=block_size,
            config=config,
        )
    out = validate_inputs(
        activation, weight, activation_scale, weight_scale, out_dtype, out
    )
    batch, rows, reduction = activation.shape
    cols = weight.shape[2]
    if batch * rows * cols == 0:
        return out
    if reduction == 0:
        out.zero_()
        return out
    a_stride = activation.stride()
    b_sb, b_sk, b_sn = weight.stride()
    if a_stride[2] != 1 or b_sk != 1:
        return generic_bmm_w8a8(
            activation,
            weight,
            activation_scale,
            weight_scale,
            out_dtype,
            out,
            block_size=block_size,
            config=None,
        )

    device = activation.device
    cur_device = torch.cuda.current_device()
    device_index = cur_device if device.index is None else device.index
    if device_index == cur_device:
        _dispatch_nt(
            device_index,
            activation,
            a_stride,
            weight,
            b_sb,
            b_sn,
            activation_scale,
            weight_scale,
            out,
            out_dtype,
            batch,
            rows,
            cols,
            reduction,
        )
    else:
        with torch_device_fn.device(device):
            _dispatch_nt(
                device_index,
                activation,
                a_stride,
                weight,
                b_sb,
                b_sn,
                activation_scale,
                weight_scale,
                out,
                out_dtype,
                batch,
                rows,
                cols,
                reduction,
            )
    return out
