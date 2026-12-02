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

import torch
import triton
import triton.language as tl

from flag_gems import runtime
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils import triton_lang_extension as ext
from flag_gems.utils.limits import get_dtype_min
from flag_gems.utils.tile_solver import (
    get_device_topology,
    solve_occupancy_adaptive_split_n,
)

logger = logging.getLogger(__name__)
_ARGMAX_SPLIT_WS: dict[torch.device, tuple[torch.Tensor, torch.Tensor]] = {}


def _get_argmax_workspace(device: torch.device, needed_elems: int):
    """Return per-device `(part_val, part_idx)` scratch buffers for 2-stage Split-N argmax."""
    buf = _ARGMAX_SPLIT_WS.get(device)
    if buf is None or buf[0].numel() < needed_elems:
        alloc_elems = max(needed_elems, 4096)
        buf = (
            torch.empty((alloc_elems,), dtype=torch.float32, device=device),
            torch.empty((alloc_elems,), dtype=torch.int32, device=device),
        )
        _ARGMAX_SPLIT_WS[device] = buf
    return buf[0], buf[1]


@libentry()
@triton.jit
def argmax_kernel_1(
    inp,
    mid_value,
    mid_index,
    M,
    BLOCK_SIZE: tl.constexpr,
):
    pid = ext.program_id(0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    inp_ptrs = inp + offset
    mask = offset < M
    min_value = get_dtype_min(inp.type.element_ty)
    inp_val = tl.load(inp_ptrs, mask=mask, other=min_value)
    max_val, max_index = tl.max(inp_val, axis=0, return_indices=True)
    max_index = max_index + pid * BLOCK_SIZE
    mid_value_ptr = mid_value + pid
    max_index_ptr = mid_index + pid
    tl.store(mid_value_ptr, max_val)
    tl.store(max_index_ptr, max_index)


@libentry()
@triton.jit
def argmax_kernel_2(mid_value, mid_index, out, mid_size, BLOCK_MID: tl.constexpr):
    offset = tl.arange(0, BLOCK_MID)
    mid_ptrs = mid_value + offset
    mask = offset < mid_size
    min_value = get_dtype_min(mid_value.type.element_ty)
    mid_val = tl.load(mid_ptrs, mask=mask, other=min_value)
    index_val = tl.argmax(mid_val, axis=0)
    mid_index_ptrs = mid_index + index_val
    out_val = tl.load(mid_index_ptrs)
    tl.store(out, out_val.to(out.dtype.element_ty))


@libentry()
@triton.heuristics(runtime.get_heuristic_config("argmax_non_inner"))
@triton.jit
def argmax_kernel_non_inner(
    inp,
    out_index,
    M,
    N,
    K,
    TILE_K: tl.constexpr,
    TILE_N: tl.constexpr,
    ONE_TILE_PER_CTA: tl.constexpr,
):
    pid_m = ext.program_id(0)
    pid_k = ext.program_id(1)
    k_offset = pid_k * TILE_K + tl.arange(0, TILE_K)

    if tl.constexpr(inp.dtype.element_ty == tl.float16) or tl.constexpr(
        inp.dtype.element_ty == tl.bfloat16
    ):
        cdtype = tl.float32
    else:
        cdtype = inp.dtype.element_ty

    min_value = get_dtype_min(cdtype)

    if ONE_TILE_PER_CTA:
        n_offset = tl.arange(0, TILE_N)
        offset = pid_m * N * K + n_offset[:, None] * K + k_offset
        mask = k_offset < K and n_offset[:, None] < N
        inp_ptrs = inp + offset
        inp_vals = tl.load(inp_ptrs, mask=mask, other=min_value)
        local_max, local_argmax = tl.max(
            inp_vals, 0, return_indices=True, return_indices_tie_break_left=True
        )
        offset_index = pid_m * K + k_offset
        out_index_ptrs = out_index + offset_index
        mask1 = k_offset < K
        tl.store(
            out_index_ptrs, local_argmax.to(out_index.dtype.element_ty), mask=mask1
        )
    else:
        max_values = tl.full([TILE_K], dtype=cdtype, value=min_value)
        argmax_values = tl.full([TILE_K], dtype=tl.int64, value=0)

        for start_n in range(0, N, TILE_N):
            n_offset = start_n + tl.arange(0, TILE_N)
            offset = pid_m * N * K + n_offset[:, None] * K + k_offset
            mask = k_offset < K and n_offset[:, None] < N
            inp_ptrs = inp + offset
            inp_vals = tl.load(inp_ptrs, mask=mask, other=min_value)
            local_max, local_argmax = tl.max(
                inp_vals, 0, return_indices=True, return_indices_tie_break_left=True
            )
            update = local_max > max_values
            max_values = tl.where(update, local_max, max_values)
            argmax_values = tl.where(update, start_n + local_argmax, argmax_values)
        offset_index = pid_m * K + k_offset
        out_index_ptrs = out_index + offset_index
        mask1 = k_offset < K
        tl.store(
            out_index_ptrs, argmax_values.to(out_index.dtype.element_ty), mask=mask1
        )


# Fast inner-dimension (`K == 1`, e.g., `[M, vocab_size]`) argmax kernel:
#   - Uses unmasked full-tile vector loads across `N // TILE_N` iterations and masks only
#     the remainder tail, preserving exact leftmost tie-breaking (`best_vals == global_max`).
#   - Specializes `INDEX_INT32` and `USE_INT32_PTR` when `M * N < 2^31` to halve index
#     register pressure and avoid 64-bit address arithmetic inside the hot loop.
@triton.jit(do_not_specialize=["M", "N"])
def argmax_kernel_inner(
    inp,
    out_index,
    M,
    N,
    TILE_N: tl.constexpr,
    ONE_TILE_PER_CTA: tl.constexpr,
    INDEX_INT32: tl.constexpr = True,
    USE_INT32_PTR: tl.constexpr = True,
):
    """Single-CTA inner-dimension (`K == 1`) row argmax with leftmost tie-breaking."""
    pid_m = tl.program_id(0) if USE_INT32_PTR else tl.program_id(0).to(tl.int64)
    N_ptr = N if USE_INT32_PTR else N.to(tl.int64)
    dtype = inp.type.element_ty
    min_value = get_dtype_min(dtype)
    out_ty: tl.constexpr = out_index.dtype.element_ty

    if ONE_TILE_PER_CTA:
        n_offset = tl.arange(0, TILE_N)
        inp_vals = tl.load(
            inp + pid_m * N_ptr + n_offset, mask=n_offset < N, other=min_value
        )
        _, local_argmax = tl.max(
            inp_vals, 0, return_indices=True, return_indices_tie_break_left=True
        )
        tl.store(out_index + pid_m, local_argmax.to(out_ty))
    else:
        idx_dtype: tl.constexpr = tl.int32 if INDEX_INT32 else tl.int64
        row_ptr = inp + pid_m * N_ptr
        best_idxs = tl.arange(0, TILE_N).to(idx_dtype)
        best_vals = tl.load(row_ptr + best_idxs)
        loop_time, remainder = N // TILE_N, N % TILE_N
        # Unmasked full-tile scan over `N // TILE_N` chunks; strict `>` keeps earliest lane winner.
        for start_n in range(1, loop_time):
            n_offset = (start_n * TILE_N + tl.arange(0, TILE_N)).to(idx_dtype)
            inp_vals = tl.load(row_ptr + n_offset)
            update = inp_vals > best_vals
            best_vals = tl.where(update, inp_vals, best_vals)
            best_idxs = tl.where(update, n_offset, best_idxs)
        if remainder:
            n_offset = (loop_time * TILE_N + tl.arange(0, TILE_N)).to(idx_dtype)
            inp_vals = tl.load(row_ptr + n_offset, mask=n_offset < N, other=min_value)
            update = inp_vals > best_vals
            best_vals = tl.where(update, inp_vals, best_vals)
            best_idxs = tl.where(update, n_offset, best_idxs)
        # Resolve ties across lanes by selecting the minimum index matching `global_max`.
        global_max = tl.max(best_vals, axis=0)
        tie_idxs = tl.where(best_vals == global_max, best_idxs, N.to(idx_dtype))
        ans = tl.minimum(tl.min(tie_idxs, axis=0), (N - 1).to(idx_dtype))
        tl.store(out_index + pid_m, ans.to(out_ty))


# Stage-1 & Stage-2 kernels for occupancy-adaptive Split-N row argmax:
# In small-batch LLM Decode (`M < num_sms`) over wide vocabularies (`N > 32768`), a single
# CTA per row leaves most CUs idle. Splitting `N` into `SPLIT_N` chunks (`4/8/16`) across
# `grid = (M, SPLIT_N)` saturates all CUs, followed by a 1-warp Stage-2 tie-breaking merge.
@triton.jit(do_not_specialize=["N"])
def _argmax_splitn_stage1_kernel(
    inp,
    part_val_ptr,
    part_idx_ptr,
    N,
    SPLIT_N: tl.constexpr,
    CHUNK_N: tl.constexpr,
    TILE_N: tl.constexpr,
):
    """Stage-1 Split-N argmax: reduce one `[start_s, end_s)` chunk per CTA into partial `(val, idx)`."""
    pid_m, pid_s = tl.program_id(0), tl.program_id(1)
    row_ptr = inp + pid_m * N
    start_s = pid_s * CHUNK_N
    end_s = tl.minimum(start_s + CHUNK_N, N)
    dtype = inp.type.element_ty
    min_value = get_dtype_min(dtype)
    # Use `best_idxs == N` as an "uninitialized lane" sentinel so valid `min_value` entries still win.
    best_vals = tl.full([TILE_N], value=min_value, dtype=dtype)
    best_idxs = tl.full([TILE_N], value=N, dtype=tl.int32)
    for start_n in range(start_s, end_s, TILE_N):
        n_offset = start_n + tl.arange(0, TILE_N)
        mask = n_offset < end_s
        inp_vals = tl.load(row_ptr + n_offset, mask=mask, other=min_value)
        update = mask & ((inp_vals > best_vals) | (best_idxs == N))
        best_vals = tl.where(update, inp_vals, best_vals)
        best_idxs = tl.where(update, n_offset, best_idxs)
    local_max = tl.max(best_vals, axis=0)
    local_idx = tl.min(tl.where(best_vals == local_max, best_idxs, N), axis=0)
    out_slot = pid_m * SPLIT_N + pid_s
    tl.store(part_val_ptr + out_slot, local_max.to(tl.float32))
    tl.store(part_idx_ptr + out_slot, local_idx)


@triton.jit(do_not_specialize=["N"])
def _argmax_splitn_stage2_kernel(
    part_val_ptr, part_idx_ptr, out_index, N, SPLIT_N: tl.constexpr
):
    """Stage-2 Split-N argmax: merge `SPLIT_N` partial `(max, idx)` pairs with leftmost tie-breaking."""
    pid_m = tl.program_id(0)
    base = pid_m * SPLIT_N + tl.arange(0, SPLIT_N)
    pm, pi = tl.load(part_val_ptr + base), tl.load(part_idx_ptr + base)
    valid = pi < N
    global_max = tl.max(tl.where(valid, pm, -float("inf")), axis=0)
    ans = tl.minimum(tl.min(tl.where(valid & (pm == global_max), pi, N), axis=0), N - 1)
    tl.store(out_index + pid_m, ans.to(out_index.dtype.element_ty))


def _launch_argmax_inner(inp, out_index, M: int, N: int):
    """Dispatch inner-axis `[M, N]` argmax to 2-stage Split-N or 1-stage kernel based on CU occupancy."""
    split_n = solve_occupancy_adaptive_split_n(M, N, get_device_topology().num_sms)
    if split_n > 1:
        tile_n = 4096
        # Round per-split chunk size up to a multiple of `tile_n` for aligned vector loads.
        chunk_n = ((N + split_n - 1) // split_n + tile_n - 1) // tile_n * tile_n
        part_val, part_idx = _get_argmax_workspace(inp.device, M * split_n)
        _argmax_splitn_stage1_kernel[(M, split_n)](
            inp,
            part_val,
            part_idx,
            N,
            SPLIT_N=split_n,
            CHUNK_N=chunk_n,
            TILE_N=tile_n,
            num_warps=8,
        )
        _argmax_splitn_stage2_kernel[(M,)](
            part_val, part_idx, out_index, N, SPLIT_N=split_n, num_warps=1
        )
        return
    tile_n = (1 << (N - 1).bit_length() if N > 1 else 1) if N <= 32768 else 4096
    argmax_kernel_inner[(M, 1, 1)](
        inp,
        out_index,
        M,
        N,
        TILE_N=tile_n,
        ONE_TILE_PER_CTA=(N <= 32768),
        INDEX_INT32=(N < (1 << 31)),
        USE_INT32_PTR=((M * N) < (1 << 31)),
        num_warps=(4 if tile_n < 2048 else 8),
    )


def _bind_out(expected_shape, device, out):
    """Return `(write_buf, dst_out)` for direct write when `out` is contiguous or via a staging copy."""
    if out is None:
        buf = torch.empty(expected_shape, dtype=torch.int64, device=device)
        return buf, None
    if tuple(out.shape) == tuple(expected_shape) and out.is_contiguous():
        return out, None
    return torch.empty(expected_shape, dtype=out.dtype, device=device), out


def argmax(inp, dim=None, keepdim=False, *, dtype=None, out=None):
    """Return indices of maximum values of `inp` across all elements or along `dim`, supporting `out`."""
    logger.debug("GEMS ARGMAX")
    if dim is None:
        M = inp.numel()
        dtype = inp.dtype if dtype is None else dtype
        block_size = triton.next_power_of_2(math.ceil(math.sqrt(M)))
        mid_size = triton.cdiv(M, block_size)
        block_mid = triton.next_power_of_2(mid_size)
        mid_value = torch.empty((mid_size,), dtype=dtype, device=inp.device)
        mid_index = torch.empty((mid_size,), dtype=torch.int64, device=inp.device)
        out_shape = [1] * inp.dim() if keepdim else []
        out_buf, dst_out = _bind_out(out_shape, inp.device, out)
        with torch_device_fn.device(inp.device):
            argmax_kernel_1[(mid_size, 1, 1)](inp, mid_value, mid_index, M, block_size)
            argmax_kernel_2[(1, 1, 1)](
                mid_value, mid_index, out_buf, mid_size, block_mid
            )
        return dst_out.copy_(out_buf) if dst_out is not None else out_buf

    ndim = inp.ndim
    assert -ndim <= dim < ndim, "Invalid dim"
    # Fast path for contiguous 2D `[M, N]` last-dim argmax (greedy token sampling on logits),
    # bypassing general N-D shape slicing and `math.prod` dispatch overhead.
    if ndim == 2 and (dim == -1 or dim == 1) and inp.is_contiguous():
        M, N = inp.shape
        out_shape = (M, 1) if keepdim else (M,)
        if M == 0 or N == 0:
            res = torch.zeros(
                out_shape,
                dtype=(out.dtype if out is not None else torch.int64),
                device=inp.device,
            )
            return out.copy_(res) if out is not None else res
        out_buf, dst_out = _bind_out(out_shape, inp.device, out)
        with torch_device_fn.device(inp.device):
            _launch_argmax_inner(inp, out_buf, M, N)
        return dst_out.copy_(out_buf) if dst_out is not None else out_buf

    shape = inp.shape
    dim = dim % ndim
    out_shape = (
        (*shape[:dim], 1, *shape[dim + 1 :])
        if keepdim
        else (*shape[:dim], *shape[dim + 1 :])
    )
    if inp.numel() == 0:
        res = torch.zeros(
            out_shape,
            dtype=(out.dtype if out is not None else torch.int64),
            device=inp.device,
        )
        return out.copy_(res) if out is not None else res
    N = shape[dim]
    M = math.prod(shape[:dim])
    K = inp.numel() // M // N
    if not inp.is_contiguous():
        inp = inp.contiguous()
    out_buf, dst_out = _bind_out(out_shape, inp.device, out)
    with torch_device_fn.device(inp.device):
        if K > 1:
            grid = lambda meta: (M, triton.cdiv(K, meta["TILE_K"]))
            argmax_kernel_non_inner[grid](inp, out_buf, M, N, K)
        else:
            _launch_argmax_inner(inp, out_buf, M, N)
    return dst_out.copy_(out_buf) if dst_out is not None else out_buf
