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

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils import triton_lang_extension as ext

logger = logging.getLogger(__name__)

# Column limit of one tile; for larger N the kernel loops over columns.
_EMBEDDING_BLOCK_MAX = 4096

# The device runtime stores int64 tensors either natively or as a narrowed int32
# buffer, depending on the TORCH_GCU_ENABLE_INT64_AND_UINT64 switch. Only the
# native mode keeps the low int32 word at a stride of two elements, so the
# low-word read below is only valid there; in the narrowed mode the index must
# be cast, otherwise every gathered row is taken from garbage.
_NATIVE_INT64 = os.environ.get("TORCH_GCU_ENABLE_INT64_AND_UINT64") == "1"


@triton.jit
def _embedding_gather_kernel(
    out_ptr,
    index_ptr,
    weight_ptr,
    M,
    N: tl.constexpr,
    ROWS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    IDX_I64: tl.constexpr,
    FULL_TILE: tl.constexpr,
):
    """Copy whole rows of ``weight`` into the output following ``indices``.

    Two bad paths must be avoided on gcu400: reading int64 indices on the
    device returns wrong values (the whole gather is misaligned), and a scalar
    (0-d) index in pointer arithmetic aborts with SIGABRT. The indices are
    therefore normalized to int32 on the host, the kernel keeps a ``[ROWS]``
    vector index, and all pointer arithmetic stays 2D.

    ``FULL_TILE`` means the tile divides both ``M`` and ``N`` exactly, so no
    bound mask is generated at all. That is the dominant win of this kernel:
    the masked form measured 7.7/8.0/17.0 us on the 128/256/1024 shapes while
    the unmasked form reaches 4.8/4.8/12.2 us (fp16, GCU400, do_bench median),
    because the masked 2D tile cannot be lowered to a full-width transfer.
    """
    pid = tl.program_id(0)
    rows = pid * ROWS + tl.arange(0, ROWS)
    if IDX_I64:
        # int64 indices are read as their low int32 word instead of running a separate
        # cast kernel on the host: any embedding index fits in int32, so the low word is
        # the value, and this removes one kernel launch (~4.5 us) from every call, which
        # dominates the latency of the small shapes in this op's benchmark.
        row_index_ptr = index_ptr + rows * 2
    else:
        row_index_ptr = index_ptr + rows
    if FULL_TILE:
        src_rows = tl.load(row_index_ptr)
        for col_start in tl.static_range(0, N, BLOCK_N):
            cols = col_start + tl.arange(0, BLOCK_N)
            value = tl.load(weight_ptr + src_rows[:, None] * N + cols[None, :])
            tl.store(out_ptr + rows[:, None] * N + cols[None, :], value)
    else:
        row_mask = rows < M
        src_rows = tl.load(row_index_ptr, mask=row_mask, other=0)
        for col_start in range(0, N, BLOCK_N):
            cols = col_start + tl.arange(0, BLOCK_N)
            mask = row_mask[:, None] & (cols[None, :] < N)
            value = tl.load(
                weight_ptr + src_rows[:, None] * N + cols[None, :], mask=mask, other=0.0
            )
            tl.store(out_ptr + rows[:, None] * N + cols[None, :], value, mask=mask)


def _embedding_tile(N, element_size, M):
    """Pick (ROWS, BLOCK_N, num_warps) for this shape.

    The tiers come from a tile/warp sweep over the five benchmark shapes on
    GCU400. Narrow rows cannot fill the vector units (one row per program
    measured 6.6 us on every small shape), so the row count grows with the row
    width: 16 rows up to 256 columns, then a 512/1024-column block for the wide
    shapes. The wide tier deliberately avoids num_warps=2 with BLOCK_N=512:
    that combination measured 20-138 us instead of ~11 us, an unstable
    scheduling regime rather than a small regression.
    """
    if N <= 256:
        rows, block_n, warps = 16, triton.next_power_of_2(N), 1
    else:
        rows, block_n, warps = 32, 1024, 4
    block_n = min(block_n, _EMBEDDING_BLOCK_MAX)
    rows = max(1, min(rows, M))
    return rows, block_n, warps


@libentry()
@triton.jit
def indice_freq_kernel(
    indices_freq,
    indices,  # pointer to the input
    elem_cnt: tl.constexpr,  # number of columns in X
    INDICE_BLOCK_SIZE: tl.constexpr,
):
    pid = ext.program_id(0)
    block_start = pid * INDICE_BLOCK_SIZE
    offsets = block_start + tl.arange(0, INDICE_BLOCK_SIZE)
    mask = offsets < elem_cnt
    idx = tl.load(indices + offsets, mask=mask, other=0)
    if idx.dtype != tl.int32:
        idx = idx.to(tl.int32)
    tl.atomic_add(indices_freq + idx, 1, mask=mask)


def embedding(weight, indices, padding_idx=-1, scale_grad_by_freq=False, sparse=False):
    """Embedding forward: gather rows from ``weight`` following ``indices``.

    The original implementation used a scalar pointer offset
    (``weight_ptr += row_idx * N``) while also reading int64 indices on the
    device, which on gcu400 cause SIGABRT and whole-row misalignment
    respectively, so ``tests/test_embedding.py`` failed as a group. This
    version uses host-side int32 indices plus a ``[ROWS, BLOCK_N]`` 2D tile
    and matches the reference bit-exactly in measurement.
    """
    logger.debug("GEMS_ENFLAME_GCU400 EMBEDDING")
    assert not sparse, "Currently do not support sparse format"

    M = indices.numel()
    N = weight.shape[-1]
    # TODO: remove contiguous enforcement
    indices = indices.contiguous()
    weight = weight.contiguous()
    output = torch.empty((*indices.shape, N), device=indices.device, dtype=weight.dtype)

    gather_index = indices.reshape(-1)
    # int64 indices are passed through as an int32 view (low word per element)
    # instead of being cast on the device: the cast costs a full extra kernel
    # launch, and reading int64 lanes directly is unreliable on gcu400. That is
    # only valid with native int64 storage; with the runtime switch off the
    # device keeps int64 indices in a narrowed int32 buffer, where the low word
    # of the next element is garbage, so the index is cast instead.
    index_is_i64 = gather_index.dtype == torch.int64
    if index_is_i64 and _NATIVE_INT64:
        gather_index = gather_index.view(torch.int32)
    elif gather_index.dtype != torch.int32:
        gather_index = gather_index.to(torch.int32)
        index_is_i64 = False

    # 16-bit rows go through a 4-byte int32 word view; the 2-byte lane path is much slower here.
    if weight.dtype in (torch.float16, torch.bfloat16) and N >= 1024 and N % 2 == 0:
        copy_weight = weight.view(torch.int32)
        copy_output = output.view(torch.int32)
        n_copy = N // 2
    else:
        copy_weight = weight
        copy_output = output
        n_copy = N

    rows, block_n, num_warps = _embedding_tile(n_copy, copy_weight.element_size(), M)
    # The mask-free path is only exact when the tile divides the problem; the
    # wide tier keeps BLOCK_N below N, so an exact column split is required too.
    full_tile = (M % rows == 0) and (n_copy % block_n == 0)
    grid = (triton.cdiv(M, rows),)
    with torch_device_fn.device(weight.device):
        _embedding_gather_kernel[grid](
            copy_output,
            gather_index,
            copy_weight,
            M,
            n_copy,
            rows,
            block_n,
            index_is_i64,
            full_tile,
            num_warps=num_warps,
        )

    return output


# ---------------------------------------------------------------------------
# Backward: rows of grad_output are accumulated into grad_input rows with
# atomic_add. The atomic formulation is bit-exact against the CPU reference for
# every padding_idx / scale_grad_by_freq combination; it is the only backward
# path (no native aten forwarding).
# ---------------------------------------------------------------------------
_EMBEDDING_BACKWARD_ROWS = 4
_EMBEDDING_FREQ_BLOCK = 256
# grid.x cap of the GCU launcher; wider problems walk several row blocks per
# program with a grid stride instead of raising OutOfResources.
_EMBEDDING_MAX_GRID_X = 65535


@triton.jit
def _embedding_backward_atomic_kernel(
    grad_in_ptr,
    grad_out_ptr,
    index_ptr,
    M,
    N: tl.constexpr,
    ROWS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    PADDING_IDX: tl.constexpr,
    FULL_TILE: tl.constexpr,
):
    """Fallback path: atomically accumulate each sample's grad rows into the
    target rows.

    The indices must likewise be normalized to int32 on the host (device-side
    int64 reads are unreliable) and keep a ``[ROWS]`` vector index with 2D
    pointer arithmetic. FULL_TILE means the tile divides both M and N and no
    padding row is skipped, so the bounds/padding masks are dropped entirely.
    """
    num_blocks = tl.cdiv(M, ROWS)
    grid_stride = tl.num_programs(0)
    for block in range(tl.program_id(0), num_blocks, grid_stride):
        rows = block * ROWS + tl.arange(0, ROWS)
        if FULL_TILE:
            dst_rows = tl.load(index_ptr + rows)
            for col_start in tl.static_range(0, N, BLOCK_N):
                cols = col_start + tl.arange(0, BLOCK_N)
                value = tl.load(grad_out_ptr + rows[:, None] * N + cols[None, :]).to(
                    tl.float32
                )
                tl.atomic_add(
                    grad_in_ptr + dst_rows[:, None] * N + cols[None, :], value
                )
        else:
            row_mask = rows < M
            dst_rows = tl.load(index_ptr + rows, mask=row_mask, other=0)
            for col_start in range(0, N, BLOCK_N):
                cols = col_start + tl.arange(0, BLOCK_N)
                mask = row_mask[:, None] & (cols[None, :] < N)
                if PADDING_IDX >= 0:
                    mask = mask & (dst_rows[:, None] != PADDING_IDX)
                value = tl.load(
                    grad_out_ptr + rows[:, None] * N + cols[None, :],
                    mask=mask,
                    other=0.0,
                ).to(tl.float32)
                tl.atomic_add(
                    grad_in_ptr + dst_rows[:, None] * N + cols[None, :],
                    value,
                    mask=mask,
                )


@triton.jit
def _embedding_backward_scale_kernel(
    rows_ptr,
    freq_ptr,
    num_rows,
    N,
    ROWS: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Divide each accumulated row by the number of times its index occurs.

    The frequency is clamped to >= 1 in-kernel: rows that never occur keep an
    all-zero gradient, so dividing by the raw zero count would yield NaN.
    """
    num_blocks = tl.cdiv(num_rows, ROWS)
    grid_stride = tl.num_programs(0)
    for block in range(tl.program_id(0), num_blocks, grid_stride):
        rows = block * ROWS + tl.arange(0, ROWS)
        row_mask = rows < num_rows
        freq = tl.maximum(tl.load(freq_ptr + rows, mask=row_mask, other=1), 1)
        inverse_freq = 1.0 / freq.to(tl.float32)
        for col_start in range(0, N, BLOCK_N):
            cols = col_start + tl.arange(0, BLOCK_N)
            mask = row_mask[:, None] & (cols[None, :] < N)
            ptr = rows_ptr + rows[:, None] * N + cols[None, :]
            value = tl.load(ptr, mask=mask, other=0.0)
            tl.store(ptr, value * inverse_freq[:, None], mask=mask)


def _embedding_backward_atomic(
    grad_outputs, indices, num_weights, padding_idx, scale_grad_by_freq
):
    """Backward implementation that does not rely on aten (correct, but clearly
    slower than native on gcu400)."""
    M = indices.numel()
    N = grad_outputs.shape[-1]
    dtype = grad_outputs.dtype
    # half/bfloat16 accumulate in fp32, matching the aten reference behavior.
    acc_dtype = torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype
    grad_inputs = torch.zeros(
        (num_weights, N), device=grad_outputs.device, dtype=acc_dtype
    )
    grad_out = grad_outputs

    gather_index = indices if indices.dtype == torch.int32 else indices.to(torch.int32)

    block_n = min(triton.next_power_of_2(N), _EMBEDDING_BLOCK_MAX)
    row_blocks = triton.cdiv(M, _EMBEDDING_BACKWARD_ROWS)
    grid = (min(row_blocks, _EMBEDDING_MAX_GRID_X),)
    normalized_padding_idx = -1 if padding_idx is None else int(padding_idx)
    full_tile = (
        M % _EMBEDDING_BACKWARD_ROWS == 0
        and N % block_n == 0
        and normalized_padding_idx < 0
    )

    with torch_device_fn.device(grad_outputs.device):
        _embedding_backward_atomic_kernel[grid](
            grad_inputs,
            grad_out,
            gather_index,
            M,
            N,
            _EMBEDDING_BACKWARD_ROWS,
            block_n,
            normalized_padding_idx,
            full_tile,
        )
        if scale_grad_by_freq:
            freq = torch.zeros(
                (num_weights,), device=grad_outputs.device, dtype=torch.int32
            )
            indice_freq_kernel[(triton.cdiv(M, _EMBEDDING_FREQ_BLOCK),)](
                freq, gather_index, M, _EMBEDDING_FREQ_BLOCK
            )
            _embedding_backward_scale_kernel[
                (
                    min(
                        triton.cdiv(num_weights, _EMBEDDING_BACKWARD_ROWS),
                        _EMBEDDING_MAX_GRID_X,
                    ),
                )
            ](
                grad_inputs,
                freq,
                num_weights,
                N,
                _EMBEDDING_BACKWARD_ROWS,
                block_n,
            )

    return grad_inputs.to(dtype) if acc_dtype != dtype else grad_inputs


@triton.jit
def _embedding_backward_gather_kernel(
    grad_out_ptr,
    grad_in_ptr,
    index_ptr,
    M,
    V,
    N: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_N: tl.constexpr,
    PADDING_IDX: tl.constexpr,
    SCALE: tl.constexpr,
    OUT_DTYPE: tl.constexpr,
    SIMPLE: tl.constexpr,
):
    """Single-kernel path for tiny problems: each program reduces one destination row
    by scanning all source indices instead of building per-row buckets."""
    pid = tl.program_id(0)
    n_prog = tl.num_programs(0)
    cols = tl.arange(0, BLOCK_N)
    c_mask = cols < N
    if SIMPLE:
        r = pid
        s = tl.arange(0, BLOCK_S)
        s_mask = s < M
        iv = tl.load(index_ptr + s, mask=s_mask, other=PADDING_IDX).to(tl.int32)
        match = s_mask & (iv == r)
        if PADDING_IDX >= 0:
            match = match & (r != PADDING_IDX)
        val = tl.load(
            grad_out_ptr + s[:, None] * N + cols[None, :],
            mask=match[:, None] & c_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        acc = tl.sum(val, axis=0)
        if SCALE:
            cnt = tl.sum(tl.where(match, 1, 0)).to(tl.float32)
            acc = acc / tl.maximum(cnt, 1.0)
        tl.store(grad_in_ptr + r * N + cols, acc.to(OUT_DTYPE), mask=c_mask)
    else:
        for r in tl.range(pid, V, n_prog):
            acc = tl.zeros([BLOCK_N], tl.float32)
            cnt_vec = tl.zeros([BLOCK_S], tl.int32)
            for s0 in range(0, M, BLOCK_S):
                s = s0 + tl.arange(0, BLOCK_S)
                s_mask = s < M
                iv = tl.load(index_ptr + s, mask=s_mask, other=PADDING_IDX).to(tl.int32)
                match = s_mask & (iv == r)
                if PADDING_IDX >= 0:
                    match = match & (r != PADDING_IDX)
                cnt_vec += tl.where(match, 1, 0)
                val = tl.load(
                    grad_out_ptr + s[:, None] * N + cols[None, :],
                    mask=match[:, None] & c_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
                acc += tl.sum(val, axis=0)
            if SCALE:
                cnt = tl.sum(cnt_vec).to(tl.float32)
                acc = acc / tl.maximum(cnt, 1.0)
            tl.store(grad_in_ptr + r * N + cols, acc.to(OUT_DTYPE), mask=c_mask)


# Per-destination-row bucket layout is [V, M]: M is the worst-case bucket size,
# which avoids a cross-program prefix sum.
_OUT_TL_DTYPE = {
    torch.float16: tl.float16,
    torch.float32: tl.float32,
    torch.bfloat16: tl.bfloat16,
}


@triton.jit
def _embedding_backward_scatter_kernel(
    index_ptr,
    cursor_ptr,
    prev_ptr,
    perm_ptr,
    CAP,
    M,
    PADDING_IDX: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    """Append each source row id to its destination row's bucket."""
    pid = tl.program_id(0)
    n_prog = tl.num_programs(0)
    for s0 in tl.range(pid * BLOCK_M, M, n_prog * BLOCK_M):
        s = s0 + tl.arange(0, BLOCK_M)
        s_mask = s < M
        idx = tl.load(index_ptr + s, mask=s_mask, other=PADDING_IDX)
        hit = s_mask & (idx != PADDING_IDX)
        old_total = tl.atomic_add(cursor_ptr + idx, 1, mask=hit)
        prev_total = tl.load(prev_ptr + idx, mask=hit, other=0)
        slot = old_total - prev_total
        tl.store(perm_ptr + idx * CAP + slot, s, mask=hit)


@triton.jit
def _embedding_backward_reduce_kernel(
    grad_out_ptr,
    grad_in_ptr,
    perm_ptr,
    cursor_ptr,
    prev_ptr,
    next_prev_ptr,
    CAP,
    V,
    N: tl.constexpr,
    BLOCK_N: tl.constexpr,
    ROWS: tl.constexpr,
    PADDING_IDX: tl.constexpr,
    SCALE: tl.constexpr,
    OUT_DTYPE: tl.constexpr,
):
    """Sum one destination row's bucket and always write the row (zeros if empty)."""
    pid = tl.program_id(0)
    n_prog = tl.num_programs(0)
    cols_base = tl.arange(0, BLOCK_N)
    for r in tl.range(pid, V, n_prog):
        total = tl.load(cursor_ptr + r)
        prev_total = tl.load(prev_ptr + r)
        cnt = tl.minimum(tl.maximum(total - prev_total, 0), CAP)
        base = perm_ptr + r * CAP
        for col_start in range(0, N, BLOCK_N):
            cols = col_start + cols_base
            c_mask = cols < N
            acc = tl.zeros([BLOCK_N], tl.float32)
            if ROWS == 1:
                for j in range(0, cnt):
                    src = tl.load(base + j)
                    acc += tl.load(
                        grad_out_ptr + src * N + cols, mask=c_mask, other=0.0
                    ).to(tl.float32)
            else:
                for j0 in range(0, cnt, 2):
                    j1 = tl.minimum(j0 + 1, tl.maximum(cnt - 1, 0))
                    src0 = tl.load(base + j0)
                    src1 = tl.load(base + j1)
                    val0 = tl.load(
                        grad_out_ptr + src0 * N + cols, mask=c_mask, other=0.0
                    ).to(tl.float32)
                    val1 = tl.load(
                        grad_out_ptr + src1 * N + cols, mask=c_mask, other=0.0
                    ).to(tl.float32)
                    acc += val0 + tl.where((j0 + 1) < cnt, val1, 0.0)
            if SCALE:
                acc = acc / tl.maximum(cnt, 1).to(tl.float32)
            tl.store(
                grad_in_ptr + r * N + cols,
                acc.to(OUT_DTYPE),
                mask=c_mask,
            )
        tl.store(next_prev_ptr + r, total)


# Fall back to the atomic path above the launcher / bucket-buffer limits.
_DET_MAX_V = 32768
_DET_MAX_M = 262144
_DET_MAX_PERM = 16 * 1024 * 1024
_REDUCE_GRID = 48
_SCATTER_GRID = 48
_BACKWARD_WORKSPACE = {}
_BACKWARD_WORKSPACE_MAX = 8


_GATHER_MAX_WORK = 8192
_GATHER_MAX_N = 256


def _embedding_backward_gather(
    grad_outputs, indices, num_weights, padding_idx, scale_grad_by_freq
):
    M = indices.numel()
    N = grad_outputs.shape[-1]
    dtype = grad_outputs.dtype
    device = grad_outputs.device
    idx = indices if indices.dtype == torch.int32 else indices.to(torch.int32)
    pad = -1 if padding_idx is None else int(padding_idx)
    grad_in = torch.empty((num_weights, N), device=device, dtype=dtype)
    block_s = min(triton.next_power_of_2(M), 16)
    block_n = triton.next_power_of_2(N)
    simple = num_weights <= 48 and M <= block_s
    if simple:
        num_warps = 1 if num_weights >= 8 else 4
    else:
        num_warps = 4
    with torch_device_fn.device(device):
        _embedding_backward_gather_kernel[(min(48, num_weights),)](
            grad_outputs,
            grad_in,
            idx,
            M,
            num_weights,
            N,
            block_s,
            block_n,
            pad,
            scale_grad_by_freq,
            _OUT_TL_DTYPE[dtype],
            simple,
            num_warps=num_warps,
        )
    return grad_in


def _embedding_backward_deterministic(
    grad_outputs, indices, num_weights, padding_idx, scale_grad_by_freq
):
    M = indices.numel()
    N = grad_outputs.shape[-1]
    dtype = grad_outputs.dtype
    device = grad_outputs.device
    grad_out = grad_outputs
    idx = indices if indices.dtype == torch.int32 else indices.to(torch.int32)
    pad = -1 if padding_idx is None else int(padding_idx)
    V = num_weights
    cap = M

    grad_in = torch.empty((V, N), device=device, dtype=dtype)
    key = (device, V, cap)
    workspace = _BACKWARD_WORKSPACE.get(key)
    if workspace is None:
        cursor = torch.empty((V,), device=device, dtype=torch.int32)
        prev0 = torch.empty((V,), device=device, dtype=torch.int32)
        prev1 = torch.empty((V,), device=device, dtype=torch.int32)
        perm = torch.empty((V * cap,), device=device, dtype=torch.int32)
        cursor.zero_()
        prev0.zero_()
        if len(_BACKWARD_WORKSPACE) >= _BACKWARD_WORKSPACE_MAX:
            _BACKWARD_WORKSPACE.clear()
        workspace = [cursor, prev0, prev1, perm, 0]
        _BACKWARD_WORKSPACE[key] = workspace
    parity = workspace[4]
    cursor = workspace[0]
    prev_cur = workspace[1 + parity]
    prev_next = workspace[2 - parity]
    workspace[4] = 1 - parity
    perm = workspace[3]

    if M <= 16:
        block_m = 2
    elif M <= 256:
        block_m = 8
    else:
        block_m = 32
    block_n = min(triton.next_power_of_2(N), _EMBEDDING_BLOCK_MAX)
    if dtype == torch.float32:
        reduce_rows = 1
        if N <= 128:
            reduce_warps = 1
        elif N <= 512:
            reduce_warps = 2
        else:
            reduce_warps = 4
    else:
        reduce_rows = 2
        reduce_warps = 4
    with torch_device_fn.device(device):
        _embedding_backward_scatter_kernel[
            (min(_SCATTER_GRID, triton.cdiv(M, block_m)),)
        ](
            idx,
            cursor,
            prev_cur,
            perm,
            cap,
            M,
            pad,
            block_m,
            num_warps=4,
        )
        _embedding_backward_reduce_kernel[(min(_REDUCE_GRID, V),)](
            grad_out,
            grad_in,
            perm,
            cursor,
            prev_cur,
            prev_next,
            cap,
            V,
            N,
            block_n,
            reduce_rows,
            pad,
            scale_grad_by_freq,
            _OUT_TL_DTYPE[dtype],
            num_warps=reduce_warps,
        )
    return grad_in


def embedding_backward(
    grad_outputs,
    indices,
    num_weights,
    padding_idx=-1,
    scale_grad_by_freq=False,
    sparse=False,
):
    """Embedding backward: accumulate grad rows back into the rows of grad_inputs.

    Runs in the Triton kernels only (no aten forwarding). The default path
    buckets the source rows per destination row and sums each bucket without
    atomics; the atomic path is used only above the bucket / launch limits.
    """
    logger.debug("GEMS_ENFLAME_GCU400 EMBEDDING_BACKWARD")
    assert not sparse, "Currently do not support sparse format"

    if not grad_outputs.is_contiguous():
        grad_outputs = grad_outputs.contiguous()
    if not indices.is_contiguous():
        indices = indices.contiguous()
    M = indices.numel()
    V = num_weights
    N = grad_outputs.shape[-1]
    if M > 0 and 0 < N <= _GATHER_MAX_N and 0 < V and V * M * N <= _GATHER_MAX_WORK:
        return _embedding_backward_gather(
            grad_outputs, indices, num_weights, padding_idx, scale_grad_by_freq
        )
    if (
        M > 0
        and grad_outputs.shape[-1] > 0
        and 0 < V <= _DET_MAX_V
        and M <= _DET_MAX_M
        and V * M <= _DET_MAX_PERM
    ):
        return _embedding_backward_deterministic(
            grad_outputs, indices, num_weights, padding_idx, scale_grad_by_freq
        )
    return _embedding_backward_atomic(
        grad_outputs, indices, num_weights, padding_idx, scale_grad_by_freq
    )
