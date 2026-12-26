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

from flag_gems import runtime
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)


def _contig_fast(t, pad=0):
    """Contiguous (copy-if-needed) via ``aten::_copy_from``.

    ``t.clone()`` / ``t.contiguous()`` (on a non-contiguous tensor) funnel into
    ``aten::copy_``, which gems overrides with a Triton pointwise kernel
    (measured ~3.4 ms for 1M elements, i.e. the dominant fixed cost of an
    index_add call inside the gems dispatch). ``aten::_copy_from`` is never
    overridden and dispatches to the vendor strided-copy engine (same pattern
    as the slice_backward / resize / constant_pad_nd fixes).

    ``pad`` reserves extra elements after the tensor's logical view (held by
    the returned view's storage) for the unique-path kernel's scratch slot.
    """
    if t.is_contiguous() and pad == 0:
        return t
    buf = torch.empty(t.numel() + pad, dtype=t.dtype, device=t.device)
    dst = buf[: t.numel()].view(t.shape)
    torch.ops.aten._copy_from(t, dst, False)
    return dst


def _clone_fast(t, pad=0):
    """Always-copy variant (``t.clone()`` semantics), ``_copy_from`` based."""
    buf = torch.empty(t.numel() + pad, dtype=t.dtype, device=t.device)
    dst = buf[: t.numel()].view(t.shape)
    torch.ops.aten._copy_from(t, dst, False)
    return dst


# def cfggen():
#     block_m = [1, 2, 4]
#     block_n = [128, 1024, 2048, 4096]
#     configs = [
#         triton.Config({"BLOCK_M": m, "BLOCK_N": n}, num_warps=4)
#         for m in block_m
#         for n in block_n
#     ]
#     return configs


@libentry()
# @triton.autotune(configs=cfggen(), key=["M", "N"])
@triton.heuristics(runtime.get_heuristic_config("index_add"))
# @triton.autotune(
#     configs=[], generate_configs="index_add", op_affiliation="cluster", row_sign="M", col_sign="N",
#     key=["M", "N"],
# )
@triton.jit
def index_add_kernel(
    index,
    src,
    inp_cont,
    M: tl.constexpr,
    N: tl.constexpr,
    alpha,
    inp_len,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    # Fast path: index is unique. Each destination cell is written by exactly
    # one program, so plain (non-atomic) load-add-store is safe and fast.
    pid_x = tl.program_id(axis=0)
    pid_y = tl.program_id(axis=1)
    rows_offsets = pid_x * BLOCK_M + tl.arange(0, BLOCK_M)[:, None]
    cols_offsets = pid_y * BLOCK_N + tl.arange(0, BLOCK_N)

    # XPU masks are unreliable (masked stores write every lane and masked
    # loads can issue the tail address / mis-handle `other=`). Clamp every
    # lane's load address instead, and send out-of-range lanes to the single
    # scratch slot past the logical inp view with a zero addend: a duplicate
    # read-modify-write is not idempotent on this backend, so tail lanes must
    # never touch an active destination.
    active = (rows_offsets < M) & (cols_offsets < N)[None, :]
    row_safe = tl.minimum(rows_offsets, M - 1)
    col_safe = tl.minimum(cols_offsets, N - 1)
    cur_indices = tl.load(index + col_safe).to(tl.int64)
    inp_off = row_safe.to(tl.int64) * inp_len + cur_indices[None, :]
    scratch = row_safe.to(tl.int64) * 0 + (M * inp_len)
    inp_off = tl.where(active, inp_off, scratch)
    cur_inp = tl.load(inp_cont + inp_off)
    src_off = row_safe.to(tl.int64) * N + col_safe[None, :].to(tl.int64)
    cur_src = tl.load(src + src_off)
    addend = tl.where(active, alpha * cur_src, cur_src * 0)
    tl.store(inp_cont + inp_off, cur_inp + addend)


@triton.jit
def _sum_int64(vec):
    """Sum a 1-D int64 tile bit-exactly without a 64-bit ``tl.sum``.

    Under FlagTree 0.7.1 the XPU backend miscompiles ``tl.sum`` on an int64
    tile into an illegal memory access (error 700). Split every
    two's-complement value into four 16-bit fields, reduce each field as
    int32 (64 * 0xffff < 2**31, so the partial sums cannot overflow) and
    reassemble modulo 2**64, matching int64 wrap-around.
    """
    MASK: tl.constexpr = 0xFFFF
    w0 = tl.sum((vec & MASK).to(tl.int32), axis=0)
    w1 = tl.sum(((vec >> 16) & MASK).to(tl.int32), axis=0)
    w2 = tl.sum(((vec >> 32) & MASK).to(tl.int32), axis=0)
    w3 = tl.sum(((vec >> 48) & MASK).to(tl.int32), axis=0)
    return (
        w0.to(tl.int64)
        + (w1.to(tl.int64) << 16)
        + (w2.to(tl.int64) << 32)
        + (w3.to(tl.int64) << 48)
    )


@libentry()
@triton.jit
def index_add_seg_kernel(
    src_ptr,
    perm_ptr,
    v_ptr,
    head_ptr,
    len_ptr,
    out_ptr,
    M,
    N,
    out_len,
    U,
    alpha,
    BLOCK_S: tl.constexpr,
    BLOCK_C: tl.constexpr,
    INT64_SUM: tl.constexpr,
):
    # Deterministic duplicate-safe path. The index is sorted once (host side);
    # equal values form adjacent runs ("segments"). One program handles one row
    # and BLOCK_S segments; each segment's source columns are summed with a
    # bounded 1D column-tile reduction and accumulated into the unique
    # destination column of that segment. There are no atomics and no
    # cross-program writes to the same cell. (1D-only structure: the 2D
    # gather+reduce variant fails the XPU uni_sram lowering pass.)
    pid_m = tl.program_id(axis=0)
    pid_s = tl.program_id(axis=1)
    r = pid_m
    cc = tl.arange(0, BLOCK_C)
    r_off = r.to(tl.int64) * N
    out_row = r.to(tl.int64) * out_len
    for s in tl.static_range(BLOCK_S):
        gs = pid_s * BLOCK_S + s
        # XPU masked memory accesses are unreliable; skip out-of-range segment
        # slots with a uniform branch instead of masking every access.
        if gs < U:
            c0_t = tl.load(head_ptr + gs)
            l_s = tl.load(len_ptr + gs)
            j_s = tl.load(v_ptr + c0_t)
            m_s = cc < l_s
            # Read within the padded buffers, then zero out-of-segment lanes
            # explicitly (never rely on a masked load's `other=`).
            cols = tl.load(perm_ptr + tl.where(m_s, c0_t + cc, 0))
            col_clamped = tl.minimum(tl.where(m_s, cols, 0), N - 1)
            vals = tl.load(src_ptr + r_off + col_clamped)
            vals = tl.where(m_s, vals, 0)
            if INT64_SUM:
                seg_sum = _sum_int64(vals)
            else:
                seg_sum = tl.sum(vals, axis=0)
            dst = out_row + j_s
            cur = tl.load(out_ptr + dst)
            tl.store(out_ptr + dst, cur + alpha * seg_sum)


@libentry()
@triton.jit
def index_add_seg_loop_kernel(
    src_ptr,
    perm_ptr,
    v_ptr,
    head_ptr,
    len_ptr,
    out_ptr,
    M,
    N,
    out_len,
    U,
    alpha,
    BLOCK_S: tl.constexpr,
    BLOCK_C: tl.constexpr,
    INT_SUM: tl.constexpr,
):
    # Same deterministic segment reduction for segments longer than BLOCK_C:
    # each segment's source columns are accumulated in column tiles.
    pid_m = tl.program_id(axis=0)
    pid_s = tl.program_id(axis=1)
    r = pid_m
    cc = tl.arange(0, BLOCK_C)
    r_off = r.to(tl.int64) * N
    out_row = r.to(tl.int64) * out_len
    for s in tl.static_range(BLOCK_S):
        gs = pid_s * BLOCK_S + s
        if gs < U:
            c0_t = tl.load(head_ptr + gs)
            l_s = tl.load(len_ptr + gs)
            j_s = tl.load(v_ptr + c0_t)
            if src_ptr.dtype.element_ty.is_floating():
                acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
            else:
                acc = tl.zeros((BLOCK_C,), dtype=tl.int64)
            for k in range(0, l_s, BLOCK_C):
                kk = k + cc
                m_s = kk < l_s
                cols = tl.load(perm_ptr + tl.where(m_s, c0_t + kk, 0))
                col_clamped = tl.minimum(tl.where(m_s, cols, 0), N - 1)
                vals = tl.load(src_ptr + r_off + col_clamped)
                vals = tl.where(m_s, vals, 0)
                acc += vals
            if INT_SUM:
                seg_sum = _sum_int64(acc)
            else:
                seg_sum = tl.sum(acc, axis=0)
            dst = out_row + j_s
            cur = tl.load(out_ptr + dst)
            tl.store(out_ptr + dst, cur + alpha * seg_sum)


# Duplicate-safe segment-reduction tile sizes (bounded: BLOCK_S * BLOCK_C
# stays well under the XPU tl.sum safety ceiling of 8192 elements).
index_add_seg_block_s = 64
index_add_seg_block_c = 64

# The chunked integer reduction issues four int32 sums per segment slot; a
# 64-slot unroll trips the XPU compiler into the same runtime fault, so the
# integer segment paths use a narrower strip.
index_add_seg_int_block_s = 4

# The chunked int64 loop reduction faults in the XPU compiler (error 719) when
# the 4-slot strip runs several active int64 segments in one program; use one
# segment per program for that path.
index_add_seg_int64_loop_block_s = 1

# Fixed tiles reused by the non-atomic fast kernel when invoked without
# heuristics (bounded, mirrors the index_add heuristics caps).
index_add_fast_block_m = 8
index_add_fast_block_n = 512


def _index_add_sort(index):
    """Deterministic sort of an index returning (sorted_values, perm).

    Reuses the backend-local radix sort (deterministic, works inside the gems
    dispatch context without the tl.argsort lowering that fails on XPU).
    """
    N = index.numel()
    if N <= 1:
        return index, torch.arange(N, dtype=torch.int64, device=index.device)
    from .sort import radix_sort_low_mem  # backend-local reuse, no dispatch

    flat = index.reshape(1, -1)
    v, perm = radix_sort_low_mem(flat, k_bits=4)
    return v.reshape(-1), perm.reshape(-1)


@libentry()
@triton.jit
def index_mark_unique_kernel(index_ptr, mark_ptr, N, BLOCK: tl.constexpr):
    # Writes 1 at mark[index[i]] for every index element. Concurrent writes of
    # the same value 1 to one slot are benign (no atomicity requirement), so
    # after this kernel sum(mark) == number of distinct index values.
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    # Clamp tail lanes to the last element. An unhonoured store mask then
    # just repeats the last active lane's write of 1, and the load never
    # leaves the index buffer.
    safe = tl.minimum(offs, N - 1)
    v = tl.load(index_ptr + safe).to(tl.int64)
    tl.store(mark_ptr + v, tl.full((BLOCK,), 1, dtype=tl.int32))


def _index_unique_gate(index, inp_len):
    """Sound duplicate check in O(N): distinct_count == N  <=>  no duplicates.

    A per-value marker buffer is set to 1 (same-value concurrent writes are
    deterministic); sum(markers) equals the number of distinct index values,
    so sum == N iff the index contains no duplicate. No sorting required and
    the path stays entirely on XPU.
    """
    N = index.numel()
    if N <= 1:
        return True
    block = 256
    grid = (triton.cdiv(N, block),)
    mark = torch.zeros((inp_len,), dtype=torch.int32, device=index.device)
    index_mark_unique_kernel[grid](index, mark, N, BLOCK=block)
    return bool(mark.sum().item() == N)


@libentry()
@triton.jit
def index_seg_flags_kernel(v_ptr, flags_ptr, N, BLOCK: tl.constexpr):
    # flags[i] = 1 when sorted position i starts a new segment (v[i] != v[i-1]).
    # Written as a device kernel so the comparison never goes through the
    # pointwise codegen path (which fails to lower large N tiles on XPU).
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    # Clamp tail lanes to position N-1: they load the same values as the last
    # active lane and rewrite the same flag value, so neither an issued tail
    # address nor an unhonoured store mask can escape the buffer.
    safe = tl.minimum(offs, N - 1)
    cur = tl.load(v_ptr + safe)
    prev_off = tl.where(safe > 0, safe - 1, 0)
    prev = tl.load(v_ptr + prev_off)
    is_head = tl.where(safe == 0, True, cur != prev)
    tl.store(flags_ptr + safe, is_head.to(tl.int64))


@triton.jit
def _segment_max_kernel(X, RESULT, N: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    # Clamp to the last element instead of relying on a masked load: the max
    # is unchanged by repeating an already-included element, and no lane issues
    # an out-of-bounds address.
    val = tl.load(X + tl.minimum(i, N - 1))
    tl.store(RESULT + tl.program_id(0), tl.max(val, axis=0))


def _max_segment_length(lengths):
    # The KLX max override copies a scalar out of a padded row. Avoid the
    # strided scalar-copy path when index_add runs inside a dispatch context.
    while lengths.numel() > 1:
        blocks = triton.cdiv(lengths.numel(), 256)
        reduced = torch.empty((blocks,), device=lengths.device, dtype=lengths.dtype)
        with torch_device_fn.device(lengths.device):
            _segment_max_kernel[(blocks,)](lengths, reduced, lengths.numel(), 256)
        lengths = reduced
    return int(lengths.item())


def _index_add_segments(index, block_s, block_c):
    """Deterministic duplicate classification of an index tensor.

    Returns sorted values ``v``, the sort permutation ``perm`` and padded
    per-segment tables (head column offset / length) used by the duplicate-safe
    kernel. See ``index_add_seg_kernel``.
    """
    N = index.numel()
    v, perm = _index_add_sort(index)
    # int64 marker channel (device kernel, avoids the XPU pointwise ne crash).
    flag_blk = 256
    flags = torch.zeros((N,), dtype=torch.int64, device=index.device)
    index_seg_flags_kernel[(triton.cdiv(N, flag_blk),)](v, flags, N, BLOCK=flag_blk)
    heads = torch.nonzero(flags).reshape(-1)  # (U,) start column of each segment
    U = heads.numel()
    lens = torch.cat((heads[1:] - heads[:-1], (N - heads[-1]).reshape(1))).to(
        torch.int32
    )
    # Padded copies so masked lanes never read past the physical buffers.
    n_pad = ((N + block_c - 1) // block_c) * block_c
    u_pad = ((U + block_s - 1) // block_s) * block_s
    perm_pad = torch.zeros((n_pad,), dtype=torch.int64, device=index.device)
    perm_pad[:N] = perm
    v_pad = torch.zeros((n_pad,), dtype=torch.int64, device=index.device)
    v_pad[:N] = v
    head_pad = torch.zeros((u_pad,), dtype=torch.int64, device=index.device)
    head_pad[:U] = heads
    len_pad = torch.zeros((u_pad,), dtype=torch.int32, device=index.device)
    len_pad[:U] = lens
    return v_pad, perm_pad, head_pad, len_pad, U, _max_segment_length(lens)


def index_add(inp, dim, index, src, alpha=1):
    logger.debug("GEMS_KUNLUNXIN INDEX_ADD")
    # Cheap host-side bound check. A full tensor compare against a freshly
    # allocated ones(...) tensor (the previous form) was measured at ~5ms per
    # call on XPU (cross-device compare + allocation + sync), i.e. the single
    # dominant fixed cost for small shapes. .all() is one device reduction +
    # one sync and preserves the assert semantics (0 <= index < size(dim)).
    assert bool(
        ((index >= 0) & (index < inp.size(dim))).all()
    ), "0 <= index < self.size(dim)"
    assert dim >= -inp.ndim and dim < inp.ndim, "Invalid dim"
    assert index.numel() == src.size(
        dim
    ), "The dimth dimension of source must have the same size as the length of index"
    assert (
        inp.ndim == src.ndim
    ), "Self and source should have the same number of dimensions"
    assert (
        ((inp.size(i) == src.size(i)) or i == dim) for i in range(0, inp.ndim)
    ), "src.size(d) == self.size(d) for all dimensions d != dim"

    inp = _contig_fast(inp)
    index = _contig_fast(index)
    src = _contig_fast(src)

    dim = dim % inp.ndim
    inp_len = inp.size(dim)
    N = index.numel()
    M = src.numel() // N if N > 0 else 0
    fine_dim = inp.ndim - 1
    if dim != fine_dim:
        # Same shape transform as dim_compress (move `dim` last + contiguous),
        # but with the vendor strided-copy engine instead of the gems copy_
        # override (perf: contiguous() on the permuted view is O(numel) Triton).
        order = [i for i in range(inp.ndim) if i != dim] + [dim]
        inp = _contig_fast(inp.permute(order))
        src = _contig_fast(src.permute(order))
    inp_cont = _clone_fast(inp, pad=1)

    if N > 0 and M > 0:
        if _index_unique_gate(index, inp_len):
            # Index has no duplicates: exactly one writer per destination
            # cell, so the plain non-atomic load-add-store kernel is safe
            # (heuristics supply the bounded BLOCK_M/BLOCK_N at launch).
            grid = lambda meta: (
                triton.cdiv(M, min(index_add_fast_block_m, meta["BLOCK_M"])),
                triton.cdiv(N, min(index_add_fast_block_n, meta["BLOCK_N"])),
            )
            index_add_kernel[grid](index, src, inp_cont, M, N, alpha, inp_len)
        else:
            # Duplicate index values: deterministic segment reduction, no
            # atomics, no cross-program writes to the same cell.
            v_pad, perm_pad, head_pad, len_pad, U, len_max = _index_add_segments(
                index, index_add_seg_block_s, index_add_seg_block_c
            )
            seg_args = (
                src,
                perm_pad,
                v_pad,
                head_pad,
                len_pad,
                inp_cont,
                M,
                N,
                inp_len,
                U,
                alpha,
            )
            if len_max <= index_add_seg_block_c:
                if src.dtype == torch.int64:
                    block_s = index_add_seg_int_block_s
                else:
                    block_s = index_add_seg_block_s
                grid = (M, triton.cdiv(U, block_s))
                index_add_seg_kernel[grid](
                    *seg_args,
                    BLOCK_S=block_s,
                    BLOCK_C=index_add_seg_block_c,
                    INT64_SUM=(src.dtype == torch.int64),
                )
            else:
                if src.dtype.is_floating_point:
                    block_s = index_add_seg_block_s
                    int_sum = False
                elif src.dtype == torch.int64:
                    block_s = index_add_seg_int64_loop_block_s
                    int_sum = True
                else:
                    block_s = index_add_seg_int_block_s
                    int_sum = True
                grid = (M, triton.cdiv(U, block_s))
                index_add_seg_loop_kernel[grid](
                    *seg_args,
                    BLOCK_S=block_s,
                    BLOCK_C=index_add_seg_block_c,
                    INT_SUM=int_sum,
                )
    if dim != fine_dim:
        order = [i for i in range(inp_cont.ndim - 1)]
        order.insert(dim, fine_dim)
        return _contig_fast(inp_cont.permute(order))
    else:
        return inp_cont


def index_add_(inp, dim, index, src, alpha=1):
    logger.debug("GEMS_KUNLUNXIN INDEX_ADD_")
    # Cheap host-side bound check (identical semantics to the previous
    # .equal(torch.ones(..., device="cuda")) form; the old form measured
    # ~5ms per call on XPU because it allocates a cross-device ones-tensor
    # and does a full elementwise compare, i.e. the dominant fixed cost for
    # small shapes). .all() is one device reduction + one sync. Guarded for
    # empty index: t.all() on a 0-element tensor goes through the vendor
    # `all` override which divides by zero.
    if index.numel() > 0:
        assert bool(
            ((index >= 0) & (index < inp.size(dim))).all()
        ), "0 <= index < self.size(dim)"
    assert dim >= -inp.ndim and dim < inp.ndim, "Invalid dim"
    assert index.numel() == src.size(
        dim
    ), "The dimth dimension of source must have the same size as the length of index"
    assert (
        inp.ndim == src.ndim
    ), "Self and source should have the same number of dimensions"
    assert (
        ((inp.size(i) == src.size(i)) or i == dim) for i in range(0, inp.ndim)
    ), "src.size(d) == self.size(d) for all dimensions d != dim"

    # Empty index is a no-op in torch semantics. Must come before the bound
    # check: t.all() on a 0-element tensor goes through the vendor `all`
    # override which divides by zero (and src.numel() // 0 would raise too).
    if index.numel() == 0:
        return inp

    # clone/contig via the vendor strided-copy engine (aten::_copy_from is
    # never overridden): torch.clone()/contiguous() funnel into the gems
    # copy_ override (Triton pointwise, ~3.4ms/1M elements on XPU).
    inp_cont = _clone_fast(inp, pad=1)
    index = _contig_fast(index)
    src = _contig_fast(src)

    dim = dim % inp_cont.ndim
    inp_len = inp_cont.size(dim)
    N = index.numel()
    M = src.numel() // N if N > 0 else 0
    fine_dim = inp_cont.ndim - 1
    if dim != fine_dim:
        # Same shape transform as dim_compress (move `dim` last + contiguous),
        # but with the vendor strided-copy engine instead of the gems copy_
        # override (perf: contiguous() on the permuted view is O(numel) Triton).
        order = [i for i in range(inp_cont.ndim) if i != dim] + [dim]
        inp_cont = _contig_fast(inp_cont.permute(order), pad=1)
        src = _contig_fast(src.permute(order))

    if N > 0 and M > 0:
        if _index_unique_gate(index, inp_len):
            # Index has no duplicates: exactly one writer per destination
            # cell, so the plain non-atomic load-add-store kernel is safe
            # (heuristics supply the bounded BLOCK_M/BLOCK_N at launch).
            grid = lambda meta: (
                triton.cdiv(M, min(index_add_fast_block_m, meta["BLOCK_M"])),
                triton.cdiv(N, min(index_add_fast_block_n, meta["BLOCK_N"])),
            )
            index_add_kernel[grid](index, src, inp_cont, M, N, alpha, inp_len)
        else:
            # Duplicate index values: deterministic segment reduction.
            v_pad, perm_pad, head_pad, len_pad, U, len_max = _index_add_segments(
                index, index_add_seg_block_s, index_add_seg_block_c
            )
            seg_args = (
                src,
                perm_pad,
                v_pad,
                head_pad,
                len_pad,
                inp_cont,
                M,
                N,
                inp_len,
                U,
                alpha,
            )
            if len_max <= index_add_seg_block_c:
                if src.dtype == torch.int64:
                    block_s = index_add_seg_int_block_s
                else:
                    block_s = index_add_seg_block_s
                grid = (M, triton.cdiv(U, block_s))
                index_add_seg_kernel[grid](
                    *seg_args,
                    BLOCK_S=block_s,
                    BLOCK_C=index_add_seg_block_c,
                    INT64_SUM=(src.dtype == torch.int64),
                )
            else:
                if src.dtype.is_floating_point:
                    block_s = index_add_seg_block_s
                    int_sum = False
                elif src.dtype == torch.int64:
                    block_s = index_add_seg_int64_loop_block_s
                    int_sum = True
                else:
                    block_s = index_add_seg_int_block_s
                    int_sum = True
                grid = (M, triton.cdiv(U, block_s))
                index_add_seg_loop_kernel[grid](
                    *seg_args,
                    BLOCK_S=block_s,
                    BLOCK_C=index_add_seg_block_c,
                    INT_SUM=int_sum,
                )
    if dim != fine_dim:
        order = [i for i in range(inp_cont.ndim - 1)]
        order.insert(dim, fine_dim)
        inp_cont = _contig_fast(inp_cont.permute(order))
        torch.ops.aten._copy_from(inp_cont, inp, False)
        return inp
    else:
        torch.ops.aten._copy_from(inp_cont, inp, False)
        return inp
