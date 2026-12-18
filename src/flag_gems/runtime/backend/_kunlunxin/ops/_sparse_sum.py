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
"""Kunlunxin specialization of ``aten::_sparse_sum`` (all five overloads).

Two properties of this target drive the design:

* vector ``atomic_add``/scatter stores cost about a microsecond per lane, so
  the shared implementation's atomic scatter dominates the runtime and its
  cross-block ``cumsum`` emit writes uninitialized output positions;
* a Triton kernel with a *dynamic* per-program loop is roughly 10 us per
  program even when the loop body is trivial, while a loop-free vector kernel
  over the same grid is tens of microseconds in total.

The projection is therefore rebuilt as a uniform, loop-free segmented reduction
pipeline.  For a stored-entry axis ordered by the kept-coordinate key:

1. ``_ssum_keys`` computes, per entry, the rank of its kept sparse coordinates
   (the output key) as int32.  The key sequence is non-decreasing for a
   coalesced input that keeps a prefix of the sparse dims; other layouts run
   the kunlunxin ``sort`` kernel and one ``index_select`` permutes the values.
2. ``nonzero`` on the key-change mask yields the compact run offsets
   (``run_start``), so each output position is one contiguous key run.
3. ``_ssum_seg_scan_blocks`` builds an inclusive *segmented* sum per value
   block, resetting the accumulator on every key change so each key's running
   sum is independent (no cross-key prefix subtraction: a large or non-finite
   value in one key cannot cancel or poison another key).  The remaining
   cross-block carry of a run is summarised per block by
   ``_ssum_block_prefix_local`` and propagated across chunks when needed.
4. ``_ssum_emit_seg`` gathers the run-end segmented sum, adds the carry of the
   previous same-key block if the run crosses a block boundary, and decodes the
   run's key back into the kept coordinates.  Every load and store is a vector
   operation; there is no per-run loop and no scatter.

A kept dense dim makes the values ``(nnz, dense_num)``.  A strided vector
access (``offs * DENSE_NUM + j``) is miscompiled by this target, so such cases
transpose to a column-major buffer and run the scan/emit pipeline once per
dense column over a contiguous entry row.

The value-only sums (``_sparse_sum`` / ``.dtype``) and the all-dims dense
result fold the stored values with an order-independent compensated (two-sum)
tree.  fp32 results are compared against the fp64 CPU reference within about
one ulp, and a plain ``tl.sum`` tree can drift a few ulp depending on the
reduction order the backend lowering picks.

``fp64_enabled`` is False on this backend: every float64 tensor (including
``torch.empty(..., dtype=torch.float64)``) is materialized as float32, so
requests asking for a float64 result accumulate and return float32.  There is
no float64 arithmetic in any kernel.
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.ops._sparse_sum import (
    _check_coo,
    _int_table,
    _mask_bits,
    _normalize_dims,
    _numel,
    _ssum_dense_sum,
    _ssum_stage1,
    _ssum_stage2,
    _sum_result_dtype,
)
from flag_gems.ops.sparse_coo_tensor import sparse_coo_tensor
from flag_gems.runtime import torch_device_fn

from .index_select import index_select
from .nonzero import nonzero
from .sort import sort

logger = logging.getLogger(__name__)

_ACC_F32 = tl.constexpr(0)
_ACC_I64 = tl.constexpr(2)

_F32_ACC_DTYPES = {torch.float16, torch.bfloat16, torch.float32}
_BLOCK = 1024
# ``tl.associative_scan`` lowers on XPU only for tiles up to 512 lanes.
_SCAN_BLOCK = 512
# The projection stride table only depends on the per-dim rank strides; keep
# one device copy per distinct tuple instead of rebuilding it on every call.
_STRIDE_TABLES = {}


def _stride_table(strides, device):
    key = (tuple(strides), str(device))
    table = _STRIDE_TABLES.get(key)
    if table is None:
        table = _int_table(strides, device)
        _STRIDE_TABLES[key] = table
    return table


def _acc_mode(dtype):
    """``(mode, accumulator_dtype)`` for values of ``dtype``.

    float64 requests degrade to float32: this target has no float64 storage
    or arithmetic (``fp64_enabled`` is False).  Complex values are reduced as
    two independent real lanes by the caller.
    """
    if dtype in _F32_ACC_DTYPES or dtype == torch.float64:
        return _ACC_F32, torch.float32
    return _ACC_I64, torch.int64


@triton.jit(do_not_specialize=["nnz"])
def _ssum_keys(
    idx_ptr,
    keys_ptr,
    nnz,
    stride_ptr,
    KEEP_MASK: tl.constexpr,
    SPARSE_DIM: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Row-major rank of the kept coordinates, one vector of entries per
    # program.  int32 keys suffice: the dense key space is the product of the
    # kept sparse extents, far below 2**31.
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < nnz
    key = tl.zeros([BLOCK], dtype=tl.int32)
    for d in tl.static_range(SPARSE_DIM):
        if (KEEP_MASK >> d) & 1:
            coord = tl.load(idx_ptr + d * nnz + offs, mask=mask, other=0)
            stride = tl.load(stride_ptr + d).to(tl.int32)
            key += coord.to(tl.int32) * stride
    tl.store(keys_ptr + offs, key, mask=mask)


@triton.jit
def _ssum_seg_add(left_key, left_val, right_key, right_val):
    # Segmented sum over a monotonically non-decreasing key sequence: reset
    # the accumulator on a key change so each key's sum is independent.
    same = left_key == right_key
    return right_key, right_val + tl.where(same, left_val, 0)


@triton.jit(do_not_specialize=["nnz"])
def _ssum_seg_scan_blocks(
    val_ptr,
    key_ptr,
    seg_ptr,
    first_key_ptr,
    last_key_ptr,
    tail_ptr,
    nnz,
    MODE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Inclusive per-key segmented sum inside one entry block.  The last lane
    # of the block also reports the block-local trailing-run sum and the keys
    # at both block boundaries for the cross-block carry pass.
    pid = tl.program_id(0)
    block_start = pid * BLOCK
    offs = block_start + tl.arange(0, BLOCK)
    mask = offs < nnz
    val = tl.load(val_ptr + offs, mask=mask, other=0)
    key = tl.load(key_ptr + offs, mask=mask, other=-1).to(tl.int32)
    if MODE == 0:
        val = val.to(tl.float32)
    else:
        val = val.to(tl.int64)
    _, seg = tl.associative_scan((key, val), 0, _ssum_seg_add)
    tl.store(seg_ptr + offs, seg, mask=mask)

    # Select the boundary lanes from the loaded vectors instead of scalar
    # pointer loads: a scalar GM load in a per-block program stalls the whole
    # vector pipeline on this backend.
    lane = tl.arange(0, BLOCK)
    first_key = tl.sum(tl.where(lane == 0, key, 0), axis=0)
    last_lane = tl.minimum(BLOCK, nnz - block_start) - 1
    last_sel = lane == last_lane
    last_key = tl.sum(tl.where(last_sel, key, 0), axis=0)
    tail = tl.sum(tl.where(last_sel, seg, 0), axis=0)
    tl.store(first_key_ptr + pid, first_key)
    tl.store(last_key_ptr + pid, last_key)
    tl.store(tail_ptr + pid, tail)


@triton.jit
def _ssum_block_prefix_combine(af, al, ae, bf, bl, be):
    # Concatenate two sorted key runs: the left trailing sum extends into the
    # right aggregate only when the boundary keys match and the whole right
    # part is that single key (uniform).
    same = al == bf
    uniform = bf == bl
    return af, bl, tl.where(same & uniform, ae + be, be)


@triton.jit(do_not_specialize=["nblocks"])
def _ssum_block_prefix_local(
    first_key_ptr,
    last_key_ptr,
    tail_ptr,
    pref_last_ptr,
    pref_end_ptr,
    chunk_first_ptr,
    chunk_last_ptr,
    chunk_end_ptr,
    nblocks,
    MODE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Per-chunk prefix of block summaries.  ``pref_last[i]`` is the last key
    # at the end of block i and ``pref_end[i]`` is the sum of its trailing key
    # run (local to the chunk; chunk-level carry is applied separately).
    pid = tl.program_id(0)
    start = pid * BLOCK
    lanes = tl.arange(0, BLOCK)
    idx = start + lanes
    mask = idx < nblocks
    fk = tl.load(first_key_ptr + idx, mask=mask, other=-1).to(tl.int32)
    lk = tl.load(last_key_ptr + idx, mask=mask, other=-1).to(tl.int32)
    end = tl.load(tail_ptr + idx, mask=mask, other=0)
    if MODE == 0:
        end = end.to(tl.float32)
    else:
        end = end.to(tl.int64)
    pf, pl, pe = tl.associative_scan((fk, lk, end), 0, _ssum_block_prefix_combine)
    tl.store(pref_last_ptr + idx, pl, mask=mask)
    tl.store(pref_end_ptr + idx, pe, mask=mask)

    last_lane = tl.minimum(BLOCK, nblocks - start) - 1
    sel = lanes == last_lane
    chunk_first = tl.sum(tl.where(sel, pf, 0), axis=0)
    chunk_last = tl.sum(tl.where(sel, pl, 0), axis=0)
    chunk_end = tl.sum(tl.where(sel, pe, 0), axis=0)
    tl.store(chunk_first_ptr + pid, chunk_first)
    tl.store(chunk_last_ptr + pid, chunk_last)
    tl.store(chunk_end_ptr + pid, chunk_end)


@triton.jit(do_not_specialize=["nchunks"])
def _ssum_chunk_carry(
    chunk_first_ptr,
    chunk_last_ptr,
    chunk_end_ptr,
    prev_last_ptr,
    prev_end_ptr,
    nchunks,
    MODE: tl.constexpr,
):
    # Sequential carry across the (few) block-prefix chunks.  Stores the global
    # prefix aggregate at the end of the previous chunk for each chunk.
    if MODE == 0:
        prev_end = tl.zeros((), dtype=tl.float32)
    else:
        prev_end = tl.zeros((), dtype=tl.int64)
    prev_last = tl.zeros((), dtype=tl.int32) - 1
    for c in range(0, nchunks):
        cf = tl.load(chunk_first_ptr + c).to(tl.int32)
        cl = tl.load(chunk_last_ptr + c).to(tl.int32)
        ce = tl.load(chunk_end_ptr + c)
        if MODE == 0:
            ce = ce.to(tl.float32)
        else:
            ce = ce.to(tl.int64)
        tl.store(prev_last_ptr + c, prev_last)
        tl.store(prev_end_ptr + c, prev_end)
        same = (prev_last == cf) & (cf == cl)
        end_total = tl.where(same, prev_end + ce, ce)
        prev_last = cl
        prev_end = end_total


@triton.jit(do_not_specialize=["nblocks"])
def _ssum_block_prefix_adjust(
    pref_last_ptr,
    pref_end_ptr,
    chunk_first_ptr,
    prev_last_ptr,
    prev_end_ptr,
    nblocks,
    MODE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Fold the previous chunk's global prefix into this chunk's local prefixes.
    pid = tl.program_id(0)
    lanes = tl.arange(0, BLOCK)
    idx = pid * BLOCK + lanes
    mask = idx < nblocks
    chunk_first = tl.load(chunk_first_ptr + pid).to(tl.int32)
    prev_last = tl.load(prev_last_ptr + pid).to(tl.int32)
    prev_end = tl.load(prev_end_ptr + pid)
    if MODE == 0:
        prev_end = prev_end.to(tl.float32)
    else:
        prev_end = prev_end.to(tl.int64)
    last = tl.load(pref_last_ptr + idx, mask=mask, other=-1).to(tl.int32)
    end = tl.load(pref_end_ptr + idx, mask=mask, other=0)
    if MODE == 0:
        end = end.to(tl.float32)
    else:
        end = end.to(tl.int64)
    # A local prefix is uniform iff its first key equals its last key.
    cont = (prev_last == chunk_first) & (last == chunk_first)
    end = end + tl.where(cont, prev_end, 0)
    tl.store(pref_end_ptr + idx, end, mask=mask)


@triton.jit(do_not_specialize=["out_nnz", "nnz"])
def _ssum_emit_seg(
    keys_ptr,
    seg_ptr,
    run_start_ptr,
    pref_last_ptr,
    pref_end_ptr,
    out_idx_ptr,
    out_val_ptr,
    stride_ptr,
    out_nnz,
    nnz,
    KEEP_MASK: tl.constexpr,
    SPARSE_DIM: tl.constexpr,
    BLOCK: tl.constexpr,
    SCAN_BLOCK: tl.constexpr,
):
    # One vector of output positions per program: gather each run's segmented
    # sum at its last entry, add the previous-block carry when the run started
    # before the block, and decode the run's key.
    #
    # ``run_start[p+1]`` stores the *change* position (the index just before a
    # run starts) produced by ``torch.nonzero``; run p is therefore entries
    # ``(run_start[p]+1, run_start[p+1]+1]`` (or starts at 0), which avoids a
    # separate ``+1`` pass and the padded sentinels on the host.
    pid = tl.program_id(0)
    p = pid * BLOCK + tl.arange(0, BLOCK)
    mask = p < out_nnz
    raw_start = tl.load(run_start_ptr + p, mask=mask, other=0)
    raw_end = tl.load(run_start_ptr + p + 1, mask=mask, other=0)
    start = tl.where(p > 0, raw_start + 1, 0)
    end = tl.where(p + 1 < out_nnz, raw_end + 1, nnz)
    last = tl.maximum(end - 1, 0)
    last_safe = tl.where(mask, last, 0)
    run_sum = tl.load(seg_ptr + last_safe, mask=mask, other=0)
    key_last = tl.load(keys_ptr + last_safe, mask=mask, other=0).to(tl.int32)

    blk = last_safe // SCAN_BLOCK
    has_prev = mask & (blk > 0)
    prev_blk = tl.maximum(blk - 1, 0)
    prev_last = tl.load(pref_last_ptr + prev_blk, mask=has_prev, other=-1)
    prev_end = tl.load(pref_end_ptr + prev_blk, mask=has_prev, other=0)
    cont = has_prev & (key_last == prev_last)
    run_sum = run_sum + tl.where(cont, prev_end, 0)
    tl.store(out_val_ptr + p, run_sum, mask=mask)

    key = tl.load(keys_ptr + tl.maximum(start, 0), mask=mask, other=0)
    remain = key
    row = 0
    for d in tl.static_range(SPARSE_DIM):
        if (KEEP_MASK >> d) & 1:
            stride = tl.load(stride_ptr + d).to(tl.int32)
            coord = remain // stride
            tl.store(out_idx_ptr + row * out_nnz + p, coord.to(tl.int64), mask=mask)
            remain = remain % stride
            row += 1


@triton.jit
def _two_sum(a, b):
    # Knuth error-free transformation: ``a + b`` as an unevaluated pair.
    s = a + b
    bp = s - a
    err = (a - (s - bp)) + (b - bp)
    # The residual is NaN once an operand is infinite (the two subtractions
    # above are inf-inf).  Drop it there so an infinite input still yields the
    # IEEE sum instead of NaN; finite operands give an exact, non-NaN residual.
    # Detect NaN from the integer bit pattern instead of a float compare: the
    # XPU backend cannot select a vector float compare, and a bitwise AND in
    # the reduction region trips TritonXPUUnrollControl.
    bits = tl.abs(err).to(tl.int32, bitcast=True)
    err = tl.where(bits > 0x7F800000, tl.zeros_like(err), err)
    return s, err


@triton.jit
def _compensated_add(a_hi, a_lo, b_hi, b_lo):
    # Fold two compensated partial sums, keeping the low part separate.  The
    # tree built from this combine is order independent and returns the
    # correctly rounded fp32 sum on any reduction lowering, unlike a plain
    # ``tl.sum`` tree (whose error depends on the backend's chosen order).
    s, err = _two_sum(a_hi, b_hi)
    hi, lo = _two_sum(s, a_lo + b_lo + err)
    return hi, lo


@triton.jit(do_not_specialize=["n"])
def _ssum_stage1_compensated(val_ptr, mid_hi_ptr, mid_lo_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    val = tl.load(val_ptr + offs, mask=offs < n, other=0).to(tl.float32)
    hi, lo = tl.reduce((val, tl.zeros_like(val)), 0, _compensated_add)
    tl.store(mid_hi_ptr + pid, hi)
    tl.store(mid_lo_ptr + pid, lo)


@triton.jit(do_not_specialize=["n"])
def _ssum_stage2_compensated(hi_ptr, lo_ptr, out_ptr, n, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    mask = offs < n
    hi = tl.load(hi_ptr + offs, mask=mask, other=0.0)
    lo = tl.load(lo_ptr + offs, mask=mask, other=0.0)
    hi, lo = tl.reduce((hi, lo), 0, _compensated_add)
    tl.store(out_ptr, hi + lo)


@triton.jit(do_not_specialize=["nnz"])
def _ssum_reduce_cols(
    val_ptr,
    out_ptr,
    nnz,
    MODE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Reduce the stored-entry axis of a column-major ``(out_num, nnz)`` block
    # into one dense row (one program per kept dense element).  1-D lanes keep
    # this on the fast path, and the contiguous row avoids the target's
    # miscompiled strided vector load.
    col = tl.program_id(0)
    if MODE == 0:
        acc = tl.zeros([BLOCK], dtype=tl.float32)
    else:
        acc = tl.zeros([BLOCK], dtype=tl.int64)
    for start in range(0, nnz, BLOCK):
        rows = start + tl.arange(0, BLOCK)
        mask = rows < nnz
        val = tl.load(val_ptr + col * nnz + rows.to(tl.int64), mask=mask, other=0)
        if MODE == 0:
            acc += val.to(tl.float32)
        else:
            acc += val.to(tl.int64)
    tl.store(out_ptr + col, tl.sum(acc, axis=0))


def _reduce_values(values, out_dtype):
    """``values.sum(out_dtype)`` over the whole value buffer."""
    values = values.contiguous()
    # The result dtype comes from the declared payload/request.
    total = _sum_result_dtype(values.dtype, out_dtype)
    acc_source = out_dtype if out_dtype is not None else values.dtype
    if acc_source.is_complex:
        # Complex sum = separate sums of the real and imag lanes.  Tensor.view
        # reinterprets the buffer as interleaved (re, im) pairs; the two lane
        # buffers are reduced independently and folded back with a view.
        comp = torch.float64 if acc_source == torch.complex128 else torch.float32
        comp = torch.float32 if comp == torch.float64 else comp
        lanes = values.view(comp).reshape(-1, 2)
        real = _reduce_values(lanes[:, 0].contiguous(), comp)
        imag = _reduce_values(lanes[:, 1].contiguous(), comp)
        pair = torch.empty(2, dtype=comp, device=values.device)
        pair[0].copy_(real)
        pair[1].copy_(imag)
        return pair.view(torch.complex64).squeeze(0)
    if acc_source == torch.float64:
        # No float64 storage on this target; accumulate the float32 payload.
        acc_source = torch.float32
    if out_dtype is not None and values.dtype != out_dtype:
        values = values.to(out_dtype)
    mode, acc_dtype = _acc_mode(acc_source)
    num = values.numel()
    device = values.device
    with torch_device_fn.device(device):
        if num == 0:
            out = torch.zeros((), dtype=acc_dtype, device=device)
        else:
            mid_num = triton.cdiv(num, _BLOCK)
            out = torch.empty((), dtype=acc_dtype, device=device)
            if acc_dtype == torch.float32:
                # fp32 results are compared against the fp64 CPU reference at
                # the master atol (1e-5), i.e. within about one ulp of the
                # correctly rounded sum.  A plain tl.sum tree drifts a few ulp
                # depending on the reduction order the backend picks (the CI
                # runner and the dev card differ), so fold with an
                # order-independent compensated tree instead.
                mid_hi = torch.empty(mid_num, dtype=torch.float32, device=device)
                mid_lo = torch.empty(mid_num, dtype=torch.float32, device=device)
                _ssum_stage1_compensated[(mid_num,)](
                    values, mid_hi, mid_lo, num, BLOCK=_BLOCK
                )
                _ssum_stage2_compensated[(1,)](
                    mid_hi,
                    mid_lo,
                    out,
                    mid_num,
                    BLOCK=triton.next_power_of_2(mid_num),
                )
            else:
                mid = torch.empty(mid_num, dtype=acc_dtype, device=device)
                _ssum_stage1[(mid_num,)](values, mid, num, BLOCK=_BLOCK, MODE=mode)
                _ssum_stage2[(1,)](
                    mid,
                    out,
                    mid_num,
                    BLOCK=triton.next_power_of_2(mid_num),
                    MODE=mode,
                )
    return out.to(total)


def _reduce_entry_axis(values, out_shape):
    """Reduce the stored-entry axis of a ``(nnz, *out_shape)`` value block."""
    values = values.contiguous()
    out_num = _numel(out_shape)
    out_dtype = _sum_result_dtype(values.dtype, None)
    mode, acc_dtype = _acc_mode(values.dtype)
    nnz = values.shape[0]
    device = values.device
    with torch_device_fn.device(device):
        out = torch.zeros(out_num, dtype=acc_dtype, device=device)
        if nnz and out_num:
            # Column-major so every program reads one contiguous entry row.
            values_cm = values.reshape(nnz, out_num).transpose(0, 1).contiguous()
            _ssum_reduce_cols[(out_num,)](values_cm, out, nnz, MODE=mode, BLOCK=_BLOCK)
    return out.view(out_shape).to(out_dtype)


def _sum_dense_dims(values, dense_shape, sum_dense, keep_dense):
    """Sum the requested dense dims, keeping the other dims in place."""
    out_shape = [dense_shape[d] for d in keep_dense]
    dense_num = _numel(dense_shape)
    out_num = _numel(out_shape)
    value_dtype = values.dtype
    _, acc_dtype = _acc_mode(value_dtype)
    nnz = values.shape[0]
    device = values.device
    in_strides = [0] * len(dense_shape)
    out_strides = [0] * len(dense_shape)
    run = 1
    for d in reversed(range(len(dense_shape))):
        in_strides[d] = run
        run *= dense_shape[d]
    run = 1
    for d in reversed(keep_dense):
        out_strides[d] = run
        run *= dense_shape[d]
    kept_mask = _mask_bits([d in keep_dense for d in range(len(dense_shape))])
    with torch_device_fn.device(device):
        out = torch.zeros(nnz * out_num, dtype=acc_dtype, device=device)
        if nnz and out_num and sum_dense:
            ndim = len(dense_shape)
            table = _int_table(out_strides + dense_shape + in_strides, device)
            _ssum_dense_sum[(nnz,)](
                values,
                out,
                dense_num,
                out_num,
                table,
                table[ndim : 2 * ndim],
                table[2 * ndim :],
                DENSE_DIM=ndim,
                KEEP_MASK=kept_mask,
                BLOCK=256,
            )
    # Float payloads stay in the float32 accumulator: narrowing each entry
    # back to float16/bfloat16 here would add a rounding before the sparse
    # projection, and the caller rounds the finished result once.  Integer
    # payloads keep the modular narrowing.
    if acc_dtype != torch.float32:
        return out.view(nnz, *out_shape).to(value_dtype)
    return out.view(nnz, *out_shape)


def _project(self, dims, dtype, op_name):
    """Shared body of ``.dim``, ``.dim_dtype`` and ``.dim_out``."""
    _check_coo(self, op_name)
    ndim = self.dim()
    sparse_dim = self.sparse_dim()
    dims = _normalize_dims(dims, ndim)
    shape = list(self.shape)
    dense_shape = list(self._values().shape[1:])
    sum_sparse = [d for d in dims if d < sparse_dim]
    sum_dense = [d - sparse_dim for d in dims if d >= sparse_dim]
    keep_dims = [d for d in range(ndim) if d not in dims]
    keep_sparse = [d for d in keep_dims if d < sparse_dim]
    keep_dense = [d - sparse_dim for d in keep_dims if d >= sparse_dim]

    # Only the pass-through case (no sparse dim summed) needs ATen's coalesce;
    # every reducing path folds duplicates in its own kernels.  ``coalesce``
    # on an already-coalesced tensor is a flag check.
    coalesced = self if sum_sparse else self.coalesce()
    values = coalesced._values()
    if dtype is not None and values.dtype != dtype:
        values = values.to(dtype)
    # Result dtype of this overload; ``_sum_dense_dims`` may keep a wider
    # float accumulator, so the final cast is applied on the way out.
    result_dtype = values.dtype
    if values.dtype in (torch.float16, torch.bfloat16):
        # Every reducing kernel folds in fp32 anyway; widen the payload once
        # here so a single fp32 specialization serves all dtypes.  The 16-bit
        # load variants of the shared dense-dim kernel are the slowest to
        # compile and are the ones that miscompare here.  fp16/bf16 -> fp32
        # is exact.
        values = values.to(torch.float32)
    if sum_dense:
        values = _sum_dense_dims(values, dense_shape, sum_dense, keep_dense)
    out_dense_shape = [dense_shape[d] for d in keep_dense]
    nnz = coalesced._nnz()
    device = values.device
    indices = coalesced._indices()

    if len(sum_sparse) == sparse_dim:
        # Every sparse dim is summed: the result is dense over the kept dense
        # dims (a 0-D scalar when no dense dim is kept).
        if not out_dense_shape:
            return _reduce_values(values, None).to(result_dtype)
        return _reduce_entry_axis(values, out_dense_shape).to(result_dtype)

    if not sum_sparse:
        # Only dense dims were reduced; the sparse structure is untouched.
        sizes = tuple([shape[d] for d in keep_sparse] + out_dense_shape)
        return sparse_coo_tensor(
            indices,
            values.to(result_dtype),
            size=sizes,
            device=device,
            is_coalesced=True,
        )

    if nnz:
        if not values.is_contiguous():
            values = values.contiguous()
        if not indices.is_contiguous():
            indices = indices.contiguous()
    dense_num = _numel(out_dense_shape)
    keep_mask = _mask_bits([d in keep_sparse for d in range(sparse_dim)])
    strides = [0] * sparse_dim
    key_space = 1
    for d in reversed(range(sparse_dim)):
        if d in keep_sparse:
            strides[d] = key_space
            key_space *= shape[d]
    mode, acc_dtype = _acc_mode(values.dtype)

    # Keeping a prefix of the sparse dims preserves the coalesced row-major
    # order of the stored entries, so the projected key sequence is already
    # sorted.  Any other kept set needs an explicit ordering pass.
    sorted_keys = coalesced.is_coalesced() and keep_sparse == list(
        range(len(keep_sparse))
    )

    stride_table = _stride_table(strides, device)
    if len(keep_sparse) == 1:
        # A single kept sparse dim makes the key that coordinate itself, so the
        # int64 index row is converted once and used as the key array directly.
        keys = indices[keep_sparse[0]].to(torch.int32).contiguous()
    else:
        keys = torch.empty(nnz, dtype=torch.int32, device=device)
        if nnz:
            with torch_device_fn.device(device):
                _ssum_keys[(triton.cdiv(nnz, _BLOCK),)](
                    indices.to(torch.int32),
                    keys,
                    nnz,
                    stride_table,
                    KEEP_MASK=keep_mask,
                    SPARSE_DIM=sparse_dim,
                    BLOCK=_BLOCK,
                )
    sizes = tuple([shape[d] for d in keep_sparse] + out_dense_shape)

    if nnz:
        if not sorted_keys:
            # Order the entries by key: a streaming sort plus one gather is far
            # cheaper than per-lane atomics on this target.  Equal keys become
            # adjacent runs, which is all the segmented reduction needs.
            keys, perm = sort(keys)
            values = index_select(values, 0, perm)
        change = keys[1:] != keys[:-1]
        starts = nonzero(change).flatten()
        out_nnz = int(starts.numel()) + 1
        # raw change positions; slots 0 and out_nnz are guarded in the emit
        # kernel, so only the interior needs to be written.
        run_start = torch.empty(out_nnz + 1, dtype=torch.int64, device=device)
        if out_nnz > 1:
            run_start[1:out_nnz] = starts
    else:
        out_nnz = 0

    out_indices = torch.empty(
        len(keep_sparse), out_nnz, dtype=torch.int64, device=device
    )
    # Dense elements are reduced one column at a time: the block scan kernels
    # compile unreliably with a multi-column static loop, and the column-major
    # buffers also avoid the target's miscompiled strided vector accesses.
    out_values_cm = torch.empty(dense_num, out_nnz, dtype=acc_dtype, device=device)
    if out_nnz:
        nblocks = triton.cdiv(nnz, _SCAN_BLOCK)
        nchunks = triton.cdiv(nblocks, _SCAN_BLOCK)
        if dense_num == 1:
            values_cm = values.view(1, nnz)
        else:
            values_cm = values.reshape(nnz, dense_num).transpose(0, 1).contiguous()
        seg_buf = torch.empty(nnz, dtype=acc_dtype, device=device)
        first_keys = torch.empty(nblocks, dtype=torch.int32, device=device)
        last_keys = torch.empty(nblocks, dtype=torch.int32, device=device)
        tails = torch.empty(nblocks, dtype=acc_dtype, device=device)
        pref_last = torch.empty(nblocks, dtype=torch.int32, device=device)
        pref_end = torch.empty(nblocks, dtype=acc_dtype, device=device)
        chunk_first = torch.empty(nchunks, dtype=torch.int32, device=device)
        chunk_last = torch.empty(nchunks, dtype=torch.int32, device=device)
        chunk_end = torch.empty(nchunks, dtype=acc_dtype, device=device)
        if nchunks > 1:
            chunk_prev_last = torch.empty(nchunks, dtype=torch.int32, device=device)
            chunk_prev_end = torch.empty(nchunks, dtype=acc_dtype, device=device)
        with torch_device_fn.device(device):
            for j in range(dense_num):
                val_j = values_cm[j]
                _ssum_seg_scan_blocks[(nblocks,)](
                    val_j,
                    keys,
                    seg_buf,
                    first_keys,
                    last_keys,
                    tails,
                    nnz,
                    MODE=mode,
                    BLOCK=_SCAN_BLOCK,
                )
                _ssum_block_prefix_local[(nchunks,)](
                    first_keys,
                    last_keys,
                    tails,
                    pref_last,
                    pref_end,
                    chunk_first,
                    chunk_last,
                    chunk_end,
                    nblocks,
                    MODE=mode,
                    BLOCK=_SCAN_BLOCK,
                )
                if nchunks > 1:
                    _ssum_chunk_carry[(1,)](
                        chunk_first,
                        chunk_last,
                        chunk_end,
                        chunk_prev_last,
                        chunk_prev_end,
                        nchunks,
                        MODE=mode,
                    )
                    _ssum_block_prefix_adjust[(nchunks,)](
                        pref_last,
                        pref_end,
                        chunk_first,
                        chunk_prev_last,
                        chunk_prev_end,
                        nblocks,
                        MODE=mode,
                        BLOCK=_SCAN_BLOCK,
                    )
                _ssum_emit_seg[(triton.cdiv(out_nnz, _BLOCK),)](
                    keys,
                    seg_buf,
                    run_start,
                    pref_last,
                    pref_end,
                    out_indices,
                    out_values_cm[j],
                    stride_table,
                    out_nnz,
                    nnz,
                    KEEP_MASK=keep_mask,
                    SPARSE_DIM=sparse_dim,
                    BLOCK=_BLOCK,
                    SCAN_BLOCK=_SCAN_BLOCK,
                )
    if dense_num == 1:
        out_values = out_values_cm.reshape(-1).to(result_dtype)
    else:
        out_values = (
            out_values_cm.transpose(0, 1)
            .contiguous()
            .view(out_nnz, *out_dense_shape)
            .to(result_dtype)
        )
    return sparse_coo_tensor(
        out_indices, out_values, size=sizes, device=device, is_coalesced=True
    )


def _sparse_sum(self):
    logger.debug("GEMS_KUNLUNXIN _SPARSE_SUM")
    _check_coo(self, "_sparse_sum")
    # Summing every stored value is invariant under folding duplicate
    # coordinates, so the (unsupported for integer/complex dtype on this
    # target) device coalesce is unnecessary.
    return _reduce_values(self._values(), None)


def _sparse_sum_dtype(self, *, dtype):
    logger.debug("GEMS_KUNLUNXIN _SPARSE_SUM.DTYPE")
    _check_coo(self, "_sparse_sum.dtype")
    return _reduce_values(self._values(), dtype)


def _sparse_sum_dim(self, dim):
    logger.debug("GEMS_KUNLUNXIN _SPARSE_SUM.DIM")
    return _project(self, dim, None, "_sparse_sum.dim")


def _sparse_sum_dim_dtype(self, dim, *, dtype):
    logger.debug("GEMS_KUNLUNXIN _SPARSE_SUM.DIM_DTYPE")
    return _project(self, dim, dtype, "_sparse_sum.dim_dtype")


def _sparse_sum_dim_out(self, dim, *, out):
    logger.debug("GEMS_KUNLUNXIN _SPARSE_SUM.DIM_OUT")
    result = _project(self, dim, None, "_sparse_sum.dim_out")
    if out.dtype != result.dtype:
        raise RuntimeError(
            f"Expected out tensor to have dtype {result.dtype}, but got "
            f"{out.dtype} instead"
        )
    if out.layout != result.layout:
        raise RuntimeError(
            f"Expected out tensor to have layout {result.layout}, but got "
            f"{out.layout} instead"
        )
    if tuple(out.shape) != tuple(result.shape):
        if out.layout == torch.sparse_coo:
            raise NotImplementedError(
                "Could not run 'aten::resize_' with arguments from the "
                "'Sparse" + str(out.device.type).upper() + "' backend."
            )
        out.resize_(result.shape)
    return out.copy_(result)
