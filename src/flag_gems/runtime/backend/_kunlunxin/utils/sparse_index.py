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
"""Device-side construction of sparse index metadata.

The bookkeeping a COO/CSR/CSC operator needs from the host in a naive port --
per-row counts, row-pointer prefix sums, row-major permutations, duplicate
merging and compaction -- is produced here by Triton kernels instead:

* ``bisect``      -- binary search over a sorted key array: row pointers of a
                     row-ordered entry array, and per-entry column expansion
                     of a CSC column pointer array;
* ``exclusive_scan`` -- two-level prefix sum (per-block sums, one scan of the
                     block sums, then a local scan per block);
* ``compact_by_flag`` / ``gather`` -- prefix-sum driven stable scatter, so the
                     destination of an entry comes from a scan rather than an
                     atomic cursor.

Every kernel writes to locations that are distinct per lane, so no global
atomic is involved. The only host value read back is a final scalar count used
to size an allocation.
"""

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn

# Elements per scan program.
_SCAN_BLOCK = 1024
# Elements per index program (bisection / gather / scatter). A 256-lane int64
# tile exceeds the lane budget of the lowering on this backend, so the tile is
# capped at 128.
_INDEX_BLOCK = 128
# Main tile size for CSR scan and scatter (smaller tile for small nnz).
_CSR_SMALL_NNZ = 200000
_CSR_SMALL_BLOCK = 2048
_CSR_LARGE_BLOCK = 4096
# Affine sub-tile size for CSR tails.
_CSR_SUB_BLOCK = 256
# Maximum elements per single-block prefix-max scan.
_BMAX_BLOCK = 4096
# Tile sizes for contiguous non-finite scan of the dense operand.
_NF_LARGE_TILE = 65536
_NF_SMALL_TILE = 16384
_NF_SUB_TILE = 4096
_NF_LARGE_THRESHOLD = 262144


# --------------------------------------------------------------------------
# Kernels
# --------------------------------------------------------------------------
@triton.jit(do_not_specialize=["n_keys", "n_probe"])
def _bisect_kernel(
    keys_ptr,
    probe_ptr,
    out_ptr,
    n_keys,
    n_probe,
    STEPS: tl.constexpr,
    RIGHT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    i = pid * BLOCK + tl.arange(0, BLOCK)
    m = i < n_probe
    # Index-width sensitive scalars are widened once: mixing a narrow launch
    # argument with the lane index does not lower here.
    p = tl.load(probe_ptr + i, mask=m, other=0).to(tl.int64)
    n_keys64 = n_keys.to(tl.int64)
    lo = tl.zeros((BLOCK,), dtype=tl.int64)
    hi = tl.zeros((BLOCK,), dtype=tl.int64) + n_keys64
    for _ in range(STEPS):
        mid = (lo + hi) >> 1
        inside = m & (mid < n_keys64)
        safe_mid = tl.where(inside, mid, 0)
        v = tl.load(keys_ptr + safe_mid, mask=inside, other=0).to(tl.int64)
        if RIGHT:
            c = inside & (v <= p)
        else:
            c = inside & (v < p)
        lo = tl.where(c, mid + 1, lo)
        hi = tl.where(c, hi, mid)
    tl.store(out_ptr + i, lo, mask=m)


@triton.jit(do_not_specialize=["n_keys", "n_probe"])
def _csc_column_kernel(
    ptr_ptr,
    probe_ptr,
    out_ptr,
    n_keys,
    n_probe,
    STEPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Column index of every stored entry of a CSC arrow.

    ``ptr`` is the column pointer array, so the column of entry ``p`` is
    ``searchsorted_right(ptr, p) - 1``.
    """
    pid = tl.program_id(0)
    i = pid * BLOCK + tl.arange(0, BLOCK)
    m = i < n_probe
    p = tl.load(probe_ptr + i, mask=m, other=0).to(tl.int64)
    n_keys64 = n_keys.to(tl.int64)
    lo = tl.zeros((BLOCK,), dtype=tl.int64)
    hi = tl.zeros((BLOCK,), dtype=tl.int64) + n_keys64
    for _ in range(STEPS):
        mid = (lo + hi) >> 1
        inside = m & (mid < n_keys64)
        safe_mid = tl.where(inside, mid, 0)
        v = tl.load(ptr_ptr + safe_mid, mask=inside, other=0).to(tl.int64)
        c = inside & (v <= p)
        lo = tl.where(c, mid + 1, lo)
        hi = tl.where(c, hi, mid)
    tl.store(out_ptr + i, lo - 1, mask=m)


@triton.jit(do_not_specialize=["n"])
def _block_sum_kernel(v_ptr, s_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    i = pid * BLOCK + tl.arange(0, BLOCK)
    v = tl.load(v_ptr + i, mask=i < n, other=0)
    tl.store(s_ptr + pid, tl.sum(v, 0))


@triton.jit(do_not_specialize=["nb"])
def _scan_blocks_kernel(s_ptr, o_ptr, nb, NB: tl.constexpr):
    i = tl.arange(0, NB)
    v = tl.load(s_ptr + i, mask=i < nb, other=0)
    c = tl.cumsum(v, 0) - v
    tl.store(o_ptr + i, c, mask=i < nb)


@triton.jit(do_not_specialize=["n"])
def _scan_exclusive_kernel(v_ptr, out_ptr, boff_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    i = pid * BLOCK + tl.arange(0, BLOCK)
    m = i < n
    v = tl.load(v_ptr + i, mask=m, other=0)
    c = tl.cumsum(v, 0) - v + tl.load(boff_ptr + pid)
    tl.store(out_ptr + i, c, mask=m)


@triton.jit(do_not_specialize=["n"])
def _scan_inclusive_kernel(v_ptr, out_ptr, boff_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    i = pid * BLOCK + tl.arange(0, BLOCK)
    m = i < n
    v = tl.load(v_ptr + i, mask=m, other=0)
    c = tl.cumsum(v, 0) + tl.load(boff_ptr + pid)
    tl.store(out_ptr + i, c, mask=m)


@triton.jit(do_not_specialize=["n"])
def _gather_kernel(src_ptr, idx_ptr, dst_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    i = pid * BLOCK + tl.arange(0, BLOCK)
    m = i < n
    j = tl.load(idx_ptr + i, mask=m, other=0).to(tl.int32)
    tl.store(dst_ptr + i, tl.load(src_ptr + j, mask=m, other=0), mask=m)


@triton.jit(do_not_specialize=["n", "sink"])
def _compact_kernel(src_ptr, pos_ptr, flag_ptr, dst_ptr, n, sink, BLOCK: tl.constexpr):
    """Write flagged lanes to ``dst[pos[i]]``, redirecting unflagged lanes to ``dst[sink]``."""
    pid = tl.program_id(0)
    i = pid * BLOCK + tl.arange(0, BLOCK)
    m = i < n
    f = tl.load(flag_ptr + i, mask=m, other=0)
    p = tl.load(pos_ptr + i, mask=m, other=0).to(tl.int32)
    v = tl.load(src_ptr + i, mask=m, other=0)
    keep = m & (f != 0)
    tl.store(dst_ptr + tl.where(keep, p, sink), v)


@triton.jit(do_not_specialize=["n"])
def _iota_kernel(out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    i = pid * BLOCK + tl.arange(0, BLOCK)
    m = i < n
    tl.store(out_ptr + i, i, mask=m)


@triton.jit(do_not_specialize=["n"])
def _mark_kernel(idx_ptr, flag_ptr, n, BLOCK: tl.constexpr):
    """Raise ``flag[idx[i]]``; every writer stores the same value."""
    pid = tl.program_id(0)
    i = pid * BLOCK + tl.arange(0, BLOCK)
    m = i < n
    r = tl.load(idx_ptr + i, mask=m, other=0).to(tl.int32)
    tl.store(flag_ptr + r, 1, mask=m)


@triton.jit(do_not_specialize=["n", "scale"])
def _scale_kernel(src_ptr, dst_ptr, n, scale, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    i = pid * BLOCK + tl.arange(0, BLOCK)
    m = i < n
    v = tl.load(src_ptr + i, mask=m, other=0).to(tl.int64)
    tl.store(
        dst_ptr + i,
        (v * scale.to(tl.int64)).to(dst_ptr.dtype.element_ty),
        mask=m,
    )


@triton.jit(do_not_specialize=["n", "n_cols"])
def _key_kernel(rows_ptr, cols_ptr, key_ptr, n, n_cols, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    i = pid * BLOCK + tl.arange(0, BLOCK)
    m = i < n
    r = tl.load(rows_ptr + i, mask=m, other=0).to(tl.int64)
    c = tl.load(cols_ptr + i, mask=m, other=0).to(tl.int64)
    ncols = n_cols.to(tl.int64)
    tl.store(key_ptr + i, r * ncols + c, mask=m)


@triton.jit
def _max_combine(a, b):
    return tl.maximum(a, b)


@triton.jit(do_not_specialize=["n"])
def _nf_sum_direct_kernel(
    inp_ptr, status_ptr, n, TILE: tl.constexpr, MASKED: tl.constexpr
):
    pid = tl.program_id(0)
    off = pid * TILE + tl.arange(0, TILE)
    if MASKED:
        m = off < n
        safe = tl.where(m, off, 0)
        a = tl.where(m, tl.load(inp_ptr + safe).to(tl.float32), 0.0)
    else:
        a = tl.load(inp_ptr + off).to(tl.float32)
    s = tl.sum(a, axis=0)
    bits = s.to(tl.int32, bitcast=True)
    if (bits & 0x7F800000) == 0x7F800000:
        tl.store(status_ptr, 1)


@triton.jit(do_not_specialize=["K", "N", "stride_k", "stride_n"])
def _nf_sum_2d_direct_kernel(
    inp_ptr, status_ptr, K, N, stride_k, stride_n, BLOCK_N: tl.constexpr
):
    r = tl.program_id(0)
    b = tl.program_id(1)
    j = b * BLOCK_N + tl.arange(0, BLOCK_N)
    m = j < N
    jc = tl.minimum(j, N - 1)
    off = r.to(tl.int64) * stride_k + jc.to(tl.int64) * stride_n
    a = tl.where(m, tl.load(inp_ptr + off).to(tl.float32), 0.0)
    s = tl.sum(a, axis=0)
    bits = s.to(tl.int32, bitcast=True)
    if (bits & 0x7F800000) == 0x7F800000:
        tl.store(status_ptr, 1)


@triton.jit(do_not_specialize=["M", "nnz"])
def _mark_row_starts_kernel(crow_ptr, rows_ptr, M, nnz, BLOCK: tl.constexpr):
    """Write row id ``r`` at ``rows[crow[r]]`` for every non-empty row."""
    pid = tl.program_id(0)
    r = pid * BLOCK + tl.arange(0, BLOCK)
    m = r < M
    safe_r = tl.where(m, r, 0)
    s = tl.load(crow_ptr + safe_r).to(tl.int64)
    e = tl.load(crow_ptr + safe_r + 1).to(tl.int64)
    active = m & (s < e)
    dst = tl.where(active, s, nnz.to(tl.int64))
    val = tl.where(active, r.to(tl.int32), 0)
    tl.store(rows_ptr + dst, val)


@triton.jit
def _scan_b0_affine_kernel(
    rows_ptr, bmax_ptr, col_ptr, status_ptr, BLOCK: tl.constexpr
):
    """Block 0 prefix-max and canonicality check (requires ``nnz > BLOCK``)."""
    offs = tl.arange(0, BLOCK)
    x0 = tl.load(rows_ptr + offs)
    x1 = tl.load(rows_ptr + 1 + offs)
    c0 = tl.load(col_ptr + offs)
    c1 = tl.load(col_ptr + 1 + offs)
    bad = ((x1 == 0) & (c1 <= c0)).to(tl.int32)
    if tl.sum(bad, axis=0) != 0:
        tl.store(status_ptr + 1, 1)
    p = tl.associative_scan(x0, 0, _max_combine)
    tl.store(rows_ptr + offs, p)
    tl.store(bmax_ptr + 1, tl.max(x0, axis=0))


@triton.jit(do_not_specialize=["e_base", "b_base"])
def _scan_affine_blocks_kernel(
    rows_ptr,
    bmax_ptr,
    col_ptr,
    status_ptr,
    e_base,
    b_base,
    BLOCK: tl.constexpr,
    USE_I64: tl.constexpr,
):
    """Per-block prefix-max and canonicality check for blocks at ``e_base >= 1``."""
    pid = tl.program_id(0)
    if USE_I64:
        e0 = e_base.to(tl.int64) + pid.to(tl.int64) * BLOCK
    else:
        e0 = e_base + pid * BLOCK
    offs = tl.arange(0, BLOCK)
    e = e0 + offs
    x = tl.load(rows_ptr + e)
    c = tl.load(col_ptr + e)
    cp = tl.load(col_ptr + (e0 - 1) + offs)
    bad = ((x == 0) & (c <= cp)).to(tl.int32)
    if tl.sum(bad, axis=0) != 0:
        tl.store(status_ptr + 1, 1)
    p = tl.associative_scan(x, 0, _max_combine)
    tl.store(rows_ptr + e, p)
    tl.store(bmax_ptr + b_base + pid + 1, tl.max(x, axis=0))


@triton.jit(do_not_specialize=["b_idx", "e_start", "rem"])
def _scan_tiny_rem_kernel(
    rows_ptr,
    bmax_ptr,
    col_ptr,
    status_ptr,
    b_idx,
    e_start,
    rem,
    BLOCK: tl.constexpr,
    USE_I64: tl.constexpr,
):
    offs = tl.arange(0, BLOCK)
    keep = offs < rem
    if USE_I64:
        e = e_start.to(tl.int64) + tl.where(keep, offs, 0).to(tl.int64)
        es = e_start.to(tl.int64)
    else:
        e = e_start + tl.where(keep, offs, 0)
        es = e_start
    x_raw = tl.load(rows_ptr + e)
    x = tl.where(keep, x_raw, 0)
    c = tl.load(col_ptr + e)
    ep = tl.where(e > 0, e - 1, 0)
    cp = tl.load(col_ptr + ep)
    bad = (keep & (e > 0) & (x_raw == 0) & (c <= cp)).to(tl.int32)
    if tl.sum(bad, axis=0) != 0:
        tl.store(status_ptr + 1, 1)
    p = tl.associative_scan(x, 0, _max_combine)
    p0 = tl.load(rows_ptr + es)
    tl.store(rows_ptr + e, tl.where(keep, p, p0))
    tl.store(bmax_ptr + b_idx + 1, tl.max(x, axis=0))


@triton.jit(do_not_specialize=["nb"])
def _scan_bmax_shifted_kernel(bmax_ptr, nb, BLOCK: tl.constexpr):
    """Inclusive prefix-max of ``bmax[1 : nb + 1]`` leaving ``bmax[0] == 0``."""
    offs = tl.arange(0, BLOCK)
    keep = offs < nb
    safe = 1 + tl.where(keep, offs, 0)
    x = tl.where(keep, tl.load(bmax_ptr + safe), 0)
    p = tl.associative_scan(x, 0, _max_combine)
    p0 = tl.load(bmax_ptr + 1)
    tl.store(bmax_ptr + safe, tl.where(keep, p, p0))


@triton.jit(do_not_specialize=["nb"])
def _scan_bmax_chunk_kernel(bmax_ptr, cmax_ptr, nb, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * BLOCK
    offs = base + tl.arange(0, BLOCK)
    keep = offs < nb
    safe = 1 + tl.where(keep, offs, base)
    x = tl.where(keep, tl.load(bmax_ptr + safe), 0)
    p = tl.associative_scan(x, 0, _max_combine)
    p0 = tl.load(bmax_ptr + 1 + base)
    tl.store(bmax_ptr + safe, tl.where(keep, p, p0))
    tl.store(cmax_ptr + pid + 1, tl.max(x, axis=0))


@triton.jit(do_not_specialize=["nb"])
def _apply_bmax_carry_kernel(bmax_ptr, cmax_ptr, nb, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * BLOCK
    offs = base + tl.arange(0, BLOCK)
    keep = offs < nb
    safe = 1 + tl.where(keep, offs, base)
    v = tl.load(bmax_ptr + safe)
    carry = tl.load(cmax_ptr + pid)
    tl.store(bmax_ptr + safe, tl.maximum(v, carry))


@triton.jit(do_not_specialize=["K", "e_base", "b_base"])
def _scatter_affine_blocks_kernel(
    local_rows_ptr,
    bmax_ptr,
    col_ptr,
    val_ptr,
    dense_ptr,
    K,
    e_base,
    b_base,
    BLOCK: tl.constexpr,
    USE_I64: tl.constexpr,
):
    pid = tl.program_id(0)
    if USE_I64:
        e = e_base.to(tl.int64) + pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    else:
        e = e_base + pid * BLOCK + tl.arange(0, BLOCK)
    lr = tl.load(local_rows_ptr + e)
    carry = tl.load(bmax_ptr + b_base + pid)
    r = tl.maximum(lr, carry)
    if USE_I64:
        c = tl.load(col_ptr + e).to(tl.int64)
        dst = r.to(tl.int64) * K.to(tl.int64) + c
    else:
        c = tl.load(col_ptr + e).to(tl.int32)
        dst = r * K + c
    v = tl.load(val_ptr + e)
    tl.store(dense_ptr + dst, v)


@triton.jit(do_not_specialize=["K", "b_idx", "e_start", "rem"])
def _scatter_tiny_rem_kernel(
    local_rows_ptr,
    bmax_ptr,
    col_ptr,
    val_ptr,
    dense_ptr,
    K,
    b_idx,
    e_start,
    rem,
    BLOCK: tl.constexpr,
    USE_I64: tl.constexpr,
):
    offs = tl.arange(0, BLOCK)
    keep = offs < rem
    if USE_I64:
        e = e_start.to(tl.int64) + tl.where(keep, offs, 0).to(tl.int64)
    else:
        e = e_start + tl.where(keep, offs, 0)
    lr = tl.load(local_rows_ptr + e)
    carry = tl.load(bmax_ptr + b_idx)
    r = tl.maximum(lr, carry)
    if USE_I64:
        c = tl.load(col_ptr + e).to(tl.int64)
        dst = r.to(tl.int64) * K.to(tl.int64) + c
    else:
        c = tl.load(col_ptr + e).to(tl.int32)
        dst = r * K + c
    v = tl.load(val_ptr + e)
    tl.store(dense_ptr + dst, v)


@triton.jit
def _flag_noncanon_rows_kernel(crow_ptr, col_ptr, flags_ptr):
    r = tl.program_id(0)
    start = tl.load(crow_ptr + r).to(tl.int64)
    end = tl.load(crow_ptr + r + 1).to(tl.int64)
    bad = 0
    if end - start > 1:
        prev = tl.load(col_ptr + start).to(tl.int64)
        for e in range(start + 1, end):
            cur = tl.load(col_ptr + e).to(tl.int64)
            bad = bad | (cur <= prev).to(tl.int32)
            prev = cur
    tl.store(flags_ptr + r, bad)


@triton.jit(do_not_specialize=["n", "n_rows"])
def _scatter_dense_kernel(
    rows_ptr, cols_ptr, vals_ptr, dense_ptr, n_rows, n, BLOCK: tl.constexpr
):
    """Plain scatter of unique coordinates into a dense row-major buffer."""
    pid = tl.program_id(0)
    i = pid * BLOCK + tl.arange(0, BLOCK)
    m = i < n
    r = tl.load(rows_ptr + i, mask=m, other=0).to(tl.int64)
    c = tl.load(cols_ptr + i, mask=m, other=0).to(tl.int64)
    v = tl.load(vals_ptr + i, mask=m, other=0)
    nrows = n_rows.to(tl.int64)
    tl.store(dense_ptr + r * nrows + c, v, mask=m)


@triton.jit(do_not_specialize=["n"])
def _eq_kernel(lhs_ptr, rhs_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    i = pid * BLOCK + tl.arange(0, BLOCK)
    m = i < n
    a = tl.load(lhs_ptr + i, mask=m, other=-1)
    b = tl.load(rhs_ptr + i, mask=m, other=-2)
    tl.store(out_ptr + i, (a == b).to(tl.int32), mask=m)


# Duplicate runs up to this length are summed directly; longer runs fall back
# to the prefix-sum difference (the direct sum stays exact, the difference can
# lose precision once the running total dwarfs the run).
_DIRECT_RUN = 8


@triton.jit(do_not_specialize=["n"])
def _range_sum_kernel(
    vals_ptr,
    pref_ptr,
    lo_ptr,
    hi_ptr,
    out_ptr,
    n,
    KMAX: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    i = pid * BLOCK + tl.arange(0, BLOCK)
    m = i < n
    lo = tl.load(lo_ptr + i, mask=m, other=0).to(tl.int32)
    hi = tl.load(hi_ptr + i, mask=m, other=0).to(tl.int32)

    # Clamp addresses and apply the range guard via ``tl.where``.
    direct = tl.zeros((BLOCK,), dtype=tl.float32)
    for j in range(KMAX):
        inside = (j < hi - lo) & m
        direct += tl.load(
            vals_ptr + tl.where(inside, lo + j, 0), mask=m, other=0.0
        ) * tl.where(inside, 1.0, 0.0)

    total = tl.load(pref_ptr + tl.where(hi > 0, hi - 1, 0), mask=m, other=0.0)
    before = tl.load(pref_ptr + tl.where(lo > 0, lo - 1, 0), mask=m, other=0.0)
    diff = tl.where(lo > 0, total - before, total)

    value = tl.where(hi - lo <= KMAX, direct, diff)
    tl.store(out_ptr + i, value, mask=m)


# --------------------------------------------------------------------------
# Host wrappers
# --------------------------------------------------------------------------
def _launch(fn, grid, device, *args, **kwargs):
    with torch_device_fn.device(device):
        return fn[grid](*args, **kwargs)


def _grid(n):
    return (triton.cdiv(n, _INDEX_BLOCK),)


def iota(n, device, dtype=torch.int32):
    out = torch.empty(n, dtype=dtype, device=device)
    if n:
        _launch(_iota_kernel, _grid(n), device, out, n, BLOCK=_INDEX_BLOCK)
    return out


def bisect(keys, probes, right=False):
    """Binary search ``probes`` in the ascending int array ``keys``."""
    n_keys = int(keys.numel())
    n_probe = int(probes.numel())
    out = torch.zeros(n_probe, dtype=torch.int32, device=keys.device)
    if n_probe and n_keys:
        _launch(
            _bisect_kernel,
            _grid(n_probe),
            keys.device,
            keys,
            probes,
            out,
            n_keys,
            n_probe,
            STEPS=max(n_keys.bit_length(), 1),
            RIGHT=bool(right),
            BLOCK=_INDEX_BLOCK,
        )
    return out


def _two_level_scan(values, inclusive):
    n = int(values.numel())
    out = torch.empty_like(values)
    if n == 0:
        return out
    nb = triton.cdiv(n, _SCAN_BLOCK)
    block_sums = torch.empty(nb, dtype=values.dtype, device=values.device)
    block_offs = torch.empty(nb, dtype=values.dtype, device=values.device)
    _launch(
        _block_sum_kernel,
        (nb,),
        values.device,
        values,
        block_sums,
        n,
        BLOCK=_SCAN_BLOCK,
    )
    _launch(
        _scan_blocks_kernel,
        (1,),
        values.device,
        block_sums,
        block_offs,
        nb,
        NB=triton.next_power_of_2(nb),
    )
    _launch(
        _scan_inclusive_kernel if inclusive else _scan_exclusive_kernel,
        (nb,),
        values.device,
        values,
        out,
        block_offs,
        n,
        BLOCK=_SCAN_BLOCK,
    )
    return out


def exclusive_scan(values):
    """Exclusive prefix sum of an int32 tensor."""
    return _two_level_scan(values, inclusive=False)


def inclusive_scan(values):
    """Inclusive prefix sum (int32 or float32)."""
    return _two_level_scan(values, inclusive=True)


def gather(src, idx):
    """``src[idx]`` with an int index tensor."""
    n = int(idx.numel())
    out = torch.empty(n, dtype=src.dtype, device=src.device)
    if n:
        _launch(
            _gather_kernel, _grid(n), src.device, src, idx, out, n, BLOCK=_INDEX_BLOCK
        )
    return out


def mark_rows(rows, n_rows, flag=None):
    """Zero/one table of the rows touched by ``rows``."""
    if flag is None:
        flag = torch.zeros(n_rows, dtype=torch.int32, device=rows.device)
    n = int(rows.numel())
    if n:
        _launch(_mark_kernel, _grid(n), rows.device, rows, flag, n, BLOCK=_INDEX_BLOCK)
    return flag


def scale(values, factor):
    out = torch.empty_like(values)
    n = int(values.numel())
    if n:
        _launch(
            _scale_kernel,
            _grid(n),
            values.device,
            values,
            out,
            n,
            factor,
            BLOCK=_INDEX_BLOCK,
        )
    return out


def row_pointers_from_sorted(rows, n_rows):
    """CSR row pointers of an entry array already ordered by row."""
    probes = iota(n_rows + 1, rows.device)
    return bisect(rows, probes, right=False)


def csc_entry_columns(ptr, nnz):
    """Column index of every stored entry of a CSC arrow."""
    out = torch.empty(nnz, dtype=torch.int32, device=ptr.device)
    if nnz:
        n_keys = int(ptr.numel())
        probes = iota(nnz, ptr.device)
        _launch(
            _csc_column_kernel,
            _grid(nnz),
            ptr.device,
            ptr,
            probes,
            out,
            n_keys,
            nnz,
            STEPS=max(n_keys.bit_length(), 1),
            BLOCK=_INDEX_BLOCK,
        )
    return out


def dense_scatter(rows, cols, values, n_rows, n_cols):
    """Dense image of unique coordinates."""
    dense = torch.zeros((n_rows, n_cols), dtype=values.dtype, device=values.device)
    n = int(rows.numel())
    if n:
        _launch(
            _scatter_dense_kernel,
            _grid(n),
            values.device,
            rows,
            cols,
            values,
            dense,
            n_cols,
            n,
            BLOCK=_INDEX_BLOCK,
        )
    return dense


def _launch_nonfinite_check(x, status_view):
    """Set ``status_view[0] = 1`` if ``x`` holds any inf/nan."""
    n = int(x.numel())
    if n == 0:
        return
    device = x.device
    if x.is_contiguous():
        flat = x.reshape(-1)
        tile = _NF_LARGE_TILE if n >= _NF_LARGE_THRESHOLD else _NF_SMALL_TILE
        nf = n // tile
        rem = n - nf * tile
        nf_kw = dict(
            num_warps=8,
            buffer_size_limit=8192,
            unroll_num=16,
            isCloseMemoryAsync=False,
        )
        if nf > 0:
            _launch(
                _nf_sum_direct_kernel,
                (nf,),
                device,
                flat,
                status_view,
                n,
                TILE=tile,
                MASKED=False,
                **nf_kw,
            )
        if rem > 0:
            off = nf * tile
            nf2 = rem // _NF_SUB_TILE
            rem2 = rem - nf2 * _NF_SUB_TILE
            if nf2 > 0:
                _launch(
                    _nf_sum_direct_kernel,
                    (nf2,),
                    device,
                    flat[off:],
                    status_view,
                    rem,
                    TILE=_NF_SUB_TILE,
                    MASKED=False,
                    **nf_kw,
                )
            if rem2 > 0:
                t_blk = min(_NF_SUB_TILE, max(64, triton.next_power_of_2(rem2)))
                _launch(
                    _nf_sum_direct_kernel,
                    (1,),
                    device,
                    flat[off + nf2 * _NF_SUB_TILE :],
                    status_view,
                    rem2,
                    TILE=t_blk,
                    MASKED=True,
                )
    else:
        k, cols = x.shape
        blk = min(_NF_SUB_TILE, max(64, triton.next_power_of_2(cols)))
        _launch(
            _nf_sum_2d_direct_kernel,
            (k, triton.cdiv(cols, blk)),
            device,
            x,
            status_view,
            k,
            cols,
            x.stride(0),
            x.stride(1),
            BLOCK_N=blk,
        )


def _prefix_max_shifted_inplace(bmax, nb):
    """Inclusive prefix-max of ``bmax[1 : nb + 1]`` leaving ``bmax[0] == 0``."""
    if nb <= 1:
        return
    device = bmax.device
    if nb <= _BMAX_BLOCK:
        _launch(
            _scan_bmax_shifted_kernel,
            (1,),
            device,
            bmax,
            nb,
            BLOCK=max(64, triton.next_power_of_2(nb)),
        )
        return
    nc = triton.cdiv(nb, _BMAX_BLOCK)
    cmax = torch.zeros((nc + 1,), dtype=torch.int32, device=device)
    _launch(
        _scan_bmax_chunk_kernel,
        (nc,),
        device,
        bmax,
        cmax,
        nb,
        BLOCK=_BMAX_BLOCK,
    )
    _prefix_max_shifted_inplace(cmax, nc)
    _launch(
        _apply_bmax_carry_kernel,
        (nc,),
        device,
        bmax,
        cmax,
        nb,
        BLOCK=_BMAX_BLOCK,
    )


def csr_to_dense_and_status(crow, cols, values, other, n_rows, n_cols):
    """Materialise CSR entries into a dense image and populate ``[nonfinite, noncanon]``.

    Marks each non-empty row start in a zero-initialised buffer and derives
    per-entry row ids via a two-level prefix-max scan. Before overwriting the
    start marks, entry ``e >= 1`` is in the same row as ``e - 1`` iff its mark
    is zero, so canonicality (strictly increasing columns per row) is checked
    in the same pass. Both flags land in the returned 2-element device tensor
    without synchronising, so the caller can enqueue the dense matmul before
    reading them back.
    """
    device = values.device
    nnz = int(values.numel())
    use_i64 = (n_rows * n_cols >= (1 << 31)) or (nnz >= (1 << 31))
    block = _CSR_SMALL_BLOCK if nnz < _CSR_SMALL_NNZ else _CSR_LARGE_BLOCK
    sub = _CSR_SUB_BLOCK
    scatter_kw = dict(num_warps=8, isCloseMemoryAsync=False)

    if nnz > block:
        n_full = nnz // block
        rem = nnz - n_full * block
    else:
        n_full = 0
        rem = nnz

    if n_full > 0:
        n_sub = rem // sub
        rem2 = rem - n_sub * sub
        nb = n_full + n_sub + (1 if rem2 > 0 else 0)
    elif nnz > sub:
        n_sub = nnz // sub
        rem2 = nnz - n_sub * sub
        nb = n_sub + (1 if rem2 > 0 else 0)
    else:
        n_sub = 0
        rem2 = nnz
        nb = 1 if rem2 > 0 else 0

    buf = torch.zeros((nnz + 1 + nb + 3,), dtype=torch.int32, device=device)
    rows = buf[: nnz + 1]
    bmax_st = buf[nnz + 1 :]
    status_view = bmax_st[nb + 1 :]

    _launch_nonfinite_check(other, status_view)

    dense = torch.zeros((n_rows, n_cols), dtype=values.dtype, device=device)
    if nnz == 0:
        return dense, status_view

    m_blk = min(_CSR_LARGE_BLOCK, max(64, triton.next_power_of_2(n_rows)))
    _launch(
        _mark_row_starts_kernel,
        (triton.cdiv(n_rows, m_blk),),
        device,
        crow,
        rows,
        n_rows,
        nnz,
        BLOCK=m_blk,
    )

    if n_full > 0:
        _launch(
            _scan_b0_affine_kernel,
            (1,),
            device,
            rows,
            bmax_st,
            cols,
            status_view,
            BLOCK=block,
        )
        if n_full > 1:
            _launch(
                _scan_affine_blocks_kernel,
                (n_full - 1,),
                device,
                rows,
                bmax_st,
                cols,
                status_view,
                block,
                1,
                BLOCK=block,
                USE_I64=use_i64,
            )
        if n_sub > 0:
            _launch(
                _scan_affine_blocks_kernel,
                (n_sub,),
                device,
                rows,
                bmax_st,
                cols,
                status_view,
                n_full * block,
                n_full,
                BLOCK=sub,
                USE_I64=use_i64,
            )
        rem_start = n_full * block + n_sub * sub
        rem_bidx = n_full + n_sub
    elif n_sub > 0:
        _launch(
            _scan_b0_affine_kernel,
            (1,),
            device,
            rows,
            bmax_st,
            cols,
            status_view,
            BLOCK=sub,
        )
        if n_sub > 1:
            _launch(
                _scan_affine_blocks_kernel,
                (n_sub - 1,),
                device,
                rows,
                bmax_st,
                cols,
                status_view,
                sub,
                1,
                BLOCK=sub,
                USE_I64=use_i64,
            )
        rem_start = n_sub * sub
        rem_bidx = n_sub
    else:
        rem_start = 0
        rem_bidx = 0

    if rem2 > 0:
        _launch(
            _scan_tiny_rem_kernel,
            (1,),
            device,
            rows,
            bmax_st,
            cols,
            status_view,
            rem_bidx,
            rem_start,
            rem2,
            BLOCK=max(32, triton.next_power_of_2(rem2)),
            USE_I64=use_i64,
        )

    _prefix_max_shifted_inplace(bmax_st, nb)

    if n_full > 0:
        _launch(
            _scatter_affine_blocks_kernel,
            (n_full,),
            device,
            rows,
            bmax_st,
            cols,
            values,
            dense,
            n_cols,
            0,
            0,
            BLOCK=block,
            USE_I64=use_i64,
            **scatter_kw,
        )
        if n_sub > 0:
            _launch(
                _scatter_affine_blocks_kernel,
                (n_sub,),
                device,
                rows,
                bmax_st,
                cols,
                values,
                dense,
                n_cols,
                n_full * block,
                n_full,
                BLOCK=sub,
                USE_I64=use_i64,
                **scatter_kw,
            )
    elif n_sub > 0:
        _launch(
            _scatter_affine_blocks_kernel,
            (n_sub,),
            device,
            rows,
            bmax_st,
            cols,
            values,
            dense,
            n_cols,
            0,
            0,
            BLOCK=sub,
            USE_I64=use_i64,
            **scatter_kw,
        )
    if rem2 > 0:
        _launch(
            _scatter_tiny_rem_kernel,
            (1,),
            device,
            rows,
            bmax_st,
            cols,
            values,
            dense,
            n_cols,
            rem_bidx,
            rem_start,
            rem2,
            BLOCK=max(32, triton.next_power_of_2(rem2)),
            USE_I64=use_i64,
            **scatter_kw,
        )

    return dense, status_view


def flag_noncanonical_rows(crow, cols, n_rows):
    """Per-row flag array for rows whose stored columns are not strictly increasing."""
    flags = torch.zeros((n_rows,), dtype=torch.int32, device=crow.device)
    if n_rows > 0:
        _launch(_flag_noncanon_rows_kernel, (n_rows,), crow.device, crow, cols, flags)
    return flags


def equal_flags(lhs, rhs):
    out = torch.empty(lhs.numel(), dtype=torch.int32, device=lhs.device)
    n = int(lhs.numel())
    if n:
        _launch(_eq_kernel, _grid(n), lhs.device, lhs, rhs, out, n, BLOCK=_INDEX_BLOCK)
    return out


def _range_sums(values, inclusive, lo, hi):
    """Sum of ``values[lo:hi]`` per lane (direct, with a prefix fallback)."""
    n = int(lo.numel())
    out = torch.empty(n, dtype=values.dtype, device=values.device)
    if n:
        _launch(
            _range_sum_kernel,
            _grid(n),
            values.device,
            values,
            inclusive,
            lo,
            hi,
            out,
            n,
            KMAX=_DIRECT_RUN,
            BLOCK=_INDEX_BLOCK,
        )
    return out


def coalesce_triplets(rows, cols, values, n_cols):
    """Row-major unique triplets of a COO entry set; duplicates are summed."""
    from ..ops.sort import sort as _sort

    nnz = int(rows.numel())
    if nnz == 0:
        return rows, cols, values

    device = rows.device
    keys = torch.empty(nnz, dtype=torch.int64, device=device)
    _launch(
        _key_kernel,
        _grid(nnz),
        device,
        rows,
        cols,
        keys,
        nnz,
        n_cols,
        BLOCK=_INDEX_BLOCK,
    )
    sorted_keys, perm = _sort(keys)
    perm = perm.to(torch.int32)
    srows = gather(rows, perm)
    scols = gather(cols, perm)
    svals = gather(values, perm)

    lo = bisect(sorted_keys, sorted_keys, right=False)
    hi = bisect(sorted_keys, sorted_keys, right=True)
    heads = equal_flags(lo, iota(nnz, device))

    acc = inclusive_scan(svals.to(torch.float32))
    run_sum = _range_sums(svals.to(torch.float32), acc, lo, hi).to(values.dtype)
    pos = exclusive_scan(heads)

    urows = torch.empty(nnz + 1, dtype=rows.dtype, device=device)
    ucols = torch.empty(nnz + 1, dtype=cols.dtype, device=device)
    uvals = torch.empty(nnz + 1, dtype=values.dtype, device=device)
    for src, dst in ((srows, urows), (scols, ucols), (run_sum, uvals)):
        _launch(
            _compact_kernel,
            _grid(nnz),
            device,
            src,
            pos,
            heads,
            dst,
            nnz,
            nnz,
            BLOCK=_INDEX_BLOCK,
        )
    uniq = int(heads.sum().item())
    return urows[:uniq], ucols[:uniq], uvals[:uniq]
