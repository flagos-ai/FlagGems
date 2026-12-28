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
#
# Kunlunxin (XPU) override for aten::_to_sparse_semi_structured.
#
# The generic implementation (src/flag_gems/ops/to_sparse_semi_structured.py)
# does not compile on the XPU cluster pipeline:
#   * tl.split -> UNREACHABLE at TritonToTritonXPUPass.cpp:252
#     ("TODO[dyq]: Add triton::xpu::GlobalEncodingAttr Calculation Logic")
#   * tl.join  -> UNREACHABLE at TritonToTritonXPUPass.cpp:236
#   * compact (transposed) path: a 2D pointer load inside scf.for trips
#     TritonXPUCoreTiling ("'tt.addptr' op requires the same encoding for all
#     operands") and the 3-D tile reductions do not legalize.
#
# This override keeps the exact same host-side geometry/validation contract and
# the same bit-exact layout semantics as the generic op, but is written only
# with constructs that lower on this backend:
#   * payload/metadata bits are moved as raw integers (int16/int32 views) so no
#     bf16 ALU/bitcast is emitted (XPU promotes bf16 loads to f32 and then
#     rejects the 16-bit bitcast);
#   * fast path uses 2-D (BLOCK_R, PER_META) tiles with PER_META in {8, 16, 32}
#     (multiples of 8, where XPU 2-D axis-1 reductions are exact) and per-group
#     select trees instead of tl.split/tl.join; tl.max(axis=1) replaces
#     tl.min(axis=1) (2-D min axis=1 is miscompiled on XPU);
#   * no masked loads/stores (masked stores are not honoured on XPU): rows are
#     clamped to nrows-1, the metadata column is exact because ncols % PER_META
#     == 0, and the compact-path scatter writes inactive lanes to a one-element
#     scratch slot instead of masking the store.

import logging

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn

logger = logging.getLogger(__name__)

_BLOCK_R = 64
_GATHER_CHUNK = 64
_META_W = 64
_FLAG_BLOCK = 1024


@triton.jit
def _is_nz(Vb, DTYPE: tl.constexpr):
    """Nonzero test on the raw integer view (keeps -0.0 pruned for floats)."""
    if DTYPE == 0 or DTYPE == 1:
        return (Vb.to(tl.int32) & 0x7FFF) != 0
    elif DTYPE == 2:
        return (Vb & 0x7FFFFFFF) != 0
    else:
        return Vb != 0


@triton.jit
def _to_sss_kernel(
    dense_ptr,
    packed_ptr,
    meta_ptr,
    bad_ptr,
    nrows,
    ncols,
    meta_nrows,
    grid_k,
    stride0,
    stride1,
    BLOCK_R: tl.constexpr,
    PER_META: tl.constexpr,
    KSPARSE: tl.constexpr,
    GROUP: tl.constexpr,
    INTERWEAVE: tl.constexpr,
    META_I32: tl.constexpr,
    DTYPE: tl.constexpr,  # 0 fp16, 1 bf16, 2 fp32, 3 int8
):
    """Fast path: logical row-major input with a logically valid pattern."""
    NG: tl.constexpr = PER_META // KSPARSE
    pid_r = tl.program_id(0)
    pid_k = tl.program_id(1)

    # nrows % row_align == 0; clamp out-of-range rows so the stores stay in
    # bounds without a mask (duplicate lanes write identical values).
    rows = tl.minimum(pid_r * BLOCK_R + tl.arange(0, BLOCK_R), nrows - 1)
    cols = tl.arange(0, PER_META)
    col_off = pid_k * PER_META + cols  # always < ncols (ncols % PER_META == 0)

    Vb = tl.load(dense_ptr + rows[:, None] * stride0 + col_off[None, :] * stride1)
    if DTYPE == 0 or DTYPE == 1:
        Vbits = Vb.to(tl.int32)
        nz = (Vbits & 0x7FFF) != 0
    elif DTYPE == 2:
        Vbits = Vb
        nz = (Vbits & 0x7FFFFFFF) != 0
    else:
        Vbits = Vb.to(tl.int32)
        nz = Vbits != 0

    slot = cols % KSPARSE
    grp = cols // KSPARSE
    gidx = tl.arange(0, NG)

    word = tl.zeros((BLOCK_R,), dtype=tl.uint32)
    pe = tl.zeros((BLOCK_R, NG), dtype=tl.int32)
    po = tl.zeros((BLOCK_R, NG), dtype=tl.int32)
    bad = tl.zeros((BLOCK_R,), dtype=tl.int32)

    for g in tl.static_range(NG):
        nzg = nz & (grp == g)[None, :]
        cnt = tl.sum(nzg.to(tl.int32), axis=1)
        slotv = tl.where(nzg, (KSPARSE - slot)[None, :], 0)
        c0 = KSPARSE - tl.max(slotv, axis=1)
        slotv1 = tl.where(
            nzg & (slot[None, :] != c0[:, None]), (KSPARSE - slot)[None, :], 0
        )
        c1 = KSPARSE - tl.max(slotv1, axis=1)
        v0 = tl.sum(tl.where(nzg & (slot[None, :] == c0[:, None]), Vbits, 0), axis=1)
        if KSPARSE == 4:
            v1 = tl.sum(
                tl.where(nzg & (slot[None, :] == c1[:, None]), Vbits, 0), axis=1
            )
            q = c0 | (c1 << 2)
            pe = tl.where(gidx[None, :] == g, v0[:, None], pe)
            po = tl.where(gidx[None, :] == g, v1[:, None], po)
        else:
            # KSPARSE == 2 retains one of a pair; the reference duplicates the
            # slot pattern to the 4-slot form, so the node is 4 or 14.
            q = (2 * c0) | ((2 * c0 + 1) << 2)
            pe = tl.where(gidx[None, :] == g, v0[:, None], pe)
        word = word | (q.to(tl.uint32) << (4 * g))
        bad = bad | (cnt != (KSPARSE // 2)).to(tl.int32)

    # One per-program flag word (no shared-address atomic: XPU atomic chains
    # on a single address cost milliseconds per program).  A separate
    # reduction kernel folds the per-program words into the single flag.
    tl.store(
        bad_ptr + (pid_r * grid_k + pid_k) * BLOCK_R + tl.arange(0, BLOCK_R),
        bad,
    )

    # ---- packed payload (raw bit patterns via integer views) ----
    packed_cols = pid_k * (PER_META // 2) + gidx * (KSPARSE // 2)
    pbase = packed_ptr + rows[:, None] * (ncols // 2)
    if DTYPE == 0 or DTYPE == 1:
        tl.store(pbase + packed_cols[None, :], pe.to(tl.int16))
        if KSPARSE == 4:
            tl.store(pbase + (packed_cols + 1)[None, :], po.to(tl.int16))
    elif DTYPE == 2:
        tl.store(pbase + packed_cols[None, :], pe)
    else:
        tl.store(pbase + packed_cols[None, :], pe.to(tl.int8))
        if KSPARSE == 4:
            tl.store(pbase + (packed_cols + 1)[None, :], po.to(tl.int8))

    # ---- ColumnMajorInterleaved<2> metadata reorder ----
    kt = tl.zeros((BLOCK_R,), dtype=tl.int32) + pid_k
    dr0 = (rows // GROUP) * GROUP + (rows % 8) * INTERWEAVE + (rows % GROUP) // 8
    odd_r = (dr0 % 2) == 1
    odd_c = (kt % 2) == 1
    shift = tl.where(odd_r & (~odd_c), -1, tl.where((~odd_r) & odd_c, 1, 0))
    drow = dr0 + shift
    dcol = kt - shift
    flat = (dcol // 2) * (2 * meta_nrows) + drow * 2 + (dcol % 2)
    # Every supported shape has an even meta width, so `flat` is in range; the
    # clamp only protects an odd meta width (unsupported by the native layout)
    # from writing past the metadata buffer.
    flat = tl.minimum(flat, meta_nrows * (ncols // PER_META) - 1)
    if META_I32:
        tl.store(meta_ptr + flat, word.to(tl.int32, bitcast=True))
    else:
        tl.store(meta_ptr + flat, word.to(tl.uint16).to(tl.int16, bitcast=True))


@triton.jit
def _reduce_bad(bad_ptr, flag_ptr, n, BLOCK: tl.constexpr):
    """OR-fold the padded per-program bad words into a single flag word."""
    acc = 0
    for off in range(0, n, BLOCK):
        v = tl.load(bad_ptr + off + tl.arange(0, BLOCK))
        acc += tl.sum(v, axis=0)
    tl.store(flag_ptr, acc)


@triton.jit
def _row_counts(
    src, counts, ncols, stride0, stride1, DTYPE: tl.constexpr, CHUNK: tl.constexpr
):
    """Retained-element count of one logical row (1-D, clamp instead of mask)."""
    row = tl.program_id(0)
    tot = 0
    for c0 in range(0, ncols, CHUNK):
        cols = c0 + tl.arange(0, CHUNK)
        inr = cols < ncols
        cc = tl.minimum(cols, ncols - 1)
        vb = tl.load(src + row * stride0 + cc * stride1)
        nz = _is_nz(vb, DTYPE) & inr
        tot += tl.sum(nz.to(tl.int32), axis=0)
    tl.store(counts + row, tot)


@triton.jit
def _scan_counts(counts, base, BLK: tl.constexpr):
    """Exclusive prefix sum of the padded per-row counts."""
    offs = tl.arange(0, BLK)
    c = tl.load(counts + offs)
    incl = tl.cumsum(c, axis=0)
    tl.store(base + offs, incl - c)


@triton.jit
def _pack_logical(
    src,
    packed,
    base,
    ncols,
    stride0,
    stride1,
    scratch,
    DTYPE: tl.constexpr,
    CHUNK: tl.constexpr,
):
    """masked_select over the LOGICAL row-major order, using the scan bases.

    Inactive lanes are redirected to the one-element scratch slot because a
    masked scatter store is not honoured on XPU (it would write 0 to rank-1).
    """
    row = tl.program_id(0)
    run = tl.load(base + row)
    for c0 in range(0, ncols, CHUNK):
        cols = c0 + tl.arange(0, CHUNK)
        inr = cols < ncols
        cc = tl.minimum(cols, ncols - 1)
        vb = tl.load(src + row * stride0 + cc * stride1)
        nz = _is_nz(vb, DTYPE) & inr
        incl = tl.cumsum(nz.to(tl.int32), axis=0)
        rank = run + incl - 1
        tl.store(packed + tl.where(nz, rank, scratch), vb)
        run += tl.max(incl, axis=0)


@triton.jit
def _meta_compact(
    src,
    meta_ptr,
    bad_ptr,
    nrows,
    meta_nrows,
    meta_ncols,
    stride0,
    stride1,
    BLOCK_W: tl.constexpr,
    PER_META: tl.constexpr,
    KSPARSE: tl.constexpr,
    GROUP: tl.constexpr,
    INTERWEAVE: tl.constexpr,
    META_I32: tl.constexpr,
    DTYPE: tl.constexpr,
):
    """Compact-order metadata + group validity (dim0 is the innermost strided dim)."""
    NG: tl.constexpr = PER_META // KSPARSE
    total = meta_nrows * meta_ncols
    w = tl.minimum(tl.program_id(0) * BLOCK_W + tl.arange(0, BLOCK_W), total - 1)
    j = tl.arange(0, PER_META)
    t = w[:, None] * PER_META + j[None, :]
    row = t % nrows
    col = t // nrows
    vb = tl.load(src + row * stride0 + col * stride1)
    nz = _is_nz(vb, DTYPE)
    slot = j % KSPARSE
    grp = j // KSPARSE

    word = tl.zeros((BLOCK_W,), dtype=tl.uint32)
    bad = tl.zeros((BLOCK_W,), dtype=tl.int32)
    for g in tl.static_range(NG):
        nzg = nz & (grp == g)[None, :]
        cnt = tl.sum(nzg.to(tl.int32), axis=1)
        slotv = tl.where(nzg, (KSPARSE - slot)[None, :], 0)
        c0 = KSPARSE - tl.max(slotv, axis=1)
        slotv1 = tl.where(
            nzg & (slot[None, :] != c0[:, None]), (KSPARSE - slot)[None, :], 0
        )
        c1 = KSPARSE - tl.max(slotv1, axis=1)
        if KSPARSE == 4:
            q = c0 | (c1 << 2)
        else:
            q = (2 * c0) | ((2 * c0 + 1) << 2)
        word = word | (q.to(tl.uint32) << (4 * g))
        bad = bad | (cnt != (KSPARSE // 2)).to(tl.int32)

    tl.store(
        bad_ptr + tl.program_id(0) * BLOCK_W + tl.arange(0, BLOCK_W),
        bad,
    )

    m = w // meta_ncols
    k = w % meta_ncols
    dr0 = (m // GROUP) * GROUP + (m % 8) * INTERWEAVE + (m % GROUP) // 8
    odd_r = (dr0 % 2) == 1
    odd_c = (k % 2) == 1
    shift = tl.where(odd_r & (~odd_c), -1, tl.where((~odd_r) & odd_c, 1, 0))
    drow = dr0 + shift
    dcol = k - shift
    flat = (dcol // 2) * (2 * meta_nrows) + drow * 2 + (dcol % 2)
    flat = tl.minimum(flat, meta_nrows * meta_ncols - 1)
    if META_I32:
        tl.store(meta_ptr + flat, word.to(tl.int32, bitcast=True))
    else:
        tl.store(meta_ptr + flat, word.to(tl.uint16).to(tl.int16, bitcast=True))


def _bits_view(tensor, dt):
    """Raw integer view of the same storage (no copy, same element size)."""
    if dt == torch.float16 or dt == torch.bfloat16:
        return tensor.view(torch.int16)
    if dt == torch.float32:
        return tensor.view(torch.int32)
    return tensor


def _compact_order(strides):
    """True when the mask buffer iterates dim0 fastest (the `transposed` layout)."""
    return 0 < strides[0] < strides[1]


def to_sparse_semi_structured(dense):
    logger.debug("GEMS_KUNLUNXIN TO_SPARSE_SEMI_STRUCTURED")
    if not isinstance(dense, torch.Tensor):
        raise RuntimeError(
            "_to_sparse_semi_structured: dense argument must be a Tensor"
        )
    if dense.dim() != 2:
        raise RuntimeError(
            "_to_sparse_semi_structured: Expected dense argument to be 2D tensor, "
            "got {} dims".format(dense.dim())
        )

    dt = dense.dtype
    if dt == torch.int8:
        per_meta, ksparse = 32, 4
        meta_dtype = torch.int32
        row_align = 16
        group, interweave = 16, 2
        meta_i32, dcode = True, 3
    elif dt == torch.float16 or dt == torch.bfloat16:
        per_meta, ksparse = 16, 4
        meta_dtype = torch.int16
        row_align = 32
        group, interweave = 32, 4
        meta_i32 = False
        dcode = 0 if dt == torch.float16 else 1
    elif dt == torch.float32:
        per_meta, ksparse = 8, 2
        meta_dtype = torch.int16
        row_align = 32
        group, interweave = 32, 4
        meta_i32, dcode = False, 2
    else:
        raise RuntimeError(
            "_to_sparse_semi_structured: Invalid dense argument datatype "
            "{} encountered".format(dt)
        )

    nrows, ncols = dense.shape
    if nrows % row_align != 0:
        raise RuntimeError(
            "_to_sparse_semi_structured: Number of rows of dense matrix must be "
            "divisible by {}, but it is {}".format(row_align, nrows)
        )
    if ncols % per_meta != 0:
        raise RuntimeError(
            "_to_sparse_semi_structured: Number of columns of dense matrix must be "
            "divisible by {}, but it is {}".format(per_meta, ncols)
        )

    packed = torch.empty((nrows, ncols // 2), dtype=dt, device=dense.device)
    meta_ncols = ncols // per_meta
    meta = torch.empty((nrows, meta_ncols), dtype=meta_dtype, device=dense.device)
    if packed.numel() == 0 or meta.numel() == 0:
        return packed, meta

    strides = dense.stride()
    compact = _compact_order(strides)
    dbits = _bits_view(dense, dt)

    if compact:
        # The payload is a logical masked_select while the metadata follows the
        # compact order, so the two are produced by separate kernels.  Rows may
        # hold different retained counts, so the payload needs true flat ranks.
        numel = nrows * (ncols // 2)
        packed_buf = torch.empty(numel + 1, dtype=dt, device=dense.device)
        packed = packed_buf[:numel].view(nrows, ncols // 2)
        pbits = _bits_view(packed, dt)
        blk = triton.next_power_of_2(max(nrows, 2))
        counts = torch.zeros(blk, dtype=torch.int32, device=dense.device)
        base = torch.empty(blk, dtype=torch.int32, device=dense.device)
        n_bad = triton.cdiv(meta.numel(), _META_W) * _META_W
        pad = max(_FLAG_BLOCK, triton.next_power_of_2(n_bad))
        bad = torch.zeros(pad, dtype=torch.int32, device=dense.device)
        flag = torch.empty(1, dtype=torch.int32, device=dense.device)
        with torch_device_fn.device(dense.device):
            _row_counts[(nrows,)](
                dbits,
                counts,
                ncols,
                strides[0],
                strides[1],
                DTYPE=dcode,
                CHUNK=_GATHER_CHUNK,
            )
            _scan_counts[(1,)](counts, base, BLK=blk)
            _pack_logical[(nrows,)](
                dbits,
                pbits,
                base,
                ncols,
                strides[0],
                strides[1],
                numel,
                DTYPE=dcode,
                CHUNK=_GATHER_CHUNK,
            )
            _meta_compact[(n_bad // _META_W,)](
                dbits,
                meta,
                bad,
                nrows,
                nrows,
                meta_ncols,
                strides[0],
                strides[1],
                BLOCK_W=_META_W,
                PER_META=per_meta,
                KSPARSE=ksparse,
                GROUP=group,
                INTERWEAVE=interweave,
                META_I32=meta_i32,
                DTYPE=dcode,
            )
            _reduce_bad[(1,)](bad, flag, pad, BLOCK=_FLAG_BLOCK)
    else:
        pbits = _bits_view(packed, dt)
        grid_r = triton.cdiv(nrows, _BLOCK_R)
        n_bad = grid_r * meta_ncols * _BLOCK_R
        pad = max(_FLAG_BLOCK, triton.next_power_of_2(n_bad))
        bad = torch.zeros(pad, dtype=torch.int32, device=dense.device)
        flag = torch.empty(1, dtype=torch.int32, device=dense.device)
        with torch_device_fn.device(dense.device):
            _to_sss_kernel[(grid_r, meta_ncols)](
                dbits,
                pbits,
                meta,
                bad,
                nrows,
                ncols,
                nrows,
                meta_ncols,
                strides[0],
                strides[1],
                BLOCK_R=_BLOCK_R,
                PER_META=per_meta,
                KSPARSE=ksparse,
                GROUP=group,
                INTERWEAVE=interweave,
                META_I32=meta_i32,
                DTYPE=dcode,
            )
            _reduce_bad[(1,)](bad, flag, pad, BLOCK=_FLAG_BLOCK)

    if flag.item() != 0:
        raise RuntimeError(
            "_to_sparse_semi_structured: dense argument does not match "
            "{} sparsity pattern".format("1:2" if ksparse == 2 else "2:4")
        )
    return packed, meta
