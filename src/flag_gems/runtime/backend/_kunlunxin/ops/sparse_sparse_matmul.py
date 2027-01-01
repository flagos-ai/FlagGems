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

"""Kunlunxin (XPU) SpGEMM override: sparse x sparse matrix multiplication.

Same contract as ``flag_gems.ops.sparse_sparse_matmul`` (COO inputs, coalesced
row-major COO output whose support set is the deterministic intersection
pattern with structural zeros preserved). The generic five-phase pipeline
cannot run correctly on this backend, so this override follows the atomic-free,
single-writer design the other production kernels use
(``_kunlunxin/ops/_unsafe_masked_index_put_accumulate.py``,
``_kunlunxin/ops/istft.py``, ``_kunlunxin/ops/cumsum.py``,
``_kunlunxin/ops/sparse_sampled_addmm.py``, ``_kunlunxin/ops/max_pool3d_backward.py``):

1. **`tl.atomic_add` loses updates under cross-program contention** (measured on
   this card: 2 programs adding 1 to the same address leave 1, not 2; all
   ``sem``/``scope`` variants). The generic accumulate/CSR-scatter therefore
   returns non-deterministic counts and values. This override uses **no atomics
   at all**: every output element has exactly one writer.
2. **Intra-kernel global-memory store -> cross-lane load is not coherent** (even
   after ``tl.debug_barrier()``), so a per-row dense-buffer load/add/store loop
   is not an option either. Instead the second operand is materialized **dense**
   once and each output row is produced by a pure **gather**: program ``i``
   reads B rows ``j`` for the stored entries ``(i, j)`` of A and writes only its
   own rows of the value/count buffers.
3. **Masked data-dependent scatter stores are not safely gated** (masked-off
   lanes can still write at their addresses), so the B dense fill and the final
   emit work unmasked at ``tl.where(mask, dst, scratch + lane)`` addresses with
   neutralized values -- the established production idiom.
4. **Carry chained across scans in one program corrupts long scans**, and
   ``tl.sum`` + ``tl.cumsum`` in one kernel mis-lower. The exclusive prefix sums
   (per-chunk output offsets) use the two-level grouped scan from
   ``_kunlunxin/ops/cumsum.py``: per-group ``tl.sum``, recurse on the group sums,
   then one single-shot 1D ``tl.cumsum`` + scalar prefix per group. Every scan is
   a 1D tile of ``_BLOCK`` lanes, the only scan shape lowered correctly here.
5. **int64 `<` comparisons mis-lower** on this backend, so the in-kernel binary
   searches cast the sorted int64 index arrays to int32 before comparing.
"""

import logging
import warnings

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)

_SPARSE_DTYPES = {
    torch.float16,
    torch.bfloat16,
    torch.float32,
    torch.float64,
}

# Widest 1D tile for every scan/count/gather kernel. 1024-lane single-shot 1D
# `tl.cumsum` is the scan shape this backend lowers correctly (see
# `_kunlunxin/ops/cumsum.py`), and it keeps every 2-tile offset in int32.
_BLOCK = 1024
_NUM_WARPS = 4
_BUFFER_LIMIT = 2048


@libentry()
@triton.jit(do_not_specialize=["nnz"])
def _sspm_fill_dense(
    brow_ptr,
    bcol_ptr,
    bval_ptr,
    bdense_ptr,
    bflag_ptr,
    nnz,
    NN,
    DENSE,
    BLOCK: tl.constexpr,
):
    """Materialize the stored entries of B into dense (K x NN) value/flag
    buffers. The (j, k) coordinates of a coalesced COO are unique, so every
    active lane writes a distinct address; invalid lanes go to the scratch tail
    (``DENSE + lane``) with a neutralized value instead of using a masked store.
    ``NN`` is the padded row stride of the dense buffers; values are up-cast to
    the accumulator dtype once here so the gather loop stays single-dtype."""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < nnz
    safe = tl.minimum(offs, nnz - 1)
    j = tl.load(brow_ptr + safe)
    k = tl.load(bcol_ptr + safe)
    v = tl.load(bval_ptr + safe)
    dst = j.to(tl.int64) * NN + k
    safe_dst = tl.where(m, dst, DENSE + offs)
    acc_t = bdense_ptr.dtype.element_ty
    tl.store(bdense_ptr + safe_dst, tl.where(m, v, 0).to(acc_t))
    tl.store(bflag_ptr + safe_dst, tl.where(m, 1, 0).to(tl.float32))


@libentry()
@triton.jit(do_not_specialize=["nnz"])
def _sspm_cast_values(src_ptr, dst_ptr, nnz, BLOCK: tl.constexpr):
    """Up-cast the A values once (fp16/bf16/fp32 -> accumulator dtype). Invalid
    lanes write 0 into the scratch tail so no masked store is needed."""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < nnz
    safe = tl.minimum(offs, nnz - 1)
    v = tl.load(src_ptr + safe)
    acc_t = dst_ptr.dtype.element_ty
    dst = tl.where(m, offs, nnz)
    tl.store(dst_ptr + dst, tl.where(m, v, 0).to(acc_t))


@libentry()
@triton.jit
def _sspm_row_bounds(arow_ptr, start_ptr, end_ptr, nnzA, STEPS):
    """lower_bound(arow, row) / lower_bound(arow, row + 1) via a scalar binary
    search. The coalesced COO stores row-major, so row ``row`` occupies
    [start, end) contiguously. int32 casts keep the compares off the int64
    compare path that mis-lowers here."""
    row = tl.program_id(0)
    lo0 = 0
    hi0 = nnzA
    lo1 = 0
    hi1 = nnzA
    # Runtime loop, not tl.static_range: a 32-step fully unrolled scalar
    # binary search hangs the XPU compiler.
    for _ in range(STEPS):
        mid0 = (lo0 + hi0) // 2
        v0 = tl.load(arow_ptr + tl.minimum(mid0, nnzA - 1)).to(tl.int32)
        go0 = v0 < row
        lo0 = tl.where(go0, mid0 + 1, lo0)
        hi0 = tl.where(go0, hi0, mid0)
        mid1 = (lo1 + hi1) // 2
        v1 = tl.load(arow_ptr + tl.minimum(mid1, nnzA - 1)).to(tl.int32)
        go1 = v1 < row + 1
        lo1 = tl.where(go1, mid1 + 1, lo1)
        hi1 = tl.where(go1, hi1, mid1)
    tl.store(start_ptr + row, lo0)
    tl.store(end_ptr + row, lo1)


@libentry()
@triton.jit
def _sspm_row_gather_vals(
    acol_ptr,
    aval_ptr,
    aptr_ptr,
    bdense_ptr,
    vdense_ptr,
    NN,
    BLOCK: tl.constexpr,
):
    """One program per output row ``i``: out_row = sum over the stored entries
    (i, j, a) of A of a * B[j, :] gathered from the dense materialization.
    Program ``i`` is the only writer of output row ``i`` -- no atomics, no
    cross-program or cross-lane read-after-write. One loop-carried vector only:
    this backend's vectorizer rejects two carried vectors in one loop."""
    i = tl.program_id(0)
    start = tl.load(aptr_ptr + i)
    end = tl.load(aptr_ptr + i + 1)
    acc_t = vdense_ptr.dtype.element_ty
    row_base = i.to(tl.int64) * NN
    for s in range(0, NN, BLOCK):
        offs = s + tl.arange(0, BLOCK)
        acc = tl.zeros([BLOCK], dtype=acc_t)
        for p in range(start, end):
            j = tl.load(acol_ptr + p)
            a = tl.load(aval_ptr + p)
            b = tl.load(bdense_ptr + j.to(tl.int64) * NN + offs)
            acc += a * b
        tl.store(vdense_ptr + row_base + offs, acc)


@libentry()
@triton.jit
def _sspm_row_gather_cnt(
    acol_ptr,
    aptr_ptr,
    bflag_ptr,
    cdense_ptr,
    NN,
    BLOCK: tl.constexpr,
):
    """Support counts of the same row product: every stored (i, j) whose B row
    stores column k contributes 1 to (i, k), so structural zeros are counted
    like aten does. Same single-writer gather shape as the value pass."""
    i = tl.program_id(0)
    start = tl.load(aptr_ptr + i)
    end = tl.load(aptr_ptr + i + 1)
    row_base = i.to(tl.int64) * NN
    for s in range(0, NN, BLOCK):
        offs = s + tl.arange(0, BLOCK)
        # fp32 flags/accumulator: the vectorizer accepts a single fp32
        # accumulator and fp32 loads here; int32/int8-carrying variants fail
        # TritonXPUVectorize / TritonXPUUnrollControl on this backend.
        # Counts are row lengths (<= K), exact in fp32 far below 2**24.
        cnt = tl.zeros([BLOCK], dtype=tl.float32)
        for p in range(start, end):
            j = tl.load(acol_ptr + p)
            bf = tl.load(bflag_ptr + j.to(tl.int64) * NN + offs)
            cnt += bf
        tl.store(cdense_ptr + row_base + offs, cnt)


@libentry()
@triton.jit
def _sspm_chunk_count(cdense, ccnt_ptr, BLOCK: tl.constexpr):
    """Number of touched columns in one dense chunk (tl.sum only, no scan)."""
    pid = tl.program_id(0)
    base = pid.to(tl.int64) * BLOCK
    offs = tl.arange(0, BLOCK)
    c = tl.load(cdense + base + offs)
    tl.store(ccnt_ptr + pid, tl.sum((c > 0).to(tl.int32), axis=0))


@libentry()
@triton.jit
def _sspm_group_sum(cnt_ptr, sums_ptr, BLOCK: tl.constexpr):
    """Sum of one contiguous, zero-padded group of counts (tl.sum only)."""
    g = tl.program_id(0)
    offs = g * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(cnt_ptr + offs)
    tl.store(sums_ptr + g, tl.sum(x, axis=0))


@libentry()
@triton.jit
def _sspm_group_scan_add(cnt_ptr, prefix_ptr, out_ptr, BLOCK: tl.constexpr):
    """Single-shot inclusive scan of one group plus the exclusive prefix of all
    groups before it: out[0] stays 0, out[1 + i] = prefix(group) + cumsum(x)[i].
    Pure 1D tile, unmasked by construction (counts are zero-padded)."""
    g = tl.program_id(0)
    offs = g * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(cnt_ptr + offs)
    base = tl.load(prefix_ptr + g)
    r = tl.cumsum(x, axis=0) + base
    tl.store(out_ptr + 1 + offs, r)


@libentry()
@triton.jit(do_not_specialize=["nnz"])
def _sspm_chunk_emit(
    cdense,
    vdense,
    prefix_ptr,
    orow_out,
    ocol_out,
    oval_out,
    nnz,
    C,
    BLOCK: tl.constexpr,
):
    """Emit one dense chunk's stored entries at their global row-major slots.

    ``prefix_ptr[pid]`` is the exclusive scan of the per-chunk counts over the
    flattened (row, chunk) order, so ``prefix + intra-chunk rank`` is exactly
    the row-major output position. The store is unmasked at a
    ``where(active, dst, nnz + lane)`` scratch address with neutralized values:
    masked scatter stores are not gated on this backend, and a data-dependent
    masked store corrupts the active lanes."""
    pid = tl.program_id(0)
    row = pid // C
    chunk = pid - row * C
    base = pid.to(tl.int64) * BLOCK
    offs = tl.arange(0, BLOCK)
    c = tl.load(cdense + base + offs)
    act = c > 0
    mi = act.to(tl.int32)
    rank = tl.cumsum(mi, axis=0) - mi
    pos = tl.load(prefix_ptr + pid)
    dst = pos + rank
    safe = tl.where(act, dst, nnz + offs)
    v = tl.load(vdense + base + offs)
    col = chunk * BLOCK + offs
    tl.store(orow_out + safe, row.to(tl.int64))
    tl.store(ocol_out + safe, tl.where(act, col, 0).to(tl.int64))
    tl.store(oval_out + safe, tl.where(act, v, 0).to(oval_out.dtype.element_ty))


def _scan_exclusive(cnt, n):
    """Exclusive prefix sum: out[0] = 0, out[k] = sum(cnt[:k]) for k in 1..n.

    Two-level grouped scan on zero-padded copies: per-group ``tl.sum``, recurse
    on the group sums, then one single-shot 1D ``tl.cumsum`` + scalar prefix per
    group. No runtime loop or carry wraps a scan, and every load/store is
    unmasked and in-bounds -- the only scan form this backend lowers exactly.
    """
    dev = cnt.device
    if n <= 0:
        return torch.zeros(1, dtype=torch.int32, device=dev)
    n_groups = (n + _BLOCK - 1) // _BLOCK
    words = torch.zeros(n_groups * _BLOCK, dtype=torch.int32, device=dev)
    words[:n] = cnt
    if n_groups == 1:
        out = torch.zeros(1 + _BLOCK, dtype=torch.int32, device=dev)
        _sspm_group_scan_add[(1,)](
            words,
            torch.zeros(1, dtype=torch.int32, device=dev),
            out,
            BLOCK=_BLOCK,
            num_warps=_NUM_WARPS,
            buffer_size_limit=_BUFFER_LIMIT,
        )
        return out[: n + 1]
    sums = torch.empty(n_groups, dtype=torch.int32, device=dev)
    _sspm_group_sum[(n_groups,)](
        words,
        sums,
        BLOCK=_BLOCK,
        num_warps=_NUM_WARPS,
        buffer_size_limit=_BUFFER_LIMIT,
    )
    prefixes = _scan_exclusive(sums, n_groups)
    out = torch.zeros(1 + n_groups * _BLOCK, dtype=torch.int32, device=dev)
    _sspm_group_scan_add[(n_groups,)](
        words,
        prefixes,
        out,
        BLOCK=_BLOCK,
        num_warps=_NUM_WARPS,
        buffer_size_limit=_BUFFER_LIMIT,
    )
    return out[: n + 1]


def sparse_sparse_matmul(self, other):
    logger.debug("GEMS_KUNLUNXIN SPARSE_SPARSE_MATMUL")

    if not self.is_sparse or not other.is_sparse:
        raise RuntimeError(
            "_sparse_sparse_matmul: expected sparse tensors for both operands"
        )
    if self.dim() != 2 or other.dim() != 2:
        raise RuntimeError(
            "_sparse_sparse_matmul: expected 2-D sparse tensors, got "
            f"{self.dim()}-D and {other.dim()}-D"
        )
    if self.dense_dim() != 0 or other.dense_dim() != 0:
        raise RuntimeError(
            "_sparse_sparse_matmul: expected scalar sparse values "
            "(no dense dimensions)"
        )
    if self.shape[1] != other.shape[0]:
        raise RuntimeError(
            f"mat1 and mat2 shapes cannot be multiplied "
            f"({self.shape[0]}x{self.shape[1]} and "
            f"{other.shape[0]}x{other.shape[1]})"
        )
    if self.dtype != other.dtype:
        raise RuntimeError(
            f"mat1 dtype {self.dtype} does not match mat2 dtype {other.dtype}"
        )
    if self.dtype not in _SPARSE_DTYPES:
        raise NotImplementedError(f'"sparse_matmul" not implemented for {self.dtype!s}')

    a = self.coalesce()
    b = other.coalesce()
    M, K = a.shape
    N = other.shape[1]
    dev = a.device
    dt = a.dtype
    nnzA = a._nnz()
    nnzB = b._nnz()

    a_idx = a._indices()
    b_idx = b._indices()
    arow = a_idx[0]
    acol = a_idx[1]
    aval = a._values()
    brow = b_idx[0]
    bcol = b_idx[1]
    bval = b._values()

    # The dense scratch is padded to whole _BLOCK columns so every count/emit
    # kernel can read it unmasked, in-bounds by construction.
    C = triton.cdiv(N, _BLOCK)
    NP = C * _BLOCK
    acc_dtype = torch.float64 if dt == torch.float64 else torch.float32

    with torch_device_fn.device(dev):
        cdense = torch.zeros(M * NP, dtype=torch.float32, device=dev)
        vdense = torch.zeros(M * NP, dtype=acc_dtype, device=dev)
        if nnzA > 0 and nnzB > 0:
            # ---- dense materialization of B (values + stored-entry flags) ----
            # Scratch tail after the dense matrix for the fill's invalid lanes.
            # Values are up-cast to the accumulator dtype here so the gather
            # loop below stays single-dtype (mixed-dtype loops mis-vectorize).
            bdense = torch.zeros(K * NP + _BLOCK, dtype=acc_dtype, device=dev)
            bflag = torch.zeros(K * NP + _BLOCK, dtype=torch.float32, device=dev)
            _sspm_fill_dense[(triton.cdiv(nnzB, _BLOCK),)](
                brow,
                bcol,
                bval,
                bdense,
                bflag,
                nnzB,
                NP,
                K * NP,
                BLOCK=_BLOCK,
                num_warps=_NUM_WARPS,
            )
            aval32 = torch.empty(nnzA + 1, dtype=acc_dtype, device=dev)
            _sspm_cast_values[(triton.cdiv(nnzA, _BLOCK),)](
                aval, aval32, nnzA, BLOCK=_BLOCK, num_warps=_NUM_WARPS
            )

            # ---- A row boundaries (coalesced COO is row-major contiguous) ----
            astart = torch.empty(M, dtype=torch.int32, device=dev)
            aend = torch.empty(M, dtype=torch.int32, device=dev)
            # 32 steps cover any int32 nnz, so the kernel has a single compiled
            # variant regardless of the input size.
            _sspm_row_bounds[(M,)](arow, astart, aend, nnzA, STEPS=32, num_warps=1)
            aptr = torch.empty(M + 1, dtype=torch.int32, device=dev)
            aptr[:M] = astart
            aptr[M] = nnzA

            # ---- per-output-row gather: values and support counts ----
            _sspm_row_gather_vals[(M,)](
                acol,
                aval32,
                aptr,
                bdense,
                vdense,
                NP,
                BLOCK=_BLOCK,
                num_warps=_NUM_WARPS,
            )
            _sspm_row_gather_cnt[(M,)](
                acol,
                aptr,
                bflag,
                cdense,
                NP,
                BLOCK=_BLOCK,
                num_warps=_NUM_WARPS,
            )

        # ---- exact per-chunk counts, then the global row-major offsets ----
        MC = M * C
        if MC > 0:
            ccnt = torch.empty(MC, dtype=torch.int32, device=dev)
            _sspm_chunk_count[(MC,)](cdense, ccnt, BLOCK=_BLOCK, num_warps=_NUM_WARPS)
            cprefix = _scan_exclusive(ccnt, MC)
        else:
            cprefix = torch.zeros(1, dtype=torch.int32, device=dev)

        nnz = int(cprefix[MC].item()) if MC > 0 else 0
        # One scratch lane per BLOCK lane so the emit stores can always write
        # unmasked into an in-bounds scratch region.
        orows = torch.empty(nnz + _BLOCK, dtype=torch.int64, device=dev)
        ocols = torch.empty(nnz + _BLOCK, dtype=torch.int64, device=dev)
        ovals = torch.empty(nnz + _BLOCK, dtype=dt, device=dev)
        if nnz > 0:
            _sspm_chunk_emit[(MC,)](
                cdense,
                vdense,
                cprefix,
                orows,
                ocols,
                ovals,
                nnz,
                C,
                BLOCK=_BLOCK,
                num_warps=_NUM_WARPS,
            )

        indices = torch.empty((2, nnz), dtype=torch.int64, device=dev)
        if nnz > 0:
            indices[0] = orows[:nnz]
            indices[1] = ocols[:nnz]
        # Construction of the COO metadata container only: the indices and
        # values are already produced by the Triton kernels above (same
        # construction-only use as sspaddmm.py / copy_sparse_to_sparse_.py).
        out = torch.sparse_coo_tensor(  # allow-torch-compute: construction only
            indices, ovals[:nnz], (M, N), device=dev
        )
        # The emit kernel writes each (row, col) exactly once in ascending
        # row-major order, so the returned COO is genuinely coalesced.
        out._coalesced_(True)
    return out


def _sparse_sparse_matmul_out(self, other, *, out):
    logger.debug("GEMS_KUNLUNXIN _SPARSE_SPARSE_MATMUL.OUT")
    result = sparse_sparse_matmul(self, other)
    if out.layout != torch.sparse_coo:
        raise RuntimeError(
            f"Expected out tensor to have sparse COO layout, but got " f"{out.layout}"
        )
    if out.dtype != result.dtype:
        raise RuntimeError(
            f"Expected out tensor to have dtype {result.dtype}, but got " f"{out.dtype}"
        )
    if out.shape != result.shape:
        raise RuntimeError(
            f"Expected out tensor to have shape {tuple(result.shape)}, but "
            f"got {tuple(out.shape)}"
        )
    return out.copy_(result)


def _sparse_sparse_matmul(self, other):
    warnings.warn(
        "_sparse_sparse_matmul is deprecated "
        "and will be removed in a future release; "
        "use sparse_sparse_matmul instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return sparse_sparse_matmul(self, other)
