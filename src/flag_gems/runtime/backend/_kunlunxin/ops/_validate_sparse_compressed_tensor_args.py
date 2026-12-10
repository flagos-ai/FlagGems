"""Structural validator for compressed sparse tensor arguments (CSR/CSC/BSR/BSC).

Mirrors ``aten::_validate_sparse_compressed_tensor_args``: the descriptor is
validated from host-side metadata, then the stored indices are checked on the
device by two fully vectorised passes:

* one tile of compressed segments per program validates the segment endpoints and
  counts the descending adjacent pairs that sit exactly on a segment start;
* one tile of stored entries per program validates every plain coordinate and
  counts all descending adjacent pairs.

Each descending pair belongs either to a segment interior (a violation) or to a
segment start (legal), so the two counts agree exactly when every segment is
sorted and distinct.  The reference op reports such violations from the device;
this backend cannot link ``tl.device_assert``, so the verdict is read back and
raised on the host with the reference error text.
"""

import logging
import operator

import torch
import triton
import triton.language as tl

_CSR = torch.sparse_csr
_CSC = torch.sparse_csc
_BSR = torch.sparse_bsr
_BSC = torch.sparse_bsc
_I32 = torch.int32
_I64 = torch.int64
_EMPTY = torch.empty
_INDEX = operator.index
_BAD_INDEX = (
    "invalid sparse compressed indices: bounds, endpoints, or sorted distinct entries"
)
_SEG_BLOCK = 1024
_ENTRY_BLOCK = 1024
_PACK = 16777216  # 2**24: a tile can never report more descents than lanes

# Scratch flag buffers and pinned staging buffers reused across calls: the
# validator runs once per descriptor and is dominated by launch plus
# device-to-host latency, so avoid one allocation per invocation. Every launch
# stores into each of its flag slots before the host reads them, so a reused
# buffer never carries a stale verdict.
_FLAG_BUFFERS = {}
_PINNED_STAGE = {}
_PINNED_OK = True

logger = logging.getLogger("flag_gems.ops._validate_sparse_compressed_tensor_args")


def _flag_buffer(n, device):
    key = (device, n)
    buf = _FLAG_BUFFERS.get(key)
    if buf is None:
        buf = _EMPTY(n, dtype=_I32, device=device)
        _FLAG_BUFFERS[key] = buf
    return buf


def _read_flags(flag):
    """Read the per-program verdicts back to the host.

    Staged through a reused pinned buffer on XPU: for a few bytes the D2H copy
    is latency-bound and a pinned destination avoids the extra staging a
    pageable read needs. Any failure falls back to the plain pageable read.
    """
    global _PINNED_OK
    if _PINNED_OK:
        key = (flag.device, flag.numel())
        dst = _PINNED_STAGE.get(key)
        try:
            if dst is None:
                dst = torch.empty(flag.numel(), dtype=_I32, pin_memory=True)
                _PINNED_STAGE[key] = dst
            dst.copy_(flag, non_blocking=True)
            torch.cuda.current_stream(flag.device).synchronize()
            return dst.tolist()
        except Exception:
            _PINNED_OK = False
    return flag.tolist()


@triton.jit
def _check_segments_kernel(
    comp,
    plain,
    flag,
    cdim,
    dim,
    nnz,
    nseg,
    BSHAPE: tl.constexpr,
    CSTRIDES: tl.constexpr,
    PSTRIDES: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Validate segment endpoints and count descents that sit on a segment start."""
    pid = tl.program_id(0)
    flat = pid * BLOCK + tl.arange(0, BLOCK)
    active = flat < nseg
    # Clamp the lanes past the last segment instead of masking the loads (a
    # masked load is not reliably predicated on this backend); the clamped lane
    # still addresses a real element and participates only through `active`.
    lane = tl.minimum(flat, nseg - 1)
    batch = lane // cdim
    row = lane - batch * cdim
    cb = tl.full((BLOCK,), 0, tl.int64)
    pb = tl.full((BLOCK,), 0, tl.int64)
    for d in tl.static_range(len(BSHAPE) - 1, -1, -1):
        coord = batch % BSHAPE[d]
        batch = batch // BSHAPE[d]
        cb += coord * CSTRIDES[d]
        pb += coord * PSTRIDES[d]
    nnz64 = tl.full((), 0, tl.int64) + nnz
    # Both index tensors are dense along their last dimension (checked on the
    # host before the launch), so the element step is one slot.
    lo = tl.load(comp + cb + row).to(tl.int64)
    hi = tl.load(comp + cb + (row + 1)).to(tl.int64)
    prev_start = tl.load(comp + cb + tl.maximum(row - 1, 0)).to(tl.int64)
    valid = (lo >= 0) & (hi >= lo) & (hi <= nnz64) & (hi - lo <= dim)
    valid = valid & ((row != 0) | (lo == 0))
    valid = valid & ((row != cdim - 1) | (hi == nnz64))
    bad = active & (valid == 0)
    # A segment start is a legal place for the plain coordinates to descend, but
    # only its first occurrence (empty segments repeat the previous start) may be
    # counted, and never the start at position 0 or one at/past the stored count.
    counted = active & (row > 0) & (lo > prev_start) & (lo > 0) & (lo < nnz64)
    safe = tl.where(counted, lo, 0)
    # Same reasoning as above: always address a real element and let `counted`
    # decide the contribution instead of relying on load predication.
    current = tl.load(plain + pb + safe).to(tl.int64)
    previous = tl.load(plain + pb + tl.maximum(safe - 1, 0)).to(tl.int64)
    descents = tl.sum(tl.where(counted & (previous >= current), 1, 0))
    tl.store(flag + pid, tl.max(bad.to(tl.int32), 0) * 16777216 + descents)


@triton.jit
def _check_entries_kernel(
    plain,
    flag,
    base,
    cdim,
    dim,
    nnz,
    nentry,
    BSHAPE: tl.constexpr,
    PSTRIDES: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Validate every plain coordinate and count all descending adjacent pairs."""
    pid = tl.program_id(0)
    flat = pid * BLOCK + tl.arange(0, BLOCK)
    active = flat < nentry
    # Clamp out-of-range lanes to the last stored entry instead of masking the
    # loads: this backend may transfer the addressed bytes even for a masked
    # lane, and in the final, partially-filled program the lanes past the end of
    # the buffer leaked values from neighbouring memory into the descent count
    # (e.g. 257 stored entries per row over a 256-row matrix). Every lane now
    # addresses a real element and `active` alone decides participation.
    safe = tl.minimum(flat, nentry - 1)
    batch = safe // nnz
    index = safe - batch * nnz
    pb = tl.full((BLOCK,), 0, tl.int64)
    for d in tl.static_range(len(BSHAPE) - 1, -1, -1):
        coord = batch % BSHAPE[d]
        batch = batch // BSHAPE[d]
        pb += coord * PSTRIDES[d]
    value = tl.load(plain + pb + index).to(tl.int64)
    previous = tl.load(plain + pb + tl.maximum(index - 1, 0)).to(tl.int64)
    bad = active & ((value < 0) | (value >= dim))
    ordered = active & (index > 0) & (cdim != 0)
    descents = tl.sum(tl.where(ordered & (previous >= value), 1, 0))
    # Negated so that summing the whole verdict vector is exactly zero for a
    # valid descriptor: entry descents must equal the descents counted at
    # segment starts, and the per-program violation bit sits far above any
    # possible count.
    tl.store(flag + base + pid, tl.max(bad.to(tl.int32), 0) * 16777216 - descents)


def _check_indices(is_crow, compressed_idx, plain_idx, cdim, dim, nnz):
    """Validate index content; raise the reference error on a violation."""
    cname, pname, dname = (
        ("crow_indices", "col_indices", "nrows")
        if is_crow
        else ("ccol_indices", "row_indices", "ncols")
    )
    if compressed_idx.shape[-1] != cdim + 1 or cdim < 0:
        raise RuntimeError(
            "%s have wrong shape: %s.shape[-1] = %d is not equal to %s + 1 = %d"
            % (cname, cname, compressed_idx.shape[-1], dname, cdim + 1)
        )
    if plain_idx.shape[-1] != nnz or nnz < 0:
        raise RuntimeError(
            "%s have wrong shape: %s.shape[-1] = %d is not equal to nnz = %d"
            % (pname, pname, plain_idx.shape[-1], nnz)
        )
    index_dtype = plain_idx.dtype
    if index_dtype != compressed_idx.dtype or (
        index_dtype is not _I32 and index_dtype is not _I64
    ):
        raise RuntimeError(
            "compressed and plain indices must have the same int32 or int64 dtype"
        )
    if compressed_idx.device != plain_idx.device:
        raise RuntimeError("compressed and plain indices must be on the same device")
    if compressed_idx.shape[:-1] != plain_idx.shape[:-1]:
        raise RuntimeError(
            "compressed and plain indices must have the same batch dimensions"
        )
    limit = 2147483647 if index_dtype is _I32 else 9223372036854775807
    for name, value in (
        ("plain dimension", dim),
        ("compressed dimension", cdim),
        ("nnz", nnz),
    ):
        if not -limit - 1 <= value <= limit:
            raise RuntimeError(
                "%d-bit integer overflow in %s = %d"
                % (32 if limit == 2147483647 else 64, name, value)
            )
    if cdim == 0 and nnz == 0:
        return
    bshape = compressed_idx.shape[:-1]
    count = 1
    for extent in bshape:
        count *= extent
    if not count:
        return
    cstrides = compressed_idx.stride()
    pstrides = plain_idx.stride()
    nseg = cdim * count
    nentry = nnz * count
    seg_programs = (nseg + _SEG_BLOCK - 1) // _SEG_BLOCK if nseg else 0
    entry_programs = (nentry + _ENTRY_BLOCK - 1) // _ENTRY_BLOCK if nentry else 0
    flag = _flag_buffer(seg_programs + entry_programs, plain_idx.device)
    if seg_programs:
        # An empty stored-entry array has no valid base pointer, so the
        # compressed index tensor is used as a harmless stand-in: the clamped
        # lanes then address its first element and `counted` is false throughout.
        _check_segments_kernel[(seg_programs,)](
            compressed_idx,
            plain_idx if nnz else compressed_idx,
            flag,
            cdim,
            dim,
            nnz,
            nseg,
            BSHAPE=bshape,
            CSTRIDES=cstrides[:-1],
            PSTRIDES=pstrides[:-1],
            BLOCK=_SEG_BLOCK,
            num_warps=2,
        )
    if entry_programs:
        _check_entries_kernel[(entry_programs,)](
            plain_idx,
            flag,
            seg_programs,
            cdim,
            dim,
            nnz,
            nentry,
            BSHAPE=bshape,
            PSTRIDES=pstrides[:-1],
            BLOCK=_ENTRY_BLOCK,
            num_warps=2,
        )
    verdict = _read_flags(flag)
    # Segment programs add their start descents, entry programs subtract all of
    # theirs, and every program adds a 2**24 violation bit that no count can
    # cancel, so one sum decides the descriptor.
    if sum(verdict):
        raise RuntimeError(_BAD_INDEX)


def run(compressed_indices, plain_indices, values, size, layout, check_pinning=None):
    """Validate a compressed sparse descriptor and return None."""
    if layout not in (_CSR, _CSC, _BSR, _BSC):
        raise RuntimeError(
            "layout must be SparseCsr, SparseCsc, SparseBsr or SparseBsc"
        )
    row_major = layout is _CSR or layout is _BSR
    blocked = layout is _BSR or layout is _BSC
    cname, pname = (
        ("crow_indices", "col_indices")
        if row_major
        else ("ccol_indices", "row_indices")
    )
    for tensor, name in (
        (plain_indices, pname),
        (compressed_indices, cname),
        (values, "values"),
    ):
        if not isinstance(tensor, torch.Tensor):
            raise TypeError("%s must be a Tensor" % name)
        if tensor.layout != torch.strided:
            raise RuntimeError("expected %s to be a strided tensor" % name)

    batch_ndim = compressed_indices.ndim - 1
    block_ndim = 2 if blocked else 0
    dense_ndim = values.ndim - batch_ndim - block_ndim - 1
    if batch_ndim < 0:
        raise RuntimeError("%s must have dimensionality >= 1" % cname)
    if compressed_indices.ndim != plain_indices.ndim:
        raise RuntimeError("%s and %s dimensionalities must be equal" % (cname, pname))
    if dense_ndim < 0:
        raise RuntimeError(
            "values must have dimensionality > sum of batch and block dimensionalities"
        )
    if plain_indices.numel() != 0 and plain_indices.stride(-1) != 1:
        raise RuntimeError("expected %s to be a contiguous tensor per batch" % pname)
    if compressed_indices.stride(-1) != 1:
        raise RuntimeError("expected %s to be a contiguous tensor per batch" % cname)

    size = tuple(_INDEX(extent) for extent in size)
    if len(size) != batch_ndim + 2 + dense_ndim:
        raise RuntimeError(
            "tensor dimensionality must be sum of batch, base, and dense dimensionalities"
        )
    batch_shape = size[:batch_ndim]
    if batch_ndim:
        if (
            compressed_indices.shape[:batch_ndim] != batch_shape
            or plain_indices.shape[:batch_ndim] != batch_shape
            or values.shape[:batch_ndim] != batch_shape
        ):
            raise RuntimeError(
                "all batch dimensions must be equal to tensor batch dimensions"
            )

    br = max(1, values.shape[batch_ndim + 1]) if blocked else 1
    bc = max(1, values.shape[batch_ndim + 2]) if blocked else 1
    rows = size[batch_ndim]
    cols = size[batch_ndim + 1]
    if rows < 0 or cols < 0 or rows % br or cols % bc:
        raise RuntimeError(
            "tensor shape must be nonnegative and divisible by the values blocksize"
        )
    if row_major:
        cdim = rows // br
        dim = cols // bc
    else:
        cdim = cols // bc
        dim = rows // br
    nnz = values.shape[batch_ndim]
    if compressed_indices.shape[-1] != cdim + 1:
        raise RuntimeError(
            "%s.shape[-1] must equal the compressed dimension + 1" % cname
        )
    if plain_indices.shape[-1] != nnz:
        raise RuntimeError("%s.shape[-1] must equal nnz as defined by values" % pname)

    index_dtype = compressed_indices.dtype
    if index_dtype != plain_indices.dtype or (
        index_dtype is not _I32 and index_dtype is not _I64
    ):
        raise RuntimeError("indices must have the same int32 or int64 dtype")
    device = compressed_indices.device
    if plain_indices.device != device or values.device != device:
        raise RuntimeError("device of indices must match device of values")

    if check_pinning is not False:
        pinned = compressed_indices.is_pinned()
        if pinned != plain_indices.is_pinned() or pinned != values.is_pinned():
            raise RuntimeError(
                "memory pinning of indices must match memory pinning of values"
            )
    if compressed_indices.is_meta:
        if nnz:
            raise RuntimeError("expected nnz to be 0 for sparse meta tensor")
        return None

    _check_indices(row_major, compressed_indices, plain_indices, cdim, dim, nnz)
    return None


# ---------------------------------------------------------------------------
# Kunlunxin backend entry point.  The Triton XPU backend lowers
# ``tl.device_assert`` to a no-op (see _kunlunxin/ops/assert_async.py), so the
# generic implementation cannot report invalid sparse indices on this backend.
# This entry keeps the shared dispatcher/logging contract and delegates the
# validation itself to the generated host-readback implementation above.
# ---------------------------------------------------------------------------
def _validate_sparse_compressed_tensor_args(
    compressed_indices, plain_indices, values, size, layout, check_pinning=None
):
    logger.debug("GEMS _VALIDATE_SPARSE_COMPRESSED_TENSOR_ARGS")
    return run(compressed_indices, plain_indices, values, size, layout, check_pinning)
