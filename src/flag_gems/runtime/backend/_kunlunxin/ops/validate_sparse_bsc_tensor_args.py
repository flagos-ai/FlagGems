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
# KernelGen candidate integrated unchanged (p80 screening, original sha256
# b72818994964b59e38cf3d1d3fffa74579d6f7a161b68172e7bf53effe4da754); the
# trailing wrapper only restores the master logging/API name for the backend.

"""FlagGems implementation of ``aten::_validate_sparse_bsc_tensor_args``.

The operator is a pure descriptor validator: it returns ``None`` and raises
``RuntimeError`` when the BSC metadata or the encoded index contents are not a
legal batched block-compressed-sparse-column descriptor.  Metadata predicates
(rank, dtype, device, extents, stride-1 per batch, block divisibility) are host
checks; the content predicates (``ccol_indices`` endpoints/monotonicity, plain
index bounds and strict ordering inside every block column) run in one Triton
kernel that writes a small per-program flag buffer, folded on the host into a
single exception decision.
"""

import itertools
import logging
import warnings

import torch
import triton
import triton.language as tl

_INT32_MAX = 2147483647

_DTYPE_NAMES = {
    torch.bool: "Bool",
    torch.int8: "Char",
    torch.uint8: "Byte",
    torch.int16: "Short",
    torch.int32: "Int",
    torch.int64: "Long",
    torch.float16: "Half",
    torch.bfloat16: "BFloat16",
    torch.float32: "Float",
    torch.float64: "Double",
    torch.complex64: "ComplexFloat",
    torch.complex128: "ComplexDouble",
}

_BIT_STRUCT = 1
_BIT_CONTENT = 2
_BIT_GENERAL = 4


def _dname(dtype):
    return _DTYPE_NAMES.get(dtype, str(dtype).replace("torch.", ""))


def _bsc_content_tile_body(
    c_ptr,
    r_ptr,
    flag_ptr,
    ncb,
    nnz,
    plain_blocks,
    seg_count,
    TS: tl.constexpr,
    K: tl.constexpr,
):
    """Single-pass content check over up to ``TS`` block columns per program.

    One lane per block column; the ``K`` slot positions inside a column are
    unrolled at compile time, so the kernel is straight-line code: no runtime
    loop, no masked control flow and only 1-D axis-0 reductions, all of which
    this backend can legalize. A column longer than ``K`` reports bit 4 and is
    re-checked by the general kernel, which keeps this path exact for every
    descriptor.

    This backend transfers the addressed bytes even for a masked load, so a lane
    that must not participate is redirected to element 0 of the buffer rather
    than merely masked off. The caller only uses this kernel when the descriptor
    really has block columns and plain indices.
    """
    pid = tl.program_id(0)
    ncb_safe = tl.maximum(ncb, 1)
    seg = pid * TS + tl.arange(0, TS)
    active = seg < seg_count
    b = seg // ncb_safe
    col = seg - b * ncb_safe
    cbase = b.to(tl.int64) * (ncb + 1)
    ci = tl.where(active, cbase + col, 0)
    ci_next = tl.where(active, cbase + col + 1, 0)
    start = tl.load(c_ptr + ci, mask=active, other=0).to(tl.int64)
    end = tl.load(c_ptr + ci_next, mask=active, other=0).to(tl.int64)
    bad = (start < 0) | (start > end) | (end > nnz)
    bad = bad | ((col == 0) & (start != 0)) | ((col == ncb - 1) & (end != nnz))

    # Clamp before use: corrupt pairs must not address outside the payload.
    s0 = tl.maximum(start, 0)
    s1 = tl.minimum(tl.maximum(end, 0), nnz)
    seglen = tl.maximum(s1 - s0, 0)
    rbase = b.to(tl.int64) * nnz
    acc = tl.zeros([TS], tl.int32)
    for slot in tl.static_range(0, K):
        inside = active & (slot < seglen)
        cur = tl.load(
            r_ptr + tl.where(inside, rbase + s0 + slot, 0), mask=inside, other=0
        ).to(tl.int64)
        viol = inside & ((cur < 0) | (cur >= plain_blocks))
        if slot > 0:
            prev = tl.load(
                r_ptr + tl.where(inside, rbase + s0 + (slot - 1), 0),
                mask=inside,
                other=0,
            ).to(tl.int64)
            viol = viol | (inside & (prev >= cur))
        acc = acc | tl.where(viol, 1, 0)

    n_struct = tl.sum(tl.where(active & bad, 1, 0), 0)
    n_content = tl.sum(acc, 0)
    too_long = tl.max(tl.where(active, seglen, 0), 0) > K
    bits = tl.where(n_struct > 0, 1, 0) | tl.where(n_content > 0, 2, 0)
    bits = bits | tl.where(too_long, 4, 0)
    tl.store(flag_ptr + pid, bits)


# The scalar arguments are declared non-specialising so one compiled kernel stays
# valid for every extent value, which is what makes the cached handle below safe.
try:
    _bsc_content_tile = triton.jit(
        do_not_specialize=["ncb", "nnz", "plain_blocks", "seg_count"]
    )(_bsc_content_tile_body)
    _TILE_NO_SPEC = True
except TypeError:  # Triton without do_not_specialize: never cache a handle
    _bsc_content_tile = triton.jit(_bsc_content_tile_body)
    _TILE_NO_SPEC = False

_TILE_HANDLES = {}
_FLAG_BUFFERS = {}
_PINNED_STAGE = {}
_PINNED_OK = True


def _read_flags(flag, n):
    """Read back the per-program violation bits.

    Staged through a reused pinned host buffer: the device-to-host copy of a few
    bytes is latency-bound, and a pinned destination avoids the extra staging a
    pageable destination needs. Any failure falls back to the plain pageable
    read for the rest of the session.
    """
    global _PINNED_OK
    if _PINNED_OK:
        key = (flag.device, n)
        dst = _PINNED_STAGE.get(key)
        try:
            if dst is None:
                dst = torch.empty(n, dtype=torch.int32, pin_memory=True)
                _PINNED_STAGE[key] = dst
            dst.copy_(flag, non_blocking=True)
            torch.cuda.current_stream(flag.device).synchronize()
            return dst.tolist()
        except Exception:
            _PINNED_OK = False
    return flag.tolist()


def _flag_buffer(nprog, dev):
    """Small device buffer for the per-program violation bits.

    Reused across calls: every launch stores one value into each of its
    ``nprog`` slots before the host reads them, so a buffer never carries a
    stale verdict from an earlier call. Keeping it avoids one allocation on
    every invocation.
    """
    key = (dev, nprog)
    buf = _FLAG_BUFFERS.get(key)
    if buf is None:
        buf = torch.empty(nprog, dtype=torch.int32, device=dev)
        _FLAG_BUFFERS[key] = buf
    return buf


def _launch_tile(ccol, row, flag, ncb, nnz, plain_blocks, seg_count, ts, slots, nprog):
    """Launch the lane-parallel kernel for this call.

    The compiled handle is reused when every buffer is 16-byte aligned, which is
    the only pointer property this backend specialises on (a freshly allocated
    flag buffer always is; user index tensors may be offset views). Reuse is
    keyed on the index dtype and the two constexpr tile parameters, and every
    scalar argument is non-specialising, so a cached handle cannot mismatch the
    values it is launched with. Any failure falls back to the ordinary JIT
    launch for the rest of the session.
    """
    if _TILE_NO_SPEC and not (
        ccol.data_ptr() & 15 or row.data_ptr() & 15 or flag.data_ptr() & 15
    ):
        key = (ccol.dtype, ts, slots)
        handle = _TILE_HANDLES.get(key)
        if handle is None:
            try:
                handle = _bsc_content_tile.warmup(
                    ccol,
                    row,
                    flag,
                    ncb,
                    nnz,
                    plain_blocks,
                    seg_count,
                    grid=(1, 1, 1),
                    TS=ts,
                    K=slots,
                    num_warps=8,
                )
            except Exception:
                handle = False
            _TILE_HANDLES[key] = handle
        if handle:
            try:
                handle[(nprog, 1, 1)](
                    ccol, row, flag, ncb, nnz, plain_blocks, seg_count
                )
                return
            except Exception:
                _TILE_HANDLES[key] = False
    _bsc_content_tile[(nprog,)](
        ccol,
        row,
        flag,
        ncb,
        nnz,
        plain_blocks,
        seg_count,
        TS=ts,
        K=slots,
        num_warps=8,
    )


@triton.jit
def _bsc_content_loop(
    c_ptr,
    r_ptr,
    flag_ptr,
    ncb,
    nnz,
    plain_blocks,
    seg_count,
    BLOCK: tl.constexpr,
):
    """General content check: per-column scan for arbitrary column lengths.

    Also the safe route for degenerate descriptors: with no block column or no
    plain index the loop body does not execute at all, so no load is issued (an
    empty ``row_indices`` has a null data pointer). Used additionally when some
    block column holds more plain indices than the fast path's slot count.
    Violation bits are accumulated in a BLOCK-lane vector and reduced exactly
    once after both loops: this backend cannot legalize a reduction inside a
    loop, and it aborts on a ``while`` loop that carries a mask.
    """
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    acc = tl.zeros([BLOCK], tl.int32)
    n_iters = (seg_count - pid + nprog - 1) // nprog
    for k in range(0, n_iters):
        s = pid + k * nprog
        b = s // ncb
        j = s - b * ncb
        cbase = b.to(tl.int64) * (ncb + 1)
        start = tl.load(c_ptr + cbase + j).to(tl.int64)
        end = tl.load(c_ptr + cbase + j + 1).to(tl.int64)
        bad = (start < 0) | (start > end) | (end > nnz)
        bad = bad | ((j == 0) & (start != 0)) | ((j == ncb - 1) & (end != nnz))
        acc = acc | tl.where(bad, 1, 0)
        # Clamp before use: a corrupt pair must not produce an unbounded scan.
        s0 = tl.maximum(start, 0)
        s1 = tl.minimum(tl.maximum(end, 0), nnz)
        rbase = b.to(tl.int64) * nnz
        n_inner = (s1 - s0 + (BLOCK - 1)) // BLOCK
        for kk in range(0, n_inner):
            t = s0 + kk * BLOCK
            offs = t + tl.arange(0, BLOCK)
            m = offs < s1
            cur = tl.load(r_ptr + rbase + offs, mask=m, other=0).to(tl.int64)
            pm = m & (offs > s0)
            prev = tl.load(r_ptr + rbase + offs - 1, mask=pm, other=0).to(tl.int64)
            viol = (m & ((cur < 0) | (cur >= plain_blocks))) | (pm & (prev >= cur))
            acc = acc | tl.where(viol, 2, 0)
    n_struct = tl.sum(tl.where((acc & 1) != 0, 1, 0), 0)
    n_content = tl.sum(tl.where((acc & 2) != 0, 1, 0), 0)
    bits = tl.where(n_struct > 0, 1, 0) | tl.where(n_content > 0, 2, 0)
    tl.store(flag_ptr + pid, bits)


@triton.jit
def _bsc_plain_bounds(
    r_ptr,
    flag_ptr,
    nnz,
    plain_blocks,
    BSHAPE: tl.constexpr,
    PSTRIDES: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Plain-coordinate bounds check used when the compressed axis is empty.

    With no block column there are no compressed endpoints or per-segment
    runs to verify, but ATen still rejects every stored plain coordinate that
    falls outside ``[0, plain_blocks)``. One program handles one batch element,
    mirroring the grid shape of the generic validator for this case.
    """
    pid = tl.program_id(0)
    base = tl.full((), 0, tl.int64)
    rem = pid.to(tl.int64)
    for d in tl.static_range(len(BSHAPE) - 1, -1, -1):
        coord = rem % BSHAPE[d]
        rem = rem // BSHAPE[d]
        base += coord * PSTRIDES[d]
    acc = tl.zeros([BLOCK], tl.int32)
    n_iters = (nnz + BLOCK - 1) // BLOCK
    for k in range(0, n_iters):
        offs = k * BLOCK + tl.arange(0, BLOCK)
        m = offs < nnz
        # This backend may transfer the addressed bytes even for a masked lane,
        # so an inactive lane is redirected to element 0 instead of only masked.
        val = tl.load(r_ptr + tl.where(m, base + offs, 0), mask=m, other=0).to(tl.int64)
        acc = acc | tl.where(m & ((val < 0) | (val >= plain_blocks)), 1, 0)
    n_bad = tl.sum(acc, 0)
    tl.store(flag_ptr + pid, tl.where(n_bad > 0, 2, 0))


def _raise_struct():
    raise RuntimeError(
        "invalid sparse compressed indices: `ccol_indices[..., 0] == 0`, "
        "`ccol_indices[..., -1] == nnz` and ccol_indices non-decreasing "
        "must be satisfied."
    )


def _raise_content():
    raise RuntimeError(
        "invalid sparse compressed indices: `0 <= row_indices < nrows` and "
        "`row_indices[..., ccol_indices[..., i - 1]:ccol_indices[..., i]] for "
        "all i = 1, ..., ncols are sorted and distinct along the last "
        "dimension values` must be satisfied."
    )


def _pick_block(avg_len):
    if avg_len <= 4:
        return 4
    if avg_len <= 8:
        return 8
    if avg_len <= 16:
        return 16
    if avg_len <= 64:
        return 64
    return 128


def run(ccol_indices, row_indices, values, size, check_pinning=None):
    if not (
        isinstance(ccol_indices, torch.Tensor)
        and isinstance(row_indices, torch.Tensor)
        and isinstance(values, torch.Tensor)
    ):
        raise TypeError(
            "_validate_sparse_bsc_tensor_args() expects Tensor arguments for "
            "ccol_indices, row_indices and values"
        )

    # --- index rank / dtype / device (native check order) --------------------
    c_dim = ccol_indices.dim()
    if c_dim < 1:
        raise RuntimeError(
            "ccol_indices must have dimensionality >= 1 but got %d" % c_dim
        )
    r_dim = row_indices.dim()
    if c_dim != r_dim:
        raise RuntimeError(
            "ccol_indices and row_indices dimensionalities must be equal but "
            "got %d and %d, respectively" % (c_dim, r_dim)
        )
    cdtype = ccol_indices.dtype
    rdtype = row_indices.dtype
    if cdtype != rdtype:
        raise RuntimeError(
            "ccol_indices and row_indices must have the same dtype, bot got "
            "%s and %s, respectively" % (_dname(cdtype), _dname(rdtype))
        )
    if cdtype is not torch.int64 and cdtype is not torch.int32:
        raise RuntimeError(
            "ccol_indices and row_indices dtype must be Int or Long, but got %s"
            % _dname(cdtype)
        )
    dev = ccol_indices.device
    rdev = row_indices.device
    if dev != rdev:
        raise RuntimeError(
            "device of ccol_indices (=%s) must match device of row_indices (=%s)"
            % (dev, rdev)
        )
    vdev = values.device
    if dev != vdev:
        raise RuntimeError(
            "device of ccol_indices (=%s) must match device of values (=%s)"
            % (dev, vdev)
        )

    # --- rank arithmetic ----------------------------------------------------
    batch_dim = c_dim - 1
    v_dim = values.dim()
    if v_dim <= batch_dim + 2:
        raise RuntimeError(
            "values must have dimensionality > sum of batch and block "
            "dimensionalities (=%d + 2) but got %d" % (batch_dim, v_dim)
        )
    dense_dim = v_dim - batch_dim - 3
    size_len = len(size)
    if size_len != batch_dim + 2 + dense_dim:
        raise RuntimeError(
            "tensor dimensionality must be sum of batch, base, and dense "
            "dimensionalities (=%d + 2 + %d) but got %d"
            % (batch_dim, dense_dim, size_len)
        )

    cshape = ccol_indices.shape
    rshape = row_indices.shape
    vshape = values.shape
    if batch_dim:
        cbat = cshape[:batch_dim]
        rbat = rshape[:batch_dim]
        vbat = vshape[:batch_dim]
        sbat = tuple(size[:batch_dim])
        if not (cbat == rbat and cbat == vbat and cbat == sbat):
            raise RuntimeError(
                "all batch dimensions of ccol_indices (=%s), row_indices (=%s), "
                "and values (=%s) must be equal to tensor batch dimensions (=%s)"
                % (list(cbat), list(rbat), list(vbat), list(sbat))
            )

    # --- logical extents and block shape ------------------------------------
    nrows = size[size_len - 2 - dense_dim]
    ncols = size[size_len - 1 - dense_dim]
    if type(nrows) is not int:
        nrows = int(nrows)
    if type(ncols) is not int:
        ncols = int(ncols)
    br = vshape[batch_dim + 1] or 1
    bc = vshape[batch_dim + 2] or 1
    if ncols % bc:
        raise RuntimeError(
            "tensor shape[1] (=%d) must be divisible with blocksize[1] (=%d) as "
            "defined by values shape" % (ncols, bc)
        )
    if nrows % br:
        raise RuntimeError(
            "tensor shape[0] (=%d) must be divisible with blocksize[0] (=%d) as "
            "defined by values shape" % (nrows, br)
        )

    ncb = ncols // bc
    c_len = cshape[-1]
    if c_len != ncb + 1:
        raise RuntimeError(
            "ccol_indices.shape[-1] must be equal to the number of column "
            "blocks + 1 (=%d), but got %d" % (ncb + 1, c_len)
        )
    nnz = vshape[batch_dim]
    r_len = rshape[-1]
    if r_len != nnz:
        raise RuntimeError(
            "row_indices.shape[-1] must be equal to nnz (=%d) as defined by "
            "values.shape[0], but got %d" % (nnz, r_len)
        )
    plain_blocks = nrows // br

    # --- per-batch stride-1 requirement -------------------------------------
    if ccol_indices.stride(-1) != 1:
        raise RuntimeError("expected ccol_indices to be a contiguous tensor per batch")
    # ATen only checks the plain-index last stride when at least one coordinate
    # is stored; the compressed side is always checked, even for zero batches.
    if row_indices.numel() != 0 and row_indices.stride(-1) != 1:
        raise RuntimeError("expected row_indices to be a contiguous tensor per batch")

    # --- index width overflow ----------------------------------------------
    if cdtype is torch.int32:
        if nnz > _INT32_MAX:
            raise RuntimeError("32-bit integer overflow in nnz")
        if nrows > _INT32_MAX:
            raise RuntimeError("32-bit integer overflow in row dimension")

    if check_pinning:
        try:
            pinned = ccol_indices.is_pinned()
            if row_indices.is_pinned() != pinned or values.is_pinned() != pinned:
                raise RuntimeError(
                    "all sparse compressed tensors must be pinned or none of "
                    "them must be pinned"
                )
        except RuntimeError:
            raise
        except Exception:
            pass

    # --- content validation on the device ----------------------------------
    nbatch = 1
    if batch_dim:
        for extent in cshape[:batch_dim]:
            nbatch *= int(extent)
    seg_count = nbatch * ncb
    if seg_count == 0:
        # No block column exists: compressed endpoints and per-segment ordering
        # carry no information here, but ATen still validates every stored plain
        # coordinate against the plain extent. An empty batch product or an
        # empty plain index has nothing to check.
        if nnz > 0 and nbatch > 0:
            flag = _flag_buffer(nbatch, dev)
            _bsc_plain_bounds[(nbatch,)](
                row_indices,
                flag,
                nnz,
                plain_blocks,
                BSHAPE=tuple(cshape[:batch_dim]),
                PSTRIDES=row_indices.stride()[:-1],
                BLOCK=_pick_block(nnz),
                num_warps=1,
            )
            bits = _read_flags(flag, nbatch)
            if any(bits):
                _raise_content()
        return None
    batch_strided = batch_dim and not (
        ccol_indices.is_contiguous() and row_indices.is_contiguous()
    )
    # The lane-parallel kernel is used only for descriptors that really have
    # block columns and plain indices; a degenerate one (no block column, or an
    # empty row_indices whose data pointer is null) goes to the per-column
    # kernel, which issues no load at all there.
    if seg_count > 0 and nnz > 0 and not batch_strided:
        avg_len = -(-nnz // ncb)
        slots = 1 << (avg_len - 1).bit_length()
        if slots > 32:
            slots = 32
        if seg_count > 256:
            ts = 1 << min(10, max(5, (seg_count // 8 - 1).bit_length()))
        else:
            ts = 32
        nprog = (seg_count + ts - 1) // ts
        flag = _flag_buffer(nprog, dev)
        _launch_tile(
            ccol_indices,
            row_indices,
            flag,
            ncb,
            nnz,
            plain_blocks,
            seg_count,
            ts,
            slots,
            nprog,
        )
        bits = _read_flags(flag, nprog)
        if not any(bits):
            return None
        acc = 0
        for value in bits:
            acc |= value
        if not acc & _BIT_GENERAL:
            if acc & _BIT_STRUCT:
                _raise_struct()
            _raise_content()
        # Otherwise some block column holds more plain indices than the unrolled
        # slot count: the general per-column scan below now governs the result.

    avg_len = -(-nnz // ncb) if ncb else 1
    block = _pick_block(avg_len)
    lnprog = (seg_count + 31) // 32
    if lnprog < 1:
        lnprog = 1
    elif lnprog > 512:
        lnprog = 512

    if batch_strided:
        # Non-contiguous batch layout: launch one batch-contiguous slice at a
        # time; only stride(-1) == 1 is guaranteed by the contract.
        if nbatch == 0:
            return None
        flag = torch.empty(lnprog * nbatch, dtype=torch.int32, device=dev)
        idx = 0
        for combo in itertools.product(*[range(int(e)) for e in cshape[:batch_dim]]):
            _bsc_content_loop[(lnprog,)](
                ccol_indices[combo],
                row_indices[combo],
                flag[idx * lnprog : (idx + 1) * lnprog],
                ncb,
                nnz,
                plain_blocks,
                ncb,
                BLOCK=block,
                num_warps=1,
            )
            idx += 1
    else:
        flag = _flag_buffer(lnprog, dev)
        _bsc_content_loop[(lnprog,)](
            ccol_indices,
            row_indices,
            flag,
            ncb,
            nnz,
            plain_blocks,
            seg_count,
            BLOCK=block,
            num_warps=1,
        )

    bits = _read_flags(flag, lnprog * nbatch if batch_strided else lnprog)
    if any(bits):
        acc = 0
        for value in bits:
            acc |= value
        if acc & _BIT_STRUCT:
            _raise_struct()
        _raise_content()
    return None


# --- KLX backend wrapper: restore the master module/logger interface --------
logger = logging.getLogger("flag_gems.ops.validate_sparse_bsc_tensor_args")


def validate_sparse_bsc_tensor_args(
    ccol_indices, row_indices, values, size, check_pinning=None
):
    logger.debug("GEMS_KUNLUNXIN VALIDATE_SPARSE_BSC_TENSOR_ARGS")
    return run(ccol_indices, row_indices, values, size, check_pinning)


def _validate_sparse_bsc_tensor_args(
    ccol_indices, row_indices, values, size, check_pinning=None
):
    warnings.warn(
        "_validate_sparse_bsc_tensor_args is deprecated "
        "and will be removed in a future release; "
        "use validate_sparse_bsc_tensor_args instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return validate_sparse_bsc_tensor_args(
        ccol_indices, row_indices, values, size, check_pinning
    )
