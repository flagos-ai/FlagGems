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
# c0cab73fa9bfa51fe397df888e1d24e290b20ba205cdc00646ae134be785dfbc),
# with the following review fixes applied on top of the original body:
#   * host metadata checks now mirror the repository's generic validator
#     (layout, strides, pinning, meta, index-width overflow);
#   * batched coordinate decoding is general-rank and uses the correct
#     innermost-first mixed-radix order (no 8-dimension truncation, no
#     reversed modulo for non-uniform batch shapes);
#   * the per-row ordering check is skipped when the compressed dimension is
#     zero, matching ATen (whose compressed-index iterator is then empty), so a
#     valid rows==0/nnz>0 description is not rejected; bounds are still checked.
"""Structural validator for a CSR (compressed sparse row) description.

``aten::_validate_sparse_csr_tensor_args`` validates the *description* of a CSR
tensor and returns ``None``:

* host metadata checks on ``crow_indices``, ``col_indices`` and ``values``
  (tensor-ness, layout, index dtype, device, per-batch contiguity, ranks and
  extents, memory pinning and index-width overflow) plus the requested
  ``size``;
* the index *value* invariants, which only the data itself can answer.

A metadata violation raises ``RuntimeError`` (``TypeError`` when an argument is
not a Tensor at all); a description with invalid index values raises
``RuntimeError("invalid sparse compressed indices: ...")`` naming the violated
invariant, matching the reference implementation's behaviour for such a
description.

The value invariants are checked in two fully vectorized Triton passes, one
program per block of positions and no data-dependent loop anywhere:

1. row offsets: ``crow_indices`` non-decreasing, offsets inside ``[0, nnz]``,
   first offset 0, last offset ``nnz``; the same pass scatters the row starts
   into a scratch map;
2. stored entries: ``0 <= col_indices < ncols`` and, for every entry that does
   not start a row, a strictly larger column than its predecessor.  This
   ordering check is disabled when there are no rows, because ATen then has no
   compressed segment to order.

Each pass writes only when an invariant is violated, into its own flag slot; the
host reads the flags once, so a rejection is reported by the calling thread
instead of being deferred to a later synchronization.

The host pass reads only tensor metadata. The single allocation is the small
scratch/flags block, no input is mutated and no tensor storage crosses the host
boundary.
"""

import operator

import torch
import triton
import triton.language as tl

__all__ = ["run"]

_Tensor = torch.Tensor
_INT32 = torch.int32
_INT64 = torch.int64
_I32 = tl.int32

_BLOCK = 512
_E_HEAD = (
    "invalid sparse compressed indices: crow_indices[..., 0] == 0 is not satisfied"
)
_E_MONO = (
    "invalid sparse compressed indices: crow_indices[..., i] <= "
    "crow_indices[..., i + 1] is not satisfied"
)
_E_TAIL = (
    "invalid sparse compressed indices: crow_indices[..., -1] == nnz is not satisfied"
)
_E_BOUNDS = (
    "invalid sparse compressed indices: 0 <= col_indices < ncols is not satisfied"
)
_E_SORTED = (
    "invalid sparse compressed indices: col_indices must be sorted and distinct "
    "within each row of the compressed structure"
)


@triton.jit
def _mark_body(
    crow_ptr,
    buf_ptr,
    coff,
    moff,
    foff,
    rows,
    nnz,
    cols,
    off,
    BLOCK: tl.constexpr,
):
    """Row-offset invariants of one block, plus the row-start scatter."""
    idx = off + tl.arange(0, BLOCK)
    mr = idx < rows
    start = tl.load(crow_ptr + coff + idx, mask=mr, other=0)
    stop = tl.load(crow_ptr + coff + idx + 1, mask=mr, other=0)
    mono = tl.max(((start > stop) | (stop > nnz) | (stop - start > cols)).to(_I32))
    head = tl.max(tl.where(idx == 0, (start != 0).to(_I32), 0))
    tail = tl.max(tl.where(idx == rows - 1, (stop != nnz).to(_I32), 0))
    # Mark every row start; clamped so a corrupt offset cannot write elsewhere.
    pos = tl.minimum(tl.maximum(start, 0), nnz)
    tl.store(buf_ptr + moff + pos, 1, mask=mr)
    if head != 0:
        tl.store(buf_ptr + foff, 1)
    if mono != 0:
        tl.store(buf_ptr + foff + 1, 1)
    if tail != 0:
        tl.store(buf_ptr + foff + 2, 1)


@triton.jit
def _col_body(
    col_ptr,
    buf_ptr,
    poff,
    moff,
    foff,
    nnz,
    cols,
    off,
    CHECK_ORDER: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Stored-entry invariants of one block: bounds and per-row ordering."""
    idx = off + tl.arange(0, BLOCK)
    mc = idx < nnz
    cur = tl.load(col_ptr + poff + idx, mask=mc, other=0)
    bounds = tl.max((((cur < 0) | (cur >= cols)) & mc).to(_I32))
    mp = mc & (idx > 0)
    prv = tl.load(col_ptr + poff + idx - 1, mask=mp, other=0)
    fall = (cur <= prv) & mp
    mark = tl.load(buf_ptr + moff + idx, mask=mc, other=0)
    if CHECK_ORDER:
        unordered = tl.max((fall & (mark == 0)).to(_I32))
    else:
        unordered = 0
    if bounds != 0:
        tl.store(buf_ptr + foff + 3, 1)
    if unordered != 0:
        tl.store(buf_ptr + foff + 4, 1)


@triton.jit
def _mark_flat(
    crow_ptr,
    buf_ptr,
    rows,
    nnz,
    cols,
    foff,
    BLOCK: tl.constexpr,
):
    _mark_body(
        crow_ptr,
        buf_ptr,
        0,
        0,
        foff,
        rows,
        nnz,
        cols,
        tl.program_id(0) * BLOCK,
        BLOCK,
    )


@triton.jit
def _col_flat(
    col_ptr,
    buf_ptr,
    nnz,
    cols,
    foff,
    CHECK_ORDER: tl.constexpr,
    BLOCK: tl.constexpr,
):
    _col_body(
        col_ptr,
        buf_ptr,
        0,
        0,
        foff,
        nnz,
        cols,
        tl.program_id(0) * BLOCK,
        CHECK_ORDER,
        BLOCK,
    )


@triton.jit
def _mark_batched(
    crow_ptr,
    buf_ptr,
    rows,
    nnz,
    cols,
    foff,
    span,
    nblocks,
    BATCH_SHAPE: tl.constexpr,
    BATCH_STRIDES: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Flatten block and batch coordinates into CUDA grid dimension 0;
    # dimension 1 is limited to 65535 even when the batch product is larger.
    pid = tl.program_id(0).to(tl.int64)
    bidx = pid // nblocks
    blk = pid - bidx * nblocks
    # Innermost-first mixed-radix decode of the flattened batch index.  Every
    # batch dimension is consumed, for any rank.
    coff = tl.full((), 0, tl.int64)
    rem = bidx
    for d in tl.static_range(len(BATCH_SHAPE) - 1, -1, -1):
        coord = rem % BATCH_SHAPE[d]
        rem = rem // BATCH_SHAPE[d]
        coff += coord * BATCH_STRIDES[d]
    _mark_body(
        crow_ptr,
        buf_ptr,
        coff,
        bidx * span,
        foff,
        rows,
        nnz,
        cols,
        blk * BLOCK,
        BLOCK,
    )


@triton.jit
def _col_batched(
    col_ptr,
    buf_ptr,
    nnz,
    cols,
    foff,
    span,
    nblocks,
    BATCH_SHAPE: tl.constexpr,
    BATCH_STRIDES: tl.constexpr,
    CHECK_ORDER: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Flatten block and batch coordinates into CUDA grid dimension 0;
    # dimension 1 is limited to 65535 even when the batch product is larger.
    pid = tl.program_id(0).to(tl.int64)
    bidx = pid // nblocks
    blk = pid - bidx * nblocks
    poff = tl.full((), 0, tl.int64)
    rem = bidx
    for d in tl.static_range(len(BATCH_SHAPE) - 1, -1, -1):
        coord = rem % BATCH_SHAPE[d]
        rem = rem // BATCH_SHAPE[d]
        poff += coord * BATCH_STRIDES[d]
    _col_body(
        col_ptr,
        buf_ptr,
        poff,
        bidx * span,
        foff,
        nnz,
        cols,
        blk * BLOCK,
        CHECK_ORDER,
        BLOCK,
    )


def _flatten_batches(value, ndim):
    """Flatten the leading ``ndim`` (batch) levels of a nested tolist()."""
    if ndim == 0:
        return [value]
    flat = []
    for item in value:
        flat.extend(_flatten_batches(item, ndim - 1))
    return flat


def _host_value_check(crow_indices, col_indices, ncols, nnz, batch_ndim):
    """Value invariants for host-resident operands.

    Mirrors ATen's CPU implementation: plain-index bounds are checked for every
    stored entry; the compressed checks only exist when there is at least one
    row (ATen's compressed-index iterator is empty for ``rows == 0``).
    """
    crow_rows = _flatten_batches(crow_indices.tolist(), batch_ndim)
    col_rows = _flatten_batches(col_indices.tolist(), batch_ndim)
    for crow_row, col_row in zip(crow_rows, col_rows):
        for col in col_row:
            if col < 0 or col >= ncols:
                raise RuntimeError(_E_BOUNDS)
        if len(crow_row) == 1:
            continue
        if crow_row[0] != 0:
            raise RuntimeError(_E_HEAD)
        if crow_row[-1] != nnz:
            raise RuntimeError(_E_TAIL)
        for row in range(len(crow_row) - 1):
            start = crow_row[row]
            end = crow_row[row + 1]
            if start > end or end > nnz or end - start > ncols:
                raise RuntimeError(_E_MONO)
            prev = -1
            for col in col_row[start:end]:
                if col <= prev:
                    raise RuntimeError(_E_SORTED)
                prev = col


def run(crow_indices, col_indices, values, size, check_pinning=None):
    for tensor, name in (
        (crow_indices, "crow_indices"),
        (col_indices, "col_indices"),
        (values, "values"),
    ):
        if not isinstance(tensor, _Tensor):
            raise TypeError(f"{name} must be a Tensor")
        if tensor.layout != torch.strided:
            raise RuntimeError(f"expected {name} to be a strided tensor")

    batch_ndim = crow_indices.ndim - 1
    dense_ndim = values.ndim - batch_ndim - 1
    if batch_ndim < 0:
        raise RuntimeError("crow_indices must have dimensionality >= 1")
    if crow_indices.ndim != col_indices.ndim:
        raise RuntimeError(
            "crow_indices and col_indices dimensionalities must be equal but got "
            f"{crow_indices.ndim} and {col_indices.ndim}, respectively"
        )
    if dense_ndim < 0:
        raise RuntimeError(
            "values must have dimensionality > sum of batch and block "
            f"dimensionalities (={batch_ndim} + 0) but got {values.ndim}"
        )

    # Compressed indices must retain unit last stride; the plain indices check
    # is skipped only when they have no elements (repository generic contract).
    if col_indices.numel() != 0 and col_indices.stride(-1) != 1:
        raise RuntimeError("expected col_indices to be a contiguous tensor per batch")
    if crow_indices.stride(-1) != 1:
        raise RuntimeError("expected crow_indices to be a contiguous tensor per batch")

    size = tuple(operator.index(extent) for extent in size)
    if len(size) != batch_ndim + 2 + dense_ndim:
        raise RuntimeError(
            "tensor dimensionality must be sum of batch, base, and dense "
            f"dimensionalities (={batch_ndim} + 2 + {dense_ndim}) but got {len(size)}"
        )

    batch_shape = size[:batch_ndim]
    if any(
        tensor.shape[:batch_ndim] != batch_shape
        for tensor in (crow_indices, col_indices, values)
    ):
        raise RuntimeError(
            "all batch dimensions must be equal to tensor batch dimensions"
        )

    rows, cols = size[batch_ndim : batch_ndim + 2]
    if rows < 0 or cols < 0:
        raise RuntimeError(
            "tensor shape must be nonnegative and divisible by the values blocksize"
        )
    nnz = values.shape[batch_ndim]
    if crow_indices.shape[-1] != rows + 1:
        raise RuntimeError(
            "crow_indices.shape[-1] must be equal to the number of rows + 1 "
            f"(={rows + 1}), but got {crow_indices.shape[-1]}"
        )
    if col_indices.shape[-1] != nnz:
        raise RuntimeError(
            "col_indices.shape[-1] must be equal to nnz "
            f"(={nnz}) as defined by values.shape[{batch_ndim}], but got "
            f"{col_indices.shape[-1]}"
        )

    cdtype = crow_indices.dtype
    if cdtype != col_indices.dtype:
        raise RuntimeError(
            "crow_indices and col_indices must have the same dtype, but got "
            f"{cdtype} and {col_indices.dtype}, respectively"
        )
    if cdtype not in (_INT32, _INT64):
        raise RuntimeError(
            f"crow_indices and col_indices dtype must be Int or Long, but got {cdtype}"
        )

    cdev = crow_indices.device
    if cdev != values.device:
        raise RuntimeError(
            f"device of crow_indices (={cdev}) must match device of values "
            f"(={values.device})"
        )
    if cdev != col_indices.device:
        raise RuntimeError(
            f"device of crow_indices (={cdev}) must match device of col_indices "
            f"(={col_indices.device})"
        )

    if check_pinning is not False:
        if (
            crow_indices.is_pinned() != col_indices.is_pinned()
            or crow_indices.is_pinned() != values.is_pinned()
        ):
            raise RuntimeError(
                "memory pinning of indices must match memory pinning of values"
            )

    if crow_indices.is_meta:
        if nnz:
            raise RuntimeError("expected nnz to be 0 for sparse csr meta tensor")
        return None

    # Catch overflow before the index values are interpreted in index dtype.
    limit = torch.iinfo(cdtype)
    for name, value in (
        ("plain dimension", cols),
        ("compressed dimension", rows),
        ("nnz", nnz),
    ):
        if not limit.min <= value <= limit.max:
            raise RuntimeError(f"{limit.bits}-bit integer overflow in {name} = {value}")

    # --- index value invariants
    ncols = cols
    if cdev.type != "cuda":
        _host_value_check(crow_indices, col_indices, ncols, nnz, batch_ndim)
        return None

    nb = 1
    if batch_ndim:
        for extent in batch_shape:
            nb *= extent
        if not nb:
            return None
    span = nnz + 1
    foff = nb * span
    buf = torch.zeros(foff + 5, dtype=_INT32, device=cdev)
    mark_blocks = (rows + _BLOCK - 1) // _BLOCK
    if mark_blocks < 1:
        mark_blocks = 1
    col_blocks = (nnz + _BLOCK - 1) // _BLOCK
    if col_blocks < 1:
        col_blocks = 1
    check_order = rows > 0

    if batch_ndim:
        cstride = tuple(crow_indices.stride()[:batch_ndim])
        pstride = tuple(col_indices.stride()[:batch_ndim])
        _mark_batched[(mark_blocks * nb,)](
            crow_indices,
            buf,
            rows,
            nnz,
            ncols,
            foff,
            span,
            mark_blocks,
            BATCH_SHAPE=batch_shape,
            BATCH_STRIDES=cstride,
            BLOCK=_BLOCK,
            num_warps=1,
        )
        _col_batched[(col_blocks * nb,)](
            col_indices,
            buf,
            nnz,
            ncols,
            foff,
            span,
            col_blocks,
            BATCH_SHAPE=batch_shape,
            BATCH_STRIDES=pstride,
            CHECK_ORDER=check_order,
            BLOCK=_BLOCK,
            num_warps=1,
        )
    else:
        _mark_flat[(mark_blocks,)](
            crow_indices,
            buf,
            rows,
            nnz,
            ncols,
            foff,
            BLOCK=_BLOCK,
            num_warps=1,
        )
        _col_flat[(col_blocks,)](
            col_indices,
            buf,
            nnz,
            ncols,
            foff,
            CHECK_ORDER=check_order,
            BLOCK=_BLOCK,
            num_warps=1,
        )

    problems = buf[foff:].tolist()
    if problems[0]:
        raise RuntimeError(_E_HEAD)
    if problems[1]:
        raise RuntimeError(_E_MONO)
    if problems[2]:
        raise RuntimeError(_E_TAIL)
    if problems[3]:
        raise RuntimeError(_E_BOUNDS)
    if problems[4]:
        raise RuntimeError(_E_SORTED)
    return None


def _validate_sparse_csr_tensor_args(
    crow_indices, col_indices, values, size, check_pinning=None
):
    """Kunlunxin vendor entry point for aten::_validate_sparse_csr_tensor_args."""
    return run(crow_indices, col_indices, values, size, check_pinning)
