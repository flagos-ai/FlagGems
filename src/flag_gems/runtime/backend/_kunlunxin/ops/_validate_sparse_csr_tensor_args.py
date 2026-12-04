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
# c0cab73fa9bfa51fe397df888e1d24e290b20ba205cdc00646ae134be785dfbc).
"""Structural validator for a CSR (compressed sparse row) description.

``aten::_validate_sparse_csr_tensor_args`` validates the *description* of a CSR
tensor and returns ``None``:

* host metadata checks on ``crow_indices``, ``col_indices`` and ``values``
  (tensor-ness, index dtype, device, per-batch contiguity, ranks and extents)
  plus the requested ``size``;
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
   not start a row, a strictly larger column than its predecessor.

Each pass writes only when an invariant is violated, into its own flag slot; the
host reads the flags once, so a rejection is reported by the calling thread
instead of being deferred to a later synchronization.

The host pass reads only tensor metadata. The single allocation is the small
scratch/flags block, no input is mutated and no tensor storage crosses the host
boundary.
"""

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
    off,
    BLOCK: tl.constexpr,
):
    """Row-offset invariants of one block, plus the row-start scatter."""
    idx = off + tl.arange(0, BLOCK)
    mr = idx < rows
    start = tl.load(crow_ptr + coff + idx, mask=mr, other=0)
    stop = tl.load(crow_ptr + coff + idx + 1, mask=mr, other=0)
    mono = tl.max(((start > stop) | (stop > nnz)).to(_I32))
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
    unordered = tl.max((fall & (mark == 0)).to(_I32))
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
    foff,
    BLOCK: tl.constexpr,
):
    _mark_body(
        crow_ptr, buf_ptr, 0, 0, foff, rows, nnz, tl.program_id(0) * BLOCK, BLOCK
    )


@triton.jit
def _col_flat(
    col_ptr,
    buf_ptr,
    nnz,
    cols,
    foff,
    BLOCK: tl.constexpr,
):
    _col_body(col_ptr, buf_ptr, 0, 0, foff, nnz, cols, tl.program_id(0) * BLOCK, BLOCK)


@triton.jit
def _mark_batched(
    crow_ptr,
    buf_ptr,
    rows,
    nnz,
    foff,
    stride,
    s0,
    s1,
    s2,
    s3,
    s4,
    s5,
    s6,
    s7,
    ct0,
    ct1,
    ct2,
    ct3,
    ct4,
    ct5,
    ct6,
    ct7,
    BLOCK: tl.constexpr,
    BATCH: tl.constexpr,
):
    bidx = tl.program_id(1)
    coff = 0
    rem = bidx
    if BATCH > 0:
        i0 = rem % s0
        coff += i0 * ct0
        rem = rem // s0
    if BATCH > 1:
        i1 = rem % s1
        coff += i1 * ct1
        rem = rem // s1
    if BATCH > 2:
        i2 = rem % s2
        coff += i2 * ct2
        rem = rem // s2
    if BATCH > 3:
        i3 = rem % s3
        coff += i3 * ct3
        rem = rem // s3
    if BATCH > 4:
        i4 = rem % s4
        coff += i4 * ct4
        rem = rem // s4
    if BATCH > 5:
        i5 = rem % s5
        coff += i5 * ct5
        rem = rem // s5
    if BATCH > 6:
        i6 = rem % s6
        coff += i6 * ct6
        rem = rem // s6
    if BATCH > 7:
        i7 = rem % s7
        coff += i7 * ct7
    _mark_body(
        crow_ptr,
        buf_ptr,
        coff,
        bidx * stride,
        foff,
        rows,
        nnz,
        tl.program_id(0) * BLOCK,
        BLOCK,
    )


@triton.jit
def _col_batched(
    col_ptr,
    buf_ptr,
    nnz,
    cols,
    foff,
    stride,
    s0,
    s1,
    s2,
    s3,
    s4,
    s5,
    s6,
    s7,
    pt0,
    pt1,
    pt2,
    pt3,
    pt4,
    pt5,
    pt6,
    pt7,
    BLOCK: tl.constexpr,
    BATCH: tl.constexpr,
):
    bidx = tl.program_id(1)
    poff = 0
    rem = bidx
    if BATCH > 0:
        i0 = rem % s0
        poff += i0 * pt0
        rem = rem // s0
    if BATCH > 1:
        i1 = rem % s1
        poff += i1 * pt1
        rem = rem // s1
    if BATCH > 2:
        i2 = rem % s2
        poff += i2 * pt2
        rem = rem // s2
    if BATCH > 3:
        i3 = rem % s3
        poff += i3 * pt3
        rem = rem // s3
    if BATCH > 4:
        i4 = rem % s4
        poff += i4 * pt4
        rem = rem // s4
    if BATCH > 5:
        i5 = rem % s5
        poff += i5 * pt5
        rem = rem // s5
    if BATCH > 6:
        i6 = rem % s6
        poff += i6 * pt6
        rem = rem // s6
    if BATCH > 7:
        i7 = rem % s7
        poff += i7 * pt7
    _col_body(
        col_ptr,
        buf_ptr,
        poff,
        bidx * stride,
        foff,
        nnz,
        cols,
        tl.program_id(0) * BLOCK,
        BLOCK,
    )


_ONES = (1, 1, 1, 1, 1, 1, 1, 1)
_ZEROS = (0, 0, 0, 0, 0, 0, 0, 0)


def _host_value_check(crow_indices, col_indices, ncols, nnz, shape):
    """Value invariants for non-CUDA operands, where the data is host resident."""
    crow_rows = crow_indices.reshape(-1, shape[-1]).tolist()
    col_rows = col_indices.reshape(-1, nnz).tolist() if nnz else [[] for _ in crow_rows]
    for crow_row, col_row in zip(crow_rows, col_rows):
        if crow_row[0] != 0:
            raise RuntimeError(_E_HEAD)
        for row in range(len(crow_row) - 1):
            start = crow_row[row]
            end = crow_row[row + 1]
            if start > end:
                raise RuntimeError(_E_MONO)
            if end > nnz:
                raise RuntimeError(_E_TAIL)
            prev = -1
            for col in col_row[start:end]:
                if col < 0 or col >= ncols:
                    raise RuntimeError(_E_BOUNDS)
                if col <= prev:
                    raise RuntimeError(_E_SORTED)
                prev = col
        if crow_row[-1] != nnz:
            raise RuntimeError(_E_TAIL)


def run(crow_indices, col_indices, values, size, check_pinning=None):
    if not (
        isinstance(crow_indices, _Tensor)
        and isinstance(col_indices, _Tensor)
        and isinstance(values, _Tensor)
    ):
        raise TypeError(
            "run() expected crow_indices, col_indices and values to be Tensor"
        )

    # Index dtype: both index tensors must be Int or Long and share the dtype.
    cdtype = crow_indices.dtype
    if cdtype is not col_indices.dtype:
        raise RuntimeError(
            "crow_indices and col_indices must have the same dtype, but got "
            f"{cdtype} and {col_indices.dtype}, respectively"
        )
    if cdtype is not _INT64 and cdtype is not _INT32:
        raise RuntimeError(
            f"crow_indices and col_indices dtype must be Int or Long, but got {cdtype}"
        )

    # Every operand must live on the same device.
    cdev = crow_indices.device
    vdev = values.device
    if cdev != vdev:
        raise RuntimeError(
            f"device of crow_indices (={cdev}) must match device of values (={vdev})"
        )
    pdev = col_indices.device
    if cdev != pdev:
        raise RuntimeError(
            f"device of crow_indices (={cdev}) must match device of col_indices (={pdev})"
        )

    # Index tensors must be contiguous per batch: every per-batch slice of the
    # trailing (sparse) dimension is dense.  ``values`` layout is unconstrained.
    if not crow_indices.is_contiguous() and crow_indices.stride(-1) != 1:
        raise RuntimeError("expected crow_indices to be a contiguous tensor per batch")
    if not col_indices.is_contiguous() and col_indices.stride(-1) != 1:
        raise RuntimeError("expected col_indices to be a contiguous tensor per batch")

    cshape = crow_indices.shape
    ndim = len(cshape)
    if ndim < 1:
        raise RuntimeError(f"crow_indices must have dimensionality >= 1 but got {ndim}")
    pshape = col_indices.shape
    pndim = len(pshape)
    if pndim != ndim:
        raise RuntimeError(
            "crow_indices and col_indices dimensionalities must be equal but got "
            f"{ndim} and {pndim}, respectively"
        )

    vshape = values.shape
    vdim = len(vshape)
    batch_ndim = ndim - 1
    dense_ndim = vdim - batch_ndim - 1
    if dense_ndim < 1:
        if vdim <= batch_ndim:
            raise RuntimeError(
                "values must have dimensionality > sum of batch and block "
                f"dimensionalities (={batch_ndim} + 0) but got {vdim}"
            )
        dense_ndim = 0
    elif vdim <= batch_ndim + dense_ndim:
        raise RuntimeError(
            "values must have dimensionality > sum of batch and block "
            f"dimensionalities (={batch_ndim} + {dense_ndim}) but got {vdim}"
        )

    size_rank = len(size)
    if size_rank != batch_ndim + 2 + dense_ndim:
        raise RuntimeError(
            "tensor dimensionality must be sum of batch, base, and dense "
            f"dimensionalities (={batch_ndim} + 2 + {dense_ndim}) but got {size_rank}"
        )

    rows = size[batch_ndim]
    if cshape[-1] != rows + 1:
        raise RuntimeError(
            "crow_indices.shape[-1] must be equal to the number of rows + 1 "
            f"(={rows + 1}), but got {cshape[-1]}"
        )

    nnz = vshape[batch_ndim]
    if pshape[-1] != nnz:
        raise RuntimeError(
            "col_indices.shape[-1] must be equal to nnz "
            f"(={nnz}) as defined by values.shape[{batch_ndim}], but got {pshape[-1]}"
        )

    if batch_ndim:
        cbatch = cshape[:batch_ndim]
        if (
            cbatch != pshape[:batch_ndim]
            or cbatch != vshape[:batch_ndim]
            or cbatch != tuple(size[:batch_ndim])
        ):
            raise RuntimeError(
                "all batch dimensions of crow_indices "
                f"(={list(cbatch)}), col_indices (={list(pshape[:batch_ndim])}), "
                f"and values (={list(vshape[:batch_ndim])}) must be equal to "
                f"tensor batch dimensions (={list(size[:batch_ndim])})"
            )

    if dense_ndim and vshape[batch_ndim + 1 :] != tuple(size[batch_ndim + 2 :]):
        raise RuntimeError(
            "values.shape must match the dense dimensions of size: "
            f"{list(vshape[batch_ndim + 1 :])} vs {list(size[batch_ndim + 2 :])}"
        )

    # --- index value invariants
    ncols = size[batch_ndim + 1]
    if cdev.type != "cuda":
        _host_value_check(crow_indices, col_indices, ncols, nnz, cshape)
        return None

    nb = 1
    if batch_ndim:
        for extent in cshape[:batch_ndim]:
            nb *= extent
        if not nb:
            return None
    span = nnz + 1
    foff = nb * span
    buf = torch.zeros(foff + 5, dtype=_INT32, device=cdev)
    mark_blocks = (rows + _BLOCK) // _BLOCK
    col_blocks = (nnz + _BLOCK - 1) // _BLOCK
    if col_blocks < 1:
        col_blocks = 1

    if batch_ndim:
        bshape = tuple(cshape[:batch_ndim]) + _ONES[0 : 8 - batch_ndim]
        cstride = crow_indices.stride()[:batch_ndim] + _ZEROS[0 : 8 - batch_ndim]
        pstride = col_indices.stride()[:batch_ndim] + _ZEROS[0 : 8 - batch_ndim]
        _mark_batched[(mark_blocks, nb)](
            crow_indices,
            buf,
            rows,
            nnz,
            foff,
            span,
            bshape[0],
            bshape[1],
            bshape[2],
            bshape[3],
            bshape[4],
            bshape[5],
            bshape[6],
            bshape[7],
            cstride[0],
            cstride[1],
            cstride[2],
            cstride[3],
            cstride[4],
            cstride[5],
            cstride[6],
            cstride[7],
            BLOCK=_BLOCK,
            BATCH=batch_ndim,
            num_warps=1,
        )
        _col_batched[(col_blocks, nb)](
            col_indices,
            buf,
            nnz,
            ncols,
            foff,
            span,
            bshape[0],
            bshape[1],
            bshape[2],
            bshape[3],
            bshape[4],
            bshape[5],
            bshape[6],
            bshape[7],
            pstride[0],
            pstride[1],
            pstride[2],
            pstride[3],
            pstride[4],
            pstride[5],
            pstride[6],
            pstride[7],
            BLOCK=_BLOCK,
            BATCH=batch_ndim,
            num_warps=1,
        )
    else:
        _mark_flat[(mark_blocks,)](
            crow_indices,
            buf,
            rows,
            nnz,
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
