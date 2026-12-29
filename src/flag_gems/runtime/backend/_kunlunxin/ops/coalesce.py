"""Kunlunxin override for ``aten::coalesce`` on COO sparse tensors.

The generic implementation is a bitset-rank pipeline (atomic_or histogram,
scan, masked atomic_add accumulation).  It does not work on this backend: the
frontend rejects its mixed int32/int64 arithmetic (``arith.muli`` type
mismatch at ``_fold_key``), and the XPU atomic_add drops concurrent updates
across programs (measured 947/1024 updates landing), so the accumulation
cannot be trusted even after fixing the types.

This override coalesces by sorting instead, mirroring the native CUDA
algorithm with kernels that are correct on this backend:

1. ``_linear_key_*_kernel``  - fold the COO coordinates into a row-major
                                linear key (int32 when the key space fits,
                                else int64).
2. ``sort_stable`` (backend radix sort) - sort the keys, keep the permutation.
3. ``unique_consecutive``      - merge the duplicate runs; returns each unique
                                key and the run lengths.
4. ``_gather_cast_kernel``     - permute the stored values into sorted order
                                and widen them to the accumulator dtype.
5. ``_group_sum_kernel``       - one row per unique key in a 2-D tile: load the
                                run's elements (masked by its count, chunked
                                for runs wider than the tile) and row-reduce.
6. ``_narrow_kernel`` /
   ``_decode_key_kernel``      - cast the sums back to the value dtype and
                                decode each unique key into coordinates.

No atomics are used.  The only host syncs read the unique count and the
longest run length.
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.ops.coalesce import _F32_DT, _F64_DT, _FP8, _I_DT
from flag_gems.runtime import torch_device_fn
from flag_gems.runtime.backend._kunlunxin.ops.cumsum import cumsum
from flag_gems.runtime.backend._kunlunxin.ops.sort import sort_stable
from flag_gems.runtime.backend._kunlunxin.ops.unique_consecutive import (
    unique_consecutive,
)

logger = logging.getLogger(__name__)

__all__ = ["coalesce"]

_BLOCK = 4096
_GROUP_BLOCK = 64
_RUN_TILE = 64


@triton.jit
def _linear_key_i32_kernel(
    idx_ptr,
    out_ptr,
    n,
    S: tl.constexpr,
    D1: tl.constexpr,
    D2: tl.constexpr,
    D3: tl.constexpr,
    D4: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    k = tl.load(idx_ptr + offs, mask=m, other=0).to(tl.int32)
    if S > 1:
        k = k * D1 + tl.load(idx_ptr + n + offs, mask=m, other=0).to(tl.int32)
    if S > 2:
        k = k * D2 + tl.load(idx_ptr + 2 * n + offs, mask=m, other=0).to(tl.int32)
    if S > 3:
        k = k * D3 + tl.load(idx_ptr + 3 * n + offs, mask=m, other=0).to(tl.int32)
    if S > 4:
        k = k * D4 + tl.load(idx_ptr + 4 * n + offs, mask=m, other=0).to(tl.int32)
    tl.store(out_ptr + offs, k, mask=m)


@triton.jit
def _linear_key_i64_kernel(
    idx_ptr,
    out_ptr,
    n,
    S: tl.constexpr,
    D1: tl.constexpr,
    D2: tl.constexpr,
    D3: tl.constexpr,
    D4: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    k = tl.load(idx_ptr + offs, mask=m, other=0).to(tl.int64)
    if S > 1:
        c = tl.full([BLOCK], D1, tl.int64)
        k = k * c + tl.load(idx_ptr + n + offs, mask=m, other=0).to(tl.int64)
    if S > 2:
        c = tl.full([BLOCK], D2, tl.int64)
        k = k * c + tl.load(idx_ptr + 2 * n + offs, mask=m, other=0).to(tl.int64)
    if S > 3:
        c = tl.full([BLOCK], D3, tl.int64)
        k = k * c + tl.load(idx_ptr + 3 * n + offs, mask=m, other=0).to(tl.int64)
    if S > 4:
        c = tl.full([BLOCK], D4, tl.int64)
        k = k * c + tl.load(idx_ptr + 4 * n + offs, mask=m, other=0).to(tl.int64)
    tl.store(out_ptr + offs, k, mask=m)


@triton.jit
def _gather_cast_kernel(
    src_ptr,
    idx_ptr,
    out_ptr,
    n,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    i = tl.load(idx_ptr + offs, mask=m, other=0).to(tl.int32)
    v = tl.load(src_ptr + i, mask=m, other=0)
    tl.store(out_ptr + offs, v.to(out_ptr.dtype.element_ty), mask=m)


@triton.jit
def _group_sum_kernel(
    svals_ptr,
    starts_ptr,
    counts_ptr,
    out_ptr,
    G,
    off,
    GB: tl.constexpr,
    W: tl.constexpr,
    ACCUM: tl.constexpr,
):
    pid = tl.program_id(0)
    g = pid * GB + tl.arange(0, GB)
    gm = g < G
    st = tl.load(starts_ptr + g, mask=gm, other=0).to(tl.int32)
    cnt = tl.load(counts_ptr + g, mask=gm, other=0).to(tl.int32) - off
    lanes = tl.arange(0, W)
    m = gm[:, None] & (lanes[None, :] < cnt[:, None])
    v = tl.load(svals_ptr + st[:, None] + lanes[None, :], mask=m, other=0)
    s = tl.sum(v, axis=1)
    if ACCUM:
        s = s + tl.load(out_ptr + g, mask=gm, other=0)
    tl.store(out_ptr + g, s, mask=gm)


@triton.jit
def _narrow_kernel(
    src_ptr,
    dst_ptr,
    n,
    IS_BOOL: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    v = tl.load(src_ptr + offs, mask=m, other=0)
    if IS_BOOL:
        v = (v != 0).to(tl.int64)
    tl.store(dst_ptr + offs, v.to(dst_ptr.dtype.element_ty), mask=m)


@triton.jit
def _decode_key_kernel(
    key_ptr,
    out_ptr,
    r,
    S: tl.constexpr,
    D1: tl.constexpr,
    D2: tl.constexpr,
    D3: tl.constexpr,
    D4: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < r
    k = tl.load(key_ptr + offs, mask=m, other=0).to(tl.int64)
    c1 = tl.full([BLOCK], D1, tl.int64)
    c2 = tl.full([BLOCK], D2, tl.int64)
    c3 = tl.full([BLOCK], D3, tl.int64)
    c4 = tl.full([BLOCK], D4, tl.int64)
    if S == 1:
        tl.store(out_ptr + offs, k, mask=m)
    elif S == 2:
        c0 = k // c1
        tl.store(out_ptr + offs, c0, mask=m)
        tl.store(out_ptr + r + offs, k - c0 * c1, mask=m)
    elif S == 3:
        p1 = c1 * c2
        c0 = k // p1
        rem = k - c0 * p1
        c = rem // c2
        tl.store(out_ptr + offs, c0, mask=m)
        tl.store(out_ptr + r + offs, c, mask=m)
        tl.store(out_ptr + 2 * r + offs, rem - c * c2, mask=m)
    elif S == 4:
        p1 = c1 * c2 * c3
        c0 = k // p1
        rem = k - c0 * p1
        p2 = c2 * c3
        c = rem // p2
        rem2 = rem - c * p2
        c_b = rem2 // c3
        tl.store(out_ptr + offs, c0, mask=m)
        tl.store(out_ptr + r + offs, c, mask=m)
        tl.store(out_ptr + 2 * r + offs, c_b, mask=m)
        tl.store(out_ptr + 3 * r + offs, rem2 - c_b * c3, mask=m)
    else:
        p1 = c1 * c2 * c3 * c4
        c0 = k // p1
        rem = k - c0 * p1
        p2 = c2 * c3 * c4
        c = rem // p2
        rem2 = rem - c * p2
        p3 = c3 * c4
        c_b = rem2 // p3
        rem3 = rem2 - c_b * p3
        c_c = rem3 // c4
        tl.store(out_ptr + offs, c0, mask=m)
        tl.store(out_ptr + r + offs, c, mask=m)
        tl.store(out_ptr + 2 * r + offs, c_b, mask=m)
        tl.store(out_ptr + 3 * r + offs, c_c, mask=m)
        tl.store(out_ptr + 4 * r + offs, rem3 - c_c * c4, mask=m)


@triton.jit
def _tile_max_kernel(src_ptr, out_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    v = tl.load(src_ptr + offs, mask=m, other=0).to(tl.int32)
    tl.store(out_ptr + tl.program_id(0), tl.max(v, axis=0))


@triton.jit
def _scalar_max_kernel(src_ptr, out_ptr, n, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    m = offs < n
    v = tl.load(src_ptr + offs, mask=m, other=0)
    tl.store(out_ptr, tl.max(v, axis=0))


def _max_count(counts, n):
    """Host value of the longest duplicate run (all-device reduction)."""
    dev = counts.device
    nt = triton.cdiv(n, _BLOCK)
    tiles = torch.empty(nt, dtype=torch.int32, device=dev)
    _tile_max_kernel[(nt,)](counts, tiles, n, BLOCK=_BLOCK)
    while tiles.numel() > 1024:
        m = triton.cdiv(tiles.numel(), 1024)
        nxt = torch.empty(m, dtype=torch.int32, device=dev)
        _tile_max_kernel[(m,)](tiles, nxt, tiles.numel(), BLOCK=1024)
        tiles = nxt
    out = torch.empty(1, dtype=torch.int32, device=dev)
    _scalar_max_kernel[(1,)](
        tiles,
        out,
        tiles.numel(),
        BLOCK=triton.next_power_of_2(tiles.numel()),
    )
    return int(out.item())


def coalesce(self):
    logger.debug("GEMS_KUNLUNXIN COALESCE")
    if self.layout != torch.sparse_coo:
        raise RuntimeError(
            "coalesce expected sparse coordinate tensor layout but got "
            f"{self.layout}"
        )
    if self.dense_dim() != 0:
        raise NotImplementedError("coalesce with dense dimensions is not implemented")

    values = self._values()
    vdt = values.dtype
    if vdt in _FP8 or (vdt not in _F32_DT and vdt not in _F64_DT and vdt not in _I_DT):
        raise NotImplementedError(f'"coalesce_sparse_cuda" not implemented for {vdt!r}')

    if self.is_coalesced() or self._nnz() == 0:
        return self

    shape = tuple(int(d) for d in self.shape)
    S = self.sparse_dim()
    n = self._nnz()
    dev = self.device

    if vdt in _F32_DT:
        adt = torch.float32
    elif vdt in _F64_DT:
        adt = torch.float64
    else:
        adt = torch.int64

    K = 1
    for d in shape:
        K *= d
    key64 = K >= (1 << 31)
    dims = list(shape) + [0] * (5 - len(shape))
    D1, D2, D3, D4 = dims[1], dims[2], dims[3], dims[4]
    is_bool = vdt == torch.bool

    indices = self._indices()
    grid = (triton.cdiv(n, _BLOCK),)

    with torch_device_fn.device(dev):
        keys = torch.empty(n, dtype=torch.int64 if key64 else torch.int32, device=dev)
        if key64:
            _linear_key_i64_kernel[grid](
                indices, keys, n, S=S, D1=D1, D2=D2, D3=D3, D4=D4, BLOCK=_BLOCK
            )
        else:
            _linear_key_i32_kernel[grid](
                indices, keys, n, S=S, D1=D1, D2=D2, D3=D3, D4=D4, BLOCK=_BLOCK
            )

        sk, order = sort_stable(keys, stable=True, dim=0, descending=False)
        uniq, _, counts = unique_consecutive(
            sk, return_inverse=False, return_counts=True
        )
        r = uniq.numel()

        v_src = values.view(torch.uint8) if is_bool else values
        svals = torch.empty(n, dtype=adt, device=dev)
        _gather_cast_kernel[grid](v_src, order, svals, n, BLOCK=_BLOCK)

        starts = cumsum(counts, 0) - counts
        max_count = _max_count(counts, r)
        acc = torch.empty(r, dtype=adt, device=dev)
        grid_g = (triton.cdiv(r, _GROUP_BLOCK),)
        chunks = max(1, triton.cdiv(max_count, _RUN_TILE))
        for c in range(chunks):
            _group_sum_kernel[grid_g](
                svals,
                starts,
                counts,
                acc,
                r,
                c * _RUN_TILE,
                GB=_GROUP_BLOCK,
                W=_RUN_TILE,
                ACCUM=c > 0,
            )

        out_values = torch.empty(r, dtype=torch.uint8 if is_bool else vdt, device=dev)
        _narrow_kernel[(triton.cdiv(r, _BLOCK),)](
            acc, out_values, r, IS_BOOL=is_bool, BLOCK=_BLOCK
        )
        out_indices = torch.empty((S, r), dtype=torch.int64, device=dev)
        _decode_key_kernel[(triton.cdiv(r, _BLOCK),)](
            uniq,
            out_indices,
            r,
            S=S,
            D1=D1,
            D2=D2,
            D3=D3,
            D4=D4,
            BLOCK=_BLOCK,
        )

    if is_bool:
        out_values = out_values.view(torch.bool)
    return torch.sparse_coo_tensor(
        out_indices, out_values, shape, device=dev, is_coalesced=True
    )
