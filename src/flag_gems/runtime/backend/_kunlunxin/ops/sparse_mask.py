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
"""Kunlunxin override of ``aten::sparse_mask``.

The generic implementation is correct on CUDA but has two problems on the
P800/XPU stack:

1. Its sparse-COO-``self`` path calls ``triton_coalesce`` and then a key
   binary search.  On this backend the coalesce kernel either overflows the
   unified SRAM (``OutOfResources``) or, once that is worked around, crashes
   the flagtree compiler in ``_sparse_lookup_gather_kernel``.  This override
   instead materialises ``self`` into a dense scratch buffer with a Triton
   zero-fill + scatter and then gathers the mask coordinates out of it.
2. Its dense gather launches 128-element programs.  On P800 every program
   has a fixed launch cost, which dominates for the benchmark-sized masks.
   The gather/scatter kernels here use a wide 1-D program whose block size is
   chosen by nnz.

Reference contract preserved from the generic implementation:

* the result is a sparse COO tensor with the mask's indices and
  ``is_coalesced()`` state;
* hybrid masks (``mask.sparse_dim() < self.dim()``) gather a trailing dense
  block, as ``aten::sparse_mask`` does;
* non-COO sparse ``self`` falls back to a dense materialisation;
* both the direct and the ``out=`` call form propagate autograd;
* ``out=`` copies into the caller buffer (``out.copy_``), keeping its
  storage/identity.

The sparse output is produced *inside* the custom autograd Function.  The
generic code builds it outside via ``torch.sparse_coo_tensor`` and that
factory's native autograd node has no kernel on this stack, which is why the
backward pass used to fail with "invalid device function".
"""

import logging

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

__all__ = ["sparse_mask", "sparse_mask_out"]

_MAX_DIM = 8
_NUM_WARPS = 4
# Wide programs: the gather is pure streaming; a 128-element program makes the
# per-program launch cost dominate.  2048/4096 is the best measured split.
_GATHER_BLOCK = 4096
_GATHER_BLOCK_SMALL = 2048
_GATHER_LARGE_NNZ = 204800
_FILL_BLOCK = 4096
_ND_BLOCK = 128
_ND_BLOCK_D = 128


@triton.jit
def _pick(k: tl.constexpr, a0, a1, a2, a3, a4, a5, a6, a7):
    if k == 0:
        return a0
    elif k == 1:
        return a1
    elif k == 2:
        return a2
    elif k == 3:
        return a3
    elif k == 4:
        return a4
    elif k == 5:
        return a5
    elif k == 6:
        return a6
    else:
        return a7


@triton.jit
def _gather1_kernel(
    idx_ptr,
    src_ptr,
    out_ptr,
    nnz,
    istride,
    s0,
    s1,
    s2,
    s3,
    s4,
    s5,
    s6,
    s7,
    NDIM: tl.constexpr,
    I32: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Gather one source element per stored index into a contiguous buffer."""
    pid = tl.program_id(0)
    j = pid * BLOCK + tl.arange(0, BLOCK)
    m = j < nnz
    strides = (s0, s1, s2, s3, s4, s5, s6, s7)
    if I32:
        off = tl.zeros((BLOCK,), dtype=tl.int32)
        for t in tl.static_range(NDIM):
            i = tl.load(idx_ptr + t * istride + j, mask=m, other=0)
            off += i.to(tl.int32) * strides[t]
    else:
        off = tl.zeros((BLOCK,), dtype=tl.int64)
        for t in tl.static_range(NDIM):
            i = tl.load(idx_ptr + t * istride + j, mask=m, other=0)
            off += i.to(tl.int64) * strides[t]
    v = tl.load(src_ptr + off, mask=m, other=0)
    tl.store(out_ptr + j, v, mask=m)


@triton.jit
def _scatter1_kernel(
    idx_ptr,
    src_ptr,
    out_ptr,
    nnz,
    istride,
    s0,
    s1,
    s2,
    s3,
    s4,
    s5,
    s6,
    s7,
    NDIM: tl.constexpr,
    I32: tl.constexpr,
    ACC: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Scatter one source element per stored index into a dense buffer."""
    pid = tl.program_id(0)
    j = pid * BLOCK + tl.arange(0, BLOCK)
    m = j < nnz
    strides = (s0, s1, s2, s3, s4, s5, s6, s7)
    if I32:
        off = tl.zeros((BLOCK,), dtype=tl.int32)
        for t in tl.static_range(NDIM):
            i = tl.load(idx_ptr + t * istride + j, mask=m, other=0)
            off += i.to(tl.int32) * strides[t]
    else:
        off = tl.zeros((BLOCK,), dtype=tl.int64)
        for t in tl.static_range(NDIM):
            i = tl.load(idx_ptr + t * istride + j, mask=m, other=0)
            off += i.to(tl.int64) * strides[t]
    v = tl.load(src_ptr + j, mask=m, other=0)
    if ACC:
        tl.atomic_add(out_ptr + off, v, mask=m)
    else:
        tl.store(out_ptr + off, v, mask=m)


@triton.jit
def _zero_fill_kernel(ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    o = pid * BLOCK + tl.arange(0, BLOCK)
    tl.store(ptr + o, tl.zeros((BLOCK,), dtype=ptr.dtype.element_ty), mask=o < n)


def _linear_strides(shape):
    strides = [1] * len(shape)
    run = 1
    for k in range(len(shape) - 1, -1, -1):
        strides[k] = run
        run *= int(shape[k])
    return strides


def _pad8(values):
    values = [int(v) for v in values]
    return values + [0] * (_MAX_DIM - len(values))


@triton.jit
def _gather_nd_kernel(
    idx_ptr,
    src_ptr,
    out_ptr,
    nnz,
    istride,
    s0,
    s1,
    s2,
    s3,
    s4,
    s5,
    s6,
    s7,
    d0,
    d1,
    d2,
    d3,
    d4,
    d5,
    d6,
    d7,
    z0,
    z1,
    z2,
    z3,
    z4,
    z5,
    z6,
    z7,
    D,
    P: tl.constexpr,
    Q: tl.constexpr,
    BLOCK_I: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Hybrid-mask gather: one dense trailing block per stored mask entry."""
    pid = tl.program_id(0)
    offs_i = pid * BLOCK_I + tl.arange(0, BLOCK_I)
    mask_i = offs_i < nnz
    base = tl.zeros([BLOCK_I], dtype=tl.int64)
    for k in tl.static_range(P):
        ik = tl.load(idx_ptr + k * istride + offs_i, mask=mask_i, other=0)
        base += ik.to(tl.int64) * _pick(k, s0, s1, s2, s3, s4, s5, s6, s7).to(tl.int64)
    row = offs_i.to(tl.int64) * D
    for od in range(0, D, BLOCK_D):
        offs_d = od + tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        rem = offs_d.to(tl.int64)
        lin = tl.zeros([BLOCK_D], dtype=tl.int64)
        for q in tl.static_range(Q):
            sz = _pick(q, z0, z1, z2, z3, z4, z5, z6, z7).to(tl.int64)
            st = _pick(q, d0, d1, d2, d3, d4, d5, d6, d7).to(tl.int64)
            lin += (rem % sz) * st
            rem = rem // sz
        m2 = mask_i[:, None] & mask_d[None, :]
        v = tl.load(src_ptr + base[:, None] + lin[None, :], mask=m2, other=0)
        tl.store(
            out_ptr + row[:, None] + offs_d[None, :].to(tl.int64),
            v,
            mask=m2,
        )


@triton.jit
def _scatter_nd_kernel(
    idx_ptr,
    src_ptr,
    out_ptr,
    nnz,
    istride,
    s0,
    s1,
    s2,
    s3,
    s4,
    s5,
    s6,
    s7,
    d0,
    d1,
    d2,
    d3,
    d4,
    d5,
    d6,
    d7,
    z0,
    z1,
    z2,
    z3,
    z4,
    z5,
    z6,
    z7,
    D,
    P: tl.constexpr,
    Q: tl.constexpr,
    ACC: tl.constexpr,
    BLOCK_I: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Hybrid-mask scatter: one dense trailing block per stored mask entry."""
    pid = tl.program_id(0)
    offs_i = pid * BLOCK_I + tl.arange(0, BLOCK_I)
    mask_i = offs_i < nnz
    base = tl.zeros([BLOCK_I], dtype=tl.int64)
    for k in tl.static_range(P):
        ik = tl.load(idx_ptr + k * istride + offs_i, mask=mask_i, other=0)
        base += ik.to(tl.int64) * _pick(k, s0, s1, s2, s3, s4, s5, s6, s7).to(tl.int64)
    row = offs_i.to(tl.int64) * D
    for od in range(0, D, BLOCK_D):
        offs_d = od + tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        rem = offs_d.to(tl.int64)
        lin = tl.zeros([BLOCK_D], dtype=tl.int64)
        for q in tl.static_range(Q):
            sz = _pick(q, z0, z1, z2, z3, z4, z5, z6, z7).to(tl.int64)
            st = _pick(q, d0, d1, d2, d3, d4, d5, d6, d7).to(tl.int64)
            lin += (rem % sz) * st
            rem = rem // sz
        m2 = mask_i[:, None] & mask_d[None, :]
        v = tl.load(
            src_ptr + row[:, None] + offs_d[None, :].to(tl.int64),
            mask=m2,
            other=0,
        )
        if ACC:
            tl.atomic_add(out_ptr + base[:, None] + lin[None, :], v, mask=m2)
        else:
            tl.store(out_ptr + base[:, None] + lin[None, :], v, mask=m2)


def _block_for(nnz):
    return _GATHER_BLOCK if nnz >= _GATHER_LARGE_NNZ else _GATHER_BLOCK_SMALL


def _i32(numel):
    return int(numel) < 2147483647


def _prod(values):
    out = 1
    for value in values:
        out *= int(value)
    return out


def _gather_1d(indices, source, out, nnz, strides):
    block = _block_for(nnz)
    _gather1_kernel[(triton.cdiv(nnz, block),)](
        indices,
        source,
        out,
        nnz,
        int(indices.stride(0)),
        *_pad8(strides),
        NDIM=len(strides),
        I32=_i32(source.numel()),
        BLOCK=block,
        num_warps=_NUM_WARPS,
    )


def _gather_nd(
    indices, source, out, nnz, sparse_strides, dense_strides, dense_sizes, D
):
    grid = (triton.cdiv(nnz, _ND_BLOCK),)
    # The kernel decomposes the row-major dense offset from the last axis
    # backwards; pass the trailing geometry in reverse order so multi-axis
    # dense blocks map to the correct strides.
    _gather_nd_kernel[grid](
        indices,
        source,
        out,
        nnz,
        int(indices.stride(0)),
        *_pad8(sparse_strides),
        *_pad8(list(reversed(dense_strides))),
        *_pad8(list(reversed(dense_sizes))),
        D,
        P=len(sparse_strides),
        Q=len(dense_sizes),
        BLOCK_I=_ND_BLOCK,
        BLOCK_D=_ND_BLOCK_D,
        num_warps=_NUM_WARPS,
    )


def _scatter_1d(indices, source, out, nnz, strides, acc=False):
    block = _block_for(nnz)
    _scatter1_kernel[(triton.cdiv(nnz, block),)](
        indices,
        source,
        out,
        nnz,
        int(indices.stride(0)),
        *_pad8(strides),
        NDIM=len(strides),
        I32=_i32(out.numel()),
        ACC=acc,
        BLOCK=block,
        num_warps=_NUM_WARPS,
    )


def _scatter_nd(
    indices, source, out, nnz, sparse_strides, dense_strides, dense_sizes, D, acc=False
):
    grid = (triton.cdiv(nnz, _ND_BLOCK),)
    # Mirror _gather_nd: decompose row-major dense offsets from the last axis.
    _scatter_nd_kernel[grid](
        indices,
        source,
        out,
        nnz,
        int(indices.stride(0)),
        *_pad8(sparse_strides),
        *_pad8(list(reversed(dense_strides))),
        *_pad8(list(reversed(dense_sizes))),
        D,
        P=len(sparse_strides),
        Q=len(dense_sizes),
        ACC=acc,
        BLOCK_I=_ND_BLOCK,
        BLOCK_D=_ND_BLOCK_D,
        num_warps=_NUM_WARPS,
    )


def _contiguous_index(indices):
    if indices.dim() != 2:
        indices = indices.reshape(-1, indices.shape[-1])
    return indices if indices.is_contiguous() else indices.contiguous()


def _mask_indices(mask):
    indices = mask._indices()
    if indices.dim() != 2:
        indices = indices.reshape(mask.sparse_dim(), -1)
    return _contiguous_index(indices)


class _SparseMaskDense(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, dense_self, indices, sizes, sparse_dim, dense_dim, dense_sizes, coalesced
    ):
        nnz = int(indices.shape[1])
        values = torch.empty(
            (nnz,) + tuple(dense_sizes),
            dtype=dense_self.dtype,
            device=dense_self.device,
        )
        if nnz > 0:
            if dense_dim == 0:
                _gather_1d(
                    indices,
                    dense_self,
                    values,
                    nnz,
                    [dense_self.stride(k) for k in range(sparse_dim)],
                )
            else:
                D = _prod(dense_sizes)
                _gather_nd(
                    indices,
                    dense_self,
                    values,
                    nnz,
                    [dense_self.stride(k) for k in range(sparse_dim)],
                    [dense_self.stride(sparse_dim + k) for k in range(dense_dim)],
                    dense_sizes,
                    D,
                )
        ctx.save_for_backward(indices)
        ctx.sizes = tuple(sizes)
        ctx.sparse_dim = sparse_dim
        ctx.dense_dim = dense_dim
        ctx.dense_sizes = tuple(dense_sizes)
        ctx.kernel_dtype = dense_self.dtype
        # Sparse COO assembly is metadata-only (indices + values).
        return torch.sparse_coo_tensor(  # allow-torch-compute
            indices, values, tuple(sizes), is_coalesced=bool(coalesced)
        )

    @staticmethod
    def backward(ctx, grad):
        grad_indices, grad_values, grad_coalesced = _grad_coo(grad)
        grad_values = grad_values.contiguous()
        grad_self = torch.zeros(
            ctx.sizes, dtype=ctx.kernel_dtype, device=grad_values.device
        )
        nnz = int(grad_indices.shape[1])
        if nnz > 0 and grad_values.numel() > 0:
            linear = _linear_strides(ctx.sizes)
            if ctx.dense_dim == 0:
                _scatter_1d(
                    grad_indices,
                    grad_values.reshape(-1),
                    grad_self,
                    nnz,
                    linear[: ctx.sparse_dim],
                    acc=not grad_coalesced,
                )
            else:
                D = _prod(ctx.dense_sizes)
                _scatter_nd(
                    grad_indices,
                    grad_values,
                    grad_self,
                    nnz,
                    linear[: ctx.sparse_dim],
                    linear[ctx.sparse_dim :],
                    ctx.dense_sizes,
                    D,
                    acc=not grad_coalesced,
                )
        return grad_self, None, None, None, None, None, None


def _grad_coo(grad):
    """Return ``(indices, values, coalesced)`` for a COO gradient.

    The incoming gradient may store only a strict subset of the mask
    coordinates (or store them in another order).  Scattering by its own
    coordinates, not by the mask's coordinates/count, keeps the gradient
    aligned with the forward gather.
    """
    if grad.layout != torch.sparse_coo:
        raise RuntimeError(
            "sparse_mask backward expects a sparse COO gradient, got "
            f"layout {grad.layout}"
        )
    indices = grad._indices()
    if indices.dim() != 2:
        indices = indices.reshape(grad.sparse_dim(), -1)
    return (
        _contiguous_index(indices),
        grad._values(),
        bool(grad.is_coalesced()),
    )


class _SparseMaskSparse(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        self_values,
        self_indices,
        mask_indices,
        self_shape,
        self_sparse_dim,
        mask_sparse_dim,
        mask_dense_sizes,
        coalesced,
    ):
        nnz_m = int(mask_indices.shape[1])
        buf, kernel_dtype = _dense_scratch_values(self_values, self_indices, self_shape)
        D = _prod(mask_dense_sizes)
        out = torch.empty(
            (nnz_m,) + tuple(mask_dense_sizes), dtype=kernel_dtype, device=buf.device
        )
        if nnz_m > 0:
            linear = _linear_strides(self_shape)
            if D == 1:
                _gather_1d(mask_indices, buf, out, nnz_m, linear[:mask_sparse_dim])
            else:
                _gather_nd(
                    mask_indices,
                    buf,
                    out,
                    nnz_m,
                    linear[:mask_sparse_dim],
                    linear[mask_sparse_dim:],
                    mask_dense_sizes,
                    D,
                )
        ctx.save_for_backward(self_indices, mask_indices)
        ctx.self_shape = tuple(self_shape)
        ctx.self_sparse_dim = int(self_sparse_dim)
        ctx.mask_sparse_dim = int(mask_sparse_dim)
        ctx.mask_dense_sizes = tuple(mask_dense_sizes)
        ctx.kernel_dtype = kernel_dtype
        if self_values.dtype is torch.bool:
            out = out.view(torch.bool)
        # Sparse COO assembly is metadata-only (indices + values).
        return torch.sparse_coo_tensor(  # allow-torch-compute
            mask_indices, out, tuple(self_shape), is_coalesced=bool(coalesced)
        )

    @staticmethod
    def backward(ctx, grad):
        self_indices, _mask_indices = ctx.saved_tensors
        grad_indices, grad_values, grad_coalesced = _grad_coo(grad)
        grad_values = grad_values.contiguous()
        nnz_s = int(self_indices.shape[1])
        grad_dense = torch.zeros(
            ctx.self_shape, dtype=grad_values.dtype, device=grad_values.device
        )
        D = _prod(ctx.mask_dense_sizes)
        linear = _linear_strides(ctx.self_shape)
        nnz = int(grad_indices.shape[1])
        if nnz > 0 and grad_values.numel() > 0:
            if D == 1:
                _scatter_1d(
                    grad_indices,
                    grad_values.reshape(-1),
                    grad_dense,
                    nnz,
                    linear[: ctx.mask_sparse_dim],
                    acc=not grad_coalesced,
                )
            else:
                _scatter_nd(
                    grad_indices,
                    grad_values,
                    grad_dense,
                    nnz,
                    linear[: ctx.mask_sparse_dim],
                    linear[ctx.mask_sparse_dim :],
                    ctx.mask_dense_sizes,
                    D,
                    acc=not grad_coalesced,
                )
        out = torch.zeros(
            (nnz_s,) + tuple(ctx.self_shape[ctx.self_sparse_dim :]),
            dtype=grad_values.dtype,
            device=grad_values.device,
        )
        if nnz_s > 0:
            self_dense_sizes = tuple(ctx.self_shape[ctx.self_sparse_dim :])
            if not self_dense_sizes:
                _gather_1d(
                    self_indices,
                    grad_dense,
                    out,
                    nnz_s,
                    linear[: ctx.self_sparse_dim],
                )
            else:
                _gather_nd(
                    self_indices,
                    grad_dense,
                    out,
                    nnz_s,
                    linear[: ctx.self_sparse_dim],
                    linear[ctx.self_sparse_dim :],
                    self_dense_sizes,
                    _prod(self_dense_sizes),
                )
        return out, None, None, None, None, None, None, None


def _dense_scratch_values(self_values, self_indices, shape):
    """Materialise ``self_values``/``self_indices`` into a row-major buffer."""
    values = self_values.contiguous()
    if values.dtype is torch.bool:
        values = values.view(torch.uint8)
    numel = _prod(shape)
    buf = torch.empty(numel, dtype=values.dtype, device=values.device)
    _zero_fill_kernel[(triton.cdiv(numel, _FILL_BLOCK),)](
        buf, numel, BLOCK=_FILL_BLOCK, num_warps=_NUM_WARPS
    )
    nnz = int(self_indices.shape[1])
    if nnz > 0:
        sparse_dim = len(shape) - (values.dim() - 1)
        dense_sizes = tuple(int(s) for s in shape[sparse_dim:])
        linear = _linear_strides(shape)
        if not dense_sizes:
            _scatter_1d(
                self_indices,
                values.reshape(-1),
                buf,
                nnz,
                linear[:sparse_dim],
                acc=False,
            )
        else:
            _scatter_nd(
                self_indices,
                values,
                buf,
                nnz,
                linear[:sparse_dim],
                linear[sparse_dim:],
                dense_sizes,
                _prod(dense_sizes),
                acc=False,
            )
    return buf, values.dtype


def _sparse_self_values(self):
    """Return (coalesced indices, flattened value tensor, sparse_dim)."""
    sparse_self = self if self.is_coalesced() else self.coalesce()
    indices = _contiguous_index(sparse_self._indices())
    values = sparse_self.values().contiguous()
    return indices, values


def _result(self, mask):
    if mask.layout != torch.sparse_coo:
        raise RuntimeError(
            "sparse_mask expects a sparse COO mask tensor, got layout " f"{mask.layout}"
        )
    if tuple(self.shape) != tuple(mask.shape):
        raise RuntimeError(
            "sparse_mask(): operands have incompatible sizes; self has size "
            f"{list(self.shape)} but mask has size {list(mask.shape)}"
        )
    indices = _mask_indices(mask)
    sizes = tuple(mask.shape)
    sparse_dim = int(mask.sparse_dim())
    dense_sizes = tuple(int(s) for s in sizes[sparse_dim:])
    coalesced = bool(mask.is_coalesced())

    if self.layout == torch.sparse_coo:
        s_indices, s_values = _sparse_self_values(self)
        return _SparseMaskSparse.apply(
            s_values,
            s_indices,
            indices,
            sizes,
            int(self.sparse_dim()),
            sparse_dim,
            dense_sizes,
            coalesced,
        )

    dense_self = self if self.layout == torch.strided else self.to_dense()
    dense_dim = len(dense_sizes)
    return _SparseMaskDense.apply(
        dense_self,
        indices,
        sizes,
        sparse_dim,
        dense_dim,
        dense_sizes,
        coalesced,
    )


def sparse_mask(self, mask, out=None):
    logger.debug("GEMS_KUNLUNXIN SPARSE_MASK")
    if not isinstance(self, torch.Tensor) or not isinstance(mask, torch.Tensor):
        raise TypeError("sparse_mask expects two tensors")
    result = _result(self, mask)
    if out is None:
        return result
    if not isinstance(out, torch.Tensor):
        raise TypeError("sparse_mask out= must be a tensor")
    out.copy_(result)
    return out


def sparse_mask_out(self, mask, out):
    """``aten::sparse_mask.out`` overload."""
    logger.debug("GEMS_KUNLUNXIN SPARSE_MASK.OUT")
    return sparse_mask(self, mask, out=out)
