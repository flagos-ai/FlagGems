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
"""GCU400 specialization of ``aten::_sparse_sum`` (all five overloads).

The shared implementation in ``flag_gems/ops/_sparse_sum.py`` assumes the
kernels can fold a float64 block.  This target cannot: ``fp64_enabled`` is
False, every ``tl.sum`` over a float64 block aborts the compiler
(``ReduceOpToGCU`` asserts that the reduce buffer is a memref) and even
loading a float64 buffer and truncating it to float32 fails to legalize
(``triton_gcu.elementwise_fusion_region``).  Float64 requests therefore run
the shared kernels on float32 and only the finished scalar/value buffer is
widened to float64 storage, which is the best precision this target offers.

The caller-supplied sparse ``out`` of ``.dim_out`` needs a second write: this
backend's sparse ``copy_`` grows ``nnz`` and copies the indices, but leaves
the destination value buffer empty when ``out`` starts at ``nnz == 0``.
Resizing the value storage to the result nnz and copying again delivers the
values.

Kernels and metadata helpers are imported from the shared implementation; only
the accumulator choice, the float64 storage widening and the ``out`` fill are
backend specific.
"""

import logging
import warnings

import torch
import triton

from flag_gems.ops.sparse_coo_tensor import sparse_coo_tensor
from flag_gems.ops.sparse_sum import (
    ACC_F32,
    ACC_I64,
    _check_coo,
    _int_table,
    _mask_bits,
    _normalize_dims,
    _numel,
    _ssum_count,
    _ssum_dense_sum,
    _ssum_emit,
    _ssum_reduce_rows,
    _ssum_scan,
    _ssum_scatter,
    _ssum_stage1,
    _ssum_stage2,
    _sum_result_dtype,
)
from flag_gems.runtime import torch_device_fn

logger = logging.getLogger(__name__)

_F32_ACC_DTYPES = {torch.float16, torch.bfloat16, torch.float32}
# Payload dtypes whose buffers the kernels cannot read on this target.
_UNREADABLE_DTYPES = (torch.float64, torch.complex128)


def _acc_mode(dtype):
    """Return ``(mode, accumulator_dtype)`` for values of ``dtype``.

    Float64 and complex payloads accumulate in float32: the target has no
    float64 arithmetic, and both would otherwise select the float64 reduce.
    """
    if dtype in _F32_ACC_DTYPES:
        return ACC_F32, torch.float32
    if dtype == torch.float64 or dtype.is_complex:
        return ACC_F32, torch.float32
    return ACC_I64, torch.int64


def _kernel_readable(values):
    """Narrow float64 payloads so a kernel can read them.

    Storage stays float64; only the accumulate-side copy is narrowed, and the
    result is widened back by the caller (see ``_result_dtype``).
    """
    if values.dtype == torch.float64:
        return values.to(torch.float32)
    if values.dtype == torch.complex128:
        return values.to(torch.complex64)
    return values


def _reduce_values(values, out_dtype=None):
    """``values.sum(out_dtype)`` over the whole value buffer.

    Mirrors the shared implementation except that a float64 request is
    accumulated in float32 and only the final scalar is widened: the requested
    dtype still drives the result dtype, but no float64 arithmetic runs.
    """
    values = values.contiguous()
    # Result dtype comes from the declared payload/request, before narrowing.
    total = _sum_result_dtype(values.dtype, out_dtype)
    acc_source = out_dtype if out_dtype is not None else values.dtype
    if acc_source.is_complex:
        # Complex sum = separate sums of the real and imag lanes.  The lanes
        # are reduced in float32 (complex128 lanes would need float64) and the
        # pair is assembled as complex64 before the final widening.
        lane_dtype = torch.float64 if acc_source == torch.complex128 else torch.float32
        lanes = values.view(lane_dtype).reshape(-1, 2)
        real = _reduce_values(lanes[:, 0].contiguous(), torch.float32)
        imag = _reduce_values(lanes[:, 1].contiguous(), torch.float32)
        pair = torch.empty(2, dtype=torch.float32, device=values.device)
        pair[0].copy_(real)
        pair[1].copy_(imag)
        result_dtype = (
            torch.complex128 if lane_dtype == torch.float64 else torch.complex64
        )
        return pair.view(torch.complex64).squeeze(0).to(result_dtype).to(total)
    values = _kernel_readable(values)
    mode, acc_dtype = _acc_mode(acc_source)
    num = values.numel()
    device = values.device
    with torch_device_fn.device(device):
        if num == 0:
            out = torch.zeros((), dtype=acc_dtype, device=device)
        else:
            # Two-stage reduction: 1024 elements per program keeps the
            # partial-sum buffer (num / 1024) small enough for stage 2.
            block = 1024
            mid_num = triton.cdiv(num, block)
            mid = torch.empty(mid_num, dtype=acc_dtype, device=device)
            _ssum_stage1[(mid_num,)](values, mid, num, BLOCK=block, MODE=mode)
            out = torch.empty((), dtype=acc_dtype, device=device)
            _ssum_stage2[(1,)](
                mid, out, mid_num, BLOCK=triton.next_power_of_2(mid_num), MODE=mode
            )
    return out.to(total)


def _reduce_entry_axis(values, out_shape):
    """Reduce the stored-entry axis of a ``(nnz, *out_shape)`` value block."""
    values = _kernel_readable(values.contiguous())
    out_num = _numel(out_shape)
    out_dtype = _sum_result_dtype(values.dtype, None)
    mode, acc_dtype = _acc_mode(values.dtype)
    nnz = values.shape[0]
    device = values.device
    with torch_device_fn.device(device):
        out = torch.zeros(out_num, dtype=acc_dtype, device=device)
        if nnz and out_num:
            # Columns per program for the entry-axis reduction; 256 keeps the
            # 64-row tile (BLOCK_N below) inside a 16K-element register block.
            block_c = 256
            _ssum_reduce_rows[(triton.cdiv(out_num, block_c),)](
                values, out, nnz, out_num, BLOCK_N=64, BLOCK_C=block_c
            )
    return out.view(out_shape).to(out_dtype)


def _sum_dense_dims(values, dense_shape, sum_dense, keep_dense):
    """Sum the requested dense dims, keeping the other dims in place."""
    out_shape = [dense_shape[d] for d in keep_dense]
    dense_num = _numel(dense_shape)
    out_num = _numel(out_shape)
    value_dtype = values.dtype
    _, acc_dtype = _acc_mode(values.dtype)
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
                # Each program walks one stored dense block; 256 elements per
                # pass keeps two register vectors live (value + position).
                BLOCK=256,
            )
    # Float payloads stay in the float32 accumulator: narrowing the per-entry
    # dense sums back to float16/bfloat16 here would round every entry before
    # the projection and add a second rounding on top of the final one.
    # Integer payloads keep the shared modular narrowing.
    if acc_dtype != torch.float32:
        return out.view(nnz, *out_shape).to(value_dtype)
    return out.view(nnz, *out_shape)


def _project(self, dims, dtype, op_name, result_dtype=None):
    """Shared body of ``.dim``, ``.dim_dtype`` and ``.dim_out``.

    ``dtype`` is the accumulate-side payload dtype (never float64 on this
    target); ``result_dtype`` is the declared result dtype, which may be
    float64 and is applied as a storage cast at the end.
    """
    _check_coo(self, op_name)
    ndim = self.dim()
    sparse_dim = self.sparse_dim()
    dims = _normalize_dims(dims, ndim)
    shape = list(self.shape)
    dense_shape = list(self._values().shape[1:])
    sum_sparse = [d for d in dims if d < sparse_dim]
    sum_dense = [d - sparse_dim for d in dims if d >= sparse_dim]
    # ``_ssum_scatter`` folds every stored entry into its kept coordinate with
    # atomics, so duplicate and unordered input is merged by the kernels and
    # the emitted output is sorted by key (coalesced).  Only the pass-through
    # case (no sparse dim summed) still needs ATen's coalesce -- it keeps the
    # input's own indices.
    coalesced = self if sum_sparse else self.coalesce()
    values = coalesced._values()
    declared_dtype = values.dtype if result_dtype is None else result_dtype
    if dtype is not None and values.dtype != dtype:
        values = _kernel_readable(values).to(dtype)
    else:
        values = _kernel_readable(values)
    keep_dims = [d for d in range(ndim) if d not in dims]
    keep_sparse = [d for d in keep_dims if d < sparse_dim]
    keep_dense = [d - sparse_dim for d in keep_dims if d >= sparse_dim]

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
            return _reduce_values(values, None).to(declared_dtype)
        return _reduce_entry_axis(values, out_dense_shape).to(declared_dtype)

    if not sum_sparse:
        # Only dense dims were reduced; the sparse structure is untouched.
        sizes = tuple([shape[d] for d in keep_sparse] + out_dense_shape)
        return sparse_coo_tensor(
            indices,
            values.to(declared_dtype),
            size=sizes,
            device=device,
            is_coalesced=True,
        )

    dense_num = _numel(out_dense_shape)
    if nnz:
        if not values.is_contiguous():
            values = values.contiguous()
        if not indices.is_contiguous():
            indices = indices.contiguous()

    keep_mask = _mask_bits([d in keep_sparse for d in range(sparse_dim)])
    strides = [0] * sparse_dim
    key_space = 1
    for d in reversed(range(sparse_dim)):
        if d in keep_sparse:
            strides[d] = key_space
            key_space *= shape[d]
    stride_table = _int_table(strides, device)
    _, acc_dtype = _acc_mode(values.dtype)
    # 1024 keys per program: one block covers a typical kept-dim extent
    # (<= 1024 rows/cols) in a single pass, keeping the count/scan arrays tiny.
    block = 1024
    num_blocks = max(1, triton.cdiv(key_space, block))
    with torch_device_fn.device(device):
        acc = torch.zeros(key_space * dense_num, dtype=acc_dtype, device=device)
        flag = torch.zeros(key_space, dtype=torch.int32, device=device)
        if nnz:
            _ssum_scatter[(triton.cdiv(nnz, block),)](
                indices,
                values,
                acc,
                flag,
                nnz,
                stride_table,
                DENSE_NUM=dense_num,
                KEEP_MASK=keep_mask,
                SPARSE_DIM=sparse_dim,
                BLOCK=block,
            )
        counts = torch.empty(num_blocks, dtype=torch.int32, device=device)
        bases = torch.empty(num_blocks, dtype=torch.int32, device=device)
        _ssum_count[(num_blocks,)](flag, counts, key_space, BLOCK=block)
        _ssum_scan[(1,)](counts, bases, num_blocks, BLOCK=block)
        # The exact output nnz is needed to allocate the result; take it from
        # the last base + last count through a single-element read instead of
        # an extra ``counts.sum()`` reduction kernel followed by a sync.
        out_nnz = int((bases[-1] + counts[-1]).item())
        kept = len(keep_sparse)
        out_indices = torch.empty(kept, out_nnz, dtype=torch.int64, device=device)
        out_values = torch.empty(out_nnz * dense_num, dtype=acc_dtype, device=device)
        if out_nnz:
            _ssum_emit[(num_blocks,)](
                flag,
                acc,
                out_indices,
                out_values,
                bases,
                key_space,
                out_nnz,
                stride_table,
                DENSE_NUM=dense_num,
                KEEP_MASK=keep_mask,
                SPARSE_DIM=sparse_dim,
                BLOCK=block,
            )
    sizes = tuple([shape[d] for d in keep_sparse] + out_dense_shape)
    out_values = out_values.view(out_nnz, *out_dense_shape).to(declared_dtype)
    return sparse_coo_tensor(
        out_indices, out_values, size=sizes, device=device, is_coalesced=True
    )


def _fill_sparse_out(out, result):
    """Write ``result`` into a caller-supplied sparse COO tensor.

    The backend's sparse ``copy_`` grows ``nnz`` and copies the indices but
    leaves the destination value buffer empty when ``out`` starts at
    ``nnz == 0``.  Resizing the value storage to the result nnz and copying
    again completes the write.  An ``out`` that is already sized (matching
    nnz) is filled by the first copy.
    """
    out.copy_(result)
    if out._values().shape != result._values().shape:
        out._values().resize_(result._values().shape)
        out.copy_(result)
    out._coalesced_(True)
    return out


def sparse_sum(self):
    logger.debug("GEMS_ENFLAME_GCU400 SPARSE_SUM")
    _check_coo(self, "_sparse_sum")
    return _reduce_values(self.coalesce()._values(), None)


def _sparse_sum_dtype(self, *, dtype):
    logger.debug("GEMS_ENFLAME_GCU400 _SPARSE_SUM.DTYPE")
    _check_coo(self, "_sparse_sum.dtype")
    return _reduce_values(self.coalesce()._values(), dtype)


def _sparse_sum_dim(self, dim):
    logger.debug("GEMS_ENFLAME_GCU400 _SPARSE_SUM.DIM")
    return _project(self, dim, None, "_sparse_sum.dim")


def _sparse_sum_dim_dtype(self, dim, *, dtype):
    logger.debug("GEMS_ENFLAME_GCU400 _SPARSE_SUM.DIM_DTYPE")
    # A float64 request accumulates in float32 and widens the result.
    compute_dtype = torch.float32 if dtype == torch.float64 else dtype
    return _project(
        self, dim, compute_dtype, "_sparse_sum.dim_dtype", result_dtype=dtype
    )


def _sparse_sum_dim_out(self, dim, *, out):
    logger.debug("GEMS_ENFLAME_GCU400 _SPARSE_SUM.DIM_OUT")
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
        # aten resizes a dense ``out`` in place (a deprecated behaviour); the
        # sparse backends have no resize_.  Dense: resize the caller's tensor
        # in place so the values land in the caller's storage (native
        # semantics).  Sparse: raise, matching the missing resize_ backend.
        if out.layout == torch.sparse_coo:
            raise NotImplementedError(
                "Could not run 'aten::resize_' with arguments from the "
                "'Sparse" + str(out.device.type).upper() + "' backend."
            )
        out.resize_(result.shape)
    if out.layout == torch.sparse_coo:
        return _fill_sparse_out(out, result)
    return out.copy_(result)


def _sparse_sum(self):
    warnings.warn(
        "_sparse_sum is deprecated "
        "and will be removed in a future release; "
        "use sparse_sum instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return sparse_sum(self)
