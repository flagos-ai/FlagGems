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

import logging

import torch
import triton
import triton.language as tl

from flag_gems.ops._sparse_log_softmax import _strides
from flag_gems.ops._sparse_softmax_backward_data import _wrap_dim
from flag_gems.runtime import torch_device_fn

from ._sparse_softmax import (
    _bounds_from_sorted,
    _bw_dense_kernel,
    _bw_entry_kernel,
    _case_a_backward,
    _key_all_kernel,
    _plan,
    triton_coalesce,
)
from .sort import sort

logger = logging.getLogger(__name__)


@triton.jit
def _align_grad_kernel(G, YKEY, GKEY, ALIGNED, n, width, BLOCK: tl.constexpr):
    # Coalescing sorts each support independently. Look up each output
    # coordinate in the gradient without allocating a dense coordinate map.
    row = tl.program_id(0)
    key = tl.load(YKEY + row)
    lo = 0
    hi = n
    while lo < hi:
        mid = lo + (hi - lo) // 2
        smaller = tl.load(GKEY + mid) < key
        lo = tl.where(smaller, mid + 1, lo)
        hi = tl.where(smaller, hi, mid)
    # An insertion point past the end is not a readable row. Clamp the
    # address before loading, then zero unmatched rows explicitly.
    pos = tl.minimum(lo, n - 1).to(tl.int64)
    match = tl.load(GKEY + pos) == key
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    g = tl.load(G + pos * width + col, col < width, 0.0)
    tl.store(
        ALIGNED + row.to(tl.int64) * width + col, tl.where(match, g, 0.0), col < width
    )


def _make_keys(indices, shape, skip=-1):
    k, n = indices.shape
    weights = torch.tensor(
        _strides(shape[:k], skip=skip), dtype=torch.int64, device=indices.device
    )
    keys = torch.empty(n, dtype=torch.int64, device=indices.device)
    _key_all_kernel[(triton.cdiv(n, 512),)](indices, weights, keys, n, S=k, BLOCK=512)
    return keys


def _coalesce_rows(tensor):
    # The segmented sum in triton_coalesce reads each payload row with
    # unit stride. reshape alone can retain a non-unit last stride.
    if not tensor.is_coalesced() and not tensor._values().is_contiguous():
        tensor = torch.sparse_coo_tensor(
            tensor._indices(),
            tensor._values().contiguous(),
            tensor.shape,
            device=tensor.device,
        )
    return triton_coalesce(tensor)


def _align_grad(grad, indices, values, shape):
    if not grad._nnz():
        return torch.zeros_like(values)
    gi, gv, n = _coalesce_rows(grad)
    rows = indices.shape[1]
    width = values.numel() // rows
    block = min(256, triton.next_power_of_2(width))
    aligned = torch.empty_like(values)
    _align_grad_kernel[(rows, triton.cdiv(width, block))](
        gv,
        _make_keys(indices, shape),
        _make_keys(gi, shape),
        aligned,
        n,
        width,
        block,
    )
    return aligned


def _reduce_dense(cfg, grad, values, result):
    # Tile the inner dimension too. A single capped vector would silently
    # skip the tail when the softmax axis is not the last dense dimension.
    inner = cfg["inner"]
    block = min(cfg["B_I"], 32)
    for start in range(0, inner, block):
        _bw_dense_kernel[(cfg["nnz"] * cfg["outer"],)](
            grad.view(-1)[start:],
            values.view(-1)[start:],
            result.view(-1)[start:],
            cfg["outer"],
            cfg["L"],
            inner - start,
            cfg["stride_r"],
            cfg["stride_l"],
            cfg["outer_stride"],
            B_I=block,
        )


def _check_storage_size(tensor):
    # Launch dimensions and the coalescing and backward kernels' flat
    # offsets must fit signed int32. Only stored COO entries count.
    if max(tensor._values().numel(), tensor._indices().numel()) > 2**31 - 1:
        raise NotImplementedError("Sparse COO storage exceeds the 32-bit index range")


def _compute_backward(grad, output, dim, axis):
    if not output._values().numel():
        return output._indices()[:, :0], output._values()[:0]
    _check_storage_size(grad)
    _check_storage_size(output)
    indices, values, nnz = _coalesce_rows(output)
    result = torch.empty_like(values)
    shape = output.shape
    k = output.sparse_dim()
    g = _align_grad(grad, indices, values, shape)
    if dim < 0:
        # ATen uses an entry-local derivative for negative dimensions.
        _bw_entry_kernel[(triton.cdiv(values.numel(), 512),)](
            g, values, result, values.numel(), BLOCK=512
        )
        return indices, result
    if axis >= k:
        cfg = _plan(shape, k, axis, shape[k:], nnz, indices, values.dtype, True)
        _reduce_dense(cfg, g, values, result)
    else:
        width = values.numel() // nnz
        cfg = dict(
            nnz=nnz,
            m=width,
            group_bw=True,
            stride_r=width,
            B_D=min(triton.next_power_of_2(width), 32),
        )
        keys, cfg["perm"] = sort(_make_keys(indices, shape, skip=axis))
        cfg["bounds"], cfg["ngroups"] = _bounds_from_sorted(keys)
        cfg["all_single"] = cfg["ngroups"] == nnz
        _case_a_backward(cfg, g, values, result)
    return indices, result


def _sparse_softmax_backward_data(grad_output, output, dim, self, out=None):
    logger.debug("GEMS_KUNLUNXIN SPARSE_SOFTMAX_BACKWARD_DATA")
    if not grad_output.is_sparse or not output.is_sparse:
        raise NotImplementedError("Expected sparse COO grad and output")
    if (
        grad_output.shape != output.shape
        or grad_output.sparse_dim() != output.sparse_dim()
    ):
        raise RuntimeError("grad and output sizes and sparse dimensions must match")
    if grad_output.dtype != torch.float32 or output.dtype != grad_output.dtype:
        raise RuntimeError("Expected float32 grad and output")
    if grad_output.device != output.device:
        raise RuntimeError("grad and output must be on the same device")
    axis = _wrap_dim(int(dim), output.ndim)
    with torch_device_fn.device(output.device):
        indices, values = _compute_backward(grad_output, output, dim, axis)
        result = torch.sparse_coo_tensor(
            indices, values, output.shape, device=output.device, is_coalesced=True
        )
        if out is not None:
            out.copy_(result)
            return out
        return result


def _sparse_softmax_backward_data_out(grad_output, output, dim, self, *, out):
    logger.debug("GEMS_KUNLUNXIN SPARSE_SOFTMAX_BACKWARD_DATA_OUT")
    return _sparse_softmax_backward_data(grad_output, output, dim, self, out=out)
