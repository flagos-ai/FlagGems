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
"""XPU-safe ``aten::_to_dense`` for sparse COO operands.

On this stack the stock CUDA SparseCUDA ``_to_dense`` kernel is not usable:
every ``coo.to_dense()`` call raises ``cudaErrorInvalidDeviceFunction``.
The dense image of a COO tensor is pure data movement, so this backend-local
override writes it with one Triton scatter over the stored entries (``rows``
are flattened with the row-major strides of the sparse dimensions).  It
handles arbitrary sparse rank and hybrid dense tails; duplicates of an
uncoalesced tensor are merged by ``coalesce()`` first (which is exact on this
backend).  CSR/CSC keep their working native SparseCsrCUDA kernel.

The registration is process-global and follows the ``ccol_indices_copy`` /
``adaptive_max_pool2d`` override pattern in this package.  ``_to_dense`` is
only reached from the reference/construction side, never from a FlagGems
operator kernel.
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)

_BLOCK = 128


@libentry()
@triton.jit(do_not_specialize=["nnz", "block", "sparse_dim", "total"])
def _coo_to_dense_kernel(
    indices_ptr,
    values_ptr,
    strides_ptr,
    dense_ptr,
    nnz,
    block,
    sparse_dim,
    total,
    BLOCK: tl.constexpr,
):
    """Scatter COO entries ``i`` into the flattened dense image.

    Entry ``i`` has a dense tail of ``block`` contiguous elements; its sparse
    coordinates form a linear element offset ``sum_s coord[s, i] * strides[s]``
    (the strides already include the dense tail).  The ``indices`` buffer is
    row-major ``(sparse_dim, nnz)``, ``values`` is row-major
    ``(nnz, *dense_tail)``.
    """
    pid = tl.program_id(0)
    e = pid * BLOCK + tl.arange(0, BLOCK)
    m = e < total
    e64 = e.to(tl.int64)
    nnz64 = nnz.to(tl.int64)
    block64 = block.to(tl.int64)
    entry = e64 // block64
    tail = e64 % block64
    off = tl.zeros((BLOCK,), dtype=tl.int64)
    for s in range(0, sparse_dim):
        s64 = s.to(tl.int64)
        stride = tl.load(strides_ptr + s64)
        coord = tl.load(indices_ptr + s64 * nnz64 + entry, mask=m, other=0).to(tl.int64)
        off += coord * stride
    value = tl.load(values_ptr + e64, mask=m, other=0.0)
    tl.store(
        dense_ptr + off + tail,
        value.to(dense_ptr.dtype.element_ty),
        mask=m,
    )


def _to_dense_impl(self, dtype=None, masked_grad=None):
    """Materialise a sparse COO tensor as a dense tensor on its device."""
    if self.layout != torch.sparse_coo:
        raise NotImplementedError(
            f"_to_dense: unsupported layout {self.layout} on kunlunxin"
        )
    out_dtype = dtype if dtype is not None else self.dtype
    shape = tuple(self.shape)

    if not self.is_coalesced():
        self = self.coalesce()

    sparse_dim = self.sparse_dim()
    indices = self._indices()
    values = self._values()
    if not indices.is_contiguous():
        indices = indices.contiguous()
    if not values.is_contiguous():
        values = values.contiguous()

    dense = torch.zeros(shape, dtype=out_dtype, device=self.device)
    nnz = int(values.shape[0])
    block = 1
    for extent in shape[sparse_dim:]:
        block *= extent
    total = nnz * block
    if total == 0:
        return dense

    # Row-major element stride of each sparse coordinate inside the dense
    # image's leading dimensions.
    strides = []
    running = block
    for extent in reversed(shape[:sparse_dim]):
        strides.append(running)
        running *= extent
    strides.reverse()
    strides_t = torch.tensor(strides, dtype=torch.int64, device=self.device)

    grid = (triton.cdiv(total, _BLOCK),)
    with torch_device_fn.device(self.device):
        _coo_to_dense_kernel[grid](
            indices,
            values,
            strides_t,
            dense,
            nnz,
            block,
            sparse_dim,
            total,
            BLOCK=_BLOCK,
        )
    return dense


_registration = torch.library.Library("aten", "IMPL")
_registration.impl("_to_dense", _to_dense_impl, "SparseCUDA", allow_override=True)
