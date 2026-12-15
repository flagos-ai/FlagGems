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

"""Triton implementation of ``aten::_sparse_bsc_tensor_unsafe``.

The unsafe BSC constructor assembles a ``torch.sparse_bsc`` layout tensor
from already-materialised ``(ccol_indices, row_indices, values)`` components
**without validating** the compressed-column / row indices — that is the only
difference from the validated ``torch.sparse_bsc_tensor`` constructor, whose
index checks are delegated to ``aten::_validate_sparse_bsc_tensor_args``.

There is no data-parallel arithmetic in the operator itself; the only
device-side work a call can request is the dtype conversion of the payload,
which the Triton ``_cast_kernel`` below performs before the native assembly.
Passing the converted values with the original ``dtype`` argument keeps the
native consistency check a no-op in the converted path.  Note the native
unsafe constructor performs no conversion itself — it requires
``values.dtype`` to already match the requested ``dtype`` — and it needs an
explicit ``device`` (it fails its internal device check when the kwarg is
omitted), both of which this wrapper handles.
"""

import logging

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

_COMPRESSED_UNSAFE = torch.ops.aten._sparse_compressed_tensor_unsafe
_COMPRESSED_UNSAFE_OP = _COMPRESSED_UNSAFE.default
_BSC_LAYOUT = torch.sparse_bsc

_BLOCK = 512


@triton.jit
def _cast_kernel(src_ptr, dst_ptr, n_elements, BLOCK: tl.constexpr):
    """Elementwise cast of the payload values into the requested dtype."""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(src_ptr + offs, mask=mask, other=0.0)
    tl.store(dst_ptr + offs, x.to(dst_ptr.dtype.element_ty), mask=mask)


def sparse_bsc_tensor_unsafe(
    ccol_indices,
    row_indices,
    values,
    size,
    *,
    dtype=None,
    layout=None,
    device=None,
    pin_memory=None,
):
    logger.debug("GEMS_ENFLAME_GCU400 SPARSE_BSC_TENSOR_UNSAFE")
    if dtype is None and device is None and pin_memory is None and layout is None:
        return _COMPRESSED_UNSAFE_OP(
            ccol_indices,
            row_indices,
            values,
            size,
            dtype=values.dtype,
            layout=_BSC_LAYOUT,
            device=values.device,
        )

    out_values = values
    if dtype is not None and out_values.dtype != dtype:
        out_values = torch.empty(
            out_values.shape, dtype=dtype, device=out_values.device
        )
        n = out_values.numel()
        _cast_kernel[(triton.cdiv(n, _BLOCK),)](values, out_values, n, BLOCK=_BLOCK)

    out_device = out_values.device
    if device is not None:
        target_device = torch.device(device)
        if out_device != target_device:
            out_values = out_values.to(target_device)
            out_device = target_device

    # Assemble through the sibling unsafe compressed constructor rather than
    # ``_sparse_bsc_tensor_unsafe`` itself: the FlagGems dispatch table
    # overrides this operator, so re-entering it here would recurse into this
    # wrapper.  Both constructors are the same underlying assembly (verified
    # bit-identical for valid, invalid and empty components).
    #
    # The unsafe constructor infers neither the target device nor the dtype
    # from the values: without an explicit device kwarg it fails the internal
    # values/compressed-instance device check, and without a dtype kwarg it
    # defaults the sparse tensor to float32 and then rejects any other values
    # dtype.  Pass the (possibly converted) values' device and dtype whenever
    # the caller did not specify one.
    if pin_memory is None:
        return _COMPRESSED_UNSAFE_OP(
            ccol_indices,
            row_indices,
            out_values,
            size,
            dtype=out_values.dtype,
            layout=layout if layout is not None else _BSC_LAYOUT,
            device=out_device,
        )
    return _COMPRESSED_UNSAFE(
        ccol_indices,
        row_indices,
        out_values,
        size,
        dtype=out_values.dtype,
        layout=layout if layout is not None else _BSC_LAYOUT,
        device=out_device,
        pin_memory=pin_memory,
    )
