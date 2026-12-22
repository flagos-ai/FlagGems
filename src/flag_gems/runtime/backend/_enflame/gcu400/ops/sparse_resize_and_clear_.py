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
"""Clear and resize a sparse COO tensor in place (GCU400 host-side override).

The operator performs no per-element work: it replaces the COO TensorImpl
metadata and installs empty index/value buffers, so no Triton kernel is
involved. Empty target COO templates are cached per (size, sparse/dense split,
dtype, device) and installed with ``self.data``: the input's old index/value
buffers stay untouched for any alias taken before the call, while repeated
calls avoid re-allocating zero-element device buffers on the GCU allocator.
"""

import logging

import torch

logger = logging.getLogger(__name__)

_VF_SPARSE_COO = torch._C._VariableFunctions.sparse_coo_tensor
_WITH_DIMS_OP = torch.ops.aten._sparse_coo_tensor_with_dims._op
_SPARSE_RESIZE_METHOD = torch.Tensor.sparse_resize_
_SPARSE_COO = torch.sparse_coo
_IS_GRAD_ENABLED = torch.is_grad_enabled
_LOGGER_DEBUG = logger.debug
_LOGGER_IS_ENABLED_FOR = logger.isEnabledFor
_DEBUG_LEVEL = logging.DEBUG

_EMPTY_COO_TEMPLATES = {}
_TEMPLATE_CACHE_LIMIT = 64


def _make_empty_coo(size, sparse_dim, dense_dim, dtype, device):
    if dense_dim:
        return _WITH_DIMS_OP(
            sparse_dim,
            dense_dim,
            size,
            dtype=dtype,
            layout=_SPARSE_COO,
            device=device,
            pin_memory=False,
        )
    return _VF_SPARSE_COO(size, dtype=dtype, device=device)


def sparse_resize_and_clear_(
    self: torch.Tensor, size, sparse_dim: int, dense_dim: int
) -> torch.Tensor:
    """Drop all stored entries of a sparse COO tensor and resize it in place."""
    if _LOGGER_IS_ENABLED_FOR(_DEBUG_LEVEL):
        _LOGGER_DEBUG("GEMS_ENFLAME_GCU400 SPARSE_RESIZE_AND_CLEAR_")
    if not self.is_sparse:
        raise NotImplementedError(
            "sparse_resize_and_clear_ supports sparse COO tensors only"
        )
    # The dispatcher rejects in-place ops on a leaf requiring grad before any
    # backend kernel runs; keep that contract for direct (undispatched) calls.
    if self.requires_grad and self.is_leaf and _IS_GRAD_ENABLED():
        raise RuntimeError(
            "a leaf Variable that requires grad is being used in an in-place operation"
        )

    if len(size) != sparse_dim + dense_dim:
        raise RuntimeError(
            f"number of dimensions must be sparse_dim ({sparse_dim}) + "
            f"dense_dim ({dense_dim}), but got {len(size)}"
        )

    if self._nnz() == 0:
        # Metadata-only resize: the native empty-tensor path keeps the existing
        # (empty) index/value buffers, exactly like the reference.
        _SPARSE_RESIZE_METHOD(self, size, sparse_dim, dense_dim)
        return self

    if type(size) is not tuple:
        size = tuple(size)
    key = (size, sparse_dim, dense_dim, self.dtype, self.device)
    template = _EMPTY_COO_TEMPLATES.get(key)
    if template is None:
        template = _make_empty_coo(size, sparse_dim, dense_dim, self.dtype, self.device)
        if len(_EMPTY_COO_TEMPLATES) >= _TEMPLATE_CACHE_LIMIT:
            _EMPTY_COO_TEMPLATES.clear()
        _EMPTY_COO_TEMPLATES[key] = template
    self.data = template
    return self
