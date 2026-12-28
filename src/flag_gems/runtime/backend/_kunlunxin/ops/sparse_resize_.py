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

from flag_gems import runtime
from flag_gems.ops.sparse_resize_ import sparse_resize_ as _generic_sparse_resize_

logger = logging.getLogger(__name__)

# Kunlunxin (XPU) override of sparse_resize_.
#
# ``sparse_resize_`` moves no device data when only the sparse dimensions grow
# (the formal core shapes have sparse_dim == 2), so its cost is host metadata
# work.  The generic implementation rebuilds a COO tensor and installs it via
# ``self.data`` on every call, which pays the Python COO factory dispatch cost.
#
# On this backend the native ``SparseCUDA`` kernel for ``aten::resize_as_sparse_``
# updates the COO metadata directly in the TensorImpl (target size/sparse-dense
# split, grow-only validation, dense-trailing values resize) while preserving
# the existing indices/values buffers and coalesced flag.  The kernel is
# captured at import time, before FlagGems registers any override for the sparse
# dispatch key, and invoked through ``call_boxed`` so it never re-enters
# FlagGems' ``resize_as_sparse_`` -> ``sparse_resize_`` wrapper under
# ``enable()``/``use_gems()``.  This makes the fast path reachable both for
# direct ``flag_gems.sparse_resize_`` calls and for the registered Sparse
# dispatch entry.
#
# Vendor-specific and kept here so non-kunlunxin backends keep the generic
# implementation unchanged.
_SPARSE_DISPATCH_KEY = "Sparse" + runtime.device.dispatch_key
_CAN_CAPTURE_NATIVE_KERNEL = hasattr(torch.library, "get_kernel")

if _CAN_CAPTURE_NATIVE_KERNEL:
    try:
        _NATIVE_RESIZE_AS_SPARSE = torch.library.get_kernel(
            torch.ops.aten.resize_as_sparse_.default, _SPARSE_DISPATCH_KEY
        )
        _NATIVE_KEY_SET = torch._C.DispatchKeySet(
            getattr(torch._C.DispatchKey, _SPARSE_DISPATCH_KEY)
        )
    except Exception:  # pragma: no cover - builds without the sparse kernel
        _NATIVE_RESIZE_AS_SPARSE = None
        _NATIVE_KEY_SET = None
else:
    _NATIVE_RESIZE_AS_SPARSE = None
    _NATIVE_KEY_SET = None

# The public COO factory is a C binding; looking it up through the ``torch``
# module on every call is one of the few avoidable costs of this metadata-only
# operator, so the binding is captured once at import time.
_sparse_coo_tensor = torch.sparse_coo_tensor

# Shape-only COO templates used by the in-place metadata path below. Each
# template holds no elements (empty indices/values) and only carries the target
# ``size``/sparse-dense split to the native resize. The cache is bounded so
# arbitrary user sizes cannot grow it without limit; the key includes the
# sparse/dense split so different interpretations of the same target shape get
# distinct templates.
_TEMPLATE_CACHE = {}
_TEMPLATE_CACHE_LIMIT = 128


def _get_resize_template(sparse_dim, target, device, dtype):
    key = (device, dtype, target, sparse_dim)
    tmpl = _TEMPLATE_CACHE.get(key)
    if tmpl is not None:
        return tmpl
    if len(_TEMPLATE_CACHE) >= _TEMPLATE_CACHE_LIMIT:
        _TEMPLATE_CACHE.clear()
    empty_indices = torch.empty((sparse_dim, 0), dtype=torch.long, device=device)
    empty_values = torch.empty((0,) + target[sparse_dim:], dtype=dtype, device=device)
    tmpl = _sparse_coo_tensor(empty_indices, empty_values, target)
    _TEMPLATE_CACHE[key] = tmpl
    return tmpl


def sparse_resize_(
    self: torch.Tensor, size, sparse_dim: int, dense_dim: int
) -> torch.Tensor:
    """Resize a sparse COO tensor in place and return it.

    Mirrors ``aten::sparse_resize_(Tensor(a!) self, int[] size, int sparse_dim,
    int dense_dim)``. The fast path delegates the metadata update to the native
    SparseCUDA ``resize_as_sparse_`` kernel with an empty cached COO template
    carrying only the target shape and sparse/dense split. If that native kernel
    is unavailable (or rejects the input), the generic rebuild implementation
    preserves the exact fallback contract.
    """
    logger.debug("GEMS_KUNLUNXIN SPARSE_RESIZE_")
    if self.layout != torch.sparse_coo:
        raise NotImplementedError("sparse_resize_ supports a sparse COO tensor")

    target = tuple(size)
    if len(target) != sparse_dim + dense_dim:
        raise RuntimeError(
            "number of dimensions must be sparse_dim ("
            + str(sparse_dim)
            + ") + dense_dim ("
            + str(dense_dim)
            + "), but got "
            + str(len(target))
        )

    # Growing dense dimensions of nonempty COO storage requires copying values.
    metadata_only = self._nnz() == 0 or (
        sparse_dim == self.sparse_dim()
        and dense_dim == self.dense_dim()
        and tuple(self.shape[sparse_dim:]) == target[sparse_dim:]
    )
    if metadata_only and _NATIVE_RESIZE_AS_SPARSE is not None and sparse_dim > 0:
        tmpl = _get_resize_template(sparse_dim, target, self.device, self.dtype)
        try:
            _NATIVE_RESIZE_AS_SPARSE.call_boxed(_NATIVE_KEY_SET, self, tmpl)
            return self
        except NotImplementedError:
            pass

    return _generic_sparse_resize_(self, target, sparse_dim, dense_dim)
