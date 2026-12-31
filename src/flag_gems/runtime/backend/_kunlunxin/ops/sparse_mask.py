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
"""Kunlunxin (XPU) implementation of ``aten::sparse_mask`` and ``aten::to_dense``.

Two backend-specific defects make the upstream generic path unusable:

* the generic sparse-COO branch calls ``coalesce()`` and then a binary search
  over an un-sorted table.  On XPU the generic ``triton_coalesce`` builds
  ``_key_all`` with a 256-lane, loop-carried int64 accumulator, which exceeds
  the XPU shared-memory budget (``OutOfResources: uni_sram``); even when it
  compiles it produces keys that the binary-search lookup mis-reads (all-zero
  values).
* the native sparse-to-dense kernel is broken on this backend (``invalid
  device function``), so ``to_dense`` cannot materialise a mask; that breaks
  the upstream test's backward setup and any caller that densifies a sparse
  operand.

This override fixes both without falling back to CPU/aten compute:

* strided ``self`` uses the same Triton gather as the generic dense branch.
* sparse COO ``self`` is first materialised with the vendor single-writer
  ``_sparse_coo_to_dense_kernel`` (``_dense_grad``), then gathered with the
  dense kernel.  Densifying before gathering keeps the reference's semantics
  (stored entries contribute their values, every other coordinate is zero)
  without any cross-program atomics.
* ``aten::to_dense`` / ``aten::_to_dense`` are registered for the SparseCUDA
  key on first use of ``sparse_mask`` (lazily, not at module import: an
  import-time registration makes the neighbour test
  ``_device_sparse_to_dense_supported()`` report True and reroutes its sparse
  autograd onto the broken native backward).  Once registered they are served
  by ``_dense_grad``, so a sparse COO operand densifies with the Triton kernel
  instead of the broken native one.
"""

import logging

import torch

from flag_gems.ops._sparse_mask_projection import (
    _sparse_mask_projection,
    _sparse_mask_projection_out,
)
from flag_gems.ops.sparse_mask import _SparseMaskGather
from flag_gems.runtime.backend._kunlunxin.ops.sparse_coo_tensor_with_dims_and_tensors import (
    _dense_grad,
)

logger = logging.getLogger(__name__)

_SPARSE_COO = torch.sparse_coo

_ATEN_IMPL_LIB = None
_ATEN_SPARSE_MASK_REGISTERED = False
_ATEN_TO_DENSE_REGISTERED = False
_ATEN_PROJECTION_REGISTERED = False


def _register_aten_sparse_mask_override():
    """Route ``aten::sparse_mask`` on the sparse key to this implementation.

    The native sparse-key kernel faults on XPU (``invalid device function``),
    and FlagGems' generic registration (installed by ``enable()`` later than
    this module) would otherwise overwrite ours.  The registration is therefore
    repeated on first use so the vendor dense-gather/densify implementation is
    what the dispatcher serves.
    """
    global _ATEN_IMPL_LIB, _ATEN_SPARSE_MASK_REGISTERED, _ATEN_TO_DENSE_REGISTERED
    global _ATEN_PROJECTION_REGISTERED
    if _ATEN_SPARSE_MASK_REGISTERED:
        return
    if _ATEN_IMPL_LIB is None:
        _ATEN_IMPL_LIB = torch.library.Library("aten", "IMPL")
    if not _ATEN_TO_DENSE_REGISTERED:
        # Registered lazily for the same reason as sparse_mask: the generic
        # enable()/``_FULL_CONFIG`` path can overwrite vendor registrations,
        # and an import-time to_dense registration would leak into unrelated
        # tests whose feature probes expect the native kernel to be absent.
        _ATEN_IMPL_LIB.impl(
            "to_dense", _to_dense_impl, "SparseCUDA", allow_override=True
        )
        _ATEN_IMPL_LIB.impl(
            "_to_dense", _to_dense_impl, "SparseCUDA", allow_override=True
        )
        _ATEN_TO_DENSE_REGISTERED = True
    if not _ATEN_PROJECTION_REGISTERED:
        # ``sparse_mask``'s own backward goes through the C++ autograd node
        # ``SparseMaskBackward0`` -> ``sparse_mask_like_grad`` ->
        # ``aten::_sparse_mask_projection``, which only has a native SparseCUDA
        # kernel here; that kernel has no code for this backend (``invalid
        # device function``), so a plain ``torch.autograd.grad`` through the
        # operator faults.  Serve the generic Triton projection instead.
        _ATEN_IMPL_LIB.impl(
            "_sparse_mask_projection",
            _sparse_mask_projection,
            "SparseCUDA",
            allow_override=True,
        )
        _ATEN_IMPL_LIB.impl(
            "_sparse_mask_projection.out",
            _sparse_mask_projection_out,
            "SparseCUDA",
            allow_override=True,
        )
        _ATEN_PROJECTION_REGISTERED = True
    _ATEN_IMPL_LIB.impl("sparse_mask", sparse_mask, "SparseCUDA", allow_override=True)
    _ATEN_IMPL_LIB.impl(
        "sparse_mask.out", sparse_mask_out, "SparseCUDA", allow_override=True
    )
    _ATEN_SPARSE_MASK_REGISTERED = True


def _to_dense_impl(self, *args, **kwargs):
    """Serve ``aten::to_dense`` for sparse COO via the Triton densify kernel."""
    if self.layout != _SPARSE_COO:
        raise NotImplementedError(
            "kunlunxin to_dense supports sparse COO tensors only; got layout "
            f"{self.layout}"
        )
    return _dense_grad(self)


def _dense_self(self):
    """Materialise a sparse ``self`` with the vendor Triton densify kernel."""
    if self.layout == torch.strided:
        return self
    if self.layout == _SPARSE_COO:
        # ``_dense_grad`` combines duplicate payload entries in payload order
        # (sum for float/int dtypes, OR for bool), matching the reference's
        # ``to_dense`` semantics without any cross-program atomic.
        return _dense_grad(self)
    raise NotImplementedError(
        "kunlunxin sparse_mask supports strided and sparse COO self operands "
        f"only; got layout {self.layout}"
    )


def sparse_mask(self, mask, out=None):
    logger.debug("GEMS_KUNLUNXIN SPARSE_MASK")
    _register_aten_sparse_mask_override()
    if not isinstance(self, torch.Tensor) or not isinstance(mask, torch.Tensor):
        raise TypeError("sparse_mask expects two tensors")

    if mask.layout != _SPARSE_COO:
        raise RuntimeError(
            "sparse_mask expects a sparse COO mask tensor, got layout " f"{mask.layout}"
        )

    if tuple(self.shape) != tuple(mask.shape):
        raise RuntimeError(
            "sparse_mask(): operands have incompatible sizes; self has size "
            f"{list(self.shape)} but mask has size {list(mask.shape)}"
        )

    indices = mask._indices()
    if indices.dim() != 2:
        indices = indices.reshape(mask.sparse_dim(), -1)
    sparse_dim = int(mask.sparse_dim())
    dense_dim = int(mask.dense_dim())
    sizes = tuple(mask.shape)
    dense_sizes = tuple(int(s) for s in sizes[sparse_dim:])

    # Both branches gather from a dense buffer: strided self is used directly,
    # sparse COO self is first materialised with the Triton densify kernel.
    values = _SparseMaskGather.apply(
        _dense_self(self), indices, sizes, sparse_dim, dense_dim, dense_sizes
    )

    result = torch.sparse_coo_tensor(
        indices, values, sizes, is_coalesced=bool(mask.is_coalesced())
    )

    if out is None:
        return result

    if not isinstance(out, torch.Tensor):
        raise TypeError("sparse_mask out= must be a tensor")

    out.copy_(result)
    return out


def sparse_mask_out(self, mask, out):
    """``aten::sparse_mask.out`` overload."""
    logger.debug("GEMS_KUNLUNXIN SPARSE_MASK.OUT")
    _register_aten_sparse_mask_override()
    return sparse_mask(self, mask, out=out)
