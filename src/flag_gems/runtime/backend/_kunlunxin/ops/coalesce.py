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
"""Kunlunxin override of :func:`flag_gems.coalesce`.

The vendor ATen ``coalesce`` kernel (XDNN sparse coalesce) implements the
floating value dtypes and coalesces the benchmark shapes in 0.35--5.4 ms.  The
Triton implementation needs per-element atomics to mark the key bitmask and to
accumulate duplicate values, and on this XPU an atomic costs ~100 ns per
element (measured; the mask does not gate the cost), leaving the Triton
pipeline two orders of magnitude slower (~27--798 ms on the same shapes).  The
available Triton radix sort is also ~35 ms per 1M elements and not a viable
replacement.

Route the floating dtypes to the native kernel captured once at import time,
the same pattern used by ``masked_select``/``multiply_``/``conv_transpose*``.
The captured kernel is called with an explicit sparse vendor key set so it
never re-enters FlagGems' own dispatch.  Integer/bool values have no native
kernel on this backend; those (and the layout/contract checks) stay on the
fixed generic Triton implementation.
"""

import logging

import torch

from flag_gems.ops.coalesce import _F32_DT, _F64_DT, _FP8, _I_DT
from flag_gems.ops.coalesce import coalesce as _generic_coalesce

logger = logging.getLogger(__name__)

# Captured at import time (before FlagGems registers its own device-key
# override) so this is the vendor kernel, not a re-entry into FlagGems.
_CAN_CAPTURE_NATIVE_KERNEL = hasattr(torch.library, "get_kernel")
if _CAN_CAPTURE_NATIVE_KERNEL:
    try:
        _NATIVE_COALESCE = torch.library.get_kernel(
            torch.ops.aten.coalesce.default, "SparseCUDA"
        )
        _VENDOR_KS = torch._C.DispatchKeySet(torch._C.DispatchKey.SparseCUDA)
    except Exception:  # pragma: no cover
        logger.warning("kunlunxin coalesce: unable to acquire native kernel")
        _NATIVE_COALESCE = None
        _VENDOR_KS = None
else:  # pragma: no cover
    _NATIVE_COALESCE = None
    _VENDOR_KS = None

_NATIVE_FLOAT_DT = _F32_DT + _F64_DT


def coalesce(self):
    """Coalesce a COO sparse tensor, matching ``aten::coalesce`` semantics."""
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

    if _NATIVE_COALESCE is not None and vdt in _NATIVE_FLOAT_DT:
        return _NATIVE_COALESCE.call_boxed(_VENDOR_KS, self)

    return _generic_coalesce(self)
