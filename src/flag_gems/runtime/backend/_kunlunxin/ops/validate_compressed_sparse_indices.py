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

"""Kunlunxin entry point for ``aten::_validate_compressed_sparse_indices``.

The generic implementation shares ``_check_indices`` with
``aten::_validate_sparse_csc_tensor_args``: it reports invalid stored indices
through ``tl.device_assert`` and uses ``tl.minimum`` on the segment bounds.  The
Triton XPU backend lowers ``tl.device_assert`` to a no-op (see
``_kunlunxin/ops/assert_async.py``) and the kernel fails to compile
(``arith.minsi`` / ``TritonXPUMask``), so the descriptor cannot be validated on
this backend through the generic path.

This entry keeps the shared dispatcher/logging contract and delegates to the
host-readback validator used by the Kunlunxin compressed-sparse entry points.
"""

import logging
import warnings

from ._validate_sparse_compressed_tensor_args import _check_indices

logger = logging.getLogger("flag_gems.ops.validate_compressed_sparse_indices")


def validate_compressed_sparse_indices(
    is_crow, compressed_idx, plain_idx, cdim, dim, nnz
):
    logger.debug("GEMS_KUNLUNXIN VALIDATE_COMPRESSED_SPARSE_INDICES")
    if compressed_idx.ndim == 0 or plain_idx.ndim == 0:
        raise IndexError("Dimension specified as -1 but tensor has no dimensions")
    return _check_indices(is_crow, compressed_idx, plain_idx, cdim, dim, nnz)


def _validate_compressed_sparse_indices(
    is_crow, compressed_idx, plain_idx, cdim, dim, nnz
):
    warnings.warn(
        "_validate_compressed_sparse_indices is deprecated "
        "and will be removed in a future release; "
        "use validate_compressed_sparse_indices instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return validate_compressed_sparse_indices(
        is_crow, compressed_idx, plain_idx, cdim, dim, nnz
    )
