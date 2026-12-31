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

"""Kunlunxin entry point for ``aten::_validate_sparse_csc_tensor_args``.

The generic CSC implementation shares ``_validate_metadata`` with CSR/BSR/BSC
and reports invalid stored indices through ``tl.device_assert``.  The Triton XPU
backend lowers ``tl.device_assert`` to a no-op (see
``_kunlunxin/ops/assert_async.py``) and also fails to compile that kernel
(``arith.minsi`` / ``TritonXPUMask`` / ``OutOfResources uni_sram``), so a CSC
descriptor cannot be validated on this backend through the generic path.

This entry keeps the shared dispatcher/logging contract and delegates to the
host-readback implementation used by the Kunlunxin compressed-sparse validator.
"""

import logging
import warnings

import torch

from ._validate_sparse_compressed_tensor_args import run

logger = logging.getLogger("flag_gems.ops.validate_sparse_csc_tensor_args")


def validate_sparse_csc_tensor_args(
    ccol_indices, row_indices, values, size, check_pinning=None
):
    logger.debug("GEMS_KUNLUNXIN VALIDATE_SPARSE_CSC_TENSOR_ARGS")
    return run(
        ccol_indices,
        row_indices,
        values,
        size,
        torch.sparse_csc,
        check_pinning,
    )


def _validate_sparse_csc_tensor_args(
    ccol_indices, row_indices, values, size, check_pinning=None
):
    warnings.warn(
        "_validate_sparse_csc_tensor_args is deprecated "
        "and will be removed in a future release; "
        "use validate_sparse_csc_tensor_args instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return validate_sparse_csc_tensor_args(
        ccol_indices, row_indices, values, size, check_pinning
    )
