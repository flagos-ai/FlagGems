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

"""Kunlunxin entry point for ``aten::_validate_sparse_bsr_tensor_args``."""

import logging
import warnings

import torch

from ._validate_sparse_compressed_tensor_args import run

logger = logging.getLogger(__name__)


def validate_sparse_bsr_tensor_args(
    crow_indices, col_indices, values, size, check_pinning=None
):
    logger.debug("GEMS_KUNLUNXIN VALIDATE_SPARSE_BSR_TENSOR_ARGS")
    return run(
        crow_indices,
        col_indices,
        values,
        size,
        torch.sparse_bsr,
        check_pinning,
    )


def _validate_sparse_bsr_tensor_args(
    crow_indices, col_indices, values, size, check_pinning=None
):
    warnings.warn(
        "_validate_sparse_bsr_tensor_args is deprecated "
        "and will be removed in a future release; "
        "use validate_sparse_bsr_tensor_args instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return validate_sparse_bsr_tensor_args(
        crow_indices, col_indices, values, size, check_pinning
    )
