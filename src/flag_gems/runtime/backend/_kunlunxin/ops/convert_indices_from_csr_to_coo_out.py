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
"""Kunlunxin ``aten::_convert_indices_from_csr_to_coo.out`` override.

Screening integration of the frozen generation166 candidate
(sha256 ``c6a7c48c...``).  The candidate module is copied byte-for-byte as
``convert_indices_from_csr_to_coo_candidate.py``; this file only exposes the
registered out entry point and logs the dispatch.  The functional
``_convert_indices_from_csr_to_coo`` overload keeps the existing master
Kunlunxin implementation.
"""

import logging
import warnings

from .convert_indices_from_csr_to_coo_candidate import run as _candidate_run

logger = logging.getLogger(__name__)


def convert_indices_from_csr_to_coo_out(
    crow_indices, col_indices, *, out_int32=False, transpose=False, out
):
    """``aten::_convert_indices_from_csr_to_coo.out``: write into ``out``."""
    logger.debug("GEMS_KUNLUNXIN CONVERT_INDICES_FROM_CSR_TO_COO_OUT")
    return _candidate_run(
        crow_indices,
        col_indices,
        out_int32=out_int32,
        transpose=transpose,
        out=out,
    )


def _convert_indices_from_csr_to_coo_out(
    crow_indices, col_indices, *, out_int32=False, transpose=False, out
):
    warnings.warn(
        "_convert_indices_from_csr_to_coo_out is deprecated "
        "and will be removed in a future release; "
        "use convert_indices_from_csr_to_coo_out instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return convert_indices_from_csr_to_coo_out(
        crow_indices, col_indices, out_int32=out_int32, transpose=transpose, out=out
    )
