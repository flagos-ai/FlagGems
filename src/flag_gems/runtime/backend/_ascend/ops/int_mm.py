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

from flag_gems.ops.int_mm import (
    _MAX_DOT_K_WITHOUT_INT32_OVERFLOW,
    _int_mm_impl,
    _launch_conservative,
)

logger = logging.getLogger(__name__)


def _row_major(matrix):
    strides = (matrix.shape[1], 1)
    if matrix.stride() == strides:
        return matrix

    matrix = matrix.contiguous()
    if matrix.stride() != strides:
        # PyTorch can consider a singleton dimension contiguous at any stride.
        matrix = matrix.as_strided(matrix.shape, strides)
    return matrix


def _launch_ascend(mat1, mat2, out, M, N, K):
    if K <= _MAX_DOT_K_WITHOUT_INT32_OVERFLOW:
        # CANN 9.2.1 Bisheng rejects some FlagTree dot bytecode for nonstandard
        # operand strides. Use canonical row-major strides for this kernel.
        mat1 = _row_major(mat1)
        mat2 = _row_major(mat2)
    _launch_conservative(mat1, mat2, out, M, N, K)


def int_mm(self, mat2):
    logger.debug("GEMS ASCEND INT_MM")
    return _int_mm_impl(self, mat2, _launch_ascend)


def int_mm_out(self, mat2, *, out):
    logger.debug("GEMS ASCEND INT_MM_OUT")
    return _int_mm_impl(self, mat2, _launch_ascend, out=out)
