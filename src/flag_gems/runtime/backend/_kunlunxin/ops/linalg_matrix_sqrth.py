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
import warnings

from flag_gems.ops.linalg_matrix_sqrth import linalg_matrix_sqrth

from .conj_physical import conj_physical

logger = logging.getLogger(__name__)


def linalg_matrix_sqrth_out(inp, *, out):
    logger.debug("GEMS_KUNLUNXIN LINALG_MATRIX_SQRTH_OUT")
    result = linalg_matrix_sqrth(inp)
    if out.dtype != result.dtype or out.device != result.device:
        raise RuntimeError("out tensor must match the result's dtype and device")
    if out.shape != result.shape:
        if out.numel():
            warnings.warn("Resizing an out tensor with nonzero elements", UserWarning)
        out.resize_(result.shape)
    # Kunlunxin copy_ writes physical storage without honoring the destination
    # conjugate bit. Write the conjugated values through its unflagged alias.
    if out.is_conj():
        out.conj().copy_(conj_physical(result))
    else:
        out.copy_(result)
    return out
