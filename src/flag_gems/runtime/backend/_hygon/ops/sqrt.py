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
import triton

from flag_gems.ops.sqrt import _sqrt
from flag_gems.ops.sqrt import sqrt as _generic_sqrt
from flag_gems.ops.sqrt import sqrt_ as _generic_sqrt_
from flag_gems.utils import pointwise_dynamic
from flag_gems.utils.triton_lang_helper import tl_extra_shim

logger = logging.getLogger(__name__)


@pointwise_dynamic(promotion_methods=[(0, "INT_TO_FLOAT")])
@triton.jit
def sqrt_fp64(x):
    return tl_extra_shim.sqrt(x)


def sqrt(A):
    logger.debug("GEMS_HYGON SQRT")
    if A.dtype != torch.float64:
        return _generic_sqrt(A)
    return _sqrt(A, sqrt_fp64)


def sqrt_(A):
    logger.debug("GEMS_HYGON SQRT_")
    if A.dtype != torch.float64:
        return _generic_sqrt_(A)
    return sqrt_fp64(A, out0=A)
