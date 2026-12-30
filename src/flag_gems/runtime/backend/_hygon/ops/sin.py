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

from flag_gems.ops.sin import pointwise_autograd
from flag_gems.ops.sin import sin as _generic_sin
from flag_gems.ops.sin import sin_ as _generic_sin_
from flag_gems.utils import pointwise_dynamic
from flag_gems.utils.triton_lang_helper import tl_extra_shim

logger = logging.getLogger(__name__)


@pointwise_dynamic(promotion_methods=[(0, "INT_TO_FLOAT")])
@triton.jit
def sin_fp64(x):
    return tl_extra_shim.sin(x)


def sin(A):
    logger.debug("GEMS_HYGON SIN")
    if A.dtype != torch.float64:
        return _generic_sin(A)
    return pointwise_autograd(A, sin_fp64)


def sin_(A):
    logger.debug("GEMS_HYGON SIN_")
    if A.dtype != torch.float64:
        return _generic_sin_(A)
    return sin_fp64(A, out0=A)
