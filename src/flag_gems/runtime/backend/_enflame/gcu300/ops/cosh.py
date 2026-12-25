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

import triton
import triton.language as tl

from ..utils.pointwise_dynamic import pointwise_dynamic

logger = logging.getLogger(__name__)


@pointwise_dynamic(promotion_methods=[(0, "INT_TO_FLOAT")])
@triton.jit
def cosh_func(x):
    x_fp32 = x.to(tl.float32)
    return (tl.exp(x_fp32) + tl.exp(-x_fp32)) * 0.5


def cosh(A):
    logger.debug("GEMS_ENFLAME_GCU300 COSH")
    return cosh_func(A)


def cosh_(A):
    logger.debug("GEMS_ENFLAME_GCU300 COSH_")
    cosh_func(A, out0=A)
    return A


def cosh_out(A, *, out=None):
    logger.debug("GEMS_ENFLAME_GCU300 COSH_OUT")
    if out is None:
        return cosh_func(A)
    cosh_func(A, out0=out)
    return out
