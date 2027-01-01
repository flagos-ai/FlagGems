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


@pointwise_dynamic(promotion_methods=[(0, "DEFAULT")])
@triton.jit
def ceil_func(x):
    # An integer is its own ceil.
    if x.dtype.is_floating():
        return tl.ceil(x.to(tl.float32)).to(x.dtype)
    else:
        return x


def ceil(A):
    logger.debug("GEMS_ENFLAME_GCU300 CEIL")
    return ceil_func(A)


def ceil_out(A, *, out=None):
    logger.debug("GEMS_ENFLAME_GCU300 CEIL_OUT")
    if out is None:
        return ceil_func(A)
    ceil_func(A, out0=out)
    return out


def ceil_(A):
    logger.debug("GEMS_ENFLAME_GCU300 CEIL_")
    ceil_func(A, out0=A)
    return A
