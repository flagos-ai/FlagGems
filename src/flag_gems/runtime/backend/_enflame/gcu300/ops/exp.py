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

from flag_gems.ops.exp import _needs_exp_out_staging, _prepare_exp_out

from ..utils.pointwise_dynamic import pointwise_dynamic

logger = logging.getLogger(__name__)


@pointwise_dynamic(promotion_methods=[(0, "INT_TO_FLOAT")])
@triton.jit
def exp_func(x):
    return tl.exp(x.to(tl.float32))


def exp(A):
    logger.debug("GEMS_ENFLAME_GCU300 EXP")
    return exp_func(A)


def exp_(A):
    logger.debug("GEMS_ENFLAME_GCU300 EXP_")
    return exp_func(A, out0=A)


def exp_out(A, out):
    logger.debug("GEMS_ENFLAME_GCU300 EXP_OUT")
    resized = _prepare_exp_out(A, out)
    if out.numel() == 0:
        return out
    if _needs_exp_out_staging(A, out, resized):
        out.copy_(exp_func(A))
        return out
    return exp_func(A, out0=out)
