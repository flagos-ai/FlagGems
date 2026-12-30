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

from flag_gems.ops.cos import CosFunction
from flag_gems.ops.cos import cos as _generic_cos
from flag_gems.ops.cos import cos_ as _generic_cos_
from flag_gems.utils import pointwise_dynamic
from flag_gems.utils.triton_lang_helper import tl_extra_shim

logger = logging.getLogger(__name__)


@pointwise_dynamic(promotion_methods=[(0, "INT_TO_FLOAT")])
@triton.jit
def cos_fp64(x):
    return tl_extra_shim.cos(x)


class _HygonCosFunction(CosFunction):
    @staticmethod
    def forward(ctx, A):
        ctx.save_for_backward(A)
        return cos_fp64(A)


def cos(A):
    logger.debug("GEMS_HYGON COS")
    if A.dtype != torch.float64:
        return _generic_cos(A)
    if torch.is_grad_enabled() and A.requires_grad:
        return _HygonCosFunction.apply(A)
    return cos_fp64(A)


cos.attaches_autograd = True


def cos_(A):
    logger.debug("GEMS_HYGON COS_")
    if A.dtype != torch.float64:
        return _generic_cos_(A)
    return cos_fp64(A, out0=A)
