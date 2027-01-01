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
import triton.language as tl

from ..utils.pointwise_dynamic import pointwise_dynamic

logger = logging.getLogger(__name__)


@pointwise_dynamic(is_tensor=[True, False, False], promotion_methods=[(0, "DEFAULT")])
@triton.jit
def celu_forward_kernel(x, alpha, inplace):
    return tl.where(
        x > 0,
        x,
        alpha * (tl.exp(x / alpha) - 1),
    )


def celu(A, alpha=1.0):
    logger.debug("GEMS_CAMBRICON CELU")
    if torch.is_grad_enabled() and A.requires_grad:
        from flag_gems.ops.celu import CeluAutograd

        return CeluAutograd.apply(A, alpha, False)
    return celu_forward_kernel(A, alpha, False)


def celu_(A, alpha=1.0):
    logger.debug("GEMS_CAMBRICON CELU_")
    from flag_gems.ops.celu import CeluAutograd, check_inplace, increment_version

    check_inplace(A)
    if torch.is_grad_enabled() and A.requires_grad:
        return CeluAutograd.apply(A, alpha, True)
    result = celu_forward_kernel(A, alpha, True, out0=A)
    increment_version(A)
    return result
