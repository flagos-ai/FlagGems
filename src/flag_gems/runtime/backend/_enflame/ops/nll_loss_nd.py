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
import math

import flag_gems

logger = logging.getLogger(__name__)


def nll_loss_nd_forward(input, target, weight=None, reduction=1, ignore_index=-100):
    logger.debug("GEMS_ENFLAME NLL_LOSS_ND_FORWARD")
    # Resolve the architecture-specific functions after backend registration.
    # The generic ND kernels use atomic reductions unsupported on Enflame.
    if input.ndim < 3:
        return flag_gems.nll_loss_forward(
            input, target, weight, reduction, ignore_index
        )

    n, c = input.shape[:2]
    spatial = math.prod(input.shape[2:])
    if target.numel() != n * spatial:
        raise ValueError(
            f"Target size {target.shape} doesn't match input {input.shape}"
        )
    if weight is not None and weight.numel() != c:
        raise ValueError(f"Weight shape {weight.shape} must be ({c},)")
    if reduction not in (0, 1, 2):
        raise ValueError("reduction must be 0 ('none'), 1 ('mean'), or 2 ('sum')")

    output, total_weight = flag_gems.nll_loss2d_forward(
        input.reshape(n, c, 1, spatial),
        target.reshape(n, 1, spatial),
        weight,
        reduction,
        ignore_index,
    )
    if reduction == 0:
        output = output.reshape(target.shape)
    return output, total_weight


def nll_loss_nd_backward(
    grad_output,
    input,
    target,
    weight=None,
    reduction=1,
    ignore_index=-100,
    total_weight=None,
):
    logger.debug("GEMS_ENFLAME NLL_LOSS_ND_BACKWARD")
    # The GCU300 wrappers convert int64 indices before launch. Truncating
    # them inside the generic ND kernel breaks GCU pointer analysis.
    if input.ndim < 3:
        return flag_gems.nll_loss_backward(
            grad_output, input, target, weight, reduction, ignore_index, total_weight
        )

    n, c = input.shape[:2]
    spatial = math.prod(input.shape[2:])
    if reduction == 0:
        grad_output = grad_output.reshape(n, 1, spatial)
    grad_input = flag_gems.nll_loss2d_backward(
        grad_output,
        input.reshape(n, c, 1, spatial),
        target.reshape(n, 1, spatial),
        weight,
        reduction,
        ignore_index,
        total_weight,
    )
    return grad_input.reshape(input.shape)
