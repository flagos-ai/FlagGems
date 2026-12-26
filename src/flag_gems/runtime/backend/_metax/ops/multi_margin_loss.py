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

"""Check target ranges on the host to avoid poisoning the MACA context."""

import logging

import torch

from flag_gems.ops.multi_margin_loss import _backward, _forward

logger = logging.getLogger(__name__)


def multi_margin_loss(
    input: torch.Tensor,
    target: torch.Tensor,
    p=1,
    margin=1,
    weight=None,
    reduction=1,
) -> torch.Tensor:
    logger.debug("GEMS_METAX MULTI_MARGIN_LOSS")
    return _forward(
        input, target, p, margin, weight, reduction, use_device_assert=False
    )


def multi_margin_loss_out(
    input: torch.Tensor,
    target: torch.Tensor,
    p=1,
    margin=1,
    weight=None,
    reduction=1,
    *,
    out: torch.Tensor,
) -> torch.Tensor:
    logger.debug("GEMS_METAX MULTI_MARGIN_LOSS_OUT")
    return _forward(
        input, target, p, margin, weight, reduction, out=out, use_device_assert=False
    )


def multi_margin_loss_backward(
    grad_output: torch.Tensor,
    input: torch.Tensor,
    target: torch.Tensor,
    p,
    margin,
    weight=None,
    reduction=1,
) -> torch.Tensor:
    logger.debug("GEMS_METAX MULTI_MARGIN_LOSS_BACKWARD")
    return _backward(
        grad_output,
        input,
        target,
        p,
        margin,
        weight,
        reduction,
        use_device_assert=False,
    )


def multi_margin_loss_backward_out(
    grad_output: torch.Tensor,
    input: torch.Tensor,
    target: torch.Tensor,
    p,
    margin,
    weight=None,
    reduction=1,
    *,
    grad_input: torch.Tensor,
) -> torch.Tensor:
    logger.debug("GEMS_METAX MULTI_MARGIN_LOSS_BACKWARD_OUT")
    return _backward(
        grad_output,
        input,
        target,
        p,
        margin,
        weight,
        reduction,
        grad_input=grad_input,
        use_device_assert=False,
    )
