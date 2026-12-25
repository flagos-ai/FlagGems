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

from .nllloss import NllLoss2dForwardFunctionGCU400, _as_int, _nll2d_forward_compute

logger = logging.getLogger(__name__)


def nll_loss2d(self, target, weight=None, reduction=1, ignore_index=-100):
    logger.debug("GEMS_ENFLAME_GCU400 NLL_LOSS2D")

    assert self.ndim == 4, "nll_loss2d: expected 4D input (N, C, H, W)"
    assert self.dtype in (
        torch.float16,
        torch.bfloat16,
        torch.float32,
    ), f"nll_loss2d: unsupported dtype {self.dtype}"

    reduction_val = _as_int(reduction)
    ignore_index_val = _as_int(ignore_index)

    if not torch.is_grad_enabled() or not (
        self.requires_grad or (weight is not None and weight.requires_grad)
    ):
        output, _ = _nll2d_forward_compute(
            self, target, weight, reduction_val, ignore_index_val
        )
        return output

    output, _ = NllLoss2dForwardFunctionGCU400.apply(
        self, target, weight, reduction_val, ignore_index_val
    )
    return output
