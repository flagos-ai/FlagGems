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

from flag_gems.utils import pointwise_dynamic

logger = logging.getLogger(__name__)


@pointwise_dynamic(
    is_tensor=[True, True, True, False],
    promotion_methods=[(0, 1, 2, "DEFAULT")],
)
@triton.jit
def mse_loss_backward_kernel(grad_output, self, target, norm):
    """Kernel for mse_loss_backward.

    grad = norm * (self - target) * grad_output
    where norm = 2 / self.numel() for reduction=mean (1), and 2 otherwise.
    """
    acc_dtype: tl.constexpr = (
        tl.float64
        if (
            self.dtype == tl.float64
            or target.dtype == tl.float64
            or grad_output.dtype == tl.float64
        )
        else tl.float32
    )
    diff = self.to(acc_dtype) - target.to(acc_dtype)
    return norm * diff * grad_output.to(acc_dtype)


def mse_loss_backward(grad_output, self, target, reduction=1):
    """Compute the gradient of mse_loss.

    Args:
        grad_output: Upstream gradient
        self: Input tensor (predictions)
        target: Target tensor
        reduction: Reduction mode (0=none, 1=mean, 2=sum)
    """
    logger.debug("GEMS MSE_LOSS_BACKWARD")
    norm = (2.0 / self.numel()) if (reduction == 1 and self.numel() > 0) else 2.0
    return mse_loss_backward_kernel(grad_output, self, target, norm)
