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


@pointwise_dynamic(
    is_tensor=[True, True, False], promotion_methods=[(0, 1, "DEFAULT")]
)
@triton.jit
def clamp_max_backward_kernel(grad_output, x, max_value):
    x_f32 = x.to(tl.float32)
    grad_f32 = grad_output.to(tl.float32)
    bound = max_value.to(tl.float32)
    out = tl.where(x_f32 <= bound, grad_f32, 0.0)
    return out.to(x.dtype)


def clamp_max_backward(grad_output, self, max_value):
    """Gradient of clamp_max w.r.t. its input.

    Returns grad_output where self <= max_value and zero elsewhere.
    The bound is rounded to self.dtype before comparing, mirroring the
    forward: ATen converts the Scalar to the element dtype first.
    """
    logger.debug("GEMS_TSINGMICRO CLAMP_MAX_BACKWARD")
    bound = torch.tensor(max_value, dtype=self.dtype).item()
    return clamp_max_backward_kernel(grad_output, self, bound)
