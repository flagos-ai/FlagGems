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

from flag_gems.ops.silu import silu as _shared_silu
from flag_gems.ops.silu import silu_ as _shared_silu_
from flag_gems.utils import pointwise_dynamic

logger = logging.getLogger(__name__)


@pointwise_dynamic(promotion_methods=[(0, "DEFAULT")])
@triton.jit
def silu_forward(x):
    x_fp32 = x.to(tl.float32)
    y = tl.fdiv(x_fp32, (1.0 + tl.exp(-x_fp32)))
    return y


def silu(self):
    logger.debug("GEMS_HYGON SILU")
    # The raw pointwise launch has no autograd node and computes in FP32.
    # Keep it for inference and use the shared Triton implementation for
    # FP64 and training, including gradients of the incoming gradient.
    if self.dtype == torch.float64 or (torch.is_grad_enabled() and self.requires_grad):
        return _shared_silu(self)
    return silu_forward(self)


def silu_(A):
    logger.debug("GEMS_HYGON SILU_")
    if A.dtype == torch.float64:
        return _shared_silu_(A)
    return silu_forward(A, out0=A)
