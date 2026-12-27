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

from flag_gems.ops.neg import neg_func
from flag_gems.utils import pointwise_dynamic

logger = logging.getLogger(__name__)


@pointwise_dynamic(is_tensor=[True], promotion_methods=[(0, "DEFAULT")])
@triton.jit
def _negate_small_integer(x):
    # Negating uint8 or a signed minimum can overflow at the input width.
    # ATen wraps on narrowing. Do the subtraction in a type that fits first.
    return (-x.to(tl.int64)).to(x.dtype)


def resolve_neg(A: torch.Tensor):
    logger.debug("GEMS RESOLVE_NEG")
    if not A.is_neg():
        return A
    if A.dtype in (torch.uint8, torch.int8, torch.int16, torch.int32):
        return _negate_small_integer(A._neg_view())
    return neg_func(A)
