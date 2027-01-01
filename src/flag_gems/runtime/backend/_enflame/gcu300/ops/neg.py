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

from ..utils.pointwise_dynamic import pointwise_dynamic

logger = logging.getLogger(__name__)


@pointwise_dynamic(promotion_methods=[(0, "DEFAULT")])
@triton.jit
def neg_func(x):
    return -x


def neg(A):
    if A.is_complex() or A.is_neg():
        # The kernel reads the real values in the storage: a complex tensor, or a view
        # that stands for the negation of its storage, takes the shared implementation.
        from flag_gems.ops.neg import neg as shared

        return shared(A)
    logger.debug("GEMS_ENFLAME_GCU300 NEG")
    return_dtype = A.dtype
    if A.dtype == torch.int64:
        A = A.to(torch.int32)
    return neg_func(A).to(return_dtype)


def neg_(A):
    if A.is_complex() or A.is_neg():
        # The kernel reads the real values in the storage: a complex tensor, or a view
        # that stands for the negation of its storage, takes the shared implementation.
        from flag_gems.ops.neg import neg_ as shared

        return shared(A)
    logger.debug("GEMS_ENFLAME_GCU300 NEG_")
    return_dtype = A.dtype
    if A.dtype == torch.int64:
        A = A.to(torch.int32)
    return neg_func(A, out0=A).to(return_dtype)
