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

from flag_gems.utils import pointwise_dynamic
from flag_gems.utils.triton_lang_helper import tl_extra_shim

logger = logging.getLogger(__name__)


@pointwise_dynamic(promotion_methods=[(0, "INT_TO_FLOAT")])
@triton.jit
def exp_func(x):
    if x.dtype == tl.float64:
        result = tl_extra_shim.exp(x)
    else:
        result = tl.exp(x.to(tl.float32))
    return result


def exp(A):
    logger.debug("GEMS EXP")
    if (
        isinstance(A, torch.Tensor)
        and A.requires_grad
        and torch.is_grad_enabled()
        and not A.is_complex()
    ):
        from flag_gems.ops.exp_backward import ExpFunction

        return ExpFunction.apply(A)
    return exp_func(A)


def exp_(A):
    logger.debug("GEMS EXP_")
    return exp_func(A, out0=A)


# exp.out(Tensor self, *, Tensor(a!) out) -> Tensor(a!)
def exp_out(A, out):
    logger.debug("GEMS EXP_OUT")
    return exp_func(A, out0=out)
