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
from _kunlunxin.utils.codegen_config_utils import CodeGenConfig

from flag_gems.ops.neg import _negative_value
from flag_gems.ops.neg import _needs_graph_op
from flag_gems.ops.neg import neg as graph_neg

from ..utils.pointwise_dynamic import pointwise_dynamic

logger = logging.getLogger(__name__)

config_ = CodeGenConfig(
    512,
    (65536, 65536, 65536),
    32,
    True,
    prefer_1d_tile=True,
    buffer_size_limit=4096,
    isCloseVectorization=False,
    kunlunAutoGrid=True,
    unroll_num=8,
)


@pointwise_dynamic(promotion_methods=[(0, "DEFAULT")], config=config_)
@triton.jit
def neg_func(x):
    if x.dtype == tl.bfloat16:
        # BF16 registers are widened here, so unary minus lowers to 0 - x on the
        # 16-bit value: it drops the sign of zero and canonicalizes NaN payloads
        # and signs. The shared body flips the sign bit in FP32 registers
        # instead, which reproduces native torch.neg bit patterns exactly.
        return _negative_value(x)
    return -x


def neg(A):
    logger.debug("GEMS_KUNLUNXIN NEG")
    if _needs_graph_op(A) or (torch.is_grad_enabled() and A.requires_grad):
        return graph_neg(A)
    return neg_func(A)


def neg_(A):
    logger.debug("GEMS_KUNLUNXIN NEG_")
    # A direct Python call does not pass through the aten autograd wrapper, so
    # route graph and differentiable inputs through the registered in-place op;
    # its Autograd implementation keeps the mutation in the autograd graph (and
    # raises for leaf tensors, matching torch.neg_).
    if _needs_graph_op(A) or (torch.is_grad_enabled() and A.requires_grad):
        return torch.ops.flag_gems._neg_inplace_graph_v1.default(A)
    return neg_func(A, out0=A)
