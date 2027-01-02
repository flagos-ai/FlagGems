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

import torch
import triton
import triton.language as tl
from _kunlunxin.utils.codegen_config_utils import CodeGenConfig

from ..utils.pointwise_dynamic import pointwise_dynamic

logger = logging.getLogger(__name__)

_SCALE = tl.constexpr(math.pi / 180.0)

# d/dx deg2rad(x) = pi / 180: a pure scaled copy of the upstream gradient.
# The generic ops/deg2rad_backward.py hand-written kernel (one element per
# lane, BLOCK_SIZE=1024/256, no CodeGenConfig) lowers to a narrow-DMA path on
# P800 and is ~30x slower than the native ATen mul for large tensors.
# Rewrite as pointwise_dynamic mirroring sibling deg2rad.py (unary INT_TO_FLOAT
# + tuned config_), vec-OPEN (isCloseVectorization=False) like the scaled-copy
# family -> contiguous block-DMA tiles.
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


@pointwise_dynamic(promotion_methods=[(0, "INT_TO_FLOAT")], config=config_)
@triton.jit
def deg2rad_backward_func(grad_output):
    return grad_output.to(tl.float32) * _SCALE


# Small tensors are launch-latency bound: the codegen wrapper's per-call Python
# work costs more than the kernel itself and makes a 4K-element backward ~4x
# slower than the native ATen mul. A direct flat launch tracks the native
# latency there, while the codegen (block-DMA) kernel is required above ~64K
# elements, where one-element-per-lane lowers to a narrow-DMA path.
_BLOCK = 1024
_NUM_WARPS = 4
_SMALL_INPUT = 65536


@triton.jit
def _deg2rad_backward_flat(g_ptr, y_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n
    grad = tl.load(g_ptr + offsets, mask=mask, other=0.0)
    grad_input = grad.to(tl.float32) * _SCALE
    tl.store(
        y_ptr + offsets,
        grad_input.to(y_ptr.dtype.element_ty),
        mask=mask,
    )


def deg2rad_backward(grad_output, x=None):
    logger.debug("GEMS_KUNLUNXIN DEG2RAD_BACKWARD")
    n_elements = grad_output.numel()
    if n_elements == 0:
        return torch.empty_like(grad_output)
    if n_elements <= _SMALL_INPUT:
        grad = grad_output if grad_output.is_contiguous() else grad_output.contiguous()
        out = torch.empty_like(grad)
        _deg2rad_backward_flat[(triton.cdiv(n_elements, _BLOCK),)](
            grad, out, n_elements, BLOCK=_BLOCK, num_warps=_NUM_WARPS
        )
        return out
    # ATen's Deg2RadBackward0 multiplies in float32 opmath and casts back to
    # the input dtype; passing out0 keeps that output dtype and the input
    # layout (the generic kernel also returns grad_output's dtype).
    return deg2rad_backward_func(grad_output, out0=torch.empty_like(grad_output))
