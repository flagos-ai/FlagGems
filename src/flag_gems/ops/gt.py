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

logger = logging.getLogger(__name__)


@pointwise_dynamic(promotion_methods=[(0, 1, "ALWAYS_BOOL")])
@triton.jit
def gt_func(x, y):
    return x.to(tl.float32) > y


@pointwise_dynamic(is_tensor=[True, False], promotion_methods=[(0, 1, "ALWAYS_BOOL")])
@triton.jit
def gt_func_scalar(x, y):
    return x.to(tl.float32) > y


def _gt_forward(A, B):
    if isinstance(B, torch.Tensor):
        return gt_func(A, B)
    return gt_func_scalar(A, B)


def gt(A, B):
    logger.debug("GEMS GT")
    return _gt_forward(A, B)


def gt_scalar(A, B):
    logger.debug("GEMS GT_SCALAR")
    return gt_func_scalar(A, B)


def gt_tensor_(A, B):
    logger.debug("GEMS GT__TENSOR")
    return gt_func(A, B, out0=A)


def gt_scalar_(A, B):
    logger.debug("GEMS GT__SCALAR")
    return gt_func_scalar(A, B, out0=A)
