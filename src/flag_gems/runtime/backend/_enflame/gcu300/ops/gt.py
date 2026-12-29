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


def _is_float64_scalar(*args):
    return any(
        isinstance(a, torch.Tensor) and a.dtype == torch.float64 and a.ndim == 0
        for a in args
    )


@pointwise_dynamic(promotion_methods=[(0, 1, "ALWAYS_BOOL")])
@triton.jit
def gt_func(x, y):
    return x.to(tl.float32) > y


def gt(A, B):
    logger.debug("GEMS_ENFLAME_GCU300 GT")
    if isinstance(A, torch.Tensor) and A.dtype == torch.int64:
        A = A.to(torch.int32)
    if isinstance(B, torch.Tensor) and B.dtype == torch.int64:
        B = B.to(torch.int32)
    if _is_float64_scalar(A, B):
        dev = A.device if isinstance(A, torch.Tensor) else B.device
        A_cpu = A.cpu() if isinstance(A, torch.Tensor) else A
        B_cpu = B.cpu() if isinstance(B, torch.Tensor) else B
        return torch.gt(A_cpu, B_cpu).to(dev)
    return gt_func(A, B)


@pointwise_dynamic(is_tensor=[True, False], promotion_methods=[(0, 1, "ALWAYS_BOOL")])
@triton.jit
def gt_func_scalar(x, y):
    return x.to(tl.float32) > y


def gt_scalar(A, B):
    if A.dtype == torch.float64 and A.ndim == 0:
        return torch.gt(A.cpu(), B).to(A.device)
    if isinstance(A, torch.Tensor) and A.dtype == torch.int64:
        A = A.to(torch.int32)
    if isinstance(B, torch.Tensor) and B.dtype == torch.int64:
        B = B.to(torch.int32)
    logger.debug("GEMS_ENFLAME_GCU300 GT_SCALAR")
    return gt_func_scalar(A, B)
