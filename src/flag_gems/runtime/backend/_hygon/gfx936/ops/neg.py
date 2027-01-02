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

from flag_gems.ops.neg import _execute, _needs_graph_op, _negative_value
from flag_gems.ops.neg import neg as _generic_neg
from flag_gems.runtime import torch_device_fn

logger = logging.getLogger(__name__)


@triton.jit
def _neg_dense(x, out, n, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n
    values = tl.load(x + offsets, mask, other=0)
    tl.store(out + offsets, _negative_value(values), mask)


def neg(A):
    if (
        _needs_graph_op(A)
        or (torch.is_grad_enabled() and A.requires_grad)
        or A.dtype not in (torch.float16, torch.bfloat16, torch.float32)
        or not A.is_contiguous()
        or A.numel() >= 2**31
    ):
        return _generic_neg(A)
    logger.debug("GEMS_HYGON_GFX936 NEG")
    out = torch.empty_like(A)
    n = A.numel()
    if n:
        block = 2048 if A.element_size() == 2 and n >= 524288 else 1024
        # Share the bounded launcher cache with the generic backward path.
        # Include the kernel to keep the two argument signatures distinct.
        key = (_neg_dense, A.device, A.dtype, n, A.data_ptr() & 15, out.data_ptr() & 15)
        with torch_device_fn.device(A.device):
            _execute(_neg_dense, key, triton.cdiv(n, block), (A, out, n, block))
    return out
