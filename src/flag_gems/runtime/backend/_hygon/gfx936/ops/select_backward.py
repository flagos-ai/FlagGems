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

from flag_gems.ops.copy import copy_
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)


@libentry(cache_binding=True)
@triton.jit(do_not_specialize=["index"])
def _select_backward_kernel(
    grad,
    out,
    numel: tl.constexpr,
    inner: tl.constexpr,
    dim_size: tl.constexpr,
    index,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    if numel > 2**31 - 1:
        pid = pid.to(tl.int64)
    offsets = pid * BLOCK + tl.arange(0, BLOCK)
    rows = offsets // inner
    selected = rows % dim_size == index
    grad_offsets = rows // dim_size * inner + offsets % inner
    values = tl.load(grad + grad_offsets, (offsets < numel) & selected, other=0)
    tl.store(out + offsets, values, offsets < numel)


def select_backward(grad, input_sizes, dim, index, out=None):
    logger.debug("GEMS_HYGON_GFX936 SELECT_BACKWARD")
    sizes = tuple(input_sizes)
    dim = int(dim)
    index = int(index)
    if not -len(sizes) <= dim < len(sizes):
        raise ValueError("invalid dim")
    dim %= len(sizes)
    dim_size = sizes[dim]
    if not -dim_size <= index < dim_size:
        raise ValueError("index out of range")
    index %= dim_size

    if out is not None:
        if out.shape != sizes:
            raise ValueError("out shape mismatch")
        if out.dtype != grad.dtype:
            raise ValueError("dtype mismatch")
        if out.device != grad.device:
            raise ValueError("device mismatch")

    numel = math.prod(sizes)
    if grad.numel() != numel // dim_size:
        raise RuntimeError("grad size mismatch")
    # The kernel writes a dense result. Copy back through the view's strides
    # when needed, and keep aliased gradient storage intact during the launch.
    target = out
    if out is None or not out.is_contiguous() or torch._C._is_alias_of(out, grad):
        target = torch.empty(sizes, dtype=grad.dtype, device=grad.device)
    if numel:
        inner = math.prod(sizes[dim + 1 :])
        block = 4096
        with torch_device_fn.device(grad.device):
            _select_backward_kernel[(triton.cdiv(numel, block),)](
                grad.contiguous(), target, numel, inner, dim_size, index, block
            )
    if out is not None and target is not out:
        return copy_(out, target)
    return target
