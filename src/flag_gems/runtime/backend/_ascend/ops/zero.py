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

import flag_gems
from flag_gems.ops.zero import _prepare_zero_out

from .zeros import zero_ as _zero_strided

_MAX_GRID_X = 65535  # device grid-dimension limit (Ascend coreDim <= 65535)

logger = logging.getLogger(__name__)


@triton.jit
def zero_kernel(
    out_ptr,  # *Pointer* to tensor to be zeroed
    n_elements,  # Number of elements
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    # Grid-stride loop: the launch grid is capped (see _MAX_GRID_X).
    step = tl.num_programs(axis=0) * BLOCK_SIZE
    block_start = pid * BLOCK_SIZE
    z = tl.zeros([BLOCK_SIZE], dtype=out_ptr.dtype.element_ty)
    while block_start < n_elements:
        offsets = block_start + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements
        tl.store(out_ptr + offsets, z, mask=mask)
        block_start += step


def _launch_zero_kernel(tensor: torch.Tensor):
    assert isinstance(tensor, torch.Tensor), "Expected a torch.Tensor"
    if tensor.device.type != flag_gems.device:
        raise ValueError(f"Tensor must be on {flag_gems.device} device")
    assert tensor.is_contiguous(), "Tensor must be contiguous"
    assert tensor.numel() >= 0
    n_elements = tensor.numel()
    if n_elements == 0:
        return tensor
    grid = lambda meta: (min(triton.cdiv(n_elements, meta["BLOCK_SIZE"]), _MAX_GRID_X),)
    if flag_gems.vendor_name == "ascend":
        # A pure store kernel benefits from wide tiles: 32768 fp32 (128 KB) still
        # fits the 196 KB UB budget.
        block_size = 32768 if tensor.element_size() <= 4 else 8192
    else:
        block_size = 1024
    zero_kernel.run(tensor, n_elements, BLOCK_SIZE=block_size, grid=grid, warmup=False)
    return tensor


def zero_(x: torch.Tensor):
    if not x.is_contiguous():
        # `zero_kernel` walks flat offsets and ignores strides, so delegate
        # non-contiguous inputs to the stride-aware Ascend kernel.
        return _zero_strided(x)
    return _launch_zero_kernel(x)


def zero(self):
    logger.debug("GEMS_ASCEND ZERO")
    return zero_(torch.empty_like(self))


def zero_out(self, *, out):
    logger.debug("GEMS_ASCEND ZERO_OUT")
    return zero_(_prepare_zero_out(self, out))
