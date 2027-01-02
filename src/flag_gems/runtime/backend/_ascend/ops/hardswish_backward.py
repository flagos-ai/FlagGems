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

"""Ascend ``hardswish_backward``.

The shared pointwise kernel runs one 512-element tile per program, which on
Ascend leaves the vector pipe underfed: on 4096x4096 it measured 0.53-0.55x of
ATen for float16/bfloat16 and 0.77x for float32.  This override serves the
contiguous same-shape fast path with a persistent grid-stride kernel whose
grid is capped at the vector-core count (48) and whose tile is the widest that
still fits the 192 KiB unified buffer: 8192 elements for 16-bit types and 4096
for float32.  Small inputs shrink the tile so the work still spreads across
several cores.

The arithmetic is the generic branch ``0 / (2x + 3) / 6 / 1`` evaluated in
float32 with a reciprocal multiply; the explicit boundary selects preserve
ATen's NaN/Inf results.  Everything else (broadcast, non-contiguous operands,
dtype promotion, other dtypes) is delegated to the shared implementation.
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.ops.hardswish_backward import (
    hardswish_backward as _generic_hardswish_backward,
)
from flag_gems.runtime import torch_device_fn

logger = logging.getLogger(__name__)

# Ascend requires coreDim <= 65535 (docs/content/en/optimization/ascend.md).
_MAX_GRID = 65535


def _vector_cores(device):
    try:
        properties = triton.runtime.driver.active.utils.get_device_properties(
            device.index
        )
        cores = int(properties.get("num_vectorcore") or 0)
        if cores > 0:
            return cores
    except Exception:
        pass
    return 32


@triton.jit
def _hardswish_backward_kernel(
    grad_output_ptr,
    self_ptr,
    out_ptr,
    n_elements,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)
    for start in range(pid * BLOCK, n_elements, num_programs * BLOCK):
        offsets = start.to(tl.int64) + tl.arange(0, BLOCK)
        mask = offsets < n_elements
        grad_output = tl.load(grad_output_ptr + offsets, mask=mask, other=0)
        self_val = tl.load(self_ptr + offsets, mask=mask, other=0)
        grad_output_fp32 = grad_output.to(tl.float32)
        self_fp32 = self_val.to(tl.float32)
        slope = tl.where(
            self_fp32 <= -3.0,
            0.0,
            tl.where(self_fp32 < 3.0, (2.0 * self_fp32 + 3.0) * (1.0 / 6.0), 1.0),
        )
        result = grad_output_fp32 * slope
        tl.store(out_ptr + offsets, result.to(out_ptr.dtype.element_ty), mask=mask)


def _launch(grad_output, self, out):
    n = grad_output.numel()
    if n == 0:
        return
    cores = _vector_cores(grad_output.device)
    big_block = 8192 if grad_output.element_size() <= 2 else 4096
    # Shrink the tile for small inputs so more than one core is used; the
    # 64x64 benchmark case measured 1.2-1.4x with a 4096 tile and 1.7-3.1x
    # with a 512 tile spread over 8 cores.
    block = big_block
    while block > 512 and n < block * 4:
        block //= 2
    grid = min(triton.cdiv(n, block), cores, _MAX_GRID)
    with torch_device_fn.device(grad_output.device):
        _hardswish_backward_kernel[(grid,)](
            grad_output,
            self,
            out,
            n,
            BLOCK=block,
            num_warps=4,
        )


def hardswish_backward(grad_output, self):
    logger.debug("GEMS_ASCEND HARDSWISH_BACKWARD")
    if (
        isinstance(grad_output, torch.Tensor)
        and isinstance(self, torch.Tensor)
        and grad_output.device.type == "npu"
        and self.device == grad_output.device
        and grad_output.dtype == self.dtype
        and grad_output.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and grad_output.shape == self.shape
        and grad_output.is_contiguous()
        and self.is_contiguous()
        and grad_output.numel() < 2**31 - 8192
    ):
        out = torch.empty_like(grad_output)
        _launch(grad_output, self, out)
        return out
    return _generic_hardswish_backward(grad_output, self)
