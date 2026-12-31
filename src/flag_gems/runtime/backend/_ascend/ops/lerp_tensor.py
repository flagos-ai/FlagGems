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

"""Ascend ``lerp_tensor`` / ``lerp_tensor_``.

The previous Ascend override launched one TLE program per 4096-element tile.
At 1G elements that is 262144 programs, which exceeds the Ascend coreDim limit
of 65535 and fails the launch, and on smaller shapes the per-tile program
overhead left ~0.45-0.66x of ATen on the core benchmark.

This override keeps a persistent grid-stride kernel whose grid is capped at the
vector-core count and whose 4096-element tile fits the 192 KiB unified buffer
for the fp32 evaluation at the native precision ATen specifies: the two-branch
form is folded into one select of the base and slope so the whole body is
``base + (end - input) * slope``, which measured 1.1-1.5x of ATen for
float16/bfloat16/float32.  Small inputs shrink the tile so more than one core
is used.  In-place and out-of-place share the kernel (it reads each element
before writing it back, so aliasing the output with the input is safe).

The contiguous same-shape fast path covers the benchmarked layout; broadcast,
non-contiguous operands, other dtypes and grad-requiring autograd calls (the
shared ``lerp_tensor`` wraps them in ``LerpTensorOpFunction``) fall back to the
shared implementation.
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.ops.lerp import lerp_tensor as _generic_lerp_tensor
from flag_gems.runtime import torch_device_fn

logger = logging.getLogger(__name__)

_FAST_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_MAX_GRID = 65535
_WIDE_TILE = 4096
_SMALL_TILE = 512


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
def _lerp_tensor_kernel(x_ptr, e_ptr, w_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)
    for start in range(pid * BLOCK, n_elements, num_programs * BLOCK):
        offsets = start.to(tl.int64) + tl.arange(0, BLOCK)
        mask = offsets < n_elements
        x = tl.load(x_ptr + offsets, mask=mask, other=0).to(tl.float32)
        e = tl.load(e_ptr + offsets, mask=mask, other=0).to(tl.float32)
        w = tl.load(w_ptr + offsets, mask=mask, other=0).to(tl.float32)
        diff = e - x
        small = tl.abs(w) < 0.5
        base = tl.where(small, x, e)
        slope = tl.where(small, w, w - 1.0)
        result = base + diff * slope
        tl.store(out_ptr + offsets, result.to(out_ptr.dtype.element_ty), mask=mask)


def _launch(input, end, weight, out):
    n = input.numel()
    if n == 0:
        return
    cores = _vector_cores(input.device)
    # A 4096-element tile is the widest that fits the 192 KiB UB for the
    # fp32-lane body; small inputs use a problem-sized tile (one program for
    # <= 4096 elements measured faster than a multi-program split).
    block = _WIDE_TILE
    if n < _WIDE_TILE * 32:
        block = min(_WIDE_TILE, 1 << max(0, (n - 1).bit_length()))
        block = max(block, _SMALL_TILE)
    grid = min(triton.cdiv(n, block), cores, _MAX_GRID)
    with torch_device_fn.device(input.device):
        _lerp_tensor_kernel[(grid,)](
            input,
            end,
            weight,
            out,
            n,
            BLOCK=block,
            multibuffer=True,
        )


def _fast_path(input, end, weight):
    if not (
        isinstance(input, torch.Tensor)
        and isinstance(end, torch.Tensor)
        and isinstance(weight, torch.Tensor)
        and input.device.type == "npu"
        and end.device == input.device
        and weight.device == input.device
        and input.dtype in _FAST_DTYPES
        and end.dtype == input.dtype
        and weight.dtype == input.dtype
        and input.shape == end.shape
        and weight.shape == input.shape
        and input.is_contiguous()
        and end.is_contiguous()
        and weight.is_contiguous()
        and input.numel() < 2**31 - _WIDE_TILE
    ):
        return None
    return True


def lerp_tensor(input, end, weight):
    logger.debug("GEMS_ASCEND LERP_TENSOR")
    if _fast_path(input, end, weight) and not (
        torch.is_grad_enabled()
        and (input.requires_grad or end.requires_grad or weight.requires_grad)
    ):
        out = torch.empty_like(input)
        _launch(input, end, weight, out)
        return out
    return _generic_lerp_tensor(input, end, weight)


def lerp_tensor_(input, end, weight):
    logger.debug("GEMS_ASCEND LERP_TENSOR_")
    if _fast_path(input, end, weight) and not (
        torch.is_grad_enabled() and input.requires_grad
    ):
        _launch(input, end, weight, input)
        return input
    from flag_gems.ops.lerp import lerp_tensor_ as _generic_lerp_tensor_

    return _generic_lerp_tensor_(input, end, weight)
