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

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry, tl_extra_shim

logger = logging.getLogger(__name__)

_NUM_SIPS = 24
_GRID_CAP = _NUM_SIPS * 2


@triton.jit
def _logical_offset(linear, shape: tl.constexpr, strides: tl.constexpr):
    offset = linear * 0
    for axis in tl.static_range(len(shape) - 1, -1, -1):
        coordinate = linear % shape.value[axis]
        linear //= shape.value[axis]
        offset += coordinate * strides.value[axis]
    return offset


@libentry()
@triton.jit
def asin_backward_kernel(
    grad_output,
    x,
    grad_input,
    n_elements,
    SHAPE: tl.constexpr,
    GRAD_STRIDES: tl.constexpr,
    X_STRIDES: tl.constexpr,
    IS_CONTIGUOUS: tl.constexpr,
    LARGE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    EVEN: tl.constexpr,
):
    program_id = tl.program_id(0)
    num_programs = tl.num_programs(0)
    if LARGE:
        program_id = program_id.to(tl.int64)
        num_programs = num_programs.to(tl.int64)
    num_blocks = (n_elements + BLOCK_SIZE - 1) // BLOCK_SIZE
    for block_id in tl.range(program_id, num_blocks, num_programs):
        logical = block_id * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        if EVEN:
            if IS_CONTIGUOUS:
                grad = tl.load(grad_output + logical)
                value = tl.load(x + logical)
            else:
                grad = tl.load(
                    grad_output + _logical_offset(logical, SHAPE, GRAD_STRIDES)
                )
                value = tl.load(x + _logical_offset(logical, SHAPE, X_STRIDES))
        else:
            mask = logical < n_elements
            if IS_CONTIGUOUS:
                grad = tl.load(grad_output + logical, mask=mask, other=0.0)
                value = tl.load(x + logical, mask=mask, other=0.0)
            else:
                grad = tl.load(
                    grad_output + _logical_offset(logical, SHAPE, GRAD_STRIDES),
                    mask=mask,
                    other=0.0,
                )
                value = tl.load(
                    x + _logical_offset(logical, SHAPE, X_STRIDES),
                    mask=mask,
                    other=0.0,
                )

        # Match the dtype roundings in ATen's generated formula:
        # grad * (-self * self + 1).rsqrt().conj().
        if value.dtype == tl.float32:
            # abs(x * x) is a no-op for the non-negative square but keeps the GCU
            # backend from contracting the mul and sub into a single FMA.
            radicand = 1.0 - tl.abs(value * value)
            result = grad * tl.rsqrt(radicand)
        else:
            grad_compute = grad.to(tl.float32)
            value_compute = value.to(tl.float32)
            squared = tl_extra_shim.mul_rn(value_compute, value_compute).to(value.dtype)
            radicand = (1.0 - squared.to(tl.float32)).to(value.dtype)
            derivative = tl.rsqrt(radicand.to(tl.float32)).to(value.dtype)
            result = (grad_compute * derivative.to(tl.float32)).to(grad.dtype)
        if EVEN:
            tl.store(grad_input + logical, result)
        else:
            tl.store(grad_input + logical, result, mask=mask)


def asin_backward(grad_output: torch.Tensor, x: torch.Tensor):
    """Fused real-valued adjoint of asin in one tiled Triton kernel."""
    logger.debug("GEMS_ENFLAME_GCU400 ASIN_BACKWARD")
    if grad_output.device != x.device:
        raise RuntimeError("asin_backward: grad_output and x must share a device")
    if grad_output.dtype != x.dtype:
        raise RuntimeError("asin_backward: grad_output and x must share a dtype")
    if grad_output.shape != x.shape:
        raise RuntimeError("asin_backward: grad_output and x must share a shape")

    grad_input = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    n_elements = x.numel()
    if n_elements == 0:
        return grad_input

    block_size, num_warps = _choose_launch(n_elements, x.element_size())
    grid = (min(triton.cdiv(n_elements, block_size), _GRID_CAP),)
    with torch_device_fn.device(x.device):
        asin_backward_kernel[grid](
            grad_output,
            x,
            grad_input,
            n_elements,
            SHAPE=tuple(x.shape),
            GRAD_STRIDES=tuple(grad_output.stride()),
            X_STRIDES=tuple(x.stride()),
            IS_CONTIGUOUS=x.is_contiguous() and grad_output.is_contiguous(),
            LARGE=n_elements > 2147483647,
            BLOCK_SIZE=block_size,
            EVEN=(n_elements % block_size) == 0,
            num_warps=num_warps,
        )
    return grad_input


def _choose_launch(n_elements, itemsize):
    if n_elements <= 8192:
        return 1024, 4
    if n_elements <= 65536:
        return 8192, 2
    if itemsize == 4:
        return 32768, 4
    if n_elements > (1 << 28):
        return 131072, 4
    return 65536, 4
