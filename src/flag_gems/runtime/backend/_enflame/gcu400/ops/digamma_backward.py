# Copyright 2026, The FlagOS Contributors.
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
"""GCU400 specialization of the ``torch.digamma`` input gradient.

``grad_input = grad_output * polygamma(1, x)`` matches ATen's
``DigammaBackward0`` rounding chain: for float16/bfloat16 the trigamma is
computed in float32 from an upcast input, materialised in the input dtype, and
only then multiplied by ``grad_output``. The common implementation launches one
program per tile, whose grid exceeds the GCU400 grid.x hardware limit on large
tensors, so this copy uses a capped grid with a grid-stride loop.
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn

logger = logging.getLogger(__name__)

_BLOCK_SIZE = 1024
_GRID_SIZE = 48
_NUM_WARPS = 4


@triton.jit
def _trigamma_f32(x):
    """fp32 trigamma, mirroring ATen's CUDA ``calc_trigamma<float>``."""
    pi = tl.full([], 3.1415926535897932384626433832795028841971, tl.float32)
    c6 = tl.full([], 1.0 / 6.0, tl.float32)
    c30 = tl.full([], 1.0 / 30.0, tl.float32)
    c42 = tl.full([], 1.0 / 42.0, tl.float32)

    reflect = x < 0.5
    s = tl.sin(pi * x)
    result = tl.where(reflect, -(pi * pi) / (s * s), 0.0)
    y = tl.where(reflect, 1.0 - x, x)

    for _ in range(6):
        result += 1.0 / (y * y)
        y += 1.0

    iyy = 1.0 / (y * y)
    result += (1.0 + 1.0 / (2.0 * y) + iyy * (c6 - iyy * (c30 - iyy * c42))) / y

    sign = tl.where(reflect, -1.0, 1.0)
    return sign * result


@triton.jit
def _trigamma_f64(x):
    """fp64 trigamma, bit-exact with ATen's ``calc_trigamma<double>``."""
    pi = tl.full([], 3.1415926535897932384626433832795028841971, tl.float64)
    c6 = tl.full([], 1.0 / 6.0, tl.float64)
    c30 = tl.full([], 1.0 / 30.0, tl.float64)
    c42 = tl.full([], 1.0 / 42.0, tl.float64)

    reflect = x < 0.5
    s = tl.sin(pi * x)
    result = tl.where(reflect, -(pi * pi) / (s * s), 0.0)
    y = tl.where(reflect, 1.0 - x, x)

    for _ in range(6):
        result += 1.0 / (y * y)
        y += 1.0

    iyy = 1.0 / (y * y)
    result += (1.0 + 1.0 / (2.0 * y) + iyy * (c6 - iyy * (c30 - iyy * c42))) / y

    sign = tl.where(reflect, -1.0, 1.0)
    return sign * result


@triton.jit
def digamma_backward_kernel(
    g_ptr,
    x_ptr,
    o_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
    GRID_SIZE: tl.constexpr,
    IS64: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    num_tile = (n_elements + BLOCK_SIZE - 1) // BLOCK_SIZE
    for tile_id in tl.range(pid, num_tile, GRID_SIZE):
        offsets = tile_id * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements

        g = tl.load(g_ptr + offsets, mask=mask)
        x = tl.load(x_ptr + offsets, mask=mask)

        if IS64:
            grad_input = g * _trigamma_f64(x)
        else:
            poly = _trigamma_f32(x.to(tl.float32))
            poly = poly.to(o_ptr.dtype.element_ty)
            grad_input = g * poly

        tl.store(o_ptr + offsets, grad_input, mask=mask)


def digamma_backward(grad_output: torch.Tensor, x: torch.Tensor):
    """``grad_output * polygamma(1, x)`` for the first-order digamma gradient."""
    logger.debug("GEMS_ENFLAME_GCU400 DIGAMMA_BACKWARD")
    if not isinstance(grad_output, torch.Tensor) or not isinstance(x, torch.Tensor):
        raise TypeError("digamma_backward expects two torch.Tensor arguments")

    if grad_output.numel() == 0:
        return torch.empty(x.shape, dtype=x.dtype, device=x.device)

    if grad_output.shape != x.shape:
        grad_output = grad_output.expand(x.shape)
    grad_contig = grad_output.contiguous()
    x_contig = x.contiguous()

    grad_input = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    n_elements = x_contig.numel()
    num_tile = triton.cdiv(n_elements, _BLOCK_SIZE)
    grid = (min(_GRID_SIZE, num_tile), 1, 1)
    with torch_device_fn.device(x.device):
        digamma_backward_kernel[grid](
            grad_contig,
            x_contig,
            grad_input,
            n_elements,
            BLOCK_SIZE=_BLOCK_SIZE,
            GRID_SIZE=min(_GRID_SIZE, num_tile),
            IS64=x.dtype == torch.float64,
            num_warps=_NUM_WARPS,
        )
    return grad_input
