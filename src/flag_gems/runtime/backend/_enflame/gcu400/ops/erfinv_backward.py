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

"""Autograd bridge and Triton backward kernel for ``aten::erfinv``.

The pinned Torch build exposes no ``aten::erfinv_backward`` schema: ATen
derives the input gradient from the autograd formula
``grad * sqrt(pi)/2 * exp(self.erfinv().square())``. That formula is a
five-kernel elementwise chain -- ``erfinv`` (recomputed in the backward),
``pow``, ``exp``, a scalar multiply and the final gradient multiply -- and
every intermediate is written back in the storage dtype.

The kernel below fuses the whole chain into a single launch while keeping
ATen's per-op rounding boundaries (each intermediate is rounded to the
storage dtype), so fp32/fp16/bf16 gradients are bit-exact against native
autograd.

Domain note: ``erfinv`` is only real-valued on ``(-1, 1)``. At ``x = +-1``
the forward result is ``+-inf`` and the gradient is ``inf``; outside that
domain both are ``nan``. The kernel reproduces those values because it uses
the same libdevice primitives as ATen (``libdevice.erfinv`` / ``libdevice.exp``)
and clamps nothing.
"""

import logging
import math

import torch
import triton
import triton.language as tl
import triton.language.extra.libdevice as libdevice

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)

# d/dx erfinv(x) = sqrt(pi)/2 * exp(erfinv(x)^2).
_SQRTPI_OVER_2 = math.sqrt(math.pi) / 2.0

_SMALL_NUMEL = 4096
_SMALL_BLOCK = 256
_LARGE_BLOCK = 1024
_NUM_WARPS = 4

# GCU400 hardware limit on grid.x; the flat launch is clamped to it.
_MAX_GRID_X = 65535


@libentry()
@triton.jit(do_not_specialize=["n_elements"])
def _erfinv_backward_kernel(
    grad_output_ptr,
    x_ptr,
    grad_input_ptr,
    n_elements,
    C: tl.constexpr,
    BLOCK: tl.constexpr,
    LOWP: tl.constexpr,  # 0 = fp32, 1 = fp16, 2 = bf16
):
    pid = tl.program_id(axis=0)
    num_progs = tl.num_programs(axis=0)
    # GCU400 caps grid.x at 65535, so the launch is clamped and each program
    # walks the remaining blocks with a stride loop. When the grid is not
    # clamped every program owns exactly one block and the loop folds away.
    num_blocks = (n_elements + BLOCK - 1) // BLOCK
    arange = tl.arange(0, BLOCK)
    for block_id in tl.range(pid, num_blocks, num_progs):
        offsets = block_id * BLOCK + arange
        mask = offsets < n_elements

        grad = tl.load(grad_output_ptr + offsets, mask=mask, other=0.0)
        x = tl.load(x_ptr + offsets, mask=mask, other=0.0)

        # All math runs in fp32 and every step is rounded back to the storage
        # dtype, exactly like ATen's sequence of elementwise kernels does.
        xf = x.to(tl.float32)
        gf = grad.to(tl.float32)

        # Step 1: y = erfinv(x). ATen recomputes erfinv inside the backward graph;
        # libdevice.erfinv matches its `erfinv_kernel` for fp16/bf16/fp32 inputs.
        y = libdevice.erfinv(xf)
        if LOWP == 1:
            y = y.to(tl.float16).to(tl.float32)
        elif LOWP == 2:
            y = y.to(tl.bfloat16).to(tl.float32)

        # Step 2: squared = y.pow(2)
        squared = y * y
        if LOWP == 1:
            squared = squared.to(tl.float16).to(tl.float32)
        elif LOWP == 2:
            squared = squared.to(tl.bfloat16).to(tl.float32)

        # Step 3: exponential = exp(squared).
        if LOWP == 0:
            # libdevice.exp is bit-exact with ATen's expf on fp32.
            exponential = libdevice.exp(squared)
        else:
            # ex2.approx.f32 has ~2 ULP of error, which the storage-dtype rounding
            # of this very step absorbs for fp16/bf16 inputs.
            exponential = tl.math.exp2(squared * 1.4426950408889634)
        if LOWP == 1:
            exponential = exponential.to(tl.float16).to(tl.float32)
        elif LOWP == 2:
            exponential = exponential.to(tl.bfloat16).to(tl.float32)

        # Step 4: tmp = sqrt(pi)/2 * exponential  (scalar mul, rounded)
        tmp = C * exponential
        if LOWP == 1:
            tmp = tmp.to(tl.float16).to(tl.float32)
        elif LOWP == 2:
            tmp = tmp.to(tl.bfloat16).to(tl.float32)

        # Step 5: grad_input = tmp * grad_output  (binary mul, rounded)
        out = tmp * gf
        if LOWP == 1:
            out = out.to(tl.float16)
        elif LOWP == 2:
            out = out.to(tl.bfloat16)

        tl.store(grad_input_ptr + offsets, out, mask=mask)


def _lowp_code(dtype: torch.dtype) -> int:
    if dtype == torch.float16:
        return 1
    if dtype == torch.bfloat16:
        return 2
    return 0


def erfinv_backward(grad_output: torch.Tensor, x: torch.Tensor):
    """Gradient of ``erfinv``: ``grad_output * sqrt(pi)/2 * exp(erfinv(x)^2)``.

    Args:
        grad_output: Gradient w.r.t. the ``erfinv`` output.
        x: Original input tensor of ``erfinv`` (used to recompute the output).

    Returns:
        Gradient w.r.t. the input, with the same dtype as ``x``.
    """
    logger.debug("GEMS_ENFLAME_GCU400 ERFINV_BACKWARD")
    if grad_output.numel() == 0:
        return torch.empty(grad_output.shape, dtype=x.dtype, device=x.device)

    grad_contig = grad_output.contiguous()
    x_contig = x.contiguous()
    # The gradient keeps the forward input's dtype: ATen's formula rounds every
    # intermediate to that storage dtype.
    grad_input = torch.empty(
        grad_contig.shape, dtype=x.dtype, device=grad_contig.device
    )
    n_elements = grad_contig.numel()
    block = _SMALL_BLOCK if n_elements <= _SMALL_NUMEL else _LARGE_BLOCK
    # 1024 * 65535 elements is the largest single-wave launch; beyond that the
    # kernel strides so grid.x never exceeds the GCU400 cap.
    grid = (min(triton.cdiv(n_elements, block), _MAX_GRID_X),)
    with torch_device_fn.device(grad_output.device):
        _erfinv_backward_kernel[grid](
            grad_contig,
            x_contig,
            grad_input,
            n_elements,
            C=_SQRTPI_OVER_2,
            BLOCK=block,
            LOWP=_lowp_code(x.dtype),
            num_warps=_NUM_WARPS,
        )
    return grad_input
