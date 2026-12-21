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
"""GCU400 specialization of the ``torch.div`` input gradients.

``grad_self = grad / other`` and ``grad_other = -grad * (self / other) / other``
are evaluated with the same rounding chain as ATen's ``DivBackward0`` so the
result stays within the native oracle.  The common implementation launches one
program per tile; for tensors above 65535 * BLOCK elements that grid exceeds the
GCU400 grid.x hardware limit, so this copy uses a fixed 48-CTA grid with a
grid-stride loop instead.

The broadcast case (``self`` and ``other`` of different shapes) is not covered
by this flat path and falls back to the common general implementation, which
reduces the gradients back to each operand's own shape.
"""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.ops.div_backward import div_backward as _common_div_backward
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)

_BLOCK = 8192
_NUM_WARPS = 4
# 48 CTAs match the GCU400 SIP topology; the grid-stride loop keeps grid.x well
# under the 65535 hardware limit for arbitrarily large tensors.
_GRID = 48


@libentry()
@triton.jit(do_not_specialize=["n_elements"])
def _div_backward_kernel(
    grad_ptr,
    self_ptr,
    other_ptr,
    grad_self_ptr,
    grad_other_ptr,
    n_elements,
    IS64: tl.constexpr,
    BLOCK: tl.constexpr,
    GRID_SIZE: tl.constexpr,
):
    num_tiles = tl.cdiv(n_elements, BLOCK)
    for tile_id in tl.range(tl.program_id(0), num_tiles, GRID_SIZE):
        offsets = tile_id * BLOCK + tl.arange(0, BLOCK)
        mask = offsets < n_elements

        grad = tl.load(grad_ptr + offsets, mask=mask)
        a = tl.load(self_ptr + offsets, mask=mask)
        b = tl.load(other_ptr + offsets, mask=mask)

        if IS64:
            grad_self = grad / b
            grad_other = -grad * ((a / b) / b)
        else:
            # ATen rounds each elementwise result in the storage dtype before
            # feeding it to the next op, and uses IEEE round-to-nearest division.
            dt = grad_ptr.dtype.element_ty
            g32 = grad.to(tl.float32)
            a32 = a.to(tl.float32)
            b32 = b.to(tl.float32)

            grad_self = tl.math.div_rn(g32, b32).to(dt)
            ab = tl.math.div_rn(a32, b32).to(dt)
            ab_over_b = tl.math.div_rn(ab.to(tl.float32), b32).to(dt)
            grad_other = (-grad * ab_over_b).to(dt)

        tl.store(grad_self_ptr + offsets, grad_self, mask=mask)
        tl.store(grad_other_ptr + offsets, grad_other, mask=mask)


def _div_backward_impl(grad_output: torch.Tensor, a: torch.Tensor, b: torch.Tensor):
    """Equal-shape contiguous Triton path."""
    grad_contig = grad_output.contiguous()
    a_contig = a.contiguous()
    b_contig = b.contiguous()

    grad_self = torch.empty(a.shape, dtype=a.dtype, device=a.device)
    grad_other = torch.empty(b.shape, dtype=b.dtype, device=b.device)

    n_elements = a_contig.numel()
    if n_elements == 0:
        return grad_self, grad_other

    grid = (min(_GRID, triton.cdiv(n_elements, _BLOCK)),)
    with torch_device_fn.device(a.device):
        _div_backward_kernel[grid](
            grad_contig,
            a_contig,
            b_contig,
            grad_self,
            grad_other,
            n_elements,
            IS64=(a.dtype == torch.float64),
            BLOCK=_BLOCK,
            GRID_SIZE=_GRID,
            num_warps=_NUM_WARPS,
        )
    return grad_self, grad_other


def div_backward(
    grad_output: torch.Tensor,
    self_: torch.Tensor,
    other: torch.Tensor,
):
    """Gradients of ``self_ / other``.

    Args:
        grad_output: Upstream gradient, already broadcast to the output shape.
        self_: Numerator of the forward division.
        other: Denominator of the forward division.

    Returns:
        Tuple ``(grad_self, grad_other)`` matching the shapes of ``self_`` and
        ``other``.
    """
    logger.debug("GEMS_ENFLAME_GCU400 DIV_BACKWARD")
    if not isinstance(grad_output, torch.Tensor):
        raise TypeError("div_backward expects grad_output to be a torch.Tensor")
    if not isinstance(self_, torch.Tensor) or not isinstance(other, torch.Tensor):
        raise TypeError("div_backward expects tensor self_ and other arguments")

    if self_.shape != other.shape:
        return _common_div_backward(grad_output, self_, other)

    return _div_backward_impl(grad_output, self_, other)
