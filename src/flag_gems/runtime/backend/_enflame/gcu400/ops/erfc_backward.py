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

"""GCU400-specific ``erfc`` backward.

The shared kernel launches one CTA per 1024 elements, which exceeds the
65535-wide grid cap for inputs above 67M elements. The kernel body -- the
per-op rounding order that keeps the gradient bit-exact against ATen's
autograd chain -- is reused unchanged; only BLOCK grows when needed so the
grid stays within the hardware cap.
"""

import logging

import torch
import triton

from flag_gems.ops.erfc_backward import _NEG_M_2_SQRTPI, _erfc_backward_kernel
from flag_gems.runtime import torch_device_fn

logger = logging.getLogger(__name__)

_BLOCK_SIZE = 1024
_NUM_WARPS = 4
_GRID_CAP = 65535


def erfc_backward(grad_output: torch.Tensor, x: torch.Tensor):
    """Gradient of ``erfc``: elementwise ``-grad_output * 2/sqrt(pi) * exp(-x^2)``."""
    logger.debug("GEMS_ENFLAME_GCU400 ERFC_BACKWARD")
    if grad_output.numel() == 0:
        return torch.empty(grad_output.shape, dtype=x.dtype, device=x.device)

    grad_contig = grad_output.contiguous()
    grad_input = torch.empty(grad_contig.shape, dtype=x.dtype, device=x.device)
    n_elements = grad_contig.numel()
    block = max(_BLOCK_SIZE, triton.next_power_of_2(triton.cdiv(n_elements, _GRID_CAP)))
    grid = ((n_elements + block - 1) // block,)
    with torch_device_fn.device(grad_output.device):
        _erfc_backward_kernel[grid](
            grad_contig,
            x.contiguous(),
            grad_input,
            n_elements,
            C=_NEG_M_2_SQRTPI,
            BLOCK=block,
            num_warps=_NUM_WARPS,
        )
    return grad_input


class ErfcFunction(torch.autograd.Function):
    """Autograd bridge mirroring the shared one, wired to this backend kernel."""

    @staticmethod
    def forward(ctx, x):
        from .special_erfc import erfc

        ctx.save_for_backward(x)
        return erfc(x)

    @staticmethod
    def backward(ctx, grad_output):
        (x,) = ctx.saved_tensors
        if not ctx.needs_input_grad[0]:
            return None
        return erfc_backward(grad_output, x)


__all__ = ["erfc_backward"]
