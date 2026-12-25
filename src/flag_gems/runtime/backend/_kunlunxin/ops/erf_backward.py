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

"""Kunlunxin XPU tile selection for the shared ``erf_backward`` kernel.

The kernel body (including ATen's per-op rounding order) stays in the generic
operator module; only the launch tile differs here.
"""

import importlib
import logging

import torch

from flag_gems.ops.erf_backward import _M_2_SQRTPI, _NUM_WARPS, _erf_backward_kernel
from flag_gems.runtime import torch_device_fn

logger = logging.getLogger(__name__)

# On Kunlunxin XPU ``exp`` is a per-lane extern call and the bf16 RNE chain runs
# on the integer pipe, so the kernel is work-throughput bound rather than launch
# bound once the tile is large.  A 4x wider tile measured ~1.6x faster at 2**28
# elements there; small inputs stay launch bound and keep the narrow tile.
_BLOCK_SIZE = 16384
_SMALL_BLOCK_SIZE = 4096
_SMALL_INPUT = 65536


def erf_backward(grad_output: torch.Tensor, x: torch.Tensor):
    """Gradient of ``erf``: elementwise ``grad_output * 2/sqrt(pi) * exp(-x^2)``.

    Args:
        grad_output: Gradient w.r.t. the ``erf`` output.
        x: Original input tensor (used only for shape/dtype/device).

    Returns:
        Gradient w.r.t. the input, with the same dtype as ``x``.
    """
    logger.debug("GEMS_KUNLUNXIN ERF_BACKWARD")
    if grad_output.numel() == 0:
        return torch.empty(grad_output.shape, dtype=x.dtype, device=x.device)

    grad_contig = grad_output.contiguous()
    grad_input = torch.empty(grad_contig.shape, dtype=x.dtype, device=x.device)
    n_elements = grad_contig.numel()
    block = _BLOCK_SIZE if n_elements > _SMALL_INPUT else _SMALL_BLOCK_SIZE
    grid = ((n_elements + block - 1) // block,)
    with torch_device_fn.device(grad_output.device):
        _erf_backward_kernel[grid](
            grad_contig,
            x.contiguous(),
            grad_input,
            n_elements,
            C=_M_2_SQRTPI,
            BLOCK=block,
            num_warps=_NUM_WARPS,
        )
    return grad_input


# ``ErfFunction.backward`` resolves ``erf_backward`` from the shared module's
# globals, so updating that global keeps both the direct call and the autograd
# bridge on this XPU launch configuration.
_shared_erf_backward = importlib.import_module("flag_gems.ops.erf_backward")
_shared_erf_backward.erf_backward = erf_backward
