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

from flag_gems import runtime
from flag_gems.utils import libentry, libtuner

logger = logging.getLogger(__name__)


@libentry()
@libtuner(configs=runtime.get_tuned_config("polar"), key=["n_input"])
@triton.jit
def polar_kernel_kernel(
    abs,
    angle,
    output,
    n_input: tl.constexpr,
    n_output: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    num_warps: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    offset = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offset < n_input

    inp_abs = tl.load(abs + offset, mask=mask)
    inp_angle = tl.load(angle + offset, mask=mask)
    out_abs = inp_abs * tl.cos(inp_angle)
    out_angle = inp_abs * tl.sin(inp_angle)

    # interleave abs and angle for complex type results
    results = tl.interleave(out_abs, out_angle)
    output_offset = pid * BLOCK_SIZE * 2 + tl.arange(0, BLOCK_SIZE * 2)
    output_mask = output_offset < n_output
    tl.store(output + output_offset, results, mask=output_mask)


def polar(abs, angle):
    logger.debug("GEMS_METAX POLAR")
    # Keep the generic implementation's input contract (same device, same
    # dtype, float32/float64 only) before touching either the Triton kernel
    # or the autograd wrapper.
    from flag_gems.ops.polar import PolarFunction, _validate_polar_inputs

    _validate_polar_inputs(abs, angle)
    # The kernel indexes abs/angle linearly and assumes a dense layout; make
    # non-contiguous inputs (e.g. transposed or storage[..., 1] views) dense
    # first, otherwise the wrong elements are read.
    abs = abs.contiguous()
    angle = angle.contiguous()
    # Preserve the autograd contract of the generic implementation: the MetaX
    # override publishes a forward-only kernel, so route grad-enabled calls
    # through the shared PolarFunction wrapper instead of silently dropping
    # the autograd graph.
    if torch.is_grad_enabled() and (abs.requires_grad or angle.requires_grad):
        return PolarFunction.apply(abs, angle)
    output = torch.empty((*abs.shape, 2), dtype=abs.dtype, device=abs.device)
    n_input = abs.numel()
    n_output = output.numel()

    grid = lambda meta: (triton.cdiv(n_output, meta["BLOCK_SIZE"]),)
    polar_kernel_kernel[grid](abs, angle, output, n_input, n_output)

    return torch.view_as_complex(output)
