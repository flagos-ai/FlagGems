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

"""GCU400-specific ``upsample_nearest1d_backward``: tunable 1D launch config.

The common implementation hardcodes ``block_size`` to 256 and ``num_warps=4``. GCU400's
SIP count and vector width differ from other backends, so these two launch parameters are exposed as compile-time
tunable constants chosen by iteration probes on this backend; the compute logic and dtype/stride handling fully
follow the common Triton kernel, with unchanged operator semantics.

``BLOCK_SIZE`` is an upper bound, not a fixed tile. GCU400 pays a fixed per-program
start-up cost, so a 256-wide tile turns large inputs into thousands of short programs
and the launch rounds dominate. Measured on this backend, 2048-wide tiles are fastest
for the throughput-bound shapes (6-7x over 256) and equal-fastest for the launch-bound
ones, while going to 4096 or beyond degrades. Small inputs shrink the tile back to
``MIN_BLOCK_SIZE`` so the last wave is not mostly masked-off lanes.
"""

import importlib
import logging
import math
from typing import Optional, Sequence

import torch
import triton

from flag_gems.runtime import torch_device_fn

# flag_gems.ops's __init__ shadows the submodule with a same-named function, so fetch the module by full path.
_public = importlib.import_module("flag_gems.ops.upsample_nearest1d_backward")

logger = logging.getLogger(__name__)

# --- TUNING PARAMS START ---
# Generated per optimization round; affects only the kernel's launch shape.
BLOCK_SIZE = 2048
NUM_WARPS = 4
FORCE_PUBLIC = 0
# --- TUNING PARAMS END ---

# Floor for the adaptive tile: below this the launch is overhead-bound anyway and a
# narrow tile keeps more programs resident.
MIN_BLOCK_SIZE = 256


def _impl(
    grad_output: torch.Tensor,
    output_size: Sequence[int],
    input_size: Sequence[int],
    scales: Optional[float],
    grad_input: Optional[torch.Tensor],
) -> torch.Tensor:
    batch, channels, input_w, output_w = _public._validate_args(
        grad_output, output_size, input_size
    )
    if grad_input is None:
        grad_input = torch.empty(
            (batch, channels, input_w),
            dtype=grad_output.dtype,
            device=grad_output.device,
        )
    else:
        if grad_input.device != grad_output.device:
            raise RuntimeError(
                f"Expected grad_input on {grad_output.device}, "
                f"but got {grad_input.device}"
            )
        if grad_input.dtype != grad_output.dtype:
            raise RuntimeError(
                f"Expected grad_input dtype {grad_output.dtype}, "
                f"but got {grad_input.dtype}"
            )
        grad_input.resize_((batch, channels, input_w))

    if grad_input.numel() == 0:
        return grad_input

    backward_scale = _public._as_float32(
        float(scales) if scales is not None and scales > 0.0 else output_w / input_w
    )
    max_contributors = min(output_w, max(1, math.ceil(backward_scale) + 1))
    batch_loop = batch <= 32
    numel = channels * input_w if batch_loop else grad_input.numel()
    block_size = max(MIN_BLOCK_SIZE, min(BLOCK_SIZE, triton.next_power_of_2(numel)))

    with torch_device_fn.device(grad_output.device):
        _public._upsample_nearest1d_backward_kernel[(triton.cdiv(numel, block_size),)](
            grad_output,
            grad_input,
            numel,
            channels,
            output_w,
            input_w,
            *grad_output.stride(),
            *grad_input.stride(),
            backward_scale,
            BATCH=batch,
            BATCH_LOOP=batch_loop,
            IS_FP64=grad_output.dtype == torch.float64,
            IS_UINT8=grad_output.dtype == torch.uint8,
            MAX_CONTRIBUTORS=max_contributors,
            HAS_TAIL=_public._has_tail(input_w, output_w, backward_scale),
            BLOCK_SIZE=block_size,
            num_warps=NUM_WARPS,
        )
    return grad_input


def upsample_nearest1d_backward(
    grad_output: torch.Tensor,
    output_size: Sequence[int],
    input_size: Sequence[int],
    scales: Optional[float] = None,
) -> torch.Tensor:
    logger.debug("GEMS_ENFLAME_GCU400 UPSAMPLE_NEAREST1D_BACKWARD")
    if FORCE_PUBLIC:
        return _public.upsample_nearest1d_backward(
            grad_output, output_size, input_size, scales
        )
    return _impl(grad_output, output_size, input_size, scales, None)


def upsample_nearest1d_backward_grad_input(
    grad_output: torch.Tensor,
    output_size: Sequence[int],
    input_size: Sequence[int],
    scales: Optional[float] = None,
    *,
    grad_input: torch.Tensor,
) -> torch.Tensor:
    logger.debug("GEMS_GCU400 UPSAMPLE_NEAREST1D_BACKWARD_GRAD_INPUT")
    if FORCE_PUBLIC:
        return _public.upsample_nearest1d_backward_grad_input(
            grad_output, output_size, input_size, scales, grad_input=grad_input
        )
    return _impl(grad_output, output_size, input_size, scales, grad_input)
