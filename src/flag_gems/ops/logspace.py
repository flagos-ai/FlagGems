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
import math
import struct

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn

from ..utils import libentry, tl_extra_shim
from ..utils import triton_lang_extension as ext

logger = logging.getLogger(__name__)


def _float_to_i64_bits(val: float) -> int:
    return struct.unpack("=q", struct.pack("=d", float(val)))[0]


@libentry()
@triton.jit
def logspace_kernel(
    out_ptr,
    out_stride0,
    start,
    step_size,
    steps,
    log2_base: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = ext.program_id(0)
    idx = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = idx < steps

    exponent = start + idx * step_size
    vals = tl.exp2(log2_base * exponent)

    tl.store(out_ptr + idx * out_stride0, vals, mask=mask)


@libentry()
@triton.jit
def logspace_fp64_kernel(
    out_ptr,
    out_stride0,
    start_bits,
    end_bits,
    step_bits,
    base_bits,
    steps,
    BLOCK_SIZE: tl.constexpr,
):
    pid = ext.program_id(0).to(tl.int64)
    idx = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = idx < steps

    start_f64 = start_bits.to(tl.int64).to(tl.float64, bitcast=True)
    end_f64 = end_bits.to(tl.int64).to(tl.float64, bitcast=True)
    step_f64 = step_bits.to(tl.int64).to(tl.float64, bitcast=True)
    base_f64 = base_bits.to(tl.int64).to(tl.float64, bitcast=True)

    exponent = tl.where(
        idx == steps - 1, end_f64, start_f64 + idx.to(tl.float64) * step_f64
    )
    vals = tl_extra_shim.pow(base_f64, exponent)

    tl.store(out_ptr + idx * out_stride0, vals, mask=mask)


def logspace(
    start,
    end,
    steps,
    base=10.0,
    *,
    dtype=None,
    layout=None,
    device=None,
    pin_memory=None,
) -> torch.Tensor:
    logger.debug("GEMS LOGSPACE")
    assert steps >= 0, "number of steps must be non-negative"
    out_dtype = dtype if dtype is not None else torch.get_default_dtype()
    out = torch.empty(
        steps,
        dtype=out_dtype,
        layout=layout,
        device=device,
        pin_memory=pin_memory,
    )
    if steps == 0:
        pass
    elif steps == 1:
        if isinstance(start, torch.Tensor):
            start = start.item()
        if out_dtype == torch.float64:
            with torch_device_fn.device(out.device):
                logspace_fp64_kernel[(1,)](
                    out,
                    out.stride(0),
                    _float_to_i64_bits(start),
                    _float_to_i64_bits(start),
                    _float_to_i64_bits(0.0),
                    _float_to_i64_bits(base),
                    1,
                    BLOCK_SIZE=1,
                )
        else:
            from flag_gems.ops.fill import fill_scalar_

            fill_scalar_(out, float(base) ** float(start))
    else:
        if isinstance(start, torch.Tensor):
            start = start.item()
        if isinstance(end, torch.Tensor):
            end = end.item()
        step_size = (float(end) - float(start)) / (steps - 1)
        BLOCK_SIZE = 256  # according to benchmark, 256 is the best block size
        grid = (triton.cdiv(steps, BLOCK_SIZE),)
        with torch_device_fn.device(out.device):
            if out_dtype == torch.float64:
                logspace_fp64_kernel[grid](
                    out,
                    out.stride(0),
                    _float_to_i64_bits(start),
                    _float_to_i64_bits(end),
                    _float_to_i64_bits(step_size),
                    _float_to_i64_bits(base),
                    steps,
                    BLOCK_SIZE=BLOCK_SIZE,
                )
            else:
                logspace_kernel[grid](
                    out,
                    out.stride(0),
                    start,
                    step_size,
                    steps,
                    log2_base=math.log2(float(base)),  # math.log2 require float input
                    BLOCK_SIZE=BLOCK_SIZE,
                )

    return out
