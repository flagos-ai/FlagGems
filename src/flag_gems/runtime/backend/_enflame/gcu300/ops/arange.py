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

import torch
import triton
import triton.language as tl

from flag_gems import runtime
from flag_gems.utils import libentry

# from ..utils import triton_lang_extension as ext

logger = logging.getLogger(__name__)


@libentry()
@triton.jit
def arange_int_func(
    y_ptr,
    start: tl.int32,
    step: tl.int32,
    size: tl.int32,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    y_ptr += pid * BLOCK_SIZE
    step_offset = pid * BLOCK_SIZE * step

    cols = tl.arange(0, BLOCK_SIZE)
    arange_val = cols * step + step_offset + start
    offs = cols + pid * BLOCK_SIZE
    tl.store(y_ptr + cols, arange_val, mask=offs < size)


@libentry()
@triton.jit
def arange_float_func(
    y_ptr,
    start: tl.float32,
    step: tl.float32,
    size: tl.int32,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    y_ptr += pid * BLOCK_SIZE
    step_offset = pid * BLOCK_SIZE * step

    cols = tl.arange(0, BLOCK_SIZE).to(tl.float32)
    arange_val = cols * step + step_offset + start
    offs = tl.arange(0, BLOCK_SIZE) + pid * BLOCK_SIZE
    tl.store(y_ptr + tl.arange(0, BLOCK_SIZE), arange_val, mask=offs < size)


def arange_start(
    start, end, step=1, *, dtype=None, layout=None, device=None, pin_memory=None
):
    logger.debug("GEMS_ENFLAME_GCU300 ARANGE")
    dtype_return = dtype
    if dtype is None:
        # ATen infers the default dtype from the argument types: any
        # floating-point start/end/step produces the default float dtype,
        # all-integer arguments produce int64.
        if any(isinstance(v, float) for v in (start, end, step)):
            dtype_return = torch.get_default_dtype()
        else:
            dtype_return = torch.int64
        dtype = dtype_return
    if dtype is torch.int64:
        dtype = torch.int32

    if dtype.is_floating_point or dtype.is_complex:
        size = math.ceil((end - start) / step)
    else:
        # ATen truncates start/end/step to the integral output dtype before
        # computing the length, so arange(0.1, 5.9, 1.0, dtype=int64) has 5
        # elements, not ceil(5.8) == 6.
        i_start, i_end, i_step = int(start), int(end), int(step)
        size = math.ceil((i_end - i_start) / i_step)
    size = max(int(size), 0)

    BLOCK_SIZE = 128
    if size // BLOCK_SIZE > 65535:
        BLOCK_SIZE = 32768
    grid = triton.cdiv(size, BLOCK_SIZE)

    if pin_memory is None:
        pin_memory = False

    if device is None:
        device = (
            runtime.device.name
        )  # Note(Zhengzekang): Torch default value is CPU, but triton is target to GPU.

    result = torch.empty((size,), device=device, dtype=dtype, pin_memory=pin_memory)
    if size == 0:
        return result.to(dtype_return)

    if dtype in (
        torch.int8,
        torch.uint8,
        torch.int16,
        torch.uint16,
        torch.int32,
        torch.uint32,
        torch.bool,
    ):
        arange_int_func[grid,](result, int(start), int(step), size, BLOCK_SIZE)
    else:
        arange_float_func[grid,](result, float(start), float(step), size, BLOCK_SIZE)
    return result.to(dtype_return)


def arange(end, *, dtype=None, layout=None, device=None, pin_memory=None):
    logger.debug("GEMS_ENFLAME_GCU300 ARANGE")
    return arange_start(
        0, end, 1, dtype=dtype, layout=layout, device=device, pin_memory=pin_memory
    )
