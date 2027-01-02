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

from flag_gems.ops.full import full_func, full_func_fp64
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import triton_lang_extension as ext
from flag_gems.utils.shape_utils import volume

logger = logging.getLogger(__name__)


@triton.jit(do_not_specialize=["fill_value_or_ptr"])
def full_kernel(
    output_ptr,
    n_elements,
    fill_value_or_ptr,
    FILL_VALUE_IS_PTR: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    pid = ext.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    if FILL_VALUE_IS_PTR:
        fill_value = tl.load(fill_value_or_ptr)
    else:
        fill_value = fill_value_or_ptr
    tl.store(output_ptr + offsets, fill_value, mask=mask)


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": k}, num_warps=w, num_stages=4)
        for w in [2, 4, 8, 16]  # maca support up to 16
        for k in [1024, 2048, 4096, 8192]
    ],
    key=[
        "N",
    ],
)
@triton.jit()
def full_kernel_scale(
    output_ptr,
    N,
    fill_value,
    BLOCK_SIZE: tl.constexpr,
):
    pid = ext.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < N
    tl.store(output_ptr + offsets, fill_value, mask=mask)


ALL_INT_DTYPES = (torch.int8, torch.int16, torch.int32, torch.int64)
ALL_FLOAT_DTYPES = (torch.bfloat16, torch.float16, torch.float32, torch.float64)


def check_dtype(fill_value, dtype, device):
    if isinstance(fill_value, bool):
        if dtype != torch.bool:
            fill_value = int(fill_value)
    elif (
        dtype in ALL_INT_DTYPES
        and (fill_value < torch.iinfo(dtype).min or fill_value > torch.iinfo(dtype).max)
    ) or (
        dtype in ALL_FLOAT_DTYPES
        and not (math.isinf(fill_value) or math.isnan(fill_value))
        and (fill_value < torch.finfo(dtype).min or fill_value > torch.finfo(dtype).max)
    ):
        raise RuntimeError(
            f"value cannot be converted to type {dtype} without overflow"
        )
    if dtype in [torch.double]:
        fill_value = torch.tensor(fill_value, dtype=dtype, device=device)

    return fill_value


def full_(out, N, dtype, device, fill_value):
    FILL_VALUE_IS_PTR = isinstance(fill_value, torch.Tensor)
    is_scale = True
    if FILL_VALUE_IS_PTR:
        is_scale = False

    if FILL_VALUE_IS_PTR and fill_value.numel() == 1 and dtype not in [torch.double]:
        fill_value = fill_value.item()
        is_scale = True

    grid_fn = lambda meta: (triton.cdiv(N, meta["BLOCK_SIZE"]),)
    with torch_device_fn.device(device):
        if is_scale:
            full_kernel_scale[grid_fn](
                out,
                N,
                fill_value,
            )
        else:
            full_kernel[grid_fn](
                out,
                N,
                fill_value,
                FILL_VALUE_IS_PTR=FILL_VALUE_IS_PTR,
                BLOCK_SIZE=1024,
            )
    return out


def full(size, fill_value, *, dtype=None, layout=None, device=None, pin_memory=None):
    logger.debug("GEMS_METAX FULL")
    if device is None:
        device = torch.device("cpu")
    if dtype is None:
        if isinstance(fill_value, bool):
            dtype = torch.bool
        elif isinstance(fill_value, int):
            dtype = torch.int64
        else:
            dtype = torch.get_default_dtype()
    fill_value = check_dtype(fill_value, dtype, device)

    out = torch.empty(size, device=device, dtype=dtype)

    if isinstance(fill_value, torch.Tensor):
        return full_func(out, fill_value, out0=out)
    if dtype == torch.float64:
        # A python float scalar reaches the Triton kernel marshalled as fp32,
        # losing fp64-only bits (1.0000000000001 -> 1.0). Pass the exact bit
        # pattern as an int64 and bitcast inside the kernel, matching
        # flag_gems.ops.full.
        bits = struct.unpack("q", struct.pack("d", float(fill_value)))[0]
        return full_func_fp64(out, bits, out0=out)

    N = volume(size)
    return full_(out, N, dtype, device, fill_value)
