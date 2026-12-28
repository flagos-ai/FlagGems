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

from flag_gems.utils.pointwise_dynamic import pointwise_dynamic

logger = logging.getLogger(__name__)


ALL_INT_DTYPES = (torch.int8, torch.int16, torch.int32, torch.int64)
ALL_FLOAT_DTYPES = (torch.bfloat16, torch.float16, torch.float32, torch.float64)


def _validate_fill_value(fill_value, dtype):
    if isinstance(fill_value, bool):
        if dtype != torch.bool:
            fill_value = int(fill_value)

    elif (
        dtype in ALL_INT_DTYPES
        and (
            (isinstance(fill_value, float) and math.isnan(fill_value))
            or fill_value < torch.iinfo(dtype).min
            or fill_value > torch.iinfo(dtype).max
        )
    ) or (
        dtype in ALL_FLOAT_DTYPES
        and not (math.isinf(fill_value) or math.isnan(fill_value))
        and (fill_value < torch.finfo(dtype).min or fill_value > torch.finfo(dtype).max)
    ):
        raise RuntimeError(
            f"value cannot be converted to type {dtype} without overflow"
        )

    return fill_value


def check_dtype(fill_value, dtype, device):
    value = _validate_fill_value(fill_value, dtype)
    if dtype == torch.float64:
        return torch.tensor(value, dtype=dtype, device=device)
    return value


@pointwise_dynamic(is_tensor=[True, True], promotion_methods=[(0, "DEFAULT")])
@triton.jit
def full_func(out, fill_value):
    return fill_value


@pointwise_dynamic(is_tensor=[True, False], promotion_methods=[(0, "DEFAULT")])
@triton.jit
def full_func_scalar(out, fill_value):
    return tl.full(out.shape, fill_value, out.dtype)


@pointwise_dynamic(is_tensor=[True, False], promotion_methods=[(0, "DEFAULT")])
@triton.jit
def full_func_fp64(out, bits):
    value = tl.cast(bits, tl.int64).to(tl.float64, bitcast=True)
    return tl.full(out.shape, value, tl.float64)


def full(size, fill_value, *, dtype=None, layout=None, device=None, pin_memory=None):
    logger.debug("GEMS FULL")
    if device is None:
        device = torch.device("cpu")
    if dtype is None:
        if isinstance(fill_value, bool):
            dtype = torch.bool
        elif isinstance(fill_value, int):
            dtype = torch.int64
        else:
            dtype = torch.get_default_dtype()
    fill_value = _validate_fill_value(fill_value, dtype)

    out = torch.empty(size, device=device, dtype=dtype)

    if isinstance(fill_value, torch.Tensor):
        if dtype == torch.float64:
            fill_value = fill_value.to(dtype=dtype, device=device)
        return full_func(out, fill_value, out0=out)
    if dtype == torch.float64:
        bits = struct.unpack("q", struct.pack("d", float(fill_value)))[0]
        return full_func_fp64(out, bits, out0=out)
    return full_func_scalar(out, fill_value, out0=out)
