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
import struct

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn

from ..utils.pointwise_dynamic import pointwise_dynamic

logger = logging.getLogger(__name__)


@pointwise_dynamic(
    is_tensor=[True, False], promotion_methods=[(0, "DEFAULT")], num_outputs=1
)
@triton.jit
def fill_scalar_func(inp, value_scalar):
    if inp.dtype == tl.float64:
        # Python float arguments are inferred as fp32 by the Triton launcher.
        value_scalar = value_scalar.to(tl.int64).to(tl.float64, bitcast=True)
    return tl.full(inp.shape, value_scalar, dtype=inp.dtype)


@pointwise_dynamic(
    is_tensor=[True, True], promotion_methods=[(0, "DEFAULT")], num_outputs=1
)
@triton.jit
def fill_tensor_func(inp, value):
    return value


def _fill_scalar(input, value, out):
    if input.dtype == torch.float64:
        value = struct.unpack("=q", struct.pack("=d", value))[0]
    return fill_scalar_func(input, value, out0=out)


def _can_load_fill_value(input, value):
    if value.ndim != 0:
        raise RuntimeError(
            f"fill_ only supports 0-dimension value tensor but got tensor with {value.ndim} dimensions."
        )
    # PrivateUse1 tensors do not report is_cuda even on Hygon. Keep the
    # scalar conversion path for mixed dtypes; the HCU compiler does not
    # support every direct device conversion (for example FP64 to BF16).
    return value.device == input.device and value.dtype == input.dtype


def fill_scalar(input, value):
    logger.debug("GEMS_HYGON FILL")
    out = torch.empty_like(input)
    with torch_device_fn.device(input.device):
        return _fill_scalar(input, value, out)


def fill_scalar_out(input, value, *, out=None):
    logger.debug("GEMS_HYGON FILL_SCALAR_OUT")
    if out is None:
        return fill_scalar(input, value)
    with torch_device_fn.device(input.device):
        _fill_scalar(input, value, out)
    return out


def fill_tensor(input, value):
    if not _can_load_fill_value(input, value):
        return fill_scalar(input, value.item())
    logger.debug("GEMS_HYGON FILL")
    out = torch.empty_like(input)
    with torch_device_fn.device(input.device):
        return fill_tensor_func(input, value, out0=out)


def fill_tensor_out(input, value, *, out=None):
    logger.debug("GEMS_HYGON FILL_TENSOR_OUT")
    if out is None:
        return fill_tensor(input, value)
    if not _can_load_fill_value(input, value):
        return fill_scalar_out(input, value.item(), out=out)
    with torch_device_fn.device(input.device):
        fill_tensor_func(input, value, out0=out)
    return out


def fill_tensor_(self, value):
    if not _can_load_fill_value(self, value):
        return fill_scalar_(self, value.item())
    logger.debug("GEMS_HYGON FILL_TENSOR_")
    with torch_device_fn.device(self.device):
        fill_tensor_func(self, value, out0=self)
    return self


def fill_scalar_(self, value):
    logger.debug("GEMS_HYGON FILL_SCALAR_")
    with torch_device_fn.device(self.device):
        _fill_scalar(self, value, self)
    return self
