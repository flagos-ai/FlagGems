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

from flag_gems.ops.full import full_func, full_func_fp64, full_func_scalar

from .full import check_dtype

logger = logging.getLogger(__name__)


def full_like(
    x,
    fill_value,
    *,
    dtype=None,
    layout=None,
    device=None,
    pin_memory=None,
    memory_format=None,
):
    logger.debug("GEMS_METAX FULL_LIKE")
    options = {
        "device": x.device if device is None else device,
        "dtype": x.dtype if dtype is None else dtype,
    }
    if layout is not None:
        options["layout"] = layout
    if pin_memory is not None:
        options["pin_memory"] = pin_memory
    if memory_format is not None:
        options["memory_format"] = memory_format

    fill_value = check_dtype(fill_value, options["dtype"], options["device"])
    if options["dtype"] == torch.bool and not isinstance(fill_value, torch.Tensor):
        # ATen canonicalizes a bool fill to the byte pattern 0/1; storing the
        # raw float through the kernel would write 0x03 for 3.1415926.
        fill_value = bool(fill_value != 0)
    out = torch.empty_like(x, **options)
    if out.numel() == 0:
        return out
    if isinstance(fill_value, torch.Tensor):
        return full_func(out, fill_value, out0=out)
    if options["dtype"] == torch.float64:
        # A python float scalar reaches the Triton kernel marshalled as fp32,
        # losing fp64-only bits; pass the exact bit pattern instead.
        bits = struct.unpack("q", struct.pack("d", float(fill_value)))[0]
        return full_func_fp64(out, bits, out0=out)
    return full_func_scalar(out, fill_value, out0=out)
