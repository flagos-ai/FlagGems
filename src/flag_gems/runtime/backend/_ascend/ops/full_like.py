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

from flag_gems.runtime import torch_device_fn

from .full import check_dtype, full_kernel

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
    logger.debug("GEMS_ASCEND FULL_LIKE")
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
    if isinstance(fill_value, torch.Tensor):
        fill_value = fill_value.item()
    if options["dtype"] == torch.bool:
        fill_value = bool(fill_value)

    if torch.device(options["device"]).type == "cpu":
        out = torch.empty_like(x, **options)
        if out.numel() == 0:
            return out
        return out.fill_(fill_value)

    if layout in (None, torch.strided) and (
        memory_format is not None or not x.is_contiguous()
    ):
        # Resolve the requested strides via metadata allocation so
        # preserve_format (including default memory_format=None), contiguous_format,
        # and channels_last match PyTorch even when torch_npu empty_like drops strides.
        effective_memory_format = (
            torch.preserve_format if memory_format is None else memory_format
        )
        template = torch.empty_like(
            x, device="meta", memory_format=effective_memory_format
        )
        out = torch.empty_strided(
            template.shape,
            template.stride(),
            **{key: value for key, value in options.items() if key != "memory_format"},
        )
    else:
        out = torch.empty_like(x, **options)

    N = out.numel()
    if N == 0:
        return out
    # Canonicalize bool fills to 0/1 integer bytes so tl.store writes 0x00/0x01
    # instead of truncating floats/ints directly into bool storage.
    kernel_fill_value = int(fill_value) if out.dtype == torch.bool else fill_value
    BLOCK_SIZE = min(triton.next_power_of_2(math.ceil(math.sqrt(N))), 2048)
    SUBBLOCK_SIZE = min(8192, BLOCK_SIZE)
    grid_fn = lambda meta: (triton.cdiv(N, meta["BLOCK_SIZE"]),)
    with torch_device_fn.device(out.device):
        full_kernel[grid_fn](
            out,
            N,
            kernel_fill_value,
            BLOCK_SIZE=BLOCK_SIZE,
            SUBBLOCK_SIZE=SUBBLOCK_SIZE,
        )
    return out
