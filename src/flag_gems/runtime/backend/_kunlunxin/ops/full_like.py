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

from flag_gems.ops.full import _validate_fill_value
from flag_gems.ops.full_like import full_like as _generic_full_like
from flag_gems.runtime import torch_device_fn

from .full import full_kernel

logger = logging.getLogger(__name__)

# Up to this many elements a single-CTA launch is faster than the 12-cluster
# grid (the cluster launch overhead dominates tiny fills, especially 16-bit).
_SMALL_NUMEL = 8192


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
    logger.debug("GEMS_KUNLUNXIN FULL_LIKE")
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

    # Only use CPU semantics when the requested output is itself a CPU tensor.
    if torch.device(options["device"]).type == "cpu":
        return _generic_full_like(x, fill_value, **options)

    if isinstance(fill_value, torch.Tensor):
        if fill_value.ndim != 0:
            raise TypeError("full_like expects a scalar fill_value")
        fill_value = fill_value.item()
    fill_value = _validate_fill_value(fill_value, options["dtype"])
    if options["dtype"] == torch.bool:
        # Canonical bool bytes (0/1): the kernel would otherwise store the
        # truncated integer value of a float fill (e.g. 3 for 3.1415926).
        fill_value = bool(fill_value)
    out = torch.empty_like(x, **options)
    N = out.numel()
    if N == 0:
        return out
    if options["dtype"] == torch.float64:
        fill_value = torch.tensor(fill_value, dtype=out.dtype, device=out.device)
    if N <= _SMALL_NUMEL:
        grid_fn = (1, 1, 1)
        block_size = triton.next_power_of_2(N)
    else:
        grid_fn = (12, 1, 1)
        block_size = triton.next_power_of_2(triton.cdiv(N, 12))
    with torch_device_fn.device(out.device):
        full_kernel[grid_fn](
            out,
            N,
            fill_value,
            FILL_VALUE_IS_PTR=isinstance(fill_value, torch.Tensor),
            BLOCK_SIZE=block_size,
            buffer_size_limit=2048,
            isCloseDtypeConvert=True,
        )
    return out
