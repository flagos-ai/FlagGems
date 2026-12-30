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

from flag_gems.ops.full import (
    _validate_fill_value,
    check_dtype,
    full_func,
    full_func_scalar,
)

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
    logger.debug("GEMS FULL_LIKE")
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

    fill_value = _validate_fill_value(fill_value, options["dtype"])
    if options["dtype"] == torch.bool and not isinstance(fill_value, torch.Tensor):
        fill_value = bool(fill_value)
    out = torch.empty_like(x, **options)
    if out.numel() == 0:
        return out
    if out.device.type == "cpu":
        return out.fill_(fill_value)
    fill_value = check_dtype(fill_value, options["dtype"], options["device"])
    if isinstance(fill_value, torch.Tensor):
        return full_func(out, fill_value, out0=out)
    else:
        return full_func_scalar(out, fill_value, out0=out)
