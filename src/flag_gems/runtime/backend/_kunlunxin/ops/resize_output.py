# Copyright 2026, The FlagOS Contributors.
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
import warnings

import torch

from .copy import copy_

logger = logging.getLogger(__name__)


def resize_output(inp: torch.Tensor, size, device):
    logger.debug("GEMS_KUNLUNXIN RESIZE_OUTPUT")

    if not isinstance(size, tuple):
        size = tuple(size)

    out = torch.empty(size, device=device, dtype=inp.dtype)

    if inp.numel() == 0 or out.numel() == 0:
        return out

    copy_numel = min(inp.numel(), out.numel())
    src = inp.reshape(-1)[:copy_numel]
    dst = out.reshape(-1)[:copy_numel]
    copy_(dst, src)

    return out


def resize_output_(inp: torch.Tensor, size, device):
    logger.debug("GEMS_KUNLUNXIN RESIZE_OUTPUT_")

    if not isinstance(size, tuple):
        size = tuple(size)

    requested = torch.device(device)
    # ``torch.device("cuda")`` carries no index and means "the current CUDA
    # device".  The benchmark harness passes exactly ``flag_gems.device``
    # ("cuda") while the tensor lives on ``cuda:N``, so an index-less device is
    # matched by type; only an explicitly indexed device has to match
    # index-for-index.
    if requested.index is None:
        same_device = requested.type == inp.device.type
    else:
        same_device = requested == inp.device
    if not same_device:
        raise RuntimeError(
            f"_resize_output_: device mismatch, input tensor is on {inp.device} "
            f"but the requested device is {device}"
        )

    inp.resize_(size)
    return inp


def _resize_output(inp: torch.Tensor, size, device):
    warnings.warn(
        "_resize_output is deprecated "
        "and will be removed in a future release; "
        "use resize_output instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return resize_output(inp, size, device)


def _resize_output_(inp: torch.Tensor, size, device):
    warnings.warn(
        "_resize_output_ is deprecated "
        "and will be removed in a future release; "
        "use resize_output_ instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return resize_output_(inp, size, device)
