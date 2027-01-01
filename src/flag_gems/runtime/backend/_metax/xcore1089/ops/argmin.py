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
from _metax.ops.argmax import _is_c588, _wide_argmax

from flag_gems.ops.argmin import argmin as _generic_argmin

logger = logging.getLogger(__name__)


def argmin(inp, dim=None, keepdim=False, *, dtype=None):
    logger.debug("GEMS_METAX_XCORE1089 ARGMIN")
    if (
        dtype is None
        and inp.ndim >= 2
        and dim in (-1, inp.ndim - 1)
        and 128000 <= inp.shape[-1] <= 262144
        and 1 <= inp.numel() // inp.shape[-1] <= 32
        and inp.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and inp.is_contiguous()
        and inp.is_cuda
        and _is_c588(inp.device.index)
    ):
        return _wide_argmax(inp, keepdim, minimum=True)
    return _generic_argmin(inp, dim, keepdim, dtype=dtype)
