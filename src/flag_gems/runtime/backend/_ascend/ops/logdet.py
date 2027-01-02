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

from flag_gems.ops.logdet import _REGISTER_TILE_LIMIT
from flag_gems.ops.logdet import logdet as _generic_logdet
from flag_gems.runtime import torch_device_fn

from .linalg_slogdet import _slogdet_kernel

logger = logging.getLogger(__name__)


def logdet(inp):
    logger.debug("GEMS_ASCEND LOGDET")
    if (
        inp.ndim < 2
        or inp.shape[-2] != inp.shape[-1]
        or inp.dtype != torch.float32
        or inp.requires_grad
        or inp.shape[-1] > _REGISTER_TILE_LIMIT
    ):
        return _generic_logdet(inp)

    n = inp.shape[-1]
    shape = inp.shape[:-2]
    # The determinant of the empty matrix is one, including for a scalar
    # result. A zero-size batch, in contrast, has no matrices to reduce.
    if n == 0:
        return torch.zeros(shape, dtype=inp.dtype, device=inp.device)
    out = torch.empty(shape, dtype=inp.dtype, device=inp.device)
    batch = math.prod(shape)
    if batch:
        # Use Ascend's pivot selection without physically swapping rows.
        # Accumulate log(abs(pivot)) before each elimination, even for tiny
        # nonzero pivots. No intermediate sign tensor or determinant product.
        with torch_device_fn.device(inp.device):
            _slogdet_kernel[(batch,)](
                inp.contiguous(),
                None,
                out,
                n=n,
                BLOCK_N=max(16, triton.next_power_of_2(n)),
                LOGDET=True,
            )
    return out
