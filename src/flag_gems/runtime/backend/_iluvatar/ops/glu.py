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

import importlib
import logging

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn

logger = logging.getLogger(__name__)

_GLU_LARGE_HALF_THRESHOLD = 8192
_GLU_LARGE_BLOCK = 1024
_GLU_LARGE_WARPS = 8


@triton.jit
def _glu_large_lastdim_kernel(
    x,
    out,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < D

    x_row = x + row * (2 * D)
    a = tl.load(x_row + cols, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(x_row + D + cols, mask=mask, other=0.0).to(tl.float32)
    y = a * tl.sigmoid(b)

    out_row = out + row * D
    tl.store(out_row + cols, y, mask=mask)


def glu(self, dim=-1):
    assert self.shape[dim] % 2 == 0, "Split dimension must be even"

    last_dim = self.ndim - 1
    if (
        (dim == -1 or dim == last_dim)
        and self.is_contiguous()
        and self.dtype in (torch.float16, torch.bfloat16, torch.float32)
    ):
        full = self.shape[-1]
        half = full // 2
        if half >= _GLU_LARGE_HALF_THRESHOLD:
            logger.debug("GEMS_ILUVATAR GLU large last-dim path")
            out = torch.empty(
                self.shape[:-1] + (half,), dtype=self.dtype, device=self.device
            )
            rows = self.numel() // full
            if rows != 0 and half != 0:
                grid = (rows, triton.cdiv(half, _GLU_LARGE_BLOCK))
                with torch_device_fn.device(self.device):
                    _glu_large_lastdim_kernel[grid](
                        self,
                        out,
                        D=half,
                        BLOCK=_GLU_LARGE_BLOCK,
                        num_warps=_GLU_LARGE_WARPS,
                    )
            return out

    generic = importlib.import_module("flag_gems.ops.glu")
    return generic.glu(self, dim=dim)
