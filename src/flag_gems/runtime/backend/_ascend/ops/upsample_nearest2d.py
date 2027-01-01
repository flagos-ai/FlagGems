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
from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

from flag_gems import runtime
from flag_gems.runtime import device, torch_device_fn
from flag_gems.utils import triton_lang_extension as ext

logger = logging.getLogger(__name__)
device = device.name
_MAX_GRID_X = 65535  # device grid-dimension limit (Ascend coreDim <= 65535)


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_SIZE": 128}),
        triton.Config({"BLOCK_SIZE": 256}),
        triton.Config({"BLOCK_SIZE": 512}),
        triton.Config({"BLOCK_SIZE": 1024}),
        triton.Config({"BLOCK_SIZE": 2048}),
        triton.Config({"BLOCK_SIZE": 4096}),
    ],
    key=["N", "C", "OH", "OW"],
)
@triton.heuristics(runtime.get_heuristic_config("upsample_nearest2d"))
@triton.jit
def upsample_nearest2d_kernel(
    ptr_o,
    ptr_i,
    N,
    C,
    OH,
    OW,
    IH,
    IW,
    reciprocal_scale_h,
    reciprocal_scale_w,
    BLOCK_SIZE: tl.constexpr,
    SAME_H: tl.constexpr,
    SAME_W: tl.constexpr,
):
    pid = ext.program_id(axis=0).to(tl.int64)
    step = tl.num_programs(axis=0).to(tl.int64) * BLOCK_SIZE
    total = tl.full((), N, tl.int64) * C * OH * OW
    block_start = pid * BLOCK_SIZE
    while block_start < total:
        idx = block_start + tl.arange(0, BLOCK_SIZE).to(tl.int64)
        mask = idx < total
        ow = idx % OW
        oh = idx // OW % OH
        c = idx // OW // OH % C
        n = idx // OW // OH // C % N
        if SAME_H:
            ih = oh
        else:
            # tl.floor() cannot be found in 2.3.1, using int trunc
            ih = tl.minimum((oh * reciprocal_scale_h).to(tl.int64), IH - 1)
        if SAME_W:
            iw = ow
        else:
            iw = tl.minimum((ow * reciprocal_scale_w).to(tl.int64), IW - 1)
        offset_o = ((n * C + c) * OH + oh) * OW + ow
        offset_i = ((n * C + c) * IH + ih) * IW + iw
        data = tl.load(ptr_i + offset_i, mask=mask)
        tl.store(ptr_o + offset_o, data, mask=mask)
        block_start += step


def upsample_nearest2d(
    input: torch.Tensor,
    output_size: Tuple[int],
    scales_h: Optional[float] = None,
    scales_w: Optional[float] = None,
) -> torch.Tensor:
    logger.debug("GEMS_ASCEND UPSAMPLE_NEAREST2D")
    assert input.device.type == device
    assert input.ndim == 4, "The ndim of input must be 4"
    assert len(output_size) == 2, "The len of output_size must be 2"
    OH, OW = output_size
    N, C, IH, IW = input.shape
    if scales_h is not None:
        reciprocal_scale_h = 1 / scales_h
    else:
        reciprocal_scale_h = IH / OH
    if scales_w is not None:
        reciprocal_scale_w = 1 / scales_w
    else:
        reciprocal_scale_w = IW / OW
    # allocate output
    output = torch.empty((N, C, OH, OW), device=input.device, dtype=input.dtype)
    total_threads = N * C * OH * OW
    if total_threads == 0:
        return output

    def grid(META):
        return (min(triton.cdiv(total_threads, META["BLOCK_SIZE"]), _MAX_GRID_X),)

    with torch_device_fn.device(input.device):
        upsample_nearest2d_kernel[grid](
            output, input, N, C, OH, OW, IH, IW, reciprocal_scale_h, reciprocal_scale_w
        )
    return output
