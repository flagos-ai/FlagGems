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
import warnings

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn

logger = logging.getLogger(__name__)


@triton.jit
def _convert_weight_to_int4pack_kernel(
    inp_ptr,
    out_ptr,
    TOTAL: tl.constexpr,
    N: tl.constexpr,
    N2: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < TOTAL
    row = offs // N2
    col = offs - row * N2
    even = tl.load(inp_ptr + row * N + 2 * col, mask=mask, other=0)
    odd = tl.load(inp_ptr + row * N + 2 * col + 1, mask=mask, other=0)
    packed = (((odd & 0xF) << 4) | (even & 0xF)).to(tl.uint8)
    tl.store(out_ptr + offs, packed, mask=mask)


def convert_weight_to_int4pack(inp: torch.Tensor, innerKTiles: int) -> torch.Tensor:
    logger.debug("GEMS_KUNLUNXIN CONVERT_WEIGHT_TO_INT4PACK")
    assert innerKTiles in (
        2,
        4,
        8,
    ), f"innerKTiles must be 2, 4, or 8, got {innerKTiles}"
    M, N = inp.shape
    assert N % 2 == 0, f"N must be divisible by 2, got {N}"
    N2 = N // 2
    total = M * N2
    out = torch.empty((M, N2), dtype=torch.uint8, device=inp.device)
    block = min(triton.next_power_of_2(total), 1024)
    with torch_device_fn.device(inp.device):
        _convert_weight_to_int4pack_kernel[(triton.cdiv(total, block),)](
            inp, out, total, N, N2, BLOCK=block
        )
    return out


def _convert_weight_to_int4pack(inp: torch.Tensor, innerKTiles: int):
    warnings.warn(
        "_convert_weight_to_int4pack is deprecated and will be removed in a future release; "
        "use convert_weight_to_int4pack instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return convert_weight_to_int4pack(inp, innerKTiles)
