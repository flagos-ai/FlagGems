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
from flag_gems.utils.codegen_config_utils import get_codegen_config

device = device.name
logger = logging.getLogger(__name__)

# Cap the launch grid at the backend's program budget (on Ascend the vector
# core count); the kernel grid-strides over its 2D tiles so large shapes stay
# under the coreDim limit.
_MAX_GRID = get_codegen_config().max_grid_size[0]


@triton.jit
def _upsample_nearest1d_int_kernel(
    ptr_o,
    ptr_i,
    total_in,
    SCALE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Exact integer upsampling factor: expand each input tile by SCALE.

    For an integer factor, contiguous row boundaries line up across the whole
    tensor (``out[j*S + k] == in[j]``), so a flat vector tile expands via
    broadcast/reshape with no per-element div/mod, which is very slow in the
    Ascend vector pipe.
    """
    cols = tl.arange(0, BLOCK_SIZE)
    num_tiles = tl.cdiv(total_in, BLOCK_SIZE)
    out_cols = tl.arange(0, BLOCK_SIZE * SCALE)
    for tile in range(tl.program_id(0), num_tiles, tl.num_programs(0)):
        j = tile * BLOCK_SIZE + cols
        m = j < total_in
        v = tl.load(ptr_i + j, mask=m, other=0)
        expanded = tl.reshape(
            tl.broadcast_to(v[:, None], (BLOCK_SIZE, SCALE)),
            (BLOCK_SIZE * SCALE,),
        )
        o_off = tile * BLOCK_SIZE * SCALE + out_cols
        tl.store(ptr_o + o_off, expanded, mask=o_off < total_in * SCALE)


@triton.jit
def _upsample_nearest1d_pack16_kernel(
    ptr_o,
    ptr_i,
    total_in,
    BLOCK_SIZE: tl.constexpr,
):
    """Exact 2x upsampling of 16-bit data via 32-bit packed stores.

    Writes two copies of each 16-bit element as one 32-bit word, so the store
    pipe moves 4 bytes per output pair instead of 2 bytes per element (about
    half as many store instructions).  ``ptr_o`` is a 32-bit view of the
    output and ``ptr_i`` a 16-bit view of the input.
    """
    cols = tl.arange(0, BLOCK_SIZE)
    num_tiles = tl.cdiv(total_in, BLOCK_SIZE)
    for tile in range(tl.program_id(0), num_tiles, tl.num_programs(0)):
        j = tile * BLOCK_SIZE + cols
        m = j < total_in
        v = tl.load(ptr_i + j, mask=m, other=0)
        w = (v.to(tl.int32) & 0xFFFF) | ((v.to(tl.int32) & 0xFFFF) << 16)
        tl.store(ptr_o + j, w, mask=m)


@triton.autotune(
    configs=runtime.get_tuned_config("upsample_nearest1d"), key=["N", "C", "OL"]
)
@triton.heuristics(runtime.get_heuristic_config("upsample_nearest1d"))
@triton.jit
def upsample_nearest1d_kernel(
    ptr_o,
    ptr_i,
    N,
    C,
    OL,
    IL,
    reciprocal_scale_l,
    BLOCK_SIZE: tl.constexpr,
    SAME_L: tl.constexpr,
    USE_INT32_IDX: tl.constexpr,
):
    NC = N * C
    num_l_tiles = tl.cdiv(OL, BLOCK_SIZE)
    # One flat grid: each program walks consecutive (l-tile, nc) tiles.
    total_tiles = num_l_tiles * NC
    for tile in range(tl.program_id(0), total_tiles, tl.num_programs(0)):
        l_tile = tile % num_l_tiles
        nc = tile // num_l_tiles
        if USE_INT32_IDX:
            idx = l_tile * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        else:
            idx = l_tile.to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        ol = idx % OL
        if SAME_L:
            il = ol
        else:
            il = tl.minimum(
                tl.math.floor(ol.to(tl.float32) * reciprocal_scale_l).to(tl.int32),
                IL - 1,
            )
        data = tl.load(ptr_i + nc * IL + il)
        tl.store(ptr_o + nc * OL + ol, data)


def upsample_nearest1d(
    input: torch.Tensor,
    output_size: Optional[Tuple[int]] = None,
    scales: Optional[float] = None,
) -> torch.Tensor:
    logger.debug("GEMS UPSAMPLE_NEAREST1D")
    assert input.device.type == device
    assert input.ndim == 3, "The ndim of input must be 3"
    assert (
        output_size is not None or scales is not None
    ), "Either output_size or scales should be defined."

    OL = output_size[0] if output_size is not None else int(input.shape[2] * scales)
    N, C, IL = input.shape

    if scales is not None:
        reciprocal_scale_l = float(
            torch.tensor(1.0 / scales, dtype=torch.float32).item()
        )
    else:
        # Use float32 division to match PyTorch's behavior
        reciprocal_scale_l = float(
            (
                torch.tensor(IL, dtype=torch.float32)
                / torch.tensor(OL, dtype=torch.float32)
            ).item()
        )

    # allocate output
    output = torch.empty((N, C, OL), device=input.device, dtype=input.dtype)
    total_in = N * C * IL
    if IL > 0 and OL == IL * 2 and total_in > 0:
        # Benchmark and common 2x case: vectorized integer-factor kernel.
        # The expanded input/output tiles are SCALE times wider than the
        # source tile, so keep the source tile at 2048 lanes: 4096 would need
        # 229 KiB of UB (Ascend UB overflow in ConvertLinalgIRToBinary).
        block = 2048
        n_tiles = triton.cdiv(total_in, block)
        grid = (min(n_tiles, _MAX_GRID),)
        if input.dtype in (torch.float16, torch.bfloat16, torch.int16):
            # 16-bit types: pack the two copies of each element into one 32-bit
            # store, which is substantially faster than two 16-bit stores.
            block = 4096
            n_tiles = triton.cdiv(total_in, block)
            grid = (min(n_tiles, _MAX_GRID),)
            with torch_device_fn.device(input.device):
                _upsample_nearest1d_pack16_kernel[grid](
                    output.view(torch.int32),
                    input.contiguous().view(torch.int16),
                    total_in,
                    BLOCK_SIZE=block,
                    num_warps=4,
                )
            return output
        with torch_device_fn.device(input.device):
            _upsample_nearest1d_int_kernel[grid](
                output,
                input.contiguous(),
                total_in,
                SCALE=2,
                BLOCK_SIZE=block,
                num_warps=4,
            )
        return output
    total_threads = OL
    grid = lambda meta: (
        min(triton.cdiv(total_threads, meta["BLOCK_SIZE"]) * N * C, _MAX_GRID),
    )

    with torch_device_fn.device(input.device):
        upsample_nearest1d_kernel[grid](
            output,
            input,
            N,
            C,
            OL,
            IL,
            reciprocal_scale_l,
        )
    return output
