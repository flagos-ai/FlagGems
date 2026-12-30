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

from dataclasses import dataclass
from typing import Tuple

import triton

from flag_gems.runtime import device
from flag_gems.runtime.backend import _state
from flag_gems.runtime.common import vendors
from flag_gems.utils.triton_version_utils import _triton_version_at_least


def default_heuristics_for_num_warps(tile_size):
    if tile_size < 2048:
        return 4
    elif tile_size < 4096:
        return 8
    else:
        return 16


def metax_heuristics_for_num_warps(tile_size):
    if tile_size <= 1024:
        return 4
    else:
        return 8  # MetaX C550: max 512 threads = 8 warps × 64 threads/warp


def hygon_heuristics_for_num_warps(tile_size):
    if tile_size <= 1024:
        return 4
    elif tile_size <= 2048:
        return 8
    else:
        return 16


def cambricon_heuristics_for_num_warps(tile_size):
    return 1


def tsingmicro_heuristics_for_num_warps(tile_size):
    return 1


def sunrise_heuristics_for_num_warps(tile_size):
    if tile_size < 1024:
        return 4
    elif tile_size < 2048:
        return 8
    elif tile_size < 4096:
        return 16
    else:
        return 32


def enflame_heuristics_for_num_warps(tile_size):
    return 4


def mthreads_heuristics_for_num_warps(tile_size):
    # MUSA hardware limits: maxntidx=128 (4 warps × 32 threads/warp)
    # Use max warps for all non-trivial tiles to maximize occupancy
    if tile_size < 256:
        return 1
    else:
        return 4


def evas_heuristics_for_num_warps(tile_size):
    return 1


@dataclass
class CodeGenConfig:
    max_tile_size: int
    max_grid_size: Tuple[int, int, int]
    max_num_warps_per_cta: int

    prefer_block_pointer: bool
    prefer_1d_tile: bool
    balance_grid: bool = False
    # gen_configs: -> configs
    # prune_config: (as jit function, ) cofigs -> configs

    def __post_init__(self):
        if self.prefer_1d_tile:
            self.prefer_block_pointer = False
        if getattr(device, "vendor", None) == vendors.KUNLUNXIN:
            # The Triton XPU legalize pass rejects the ND-tile codegen (its
            # 64-bit tile-id arithmetic mixes scalar i64 with tensor i32 and
            # fails with an arith.addi type mismatch), so the 1D-tile
            # lowering is the only path that compiles on Kunlunxin.
            self.prefer_1d_tile = True
            self.prefer_block_pointer = False
        # Triton >= 3.9 removed block pointers in favor of the tensor descriptor API:
        # tl.make_block_ptr only raises NotImplementedError, so fall back to the
        # masked-pointer codegen.
        if self.prefer_block_pointer and _triton_version_at_least(3, 9):
            self.prefer_block_pointer = False


CODEGEN_COFIGS = {
    vendors.NVIDIA: CodeGenConfig(
        512,
        (65536, 65536, 65536),
        32,
        True,
        prefer_1d_tile=int(triton.__version__[0]) < 3,
    ),
    vendors.CAMBRICON: (
        CodeGenConfig(
            8192,
            tuple([_state.vendor_module.TOTAL_CORE_NUM, 1, 1]),
            32,
            True,
            prefer_1d_tile=int(triton.__version__[0]) < 3,
        )
        if _state.vendor_module.vendor_info.vendor_name == "cambricon"
        else None
    ),
    vendors.METAX: CodeGenConfig(
        2048,
        (65536, 65536, 65536),
        8,  # MetaX C550: max 512 threads = 8 warps × 64 threads/warp
        True,
        prefer_1d_tile=int(triton.__version__[0]) < 3,
    ),
    vendors.MTHREADS: CodeGenConfig(
        1024,
        (2147483647, 2147483647, 2147483647),
        32,
        True,
        prefer_1d_tile=int(triton.__version__[0]) < 3,
    ),
    vendors.KUNLUNXIN: CodeGenConfig(
        512,
        (65536, 65536, 65536),
        32,
        True,
        prefer_1d_tile=True,
    ),
    # triton-ascend does not queue programs beyond the number of vector cores
    # the device has: it pads the launch up to the next multiple of that count
    # and every padding CTA reports program_id == 0. Program 0 therefore runs
    # many times over, so an in-place kernel (log_, ...) applies its update
    # repeatedly and corrupts the first tile. 48 is neither <= the core count
    # nor a multiple of it, which is what made exponential_ -- a composite of
    # uniform_ and log_ -- return NaNs in the first tile for large tensors
    # (#6446). Capping the grid at the real core count keeps
    # `num_ctas = min(max_grid_size[0], num_tiles)` inside the range
    # triton-ascend launches as a single, duplicate-free wave.
    vendors.ASCEND: (
        CodeGenConfig(
            512,
            tuple([_state.vendor_module.CORE_NUM, 1, 1]),
            32,
            False,
            prefer_1d_tile=True,
        )
        if _state.vendor_module.vendor_info.vendor_name == "ascend"
        else None
    ),
    vendors.HYGON: CodeGenConfig(
        2048,
        (65536, 65536, 65536),
        16,
        True,
        prefer_1d_tile=int(triton.__version__[0]) < 3,
    ),
    vendors.ILUVATAR: CodeGenConfig(
        1024,
        (65536, 65536, 65536),
        32,
        False,
        prefer_1d_tile=True,
    ),
    vendors.TSINGMICRO: CodeGenConfig(
        4096,
        (16, 16, 16),
        1,
        True,
        prefer_1d_tile=int(triton.__version__[0]) < 3,
    ),
    vendors.ENFLAME: CodeGenConfig(
        512 * 8,
        (12, 1, 1),
        4,
        True,
        prefer_1d_tile=int(triton.__version__[0]) < 3,
    ),
    vendors.SPACEMIT: CodeGenConfig(
        512,
        (8, 512, 512),
        16,
        True,
        prefer_1d_tile=True,
    ),
    vendors.EVAS: CodeGenConfig(
        8192,
        (65536, 65536, 65536),
        1,
        False,
        prefer_1d_tile=True,
    ),
}

HEURISTICS_CONFIG = {
    vendors.NVIDIA: default_heuristics_for_num_warps,
    vendors.METAX: metax_heuristics_for_num_warps,
    vendors.CAMBRICON: cambricon_heuristics_for_num_warps,
    vendors.HYGON: hygon_heuristics_for_num_warps,
    vendors.TSINGMICRO: tsingmicro_heuristics_for_num_warps,
    vendors.SUNRISE: sunrise_heuristics_for_num_warps,
    vendors.ENFLAME: enflame_heuristics_for_num_warps,
    vendors.MTHREADS: mthreads_heuristics_for_num_warps,
    vendors.EVAS: evas_heuristics_for_num_warps,
}


def get_codegen_config():
    if device.vendor not in CODEGEN_COFIGS:
        return CODEGEN_COFIGS.get(vendors.NVIDIA)
    return CODEGEN_COFIGS.get(device.vendor)


def get_heuristics_for_num_warps_fn():
    """Resolve the active backend's immutable pointwise warp policy.

    Pointwise PT2 plans call this once while materializing outside Dynamo, then
    retain the returned function as structural launch policy.  Runtime tile
    buckets may remain symbolic without re-running backend dispatch in a graph.
    """

    if device.vendor not in HEURISTICS_CONFIG:
        return HEURISTICS_CONFIG.get(vendors.NVIDIA)
    return HEURISTICS_CONFIG.get(device.vendor)


def get_heuristics_for_num_warps(tile_size):
    return get_heuristics_for_num_warps_fn()(tile_size)
