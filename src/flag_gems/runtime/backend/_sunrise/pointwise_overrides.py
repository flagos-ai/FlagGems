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

"""Pointwise policies for operators shared with the common implementation."""

from flag_gems.runtime.backend.pointwise import PointwiseOverride
from flag_gems.utils.codegen_config_utils import CodeGenConfig

_ABS = PointwiseOverride(
    config=CodeGenConfig(
        max_tile_size=1024,
        max_grid_size=(65535, 65535, 65535),
        max_num_warps_per_cta=32,
        prefer_block_pointer=True,
        prefer_1d_tile=True,
    )
)
_BITWISE_AND = PointwiseOverride(
    config=CodeGenConfig(
        max_tile_size=2048,
        max_grid_size=(65535, 65535, 65535),
        max_num_warps_per_cta=32,
        prefer_block_pointer=True,
        prefer_1d_tile=True,
    )
)
_COS = PointwiseOverride(
    config=CodeGenConfig(
        max_tile_size=512,
        max_grid_size=(65535, 65535, 65535),
        max_num_warps_per_cta=32,
        prefer_block_pointer=True,
        prefer_1d_tile=True,
    )
)
_LOGICAL_OR = PointwiseOverride(
    config=CodeGenConfig(
        max_tile_size=1024,
        max_grid_size=(65535, 65535, 65535),
        max_num_warps_per_cta=8,
        prefer_block_pointer=True,
        prefer_1d_tile=False,
    )
)
_POW = PointwiseOverride(
    config=CodeGenConfig(
        max_tile_size=512,
        max_grid_size=(65535, 65535, 65535),
        max_num_warps_per_cta=32,
        prefer_block_pointer=False,
        prefer_1d_tile=True,
    )
)
_WHERE = PointwiseOverride(
    config=CodeGenConfig(
        max_tile_size=256,
        max_grid_size=(65535, 65535, 65535),
        max_num_warps_per_cta=16,
        prefer_block_pointer=True,
        prefer_1d_tile=True,
    )
)

POINTWISE_OVERRIDES = {
    "ops.abs.abs_func": _ABS,
    "ops.bitwise_and.bitwise_and_func": _BITWISE_AND,
    "ops.bitwise_and.bitwise_and_func_scalar": _BITWISE_AND,
    "ops.cos.cos_func": _COS,
    "ops.isnan.isnan_func": _ABS,
    "ops.logical_and.logical_and_func": _BITWISE_AND,
    "ops.logical_or.logical_or_func": _LOGICAL_OR,
    "ops.pow.pow_func": _POW,
    "ops.pow.pow_func_tensor_scalar": _POW,
    "ops.where.where_inner": _WHERE,
}
