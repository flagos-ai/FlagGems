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

import triton

from flag_gems.runtime.backend.pointwise import PointwiseOverride
from flag_gems.utils.codegen_config_utils import CodeGenConfig

_WIDE_TILE = PointwiseOverride(
    config=CodeGenConfig(
        max_tile_size=4096,
        max_grid_size=(1024, 1, 1),
        max_num_warps_per_cta=32,
        prefer_block_pointer=False,
        prefer_1d_tile=int(triton.__version__[0]) < 3,
    )
)
_DIAGONAL = PointwiseOverride(
    config=CodeGenConfig(
        2048,
        (48, 1, 1),
        32,
        False,
        prefer_1d_tile=int(triton.__version__[0]) < 3,
    )
)

POINTWISE_OVERRIDES = {
    "ops.bitwise_xor.bitwise_xor_func": _WIDE_TILE,
    "ops.bitwise_xor.bitwise_xor_func_scalar": _WIDE_TILE,
    "ops.diagonal.copy_func": _DIAGONAL,
    "ops.xlogy.xlogy_func": _WIDE_TILE,
    "ops.xlogy.xlogy_func_tensor_scalar": _WIDE_TILE,
}
