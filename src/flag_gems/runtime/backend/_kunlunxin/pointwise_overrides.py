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

from .utils.codegen_config_utils import CodeGenConfig
from .utils.pointwise_dynamic import PointwiseDynamicFunction

_BACKEND = PointwiseOverride(implementation=PointwiseDynamicFunction)
_ABS = PointwiseOverride(
    implementation=PointwiseDynamicFunction,
    config=CodeGenConfig(
        max_tile_size=512,
        max_grid_size=(65536, 65536, 65536),
        max_num_warps_per_cta=32,
        prefer_block_pointer=True,
        prefer_1d_tile=True,
        isCloseMemoryAsync=False,
    ),
)
_ADDCDIV = PointwiseOverride(
    implementation=PointwiseDynamicFunction,
    config=CodeGenConfig(
        512,
        (65536, 65536, 65536),
        32,
        True,
        prefer_1d_tile=True,
        buffer_size_limit=4096,
        isCloseVectorization=True,
        unroll_num=8,
    ),
)
# Keep async copies closed for logical_or. They can inflate XPU IR for large tiles.
_AUTO_GRID = PointwiseOverride(
    implementation=PointwiseDynamicFunction,
    config=CodeGenConfig(
        512,
        (65536, 65536, 65536),
        32,
        True,
        prefer_1d_tile=True,
        kunlunAutoGrid=True,
        unroll_num=8,
    ),
)
_AUTO_GRID_ASYNC = PointwiseOverride(
    implementation=PointwiseDynamicFunction,
    config=CodeGenConfig(
        512,
        (65536, 65536, 65536),
        32,
        True,
        prefer_1d_tile=True,
        isCloseMemoryAsync=False,
        kunlunAutoGrid=True,
        unroll_num=8,
    ),
)
_COS = PointwiseOverride(
    implementation=PointwiseDynamicFunction,
    config=CodeGenConfig(
        512,
        (65536, 65536, 65536),
        32,
        True,
        prefer_1d_tile=True,
        buffer_size_limit=4096,
        isCloseVectorization=False,
        kunlunAutoGrid=True,
        unroll_num=8,
    ),
)
_EXPM1 = PointwiseOverride(
    implementation=PointwiseDynamicFunction,
    config=CodeGenConfig(
        512,
        (65536, 65536, 65536),
        32,
        True,
        prefer_1d_tile=True,
        buffer_size_limit=4096,
        isCloseVectorization=True,
        kunlunAutoGrid=True,
        unroll_num=8,
    ),
)
_ISINF = PointwiseOverride(
    implementation=PointwiseDynamicFunction,
    config=CodeGenConfig(
        512,
        (65536, 65536, 65536),
        32,
        True,
        prefer_1d_tile=True,
        isCloseMemoryAsync=False,
        kunlunAutoGrid=True,
        unroll_num=16,
    ),
)

POINTWISE_OVERRIDES = {
    "ops.abs.abs_func": _ABS,
    "ops.addcdiv.addcdiv_kernel": _ADDCDIV,
    "ops.bitwise_and.bitwise_and_func": _AUTO_GRID,
    "ops.bitwise_not.bitwise_not_func": _AUTO_GRID_ASYNC,
    "ops.bitwise_or.bitwise_or_func": _AUTO_GRID_ASYNC,
    "ops.cos.cos_func": _COS,
    "ops.expm1.expm1_func": _EXPM1,
    "ops.isinf.isinf_func": _ISINF,
    "ops.log_sigmoid.log_sigmoid_forward": _BACKEND,
    "ops.logical_or.logical_or_func": _AUTO_GRID,
    "ops.tanh.tanh_kernel": _BACKEND,
}
