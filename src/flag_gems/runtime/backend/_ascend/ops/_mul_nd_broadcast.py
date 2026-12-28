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
"""ND-tile pointwise kernels used by the Ascend ``mul`` broadcast fallback.

Kept in their own module on purpose: ``pointwise_dynamic`` copies every
``@triton.jit`` helper of the defining module into the generated file, and
``mul.py`` holds many tuner-bound kernels whose helpers are not importable
from a generated module.
"""

from dataclasses import replace

import triton

from flag_gems.utils import pointwise_dynamic
from flag_gems.utils.codegen_config_utils import get_codegen_config

# The ND-tile codegen materialises per-axis offset/mask tensors for every
# operand.  At the shared 512-element Ascend tile the narrow integer (and
# bool) strided gather kernels overflow the 192 KiB unified buffer, so keep
# half that tile here.
_CONFIG = replace(get_codegen_config(), max_tile_size=256)


@pointwise_dynamic(promotion_methods=[(0, 1, "DEFAULT")], config=_CONFIG)
@triton.jit
def _mul_broadcast_nd_func(a, b):
    return a * b


@pointwise_dynamic(
    is_tensor=[True, True],
    promotion_methods=[(0, 1, "ALWAYS_BOOL")],
    config=_CONFIG,
)
@triton.jit
def _mul_broadcast_nd_bool(a, b):
    return a & b
