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

from flag_gems.ops.convolution import _conv_kernel, _convolution_impl

logger = logging.getLogger(__name__)

# Ascend limits the product of the grid dimensions to 65,535 (EE1003).
# A full 65,535-program mixed cube/vector launch also faults on 910B4
# with CANN 9.0.0. Use the largest power of two below the limit.
_MAX_TILES_PER_LAUNCH = 32768


def _make_launcher(grid):
    tiles = math.prod(grid)
    if tiles <= _MAX_TILES_PER_LAUNCH:
        return _conv_kernel[grid]

    def launch(*args, **meta):
        for start in range(0, tiles, _MAX_TILES_PER_LAUNCH):
            count = min(_MAX_TILES_PER_LAUNCH, tiles - start)
            _conv_kernel[(count,)](*args, tile_start=start, **meta)

    return launch


def convolution(
    input, weight, bias, stride, padding, dilation, transposed, output_padding, groups
):
    logger.debug("GEMS_ASCEND CONVOLUTION")
    # Triton-Ascend's ExtractedLoadOrStore lowering can copy a full BLOCK_K slice
    # from GM before masking the result, so clamp masked load indices in-bounds
    # whenever a tile extends past M, KDIM, or C_out_pg (issue #12743).
    return _convolution_impl(
        input,
        weight,
        bias,
        stride,
        padding,
        dilation,
        transposed,
        output_padding,
        groups,
        make_launcher=_make_launcher,
        clamp_oob_loads=True,
    )
