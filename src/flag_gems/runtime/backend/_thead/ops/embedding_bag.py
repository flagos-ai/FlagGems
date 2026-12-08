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

import triton

from flag_gems.ops.embedding_bag import (
    _embedding_bag_forward_kernel,
    _embedding_bag_impl,
)
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)
_forward_kernel = libentry(cache_binding=True)(
    _embedding_bag_forward_kernel.jit_function
)


def _embedding_bag(
    weight,
    indices,
    offsets,
    scale_grad_by_freq=False,
    mode=0,
    sparse=False,
    per_sample_weights=None,
    include_last_offset=False,
    padding_idx=-1,
):
    logger.debug("GEMS_THEAD _EMBEDDING_BAG")
    # The shared tiled path checks the strides and actual bag boundaries.
    # Validator programs publish to pinned flags independently of the output
    # tiles, so invalid input still raises without poisoning the PPU context.
    return _embedding_bag_impl(
        weight,
        indices,
        offsets,
        scale_grad_by_freq,
        mode,
        sparse,
        per_sample_weights,
        include_last_offset,
        padding_idx,
        _tiled=True,
        _validation_block=4096,
    )


def _embedding_bag_forward_only(
    weight,
    indices,
    offsets,
    scale_grad_by_freq=False,
    mode=0,
    sparse=False,
    per_sample_weights=None,
    include_last_offset=False,
    padding_idx=-1,
):
    logger.debug("GEMS_THEAD _EMBEDDING_BAG_FORWARD_ONLY")
    bags = offsets.numel() - int(include_last_offset)
    dim = weight.shape[1] if weight.ndim == 2 else 0
    average = indices.numel() // max(bags, 1)
    tile_config = None
    if 0 < bags < 64 and 0 < dim <= 64 and 0 < average <= 8:
        # More feature tiles keep the small bag grids from underfilling the PPU.
        tile_config = (average, max(4, triton.next_power_of_2(dim) // 4), 2)
    # CUDA ATen on PPU reports invalid device data through stream assertions.
    # Keep the checks in the reduction launch and let valid calls return
    # without waiting for a host-visible error flag.
    return _embedding_bag_impl(
        weight,
        indices,
        offsets,
        scale_grad_by_freq,
        mode,
        sparse,
        per_sample_weights,
        include_last_offset,
        padding_idx,
        forward_only=True,
        _kernel=_forward_kernel,
        _tiled=True,
        _tile_config=tile_config,
        _async_assert=True,
        _launch_kwargs={"reciprocal_mean": mode == 1},
    )
