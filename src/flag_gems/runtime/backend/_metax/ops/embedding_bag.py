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

import triton

from flag_gems.ops.embedding_bag import _embedding_bag_impl

logger = logging.getLogger(__name__)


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
    logger.debug("GEMS_METAX _EMBEDDING_BAG")
    bags = offsets.numel() - int(include_last_offset)
    d = weight.shape[1] if weight.ndim == 2 else 0
    n = indices.numel()
    average = triton.cdiv(n, max(bags, 1))

    # Tiled path precondition: regular bags with power-of-two length and
    # small-address-space strides.  The fixed partition mapping avoids the
    # binary-search offset-to-bag lookup, and 32-bit indexing reduces
    # register pressure on wide reductions.  Only engage it when the grid
    # is large enough to keep SMs busy — small grids waste hardware and
    # amplify the per-launch validation overhead.
    #
    # Threshold: bags >= 256 (grid >= 256) OR (bags >= 64 AND d >= 256)
    # which guarantees at least 128 * 2 = 256 active blocks.
    tiled = (
        weight.ndim == 2
        and indices.ndim == offsets.ndim == 1
        and (per_sample_weights is None or per_sample_weights.ndim == 1)
        and 0 < bags <= 1024
        and 0 < d <= 1024
        and 0 < average <= 64
        and n == bags * average
        and average == triton.next_power_of_2(average)
        and (v := weight.shape[0]) < 2**31
        and (v - 1) * weight.stride(0) + (d - 1) * weight.stride(1) < 2**31
        and n * indices.stride(0) < 2**31
        and offsets.numel() * offsets.stride(0) < 2**31
        and (per_sample_weights is None or n * per_sample_weights.stride(0) < 2**31)
        and (bags >= 256 or (bags >= 64 and d >= 256))
    )

    # Block and tile configuration tuned per shape regime.
    block_config = None
    tile_config = None

    if d >= 512 and bags >= 128:
        # Wide embedding: 1024-wide tiles improve memory coalescing across the
        # feature dimension.  Two rows per iteration keep register pressure low
        # so we can pack 4 warps per block.
        block_config = (2, 1024, 128, 4)
    elif d >= 256 and bags >= 128:
        # Medium-width: 256-wide tiles with 4–8 rows balance the reduction
        # work against the memory fetch volume.
        block_config = (4 if mode == 2 else 8, 256, 128, 4)
    elif not tiled and bags < 64 and d <= 64:
        # Very small shapes: split the embedding dimension into narrower
        # tiles to increase the grid (e.g., d=16 → block_d=8 gives 2× the
        # programs).  block_l = average covers the whole bag in one row
        # iteration.
        dim_tile = triton.next_power_of_2(max(d, 1))
        if d >= 16:
            dim_tile = max(8, dim_tile // 2)
        block_config = (
            min(triton.next_power_of_2(max(average, 1)), 16),
            dim_tile,
            min(128, triton.next_power_of_2(max(average, 1))),
            4,
        )
    elif not tiled and bags < 64 and d <= 128:
        # Small-to-moderate shapes with insufficient bags for tiling.
        dim_tile = (
            max(16, triton.next_power_of_2(d) // 2)
            if d >= 32
            else triton.next_power_of_2(d)
        )
        block_config = (
            16 if average <= 16 else 8,
            min(dim_tile, d),
            min(128, triton.next_power_of_2(max(average, 1))),
            4,
        )
    elif not tiled and d >= 128 and bags >= 64:
        # Moderate shapes where tiling was declined (d < 256 or bags < 256).
        # Use 64-wide dim tiles for enough parallelism (2× grid vs 1× tiled).
        block_config = (
            16 if average <= 16 else 8,
            min(64, triton.next_power_of_2(d)),
            min(128, triton.next_power_of_2(max(average, 1))),
            4,
        )

    if tiled:
        # Tiled path tile configuration: the per-bag index block is the
        # regular bag length.  Use wide feature tiles for short bags and
        # narrower ones for long bags to keep the per-block work balanced.
        tile_config = (
            min(32, average),
            min(512 if average <= 8 else 128, triton.next_power_of_2(d)),
            4 if d >= 256 or average >= 32 else 2,
        )

    # Reduction-mode optimizations: key_max uses integer-keyed argmax;
    # reciprocal_mean replaces division with reciprocal multiplication.
    # skip_pad_scale is NOT enabled — the CUDA ATen contract requires
    # multiplying zero padding values by their per_sample_weights,
    # preserving NaN from nonfinite weights.
    launch_kwargs = {}
    if mode == 2:
        launch_kwargs["key_max"] = True
    elif mode == 1:
        launch_kwargs["reciprocal_mean"] = True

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
        _block_config=block_config,
        _tiled=tiled,
        _tile_config=tile_config,
        _mapped_error=True,
        _validation_block=4096 if tiled else 0,
        _launch_kwargs=launch_kwargs,
    )


def embedding_bag_forward_only(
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
    logger.debug("GEMS_METAX EMBEDDING_BAG_FORWARD_ONLY")
    bags = offsets.numel() - int(include_last_offset)
    d = weight.shape[1] if weight.ndim == 2 else 0
    n = indices.numel()
    average = triton.cdiv(n, max(bags, 1))

    # Same tiling conditions as the main _embedding_bag path.
    tiled = (
        weight.ndim == 2
        and indices.ndim == offsets.ndim == 1
        and (per_sample_weights is None or per_sample_weights.ndim == 1)
        and 0 < bags <= 1024
        and 0 < d <= 1024
        and 0 < average <= 64
        and n == bags * average
        and average == triton.next_power_of_2(average)
        and (v := weight.shape[0]) < 2**31
        and (v - 1) * weight.stride(0) + (d - 1) * weight.stride(1) < 2**31
        and n * indices.stride(0) < 2**31
        and offsets.numel() * offsets.stride(0) < 2**31
        and (per_sample_weights is None or n * per_sample_weights.stride(0) < 2**31)
        and (bags >= 256 or (bags >= 64 and d >= 256))
    )

    block_config = None
    tile_config = None

    if d >= 512 and bags >= 128:
        block_config = (2, 1024, 128, 4)
    elif d >= 256 and bags >= 128:
        block_config = (4 if mode == 2 else 8, 256, 128, 4)
    elif not tiled and bags < 64 and d <= 64:
        dim_tile = triton.next_power_of_2(max(d, 1))
        if d >= 16:
            dim_tile = max(8, dim_tile // 2)
        block_config = (
            min(triton.next_power_of_2(max(average, 1)), 16),
            dim_tile,
            min(128, triton.next_power_of_2(max(average, 1))),
            4,
        )
    elif not tiled and bags < 64 and d <= 128:
        dim_tile = (
            max(16, triton.next_power_of_2(d) // 2)
            if d >= 32
            else triton.next_power_of_2(d)
        )
        block_config = (
            16 if average <= 16 else 8,
            min(dim_tile, d),
            min(128, triton.next_power_of_2(max(average, 1))),
            4,
        )
    elif not tiled and d >= 128 and bags >= 64:
        block_config = (
            16 if average <= 16 else 8,
            min(64, triton.next_power_of_2(d)),
            min(128, triton.next_power_of_2(max(average, 1))),
            4,
        )

    if tiled:
        tile_config = (
            min(32, average),
            min(512 if average <= 8 else 128, triton.next_power_of_2(d)),
            4 if d >= 256 or average >= 32 else 2,
        )

    launch_kwargs = {}
    if mode == 2:
        launch_kwargs["key_max"] = True
    elif mode == 1:
        launch_kwargs["reciprocal_mean"] = True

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
        _block_config=block_config,
        _tiled=tiled,
        _tile_config=tile_config,
        _mapped_error=True,
        _validation_block=4096 if tiled else 0,
        _launch_kwargs=launch_kwargs,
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
    warnings.warn(
        "_embedding_bag_forward_only is deprecated "
        "and will be removed in a future release; "
        "use embedding_bag_forward_only instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return embedding_bag_forward_only(
        weight,
        indices,
        offsets,
        scale_grad_by_freq,
        mode,
        sparse,
        per_sample_weights,
        include_last_offset,
        padding_idx,
    )
