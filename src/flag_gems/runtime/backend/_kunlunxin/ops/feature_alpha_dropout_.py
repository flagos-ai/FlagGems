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

# Kunlunxin(XPU) override for feature_alpha_dropout_ (in-place).
# Same 2-D grid restructure as feature_alpha_dropout: the generic apply kernel
# computes the feature index via `offsets // spatial_size` (soft integer
# division) per element; this override uses (feature, spatial-block) grid so
# the index is program_id(0) and there is no division.

import logging
import math

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils.random_utils import (
    philox_backend_seed_offset,
    uint_to_uniform_float,
)

from .feature_alpha_dropout import _fad_zero_p_one_launch

logger = logging.getLogger(__name__)

_ALPHA = 1.7580993408473766


@triton.jit(do_not_specialize=["p", "philox_seed", "philox_offset"])
def _fad_inplace_mask_kernel(
    mask_ptr,
    n_features,
    p,
    philox_seed,
    philox_offset,
    BLOCK_SIZE: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    active = offsets < n_features

    philox_seed = philox_seed.to(tl.int64)
    philox_offset = philox_offset.to(tl.int64)
    c0 = (philox_offset & 0xFFFFFFFF).to(tl.uint32)
    c1 = ((philox_offset >> 32) & 0xFFFFFFFF).to(tl.uint32)
    c0 += offsets.to(tl.uint32)
    zero = c0 * 0
    random, _, _, _ = tl.philox(philox_seed, c0, c1, zero, zero)
    keep = uint_to_uniform_float(random) > p
    tl.store(mask_ptr + offsets, keep, mask=active)


@triton.jit(do_not_specialize=["spatial_size", "scale", "shift", "dropped_value"])
def _fad_inplace_apply_kernel(
    input_ptr,
    mask_ptr,
    spatial_size,
    scale,
    shift,
    dropped_value,
    BLOCK_SPATIAL: tl.constexpr,
):
    feature_id = tl.program_id(0)
    pid = tl.program_id(1)
    spatial_offsets = pid * BLOCK_SPATIAL + tl.arange(0, BLOCK_SPATIAL)
    active = spatial_offsets < spatial_size

    keep = tl.load(mask_ptr + feature_id)
    offsets = feature_id * spatial_size + spatial_offsets

    value = tl.load(input_ptr + offsets, mask=active)
    kept_value = value * scale + shift
    output = tl.where(keep, kept_value, dropped_value)
    tl.store(input_ptr + offsets, output, mask=active)


@triton.jit(do_not_specialize=["n_elements"])
def _fad_zero_kernel(input_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    active = offsets < n_elements
    value = tl.load(input_ptr + offsets, mask=active, other=0.0)
    # `value * 0.0` matches the reference for non-finite inputs (inf * 0 is
    # NaN), but the XPU multiply folds finite lanes to +0.0 and loses the sign
    # of zero (e.g. -1.0 * 0 -> +0.0 instead of -0.0). Rebuild the signed zero
    # from the input's sign bit.
    value_f32 = value.to(tl.float32)
    nonfinite = (value_f32 != value_f32) | (tl.abs(value_f32) == float("inf"))
    bits = value_f32.to(tl.int32, bitcast=True)
    signed_zero = (bits & -2147483648).to(tl.float32, bitcast=True)
    output = tl.where(nonfinite, value_f32 * 0.0, signed_zero)
    tl.store(input_ptr + offsets, output, mask=active)


def feature_alpha_dropout_(input, p=0.5, train=True):
    logger.debug("GEMS_KUNLUNXIN FEATURE_ALPHA_DROPOUT_")

    if not (0.0 <= p <= 1.0):
        raise RuntimeError(
            f"dropout probability has to be between 0 and 1, but got {p}"
        )
    if p == 0.0 or not train or input.numel() == 0:
        return input
    if p == 1.0:
        working_input = input if input.is_contiguous() else input.contiguous()
        n_elements = working_input.numel()
        block_size = min(triton.next_power_of_2(n_elements), 1024)
        with torch_device_fn.device(working_input.device):
            _fad_zero_kernel[(triton.cdiv(n_elements, block_size),)](
                working_input, n_elements, BLOCK_SIZE=block_size
            )
        if working_input is not input:
            input.copy_(working_input)

        # Same kernel as the out-of-place operator, with the input buffer bound
        # to both pointers: every logical element is read and written exactly
        # once, in stride order, so a non-contiguous view needs neither a
        # contiguous copy nor a temporary.
        _fad_zero_p_one_launch(input, input)
        return input
    if input.ndim < 2:
        raise RuntimeError(
            "Feature dropout requires at least 2 dimensions in the input"
        )
    if not input.dtype.is_floating_point:
        raise RuntimeError("feature_alpha_dropout_ only supports floating-point inputs")

    working_input = input if input.is_contiguous() else input.contiguous()
    n_elements = working_input.numel()
    n_batch = working_input.shape[0]
    n_channels = working_input.shape[1]
    n_features = n_batch * n_channels
    spatial_size = n_elements // n_features

    scale = 1.0 / math.sqrt((_ALPHA * _ALPHA * p + 1.0) * (1.0 - p))
    shift = _ALPHA * scale * p
    dropped_value = _ALPHA * scale * (p - 1.0)

    feature_mask = torch.empty(
        n_features, dtype=torch.bool, device=working_input.device
    )
    mask_block_size = 256
    # One program per feature (or per spatial chunk when spatial_size is
    # large); a full-feature block avoids the per-element integer
    # division and keeps the mask load a per-feature scalar.
    apply_block_size = min(triton.next_power_of_2(spatial_size), 16384)

    with torch_device_fn.device(working_input.device):
        philox_seed, philox_offset = philox_backend_seed_offset(n_features)
        _fad_inplace_mask_kernel[(triton.cdiv(n_features, mask_block_size),)](
            feature_mask,
            n_features,
            p,
            philox_seed,
            philox_offset,
            BLOCK_SIZE=mask_block_size,
        )
        _fad_inplace_apply_kernel[
            (n_features, triton.cdiv(spatial_size, apply_block_size))
        ](
            working_input,
            feature_mask,
            spatial_size,
            scale,
            shift,
            dropped_value,
            BLOCK_SPATIAL=apply_block_size,
        )

    if working_input is not input:
        input.copy_(working_input)
    return input
