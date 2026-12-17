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

# Kunlunxin(XPU) override for feature_alpha_dropout.
#
# The generic implementation (src/flag_gems/ops/feature_alpha_dropout.py) is
# catastrophically slow on XPU for the large shapes: the apply kernel computes
# the feature index per element via `offsets // spatial_size` (soft integer
# division, ~30 instructions/element) and then redundantly recomputes it via a
# div/mod pair `(channel_batch // n_channels) * n_channels + (channel_batch %
# n_channels)` which is mathematically the identity.  On the (32,64,128,128)
# case this measures ~93 ms vs torch 0.16 ms (0.002x).
#
# Fix: restructure the apply kernel as a 2-D grid (feature, spatial-block) so
# the feature index is `program_id(0)` and the flat input offset is
# `feature_id * spatial_size + spatial_offset` -- zero division, zero modulo.
# The mask is loaded as a per-feature scalar.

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

logger = logging.getLogger(__name__)

_ALPHA = 1.7580993408473766


@triton.jit(do_not_specialize=["p", "philox_seed", "philox_offset"])
def _fad_mask_kernel(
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
def _fad_apply_kernel(
    input_ptr,
    mask_ptr,
    output_ptr,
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
    tl.store(output_ptr + offsets, output, mask=active)


# 16384 is the fastest measured block for this elementwise pass on XPU3
# (8.4M fp16 elements: 132us vs 208us at 4096, 158us at 8192, 137us at 32768).
_FAD_ZERO_P_ONE_BLOCK = 16384


@triton.jit
def _fad_zero_p_one_kernel(
    input_ptr,
    output_ptr,
    n_elements,
    LARGE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """``input * 0`` with IEEE signed zeros (p == 1.0 path).

    XPU ``fmul`` flushes the sign of a zero result, so ``-0.0 * 0`` comes back
    as ``+0.0``.  Keep the multiply (it turns +-inf into NaN) and re-attach the
    input sign bit to the zero result.

    Both pointers are addressed by *storage* offset: a non-contiguous view whose
    elements are laid out without gaps is a pure permutation of its storage, so
    it is passed as a 1-D view over that storage (see
    ``_fad_zero_p_one_launch``).  The kernel therefore takes no shape or stride
    arguments at all: rank, shape and layout never enter the compile key, so
    changing them does not recompile anything (this XPU backend still keys
    compiles on the launch grid, which depends on ``numel`` alone).
    """
    program_id = tl.program_id(0)
    if LARGE:
        program_id = program_id.to(tl.int64)
    offsets = program_id * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    active = offsets < n_elements
    value = tl.load(input_ptr + offsets, mask=active)
    wide = value.to(tl.float32)
    prod = wide * 0.0
    sign = wide.to(tl.int32, bitcast=True) & -2147483648
    zero = (prod.to(tl.int32, bitcast=True) | sign).to(tl.float32, bitcast=True)
    tl.store(output_ptr + offsets, zero.to(value.dtype), mask=active)


def _fad_is_dense(tensor):
    """``tensor`` is a gap-free, non-overlapping layout (any axis order)."""
    axes = sorted(
        (tensor.stride(axis), tensor.size(axis))
        for axis in range(tensor.dim())
        if tensor.size(axis) > 1
    )
    expected = 1
    for stride, size in axes:
        if stride != expected:
            return False
        expected *= size
    return True


def _fad_storage_view(tensor):
    """1-D view over the whole storage span of a dense tensor."""
    return tensor.as_strided((tensor.numel(),), (1,), tensor.storage_offset())


def _fad_without_zero_strides(tensor):
    """Drop the axes an ``expand`` duplicated (stride 0, size > 1).

    Every alias of such an axis reads the same storage element, so the result of
    an elementwise op is identical for all of them and writing the reduced view
    once is equivalent to writing all of them.
    """
    sizes, strides = [], []
    for axis in range(tensor.dim()):
        size, stride = tensor.size(axis), tensor.stride(axis)
        if size > 1 and stride == 0:
            continue
        sizes.append(size)
        strides.append(stride)
    return tensor.as_strided(tuple(sizes), tuple(strides), tensor.storage_offset())


def _fad_zero_p_one_flat(input, output):
    n_elements = input.numel()
    with torch_device_fn.device(input.device):
        _fad_zero_p_one_kernel[(triton.cdiv(n_elements, _FAD_ZERO_P_ONE_BLOCK),)](
            input,
            output,
            n_elements,
            LARGE=n_elements > 2147483647,
            BLOCK_SIZE=_FAD_ZERO_P_ONE_BLOCK,
        )


def _fad_zero_p_one_launch(input, output):
    """Write the signed zeros of ``input`` into ``output`` (p == 1.0).

    ``output`` is either ``input`` (in-place operator) or
    ``torch.empty_like(input)``.
    """
    if input.is_contiguous():
        _fad_zero_p_one_flat(input, output)
        return
    if _fad_is_dense(input) and output.stride() == input.stride():
        # Dense view (transpose / permute / narrow on the outer axes): the
        # logical order is a pure permutation of the storage order, so both
        # buffers are visited exactly once, flat.
        _fad_zero_p_one_flat(
            _fad_storage_view(input),
            _fad_storage_view(output),
        )
        return
    if output is input:
        reduced = _fad_without_zero_strides(input)
        if reduced.numel() != input.numel():
            # ``expand``: write the reduced view once instead of refusing the
            # aliased write the way ``copy_`` would.
            _fad_zero_p_one_launch(reduced, reduced)
            return
    # Gapped view (stride slice) or an out-of-place output that cannot be
    # written in storage order: gather first.  A single-pass gather would need
    # a per-element div/mod walk, which measures ~70x slower than ATen's copy
    # kernel on XPU for these views.
    source = input.contiguous()
    if output.is_contiguous():
        _fad_zero_p_one_flat(source, output)
    else:
        staged = torch.empty_like(source)
        _fad_zero_p_one_flat(source, staged)
        output.copy_(staged)


def feature_alpha_dropout(input, p=0.5, train=True):
    logger.debug("GEMS_KUNLUNXIN FEATURE_ALPHA_DROPOUT")

    if not (0.0 <= p <= 1.0):
        raise RuntimeError(
            f"dropout probability has to be between 0 and 1, but got {p}"
        )
    if p == 0.0 or not train or input.numel() == 0:
        return input
    if p == 1.0:
        output = torch.empty_like(input)
        # ``empty_like`` preserves the input strides for a dense view, so a
        # strided input stays strided and no contiguous materialisation is
        # needed on either side.
        _fad_zero_p_one_launch(input, output)
        return output
    if input.ndim < 2:
        raise RuntimeError(
            "Feature dropout requires at least 2 dimensions in the input"
        )
    if not input.dtype.is_floating_point:
        raise RuntimeError("feature_alpha_dropout only supports floating-point inputs")

    original_input = input
    input = input.contiguous()
    output = torch.empty_like(input)
    n_elements = input.numel()
    n_batch = input.shape[0]
    n_channels = input.shape[1]
    spatial_size = n_elements // (n_batch * n_channels)
    n_features = n_batch * n_channels

    scale = 1.0 / math.sqrt((_ALPHA * _ALPHA * p + 1.0) * (1.0 - p))
    shift = _ALPHA * scale * p
    dropped_value = _ALPHA * scale * (p - 1.0)

    feature_mask = torch.empty(n_features, dtype=torch.bool, device=input.device)
    mask_block_size = 256
    # One program per feature (or per spatial chunk when spatial_size is
    # large); a full-feature block avoids the per-element integer
    # division and keeps the mask load a per-feature scalar.
    apply_block_size = min(triton.next_power_of_2(spatial_size), 16384)

    with torch_device_fn.device(input.device):
        philox_seed, philox_offset = philox_backend_seed_offset(n_features)
        _fad_mask_kernel[(triton.cdiv(n_features, mask_block_size),)](
            feature_mask,
            n_features,
            p,
            philox_seed,
            philox_offset,
            BLOCK_SIZE=mask_block_size,
        )
        _fad_apply_kernel[(n_features, triton.cdiv(spatial_size, apply_block_size))](
            input,
            feature_mask,
            output,
            spatial_size,
            scale,
            shift,
            dropped_value,
            BLOCK_SPATIAL=apply_block_size,
        )

    if original_input.is_contiguous():
        return output
    result = torch.empty_like(original_input)
    result.copy_(output)
    return result
