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

"""Normalization argument/materialization helpers shared by vendor entry points."""

import torch

from flag_gems.utils.reduction_helpers import (
    accumulation_dtype,
    contiguous_cast,
    fill_scalar_,
)


def rms_norm_parameters(x, normalized_shape, weight, eps):
    normalized_shape = tuple(normalized_shape)
    if not normalized_shape or len(normalized_shape) > x.ndim:
        raise RuntimeError(
            "rms_norm expects a nonempty normalized_shape within input rank"
        )
    if tuple(x.shape[-len(normalized_shape) :]) != normalized_shape:
        raise RuntimeError(
            "rms_norm normalized_shape must match the input trailing dimensions"
        )
    if weight is not None:
        if tuple(weight.shape) != normalized_shape:
            raise RuntimeError("rms_norm weight shape must match normalized_shape")
        if weight.device != x.device:
            raise RuntimeError("rms_norm input and weight must be on the same device")
    if eps is None:
        eps = torch.finfo(accumulation_dtype(x.dtype)).eps
    if weight is None:
        weight = torch.empty(normalized_shape, dtype=x.dtype, device=x.device)
        fill_scalar_(weight, 1.0)
    return normalized_shape, weight, eps


def resolve_norm_operand(tensor):
    """Raw pointers do not encode a lazy sign, even on a contiguous view."""
    if tensor is not None and tensor.is_neg():
        from flag_gems.ops.resolve_neg import resolve_neg

        return resolve_neg(tensor)
    return tensor


def dense_norm_operand(tensor):
    if tensor is None:
        return None
    return contiguous_cast(resolve_norm_operand(tensor))


def use_packed_rms_norm(x, rows, width, *, fused=False):
    """Amortize row reductions only when enough short rows remain to fill the GPU."""
    from flag_gems import runtime

    if runtime.device.vendor_name != "nvidia" or rows < 2048 or not 32 <= width <= 512:
        return False
    if fused:
        # Wide, unaligned rows can cost more to mask than a single-row launch.
        return x.dtype in (torch.float16, torch.bfloat16) and (
            width <= 256 or width % 8 == 0
        )
    # Standalone RMSNorm rounds before weighting. Odd widths can change the
    # reduction order between a pitched input and its contiguous copy.
    return x.dtype == torch.bfloat16 and width % 8 == 0
