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


def dense_norm_backward_operand(tensor):
    """Provide the real logical values to a dense, raw-pointer norm kernel."""
    if tensor is None:
        return None
    if tensor.is_neg():
        # A contiguous lazy negative view still has the original storage.
        # Resolve only this semantic view; ordinary dense data is zero-copy.
        tensor = tensor.resolve_neg()
    return contiguous_cast(tensor)
