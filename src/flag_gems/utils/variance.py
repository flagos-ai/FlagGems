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


"""Shared numerics for the real-valued std and var_mean kernels."""

import torch
import triton
import triton.language as tl

_REAL_VARIANCE_DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)
_VARIANCE_NONFLOAT_ERRORS = {
    "std": "std and var only support floating point and complex dtypes",
    "var_mean": "var_mean only support floating point and complex dtypes",
}


def check_variance_dtype(dtype, op):
    """Validate the real compute dtypes before allocating or launching."""
    if dtype in _REAL_VARIANCE_DTYPES:
        return
    if dtype.is_complex:
        raise NotImplementedError(f"{op}: FlagGems complex input is not supported")
    if not dtype.is_floating_point:
        raise RuntimeError(_VARIANCE_NONFLOAT_ERRORS[op])
    raise RuntimeError(f"{op}: Unsupported dtype {dtype}")


@triton.jit
def welford_combine(mean_x, count_x, M_x, mean_y, count_y, M_y):
    """Merge Welford partials using Chan's formula and empty identities."""
    count = count_x + count_y
    _count = tl.maximum(count, 1)
    # A masked/empty partial is the identity. Mask delta before squaring:
    # selecting M afterwards is too late when delta**2 overflows and inf*0
    # produces NaN for a valid, constant, large-magnitude input.
    both = (count_x != 0) & (count_y != 0)
    delta = tl.where(both, mean_y - mean_x, 0.0)
    mean = mean_x + delta * count_y / _count
    M = M_x + M_y + delta * delta * count_x * count_y / _count
    mean = tl.where(count_x == 0, mean_y, mean)
    M = tl.where(count_x == 0, M_y, M)
    return tl.where(count_y == 0, mean_x, mean), count, tl.where(count_y == 0, M_x, M)


@triton.jit
def sqrt_variance(variance):
    """Clamp round-off below zero without turning NaN into zero."""
    return tl.sqrt(tl.where(variance < 0.0, 0.0, variance))


@triton.jit
def variance_shift(origin):
    limit: tl.constexpr = 2.0**965 if origin.dtype == tl.float64 else 2.0**100
    return tl.where(tl.abs(origin) <= limit, origin, 0.0)


@triton.jit
def variance_mean_from_shift(shift, offset_mean, direct_mean):
    shifted_mean = shift + offset_mean
    # An outlier anchor may nearly cancel the final offset mean. Then the
    # independently accumulated direct mean is better conditioned.
    use_shift = tl.abs(shifted_mean) * 8.0 >= tl.abs(shift)
    return tl.where(use_shift, shifted_mean, direct_mean)


@triton.jit
def variance_center_coordinates(shift, offset_mean, direct_mean):
    """Choose coordinates for x - mean without rounding a large common mean.

    If a distant anchor cancels against its offset mean, the direct
    coordinates are better conditioned. This preserves small deviations in
    mixed-sign rows as well as close large-offset values.
    """
    keep_shift = tl.abs(shift + offset_mean) * 8.0 >= tl.abs(shift)
    return tl.where(keep_shift, shift, 0.0), tl.where(
        keep_shift, offset_mean, direct_mean
    )
