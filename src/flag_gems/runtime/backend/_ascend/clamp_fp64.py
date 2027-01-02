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

"""Ascend Scalar clamp: compare binary64 storage without FP64 vector ALU."""

import math

import torch
import triton
import triton.language as tl

from flag_gems.runtime import device as runtime_device
from flag_gems.utils import pointwise_dynamic
from flag_gems.utils.scalar_promotion import checked_clamp_scalar, scalar_payload


@triton.jit
def _fp64_key(bits):
    # The same signed IEEE ordering used by the Ascend aminmax kernels.
    # Unlike aminmax, comparisons must consider the two zeros equal.
    mag = bits & 0x7FFFFFFFFFFFFFFF
    key = bits ^ ((bits >> 63) & 0x7FFFFFFFFFFFFFFF)
    return tl.where(mag == 0, 0, key)


@triton.jit
def _fp64_nan(bits):
    return (bits & 0x7FFFFFFFFFFFFFFF) > 0x7FF0000000000000


@triton.jit
def _select_bound(value, bound, IS_LOW: tl.constexpr):
    vkey, bkey = _fp64_key(value), _fp64_key(bound)
    if IS_LOW:
        prefer_bound = vkey < bkey
    else:
        prefer_bound = vkey > bkey
    prefer_bound = (~_fp64_nan(value)) & (_fp64_nan(bound) | prefer_bound)
    return tl.where(prefer_bound, bound, value)


@pointwise_dynamic(
    is_tensor=[True, False, False, False, False, False, False],
    dtypes=[None, None, None, tl.constexpr, tl.constexpr, tl.constexpr, tl.constexpr],
    promotion_methods=[(0, "DEFAULT")],
)
@triton.jit
def _clamp_fp64_bits(
    x,
    lo,
    hi,
    HAS_LO: tl.constexpr,
    HAS_HI: tl.constexpr,
    NEG_IN: tl.constexpr,
    NEG_OUT: tl.constexpr,
):
    if NEG_IN:
        x = x ^ (-0x8000000000000000)
    if HAS_LO:
        x = _select_bound(x, lo.to(tl.int64), True)
    if HAS_HI:
        x = _select_bound(x, hi.to(tl.int64), False)
    if NEG_OUT:
        x = x ^ (-0x8000000000000000)
    return x


@pointwise_dynamic(
    is_tensor=[True, True, True, False, False, False, False, False, False],
    dtypes=[
        None,
        None,
        None,
        tl.constexpr,
        tl.constexpr,
        tl.constexpr,
        tl.constexpr,
        tl.constexpr,
        tl.constexpr,
    ],
    promotion_methods=[(0, 1, 2, "DEFAULT")],
)
@triton.jit
def _clamp_fp64_tensor_bits(
    x,
    low,
    high,
    HAS_LOW: tl.constexpr,
    HAS_HIGH: tl.constexpr,
    NEG_IN: tl.constexpr,
    NEG_LOW: tl.constexpr,
    NEG_HIGH: tl.constexpr,
    NEG_OUT: tl.constexpr,
):
    if NEG_IN:
        x = x ^ (-0x8000000000000000)
    if HAS_LOW:
        if NEG_LOW:
            low = low ^ (-0x8000000000000000)
        x = _select_bound(x, low, True)
    if HAS_HIGH:
        if NEG_HIGH:
            high = high ^ (-0x8000000000000000)
        x = _select_bound(x, high, False)
    if NEG_OUT:
        x = x ^ (-0x8000000000000000)
    return x


@pointwise_dynamic(
    is_tensor=[True, True, False, False, False, False, False, False],
    dtypes=[
        None,
        None,
        None,
        None,
        tl.constexpr,
        tl.constexpr,
        tl.constexpr,
        tl.constexpr,
    ],
    promotion_methods=[(0, 1, "DEFAULT")],
)
@triton.jit
def _clamp_fp64_backward_bits(
    x,
    grad,
    lo,
    hi,
    HAS_LO: tl.constexpr,
    HAS_HI: tl.constexpr,
    NEG_IN: tl.constexpr,
    NEG_GRAD: tl.constexpr,
):
    if NEG_IN:
        x = x ^ (-0x8000000000000000)
    if NEG_GRAD:
        grad = grad ^ (-0x8000000000000000)
    key = _fp64_key(x)
    inside = ~_fp64_nan(x)
    if HAS_LO:
        low = lo.to(tl.int64)
        inside = inside & (~_fp64_nan(low)) & (key >= _fp64_key(low))
    if HAS_HI:
        high = hi.to(tl.int64)
        inside = inside & (~_fp64_nan(high)) & (key <= _fp64_key(high))
    return tl.where(inside, grad, 0)


def _raw_bits(tensor):
    # Match Ascend aminmax: view storage with the same itemsize, leaving
    # offsets and strides intact. Pass lazy neg separately to the kernel.
    physical = tensor._neg_view() if tensor.is_neg() else tensor
    return physical.view(torch.int64)


def _checked_bound(value):
    if value is None:
        return None
    return float(checked_clamp_scalar(value, torch.float64))


def _bound_bits(value):
    return 0 if value is None else scalar_payload(value, torch.float64)[0]


def supports_tensor_bounds(inp, minimum, maximum):
    return (
        (inp.device.type == "npu" or runtime_device.vendor_name == "iluvatar")
        and inp.dtype == torch.float64
        and all(
            bound is None
            or isinstance(bound, torch.Tensor)
            and bound.dtype == torch.float64
            for bound in (minimum, maximum)
        )
    )


def tensor_forward(inp, minimum, maximum, out):
    if out.numel() == 0:
        return out
    # Use real int64 views of every device operand, including 0-D bounds.
    # Out-of-place and in-place calls share the same existing stride/broadcast
    # checks in the pointwise launcher, without any FP64 vector instruction.
    x = _raw_bits(inp)
    _clamp_fp64_tensor_bits(
        x,
        x if minimum is None else _raw_bits(minimum),
        x if maximum is None else _raw_bits(maximum),
        minimum is not None,
        maximum is not None,
        inp.is_neg(),
        minimum is not None and minimum.is_neg(),
        maximum is not None and maximum.is_neg(),
        out.is_neg(),
        out0=_raw_bits(out),
    )
    return out


def scalar_output(inp):
    if not inp.is_contiguous() and torch.ops.aten.is_non_overlapping_and_dense(inp):
        # Some Ascend empty_like paths lose a dense transpose's strides.
        return torch.empty_strided(
            inp.shape, inp.stride(), dtype=inp.dtype, device=inp.device
        )
    return torch.empty_like(inp)


def scalar_forward(inp, minimum, maximum, out, *, one_bound_op):
    lo, hi = _checked_bound(minimum), _checked_bound(maximum)
    # ATen clamp(Scalar) ignores a lone NaN bound. Explicit clamp_min/max
    # and clamp with two bounds propagate NaNs instead.
    if not one_bound_op and (lo is None or hi is None):
        if lo is not None and math.isnan(lo):
            lo = None
        if hi is not None and math.isnan(hi):
            hi = None
    if out.numel() == 0:
        return out
    _clamp_fp64_bits(
        _raw_bits(inp),
        _bound_bits(lo),
        _bound_bits(hi),
        lo is not None,
        hi is not None,
        inp.is_neg(),
        out.is_neg(),
        out0=_raw_bits(out),
    )
    return out


def scalar_backward(grad, inp, minimum, maximum):
    if grad.device != inp.device or grad.shape != inp.shape:
        raise RuntimeError("clamp gradient must match the input shape and device")
    lo, hi = _checked_bound(minimum), _checked_bound(maximum)
    out = torch.empty_like(inp, memory_format=torch.contiguous_format)
    if out.numel() != 0:
        # Keep the original bounds for the VJP, even when a single NaN did
        # not affect the forward value. ATen uses inclusive comparisons.
        _clamp_fp64_backward_bits(
            _raw_bits(inp),
            _raw_bits(grad),
            _bound_bits(lo),
            _bound_bits(hi),
            lo is not None,
            hi is not None,
            inp.is_neg(),
            grad.is_neg(),
            out0=_raw_bits(out),
        )
    return out
