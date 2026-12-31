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

import torch
import triton
import triton.language as tl

from flag_gems.utils import pointwise_dynamic, tl_extra_shim


@triton.jit
def _pow_round(x, dtype: tl.constexpr):
    # Preserve the intermediate BF16 rounding of the individual ATen ops.
    # XPU may otherwise elide a cast immediately followed by its inverse.
    if dtype == tl.bfloat16:
        bits = x.to(tl.int32, bitcast=True)
        rounded = (bits + 0x7FFF + ((bits >> 16) & 1)) & -65536
        return tl.where(x != x, x, rounded.to(tl.float32, bitcast=True))
    return x.to(dtype).to(x.dtype)


@pointwise_dynamic(
    promotion_methods=[(0, 1, 2, 3, "BOOL_TO_LONG"), (0, 1, 2, 3, "BOOL_TO_LONG")],
)
@triton.jit
def _tensor_tensor_gradient(x, exponent, result, g):
    dtype: tl.constexpr = g.dtype
    compute: tl.constexpr = tl.float64 if dtype == tl.float64 else tl.float32
    a, e = (x.to(compute), exponent.to(compute))
    em1 = _pow_round(e - 1, dtype)
    power = _pow_round(tl_extra_shim.pow(a, em1), dtype)
    scale = _pow_round(e * power, dtype)
    dx = tl.where(e == 0, 0, g.to(compute) * scale).to(dtype)
    logx = _pow_round(tl_extra_shim.log(a), dtype)
    logscale = _pow_round(result.to(compute) * logx, dtype)
    de = g.to(compute) * tl.where((a == 0) & (e >= 0), 0, logscale)
    return (dx, de.to(dtype))


@pointwise_dynamic(promotion_methods=[(0, 1, 2, "BOOL_TO_LONG")])
@triton.jit
def _tensor_tensor_base_gradient(x, exponent, g):
    dtype: tl.constexpr = g.dtype
    compute: tl.constexpr = tl.float64 if dtype == tl.float64 else tl.float32
    a, e = x.to(compute), exponent.to(compute)
    em1 = _pow_round(e - 1, dtype)
    power = _pow_round(tl_extra_shim.pow(a, em1), dtype)
    scale = _pow_round(e * power, dtype)
    return tl.where(e == 0, 0, g.to(compute) * scale).to(dtype)


@pointwise_dynamic(promotion_methods=[(0, 1, 2, 3, "BOOL_TO_LONG")])
@triton.jit
def _tensor_tensor_exponent_gradient(x, exponent, result, g):
    dtype: tl.constexpr = g.dtype
    compute: tl.constexpr = tl.float64 if dtype == tl.float64 else tl.float32
    a, e = x.to(compute), exponent.to(compute)
    logx = _pow_round(tl_extra_shim.log(a), dtype)
    scale = _pow_round(result.to(compute) * logx, dtype)
    return (g.to(compute) * tl.where((a == 0) & (e >= 0), 0, scale)).to(dtype)


def _reduce_gradient(grad, shape):
    if grad.shape == shape:
        return grad
    expanded = (1,) * (grad.ndim - len(shape)) + tuple(shape)
    dims = [i for i, size in enumerate(expanded) if size == 1 and grad.shape[i] != 1]
    if not dims:
        return grad.reshape(shape)
    if grad.dtype not in (torch.float16, torch.float32, torch.bfloat16):
        from flag_gems.ops.pow import sum_to_shape

        return sum_to_shape(grad, shape)
    # Use the backend reduction and round only after FP32 accumulation.
    from flag_gems import sum_dim

    return (
        sum_dim(grad, dims, keepdim=True, dtype=torch.float32)
        .to(grad.dtype)
        .reshape(shape)
    )


def _tensor_tensor_backward(x, exponent, result, grad, needs_grad):
    # Retain generic block-pointer codegen for FP16 gradients on XPU.
    need_x, need_exponent = needs_grad
    if not need_exponent:
        dx = _tensor_tensor_base_gradient(x, exponent, grad)
        return _reduce_gradient(dx, x.shape), None
    if not need_x:
        de = _tensor_tensor_exponent_gradient(x, exponent, result, grad)
        return None, _reduce_gradient(de, exponent.shape)
    dx, de = _tensor_tensor_gradient(x, exponent, result, grad)
    return _reduce_gradient(dx, x.shape), _reduce_gradient(de, exponent.shape)
