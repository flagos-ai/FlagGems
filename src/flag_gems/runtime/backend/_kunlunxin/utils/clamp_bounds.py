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

import math

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn


@triton.jit
def _bounded(
    X,
    Lo,
    Hi,
    Out,
    n,
    shape: tl.constexpr,
    xs: tl.constexpr,
    ls: tl.constexpr,
    hs: tl.constexpr,
    os: tl.constexpr,
    tensors: tl.constexpr,
    has_lo: tl.constexpr,
    has_hi: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = i < n
    pos = i.to(tl.int64)
    xo = tl.full((BLOCK,), 0, tl.int64)
    lo = tl.full((BLOCK,), 0, tl.int64)
    hi = tl.full((BLOCK,), 0, tl.int64)
    dest = tl.full((BLOCK,), 0, tl.int64)
    for d in tl.static_range(len(shape) - 1, -1, -1):
        coord = pos % shape[d]
        pos = pos // shape[d]
        xo += coord * xs[d]
        dest += coord * os[d]
        if tensors:
            lo += coord * ls[d]
            hi += coord * hs[d]
    v = tl.load(X + xo, valid, other=0.0).to(tl.float32)
    if has_lo:
        if tensors:
            a = tl.load(Lo + lo, valid, other=0.0).to(tl.float32)
            v = tl.where(a == a, tl.where(v < a, a, v), a)
        else:
            v = tl.where(v < Lo, Lo, v)
    if has_hi:
        if tensors:
            b = tl.load(Hi + hi, valid, other=0.0).to(tl.float32)
            v = tl.where(b == b, tl.where(v > b, b, v), b)
        else:
            v = tl.where(v > Hi, Hi, v)
    tl.store(Out + dest, v, valid)


def _invoke(fn, x, call_args, out0, kwargs):
    if out0 is not None:
        return fn(x, *call_args, out0=out0, **kwargs)
    return fn(x, *call_args, **kwargs)


def _bounded_or_fallback(fn, x, bounds, kind, tensors, out0, kwargs, call_args):
    # Preserve NaNs and signed zero. Avoid vector loads across gaps in
    # offset views, including broadcast bounds and strided out buffers.
    if (
        kwargs
        or x.dtype not in (torch.float16, torch.float32, torch.bfloat16)
        or not bounds
    ):
        return _invoke(fn, x, call_args, out0, kwargs)
    if tensors and any(
        not isinstance(a, torch.Tensor) or a.dtype != x.dtype or a.device != x.device
        for a in bounds
    ):
        return _invoke(fn, x, call_args, out0, kwargs)
    if not tensors and any(type(a) not in (int, float) for a in bounds):
        return _invoke(fn, x, call_args, out0, kwargs)
    shape = (
        torch.broadcast_shapes(x.shape, *(a.shape for a in bounds))
        if tensors
        else x.shape
    )
    if out0 is not None and (
        out0.shape != shape or out0.dtype != x.dtype or out0.device != x.device
    ):
        return _invoke(fn, x, call_args, out0, kwargs)
    out = torch.empty(shape, dtype=x.dtype, device=x.device) if out0 is None else out0
    if not out.numel():
        return out
    if not tensors and any(math.isnan(a) for a in bounds):
        return out.fill_(float("nan"))
    if tensors:
        bounds = tuple(a.expand(shape) for a in bounds)
    a, b = bounds[0], bounds[-1]
    with torch_device_fn.device(x.device):
        _bounded[(triton.cdiv(out.numel(), 256),)](
            x,
            a,
            b,
            out,
            out.numel(),
            tuple(shape),
            x.expand(shape).stride(),
            a.stride() if tensors else (),
            b.stride() if tensors else (),
            out.stride(),
            tensors,
            kind != "max",
            kind != "min",
            256,
        )
    return out


def with_bounds(fn, kind, tensors):
    def apply(x, *args, out0=None, **kwargs):
        return _bounded_or_fallback(fn, x, args, kind, tensors, out0, kwargs, args)

    return apply


def with_bounds_functions(
    clamp_func_tensor, clamp_bound_tensor, clamp_func, clamp_bound_scalar
):
    """Adapt the shared ops/clamp.py kernels to the Kunlunxin bounded kernel.

    The shared kernels pass compile-time dtype/flag arguments after the bound
    operands; strip them from bound detection and forward them unchanged on
    fallback. Only fp16/fp32/bf16 inputs with matching tensor bounds use the
    KLX kernel; all other dtypes/promotions keep the shared implementation.
    """

    def bounded_tensor(x, mini, maxi, dtype, out0=None, **kwargs):
        return _bounded_or_fallback(
            clamp_func_tensor,
            x,
            (mini, maxi),
            "both",
            True,
            out0,
            kwargs,
            (mini, maxi, dtype),
        )

    def bound_tensor(x, bound, dtype, is_min, out0=None, **kwargs):
        return _bounded_or_fallback(
            clamp_bound_tensor,
            x,
            (bound,),
            "min" if is_min else "max",
            True,
            out0,
            kwargs,
            (bound, dtype, is_min),
        )

    def bounded_scalar(x, mini, maxi, dtype, min_bits, max_bits, out0=None, **kwargs):
        return _bounded_or_fallback(
            clamp_func,
            x,
            (mini, maxi),
            "both",
            False,
            out0,
            kwargs,
            (mini, maxi, dtype, min_bits, max_bits),
        )

    def bound_scalar(x, bound, dtype, is_bits, is_min, out0=None, **kwargs):
        return _bounded_or_fallback(
            clamp_bound_scalar,
            x,
            (bound,),
            "min" if is_min else "max",
            False,
            out0,
            kwargs,
            (bound, dtype, is_bits, is_min),
        )

    return bounded_tensor, bound_tensor, bounded_scalar, bound_scalar
