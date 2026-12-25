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

import torch
import triton
import triton.language as tl

from flag_gems.runtime import device
from flag_gems.utils import pointwise_dynamic

logger = logging.getLogger(__name__)

device = device.name

_FAST_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_SMALL_N = 8192
_F16_TIER1 = 1 << 19
_F16_TIER2 = 1 << 23
_F16_TIER3 = 1 << 27
_F32_TIER1 = 1 << 19
_F32_TIER2 = 1 << 22
_NPROGS = 48
_GRID_LIMIT = 65535
_INT32_SAFE = 0x7FFFFFFF


@triton.jit
def _frexp_grad(grad_output, exponent):
    # The exponent is integer-valued and nondifferentiable. Its zero value for
    # signed zero, infinity, and NaN passes the mantissa gradient through.
    return grad_output.to(tl.float32) * tl.exp2(-exponent.to(tl.float32))


_frexp_backward = pointwise_dynamic(promotion_methods=[(0, "DEFAULT")])(_frexp_grad)


@triton.jit(do_not_specialize=["N"])
def _frexp_bwd_flat_kernel(G, E, OUT, N, BLOCK: tl.constexpr, EVEN: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    if EVEN:
        g = tl.load(G + offs)
        e = tl.load(E + offs)
        o = (g.to(tl.float32) * tl.exp2(-e.to(tl.float32))).to(OUT.dtype.element_ty)
        tl.store(OUT + offs, o)
    else:
        mask = offs < N
        g = tl.load(G + offs, mask=mask, other=0.0)
        e = tl.load(E + offs, mask=mask, other=0)
        o = (g.to(tl.float32) * tl.exp2(-e.to(tl.float32))).to(OUT.dtype.element_ty)
        tl.store(OUT + offs, o, mask=mask)


@triton.jit(do_not_specialize=["N"])
def _frexp_bwd_strided_kernel(G, E, OUT, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_ctas = tl.num_programs(0)
    for tile in tl.range(pid, tl.cdiv(N, BLOCK), num_ctas):
        off = tile * BLOCK + tl.arange(0, BLOCK)
        mask = off < N
        g = tl.load(G + off, mask=mask, other=0.0)
        e = tl.load(E + off, mask=mask, other=0)
        o = (g.to(tl.float32) * tl.exp2(-e.to(tl.float32))).to(OUT.dtype.element_ty)
        tl.store(OUT + off, o, mask=mask)


def _frexp_backward_impl(grad_output, exponent):
    n = grad_output.numel()
    out = torch.empty_like(grad_output)

    if grad_output.dtype == torch.float32:
        if n < _SMALL_N:
            block, nw, strided = max(16, triton.next_power_of_2(n)), 4, False
        elif n < _F32_TIER1:
            block, nw, strided = 16384, 2, False
        elif n < _F32_TIER2:
            block, nw, strided = 32768, 2, False
        else:
            block, nw, strided = 32768, 2, True
    else:
        if n < _SMALL_N:
            block, nw, strided = max(16, triton.next_power_of_2(n)), 4, False
        elif n < _F16_TIER1:
            block, nw, strided = 16384, 4, False
        elif n < _F16_TIER2:
            block, nw, strided = 32768, 2, False
        else:
            block, nw, strided = 32768, 2, True

    if strided:
        _frexp_bwd_strided_kernel[(_NPROGS,)](
            grad_output, exponent, out, n, BLOCK=block, num_warps=nw
        )
        return out

    grid = (triton.cdiv(n, block),)
    if grid[0] <= _GRID_LIMIT:
        _frexp_bwd_flat_kernel[grid](
            grad_output,
            exponent,
            out,
            n,
            BLOCK=block,
            EVEN=(n % block == 0),
            num_warps=nw,
        )
        return out

    return _frexp_backward(grad_output, exponent)


def frexp_backward(grad_output, exponent):
    logger.debug("GEMS_ENFLAME_GCU400 FREXP_BACKWARD")
    if (
        grad_output.device.type == device
        and grad_output.dtype in _FAST_DTYPES
        and exponent.dtype == torch.int32
        and grad_output.shape == exponent.shape
        and grad_output.is_contiguous()
        and exponent.is_contiguous()
        and 0 < grad_output.numel() < _INT32_SAFE
    ):
        return _frexp_backward_impl(grad_output, exponent)
    return _frexp_backward(grad_output, exponent)
