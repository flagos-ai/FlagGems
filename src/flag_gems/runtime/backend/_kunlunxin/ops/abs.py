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

from ..utils.codegen_config_utils import CodeGenConfig
from ..utils.pointwise_dynamic import pointwise_dynamic

logger = logging.getLogger(__name__)

# Custom config with memory async enabled for better memory throughput
_abs_config = CodeGenConfig(
    max_tile_size=512,
    max_grid_size=(65536, 65536, 65536),
    max_num_warps_per_cta=32,
    prefer_block_pointer=True,
    prefer_1d_tile=True,
    isCloseMemoryAsync=False,  # Enable memory async for better overlap
)


@pointwise_dynamic(promotion_methods=[(0, "COMPLEX_TO_FLOAT")], config=_abs_config)
@triton.jit
def abs_func(x):
    return tl.abs(x)


# ---------------------------------------------------------------------------
# abs_backward (Kunlunxin).  KernelGen candidate integrated under the
# Kunlunxin backend; unchanged kernel bodies from the frozen candidate
# c5684639e34a545d18032704f0bd0d1ad58106d5002f5b696b65e5a6e4324954.
# ---------------------------------------------------------------------------
_BLOCK = 1024
_WARPS = 4
# flat backward: measured cost on this target is ~140-170 ns per CTA, i.e. the
# per-CTA memory latency is exposed rather than overlapped, so time tracks the
# number of CTAs (BLOCK 1024 -> 16384 CTAs -> 2.29 ms; BLOCK 256 -> 65536 CTAs
# -> 11.1 ms for the same 16.7M elements).  Use few, fat CTAs instead.
_BWD_BLOCK = 16384
_BWD_WARPS = 16
_INT32_MAX = 2147483647


# backward: out = grad_output * sgn(self)      (flat contiguous fast path)
# sign matches the measured platform semantics: +1 / -1 / 0, and NaN -> 0.
@triton.jit
def _abs_backward_flat(
    g_ptr,
    x_ptr,
    o_ptr,
    n,
    LONG: tl.constexpr,
    NO_MASK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    if LONG:
        offs = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    else:
        offs = pid * BLOCK + tl.arange(0, BLOCK)
    if NO_MASK:
        # n is an exact multiple of BLOCK: no per-lane predicate, so the
        # contiguous accesses can be widened instead of scalarised.
        g = tl.load(g_ptr + offs)
        x = tl.load(x_ptr + offs)
        # select chain on the gradient: no bool->float conversions and no
        # extra multiply.  x == 0 / NaN -> 0, matching the measured reference.
        # the zero branch is a typed zero so the select result keeps the data
        # dtype instead of being promoted by an integer literal.
        z = tl.zeros_like(g)
        tl.store(o_ptr + offs, tl.where(x > 0, g, tl.where(x < 0, -g, z)))
    else:
        mask = offs < n
        g = tl.load(g_ptr + offs, mask=mask, other=0)
        x = tl.load(x_ptr + offs, mask=mask, other=0)
        z = tl.zeros_like(g)
        tl.store(o_ptr + offs, tl.where(x > 0, g, tl.where(x < 0, -g, z)), mask=mask)


# general path: arbitrary strides (rank <= 8 after dim collapsing).
# dims are passed fastest-varying-first.  MODE 0 = backward.
@triton.jit
def _abs_backward_strided(
    g_ptr,
    x_ptr,
    o_ptr,
    n,
    sh0,
    sh1,
    sh2,
    sh3,
    sh4,
    sh5,
    sh6,
    sh7,
    gs0,
    gs1,
    gs2,
    gs3,
    gs4,
    gs5,
    gs6,
    gs7,
    xs0,
    xs1,
    xs2,
    xs3,
    xs4,
    xs5,
    xs6,
    xs7,
    os0,
    os1,
    os2,
    os3,
    os4,
    os5,
    os6,
    os7,
    RANK: tl.constexpr,
    MODE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    mask = offs < n
    rem = offs
    goff = tl.zeros([BLOCK], tl.int64)
    xoff = tl.zeros([BLOCK], tl.int64)
    ooff = tl.zeros([BLOCK], tl.int64)
    if RANK > 0:
        i0 = rem % sh0
        rem = rem // sh0
        if MODE == 0:
            goff += i0 * gs0
        xoff += i0 * xs0
        ooff += i0 * os0
    if RANK > 1:
        i1 = rem % sh1
        rem = rem // sh1
        if MODE == 0:
            goff += i1 * gs1
        xoff += i1 * xs1
        ooff += i1 * os1
    if RANK > 2:
        i2 = rem % sh2
        rem = rem // sh2
        if MODE == 0:
            goff += i2 * gs2
        xoff += i2 * xs2
        ooff += i2 * os2
    if RANK > 3:
        i3 = rem % sh3
        rem = rem // sh3
        if MODE == 0:
            goff += i3 * gs3
        xoff += i3 * xs3
        ooff += i3 * os3
    if RANK > 4:
        i4 = rem % sh4
        rem = rem // sh4
        if MODE == 0:
            goff += i4 * gs4
        xoff += i4 * xs4
        ooff += i4 * os4
    if RANK > 5:
        i5 = rem % sh5
        rem = rem // sh5
        if MODE == 0:
            goff += i5 * gs5
        xoff += i5 * xs5
        ooff += i5 * os5
    if RANK > 6:
        i6 = rem % sh6
        rem = rem // sh6
        if MODE == 0:
            goff += i6 * gs6
        xoff += i6 * xs6
        ooff += i6 * os6
    if RANK > 7:
        i7 = rem % sh7
        rem = rem // sh7
        if MODE == 0:
            goff += i7 * gs7
        xoff += i7 * xs7
        ooff += i7 * os7
    x = tl.load(x_ptr + xoff, mask=mask, other=0)
    if MODE == 0:
        g = tl.load(g_ptr + goff, mask=mask, other=0)
        tl.store(o_ptr + ooff, tl.where(x > 0, g, tl.where(x < 0, -g, 0)), mask=mask)
    else:
        tl.store(o_ptr + ooff, tl.abs(x), mask=mask)


def _collapse(shape, strides):
    """Drop size-1 axes and merge axes that stay contiguous in every tensor."""
    nstr = len(strides)
    keep = [i for i, s in enumerate(shape) if s != 1]
    if not keep:
        return [1], [(0,) * nstr]
    sizes = []
    strs = []
    for i in keep:
        s = shape[i]
        sts = tuple(st[i] for st in strides)
        if sizes and all(strs[-1][j] == sts[j] * s for j in range(nstr)):
            sizes[-1] *= s
        else:
            sizes.append(s)
            strs.append(sts)
    # fastest-varying dim first
    sizes.reverse()
    strs.reverse()
    return sizes, strs


def _abs_backward_impl(g, x):
    """out = g * sgn(x) with ATen-compatible sign/dtype/NaN semantics."""
    gd = g.dtype
    xd = x.dtype
    if g.shape != x.shape:
        shape = torch.broadcast_shapes(g.shape, x.shape)
        if g.shape != shape:
            g = g.expand(shape)
        if x.shape != shape:
            x = x.expand(shape)
    else:
        shape = x.shape
    od = xd if gd == xd else torch.promote_types(gd, xd)
    out = torch.empty(shape, dtype=od, device=x.device)
    n = out.numel()
    if n == 0:
        return out
    block = _BLOCK
    grid = ((n + block - 1) // block,)
    if x.is_contiguous() and g.is_contiguous():
        bblock = _BWD_BLOCK
        if n % bblock == 0:
            _abs_backward_flat[(n // bblock,)](
                g,
                x,
                out,
                n,
                LONG=n > _INT32_MAX,
                NO_MASK=True,
                BLOCK=bblock,
                num_warps=_BWD_WARPS,
            )
        else:
            if n % 4096 == 0:
                b4 = 4096
                _abs_backward_flat[(n // b4,)](
                    g,
                    x,
                    out,
                    n,
                    LONG=n > _INT32_MAX,
                    NO_MASK=True,
                    BLOCK=b4,
                    num_warps=_WARPS,
                )
                return out
            blk = 4096 if n >= 4096 else _BLOCK
            _abs_backward_flat[((n + blk - 1) // blk,)](
                g,
                x,
                out,
                n,
                LONG=n > _INT32_MAX,
                NO_MASK=False,
                BLOCK=blk,
                num_warps=_WARPS,
            )
        return out
    dims, sts = _collapse(shape, (g.stride(), x.stride(), out.stride()))
    rank = len(dims)
    if rank > 8:
        # The strided kernel carries at most 8 collapsed dimensions; use the
        # generic FlagGems kernel for the rare higher-rank layouts.
        from flag_gems.ops.abs import abs_backward as generic_abs_backward

        return generic_abs_backward(g, x)
    pad = 8 - rank
    shp = list(dims) + [1] * pad
    gst = [s[0] for s in sts] + [0] * pad
    xst = [s[1] for s in sts] + [0] * pad
    ost = [s[2] for s in sts] + [0] * pad
    _abs_backward_strided[grid](
        g,
        x,
        out,
        n,
        *shp,
        *gst,
        *xst,
        *ost,
        RANK=rank,
        MODE=0,
        BLOCK=block,
        num_warps=_WARPS,
    )
    return out


def abs_backward(grad_output, input):
    """Fused gradient of real abs: ``grad_output * sign(input)``."""
    logger.debug("GEMS_KUNLUNXIN ABS_BACKWARD")
    # Keep the generic abs_backward argument contract on this backend.
    if grad_output.device != input.device:
        raise ValueError("abs_backward: grad_output and input must be on one device")
    if grad_output.shape != input.shape:
        raise ValueError("abs_backward: grad_output and input must have the same shape")
    if grad_output.dtype != input.dtype:
        raise ValueError("abs_backward: grad_output and input must have the same dtype")
    return _abs_backward_impl(grad_output, input)


class AbsFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input):
        input = input.contiguous()
        ctx.save_for_backward(input)
        return abs_func(input)

    @staticmethod
    def backward(ctx, grad_output):
        (input,) = ctx.saved_tensors
        return abs_backward(grad_output, input)


def abs(A):
    logger.debug("GEMS_KUNLUNXIN ABS")
    if torch.is_grad_enabled() and A.requires_grad:
        return AbsFunction.apply(A)
    return abs_func(A)


def abs_(A):
    logger.debug("GEMS_KUNLUNXIN ABS_")
    abs_func(A, out0=A)
    return A
