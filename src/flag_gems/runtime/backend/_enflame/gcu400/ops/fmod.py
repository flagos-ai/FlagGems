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

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry, tl_extra_shim

from ..utils.pointwise_dynamic import pointwise_dynamic

_fma = tl_extra_shim.fma

logger = logging.getLogger(__name__)

NUM_SIPS = 24
# Binary-long-division budget: fp32 exponent range spans fewer than 2^8 steps,
# so 320 levels cover every normal input (the loop exits early at |y|).
_GROW = 320
_RED = 320


@libentry()
@triton.jit(do_not_specialize=["N", "Y_AY", "Y_INV"])
def fmod_kernel(
    X,
    Y,
    Out,
    N,
    Y_AY,
    Y_INV,
    HAS_Y: tl.constexpr,
    IS_FLOAT: tl.constexpr,
    BLOCK: tl.constexpr,
    GROW: tl.constexpr,
    RED: tl.constexpr,
):
    # fmod(x, y) = copysign(|x| mod |y|, x).
    #
    # Fast path: the 2^23 magic add/sub rounds |x|/|y| to the nearest integer
    # in fp32 (q), and the exact FMA residual r = |x| - q*|y| stays inside
    # [-|y|, 2|y|]; the two range fixups then restore the exact C99 remainder.
    # This is exact while |x/y| < 2^23.
    #
    # Large-quotient path: once |x/y| >= 2^23 the fp32 quotient drops the
    # integer part (this target's libdevice fmod has the same defect), so the
    # remainder is built by exact binary long division: grow scaled = |y|*2^k
    # to the largest power-of-two multiple that fits in |x|, then walk the
    # levels back down to |y|, subtracting whenever the running remainder fits.
    # Every subtraction has scaled <= r < 2*scaled, hence is exact by
    # Sterbenz; the loop runs only when some lane in the block needs it.
    #
    # Non-finite operands follow ATen: fmod(finite, +-inf) = x,
    # fmod(+-inf, *) = nan, any nan operand -> nan, zero divisor -> nan.
    pid = tl.program_id(0)
    num_pids = tl.num_programs(0)
    num_blocks = (N + BLOCK - 1) // BLOCK
    for block_id in tl.range(pid, num_blocks, num_pids):
        off = block_id * BLOCK + tl.arange(0, BLOCK)
        mask = off < N
        x = tl.load(X + off, mask=mask, other=0.0).to(tl.float32)
        ax = tl.abs(x)
        if HAS_Y:
            y = tl.load(Y + off, mask=mask, other=1.0).to(tl.float32)
            ay = tl.abs(y)
            z = ax / ay
        else:
            ay = Y_AY
            z = ax * Y_INV
        q = (z + 8388608.0) - 8388608.0
        r = _fma(-q, ay, ax)
        r = tl.where(r < 0.0, r + ay, r)
        r = tl.where(r >= ay, r - ay, r)
        r = tl.where(x < 0.0, -r, r)
        if IS_FLOAT:
            need = tl.max(tl.where(z == z, z, 0.0)) >= 8388608.0
            if need:
                rr = ax
                ayb = ay + tl.zeros_like(ax)
                scaled = ayb
                for _ in tl.range(0, GROW):
                    g = scaled * 2.0
                    scaled = tl.where((scaled > 0.0) & (g <= rr), g, scaled)
                for _ in tl.range(0, RED):
                    active = scaled >= ayb
                    rr = tl.where(active & (rr >= scaled), rr - scaled, rr)
                    scaled = tl.where(active, scaled * 0.5, scaled)
                r = tl.where(x < 0.0, -rr, rr)
            x_is_inf = tl.abs(x) == float("inf")
            y_is_inf = ay == float("inf")
            x_is_nan = x != x
            y_is_nan = ay != ay
            r = tl.where(y_is_inf & (~x_is_inf), x, r)
            r = tl.where(x_is_inf, float("nan"), r)
            r = tl.where(x_is_nan | y_is_nan, float("nan"), r)
            r = tl.where(ay == 0.0, float("nan"), r)
        tl.store(Out + off, r, mask=mask)


def _choose_block(N, is_fp32):
    if N <= 1:
        return 1024
    if N <= 8192:
        return 2048
    if N <= 2097152:
        return 4096
    # 16384 rather than 32768: the large-quotient reduction branch keeps
    # several BLOCK-sized temporaries live, and BLOCK=32768 spilled past the
    # GCU400 DSM budget. 16384 fits while staying bandwidth-bound.
    return 16384


@pointwise_dynamic(promotion_methods=[(0, 1, "DEFAULT")])
@triton.jit
def _fmod_broadcast_func(x, y):
    # Strided/broadcast fallback: the flat kernel walks every operand with the
    # same linear index, so a shape-mismatched operand must go through the
    # broadcast-aware codegen path instead (identical math, fp32 evaluation).
    dtype = x.dtype
    return tl_extra_shim.fmod(x.to(tl.float32), y.to(tl.float32)).to(dtype)


def _fmod_broadcast(A, B, out=None):
    if out is None:
        return _fmod_broadcast_func(A, B)
    _fmod_broadcast_func(A, B, out0=out)
    return out


def _launch(inp, other, out, has_y):
    N = inp.numel()
    is_fp32 = inp.dtype == torch.float32
    BLOCK = _choose_block(N, is_fp32)
    grid_size = min(triton.cdiv(N, BLOCK), NUM_SIPS * 2)
    y_ptr = other if has_y else inp
    if has_y:
        ay_f = 1.0
        inv_f = 1.0
    else:
        ay_f = abs(float(other))
        inv_f = 1.0 / ay_f if ay_f != 0.0 else float("inf")
    with torch_device_fn.device(inp.device):
        fmod_kernel[(grid_size,)](
            inp,
            y_ptr,
            out,
            N,
            ay_f,
            inv_f,
            HAS_Y=has_y,
            IS_FLOAT=inp.is_floating_point(),
            BLOCK=BLOCK,
            GROW=_GROW,
            RED=_RED,
            num_warps=2,
        )
    return out


def _new_like(inp):
    return torch.empty_like(inp)


def fmod_scalar(A, B):
    logger.debug("GEMS_ENFLAME FMOD_SCALAR")
    inp = A if A.is_contiguous() else A.contiguous()
    return _launch(inp, B, _new_like(inp), False)


def fmod_scalar_(A, B):
    logger.debug("GEMS_ENFLAME FMOD_SCALAR_")
    if not A.is_contiguous():
        A.copy_(fmod_scalar(A, B))
        return A
    return _launch(A, B, A, False)


def fmod_tensor(A, B):
    logger.debug("GEMS_ENFLAME FMOD_TENSOR")
    if B.dim() == 0:
        # ATen treats a zero-dimensional operand as a scalar. The flat kernel
        # would walk it as a same-shape tensor and read past its storage, so
        # route it through the scalar kernel instead.
        return fmod_scalar(A, float(B))
    if A.shape != B.shape:
        return _fmod_broadcast(A, B)
    inp = A if A.is_contiguous() else A.contiguous()
    y = B if B.is_contiguous() else B.contiguous()
    return _launch(inp, y, _new_like(inp), True)


def fmod_tensor_(A, B):
    logger.debug("GEMS_ENFLAME FMOD_TENSOR_")
    if B.dim() == 0:
        return fmod_scalar_(A, float(B))
    if A.shape != B.shape:
        A.copy_(fmod_tensor(A, B))
        return A
    y = B if B.is_contiguous() else B.contiguous()
    if not A.is_contiguous():
        A.copy_(fmod_tensor(A, y))
        return A
    return _launch(A, y, A, True)


def fmod_(A, B):
    logger.debug("GEMS_ENFLAME FMOD_")
    if isinstance(B, torch.Tensor):
        if B.dim() == 0:
            return fmod_scalar_(A, float(B))
        return fmod_tensor_(A, B)
    return fmod_scalar_(A, B)
