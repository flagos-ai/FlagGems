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
    EVEN: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # fmod(x, y) = copysign(fmod(|x|, |y|), x), computed as x - q*|y| with the
    # quotient q rounded-to-nearest-integer via the 2^23 magic add/sub (exact
    # trunc for |x/y| < 2^23; large quotients stay bounded by |x|*2^-24).
    # q can sit one unit on either side of trunc(|x|/|y|) because the fp32
    # quotient rounds; the two range fixups and the sign fixup below restore
    # the exact C99 remainder on the whole fp32 domain (randn-scale inputs are
    # bit-exact against the libm reference).  z == 0 covers x == +-0 (result
    # is x itself) and |y| == inf (fmod(x, inf) = x), matching ATen semantics;
    # y == 0 keeps the NaN produced by -q*0 with q = inf.  The scalar variant
    # multiplies by the host-computed reciprocal instead of dividing, so its
    # loop body is pure ALU work.
    #
    # EVEN is set by the host when N is an exact multiple of BLOCK: every block
    # the strided loop visits is then full, so the load/store masks (and their
    # per-lane predicate tax) can be dropped, which also unlocks num_warps=4.
    pid = tl.program_id(0)
    num_pids = tl.num_programs(0)
    if EVEN:
        num_blocks = N // BLOCK
    else:
        num_blocks = (N + BLOCK - 1) // BLOCK
    for block_id in tl.range(pid, num_blocks, num_pids):
        off = block_id * BLOCK + tl.arange(0, BLOCK)
        if EVEN:
            x = tl.load(X + off).to(tl.float32)
        else:
            mask = off < N
            x = tl.load(X + off, mask=mask, other=0.0).to(tl.float32)
        ax = tl.abs(x)
        if HAS_Y:
            if EVEN:
                y = tl.load(Y + off).to(tl.float32)
            else:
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
        # Apply the copysign fixup before the z == 0 override: r == x already
        # carries x's own sign (z == 0 means x == +-0, |y| == inf, or |x| << |y|,
        # so fmod(x, y) == x), and flipping it again would invert negative x.
        r = tl.where(x < 0.0, -r, r)
        r = tl.where(z == 0.0, x, r)
        if EVEN:
            tl.store(Out + off, r)
        else:
            tl.store(Out + off, r, mask=mask)


def _choose_block(N, is_fp32):
    if N <= 1:
        return 1024
    if N <= 8192:
        return 2048
    if N <= 2097152:
        return 4096
    if N <= 134217728:
        return 32768
    return 32768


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


@pointwise_dynamic(promotion_methods=[(0, 1, "DEFAULT")])
@triton.jit
def _fmod_other_grad(grad, x, y):
    # ATen rounds the quotient to the forward result dtype before truncation.
    quotient = tl_extra_shim.trunc(
        (x.to(tl.float32) / y.to(tl.float32)).to(grad.dtype).to(tl.float32)
    )
    return -grad.to(tl.float32) * quotient


def _launch(inp, other, out, has_y):
    N = inp.numel()
    is_fp32 = inp.dtype == torch.float32
    BLOCK = _choose_block(N, is_fp32)
    grid_size = min(triton.cdiv(N, BLOCK), NUM_SIPS * 2)
    # When every visited block is full the kernel drops its load/store masks
    # (their per-lane predicate tax).  The unmasked body then tolerates wider
    # occupancy: for fp32 inputs num_warps=4 is ~16% faster than the masked
    # num_warps=2 path, while 16-bit dtypes (fp16/bf16) prefer num_warps=2.
    even = (N % BLOCK) == 0
    num_warps = 4 if (even and is_fp32) else 2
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
            EVEN=even,
            BLOCK=BLOCK,
            num_warps=num_warps,
        )
    return out


def _new_like(inp):
    return torch.empty_like(inp)


def _sum_to_shape(value, shape):
    from .sum import sum as gems_sum
    from .sum import sum_dim

    # An empty broadcast can originate from a size-one input; reducing its
    # empty gradient must produce initialized zeros for that input.
    if tuple(value.shape) == tuple(shape):
        return value
    if value.numel() == 0:
        return torch.zeros(shape, dtype=value.dtype, device=value.device)
    # Match native half/bfloat16 reductions by accumulating in float32 and
    # rounding only after the complete broadcast reduction.
    original_dtype = value.dtype
    if value.dtype in (torch.float16, torch.bfloat16):
        value = value.to(torch.float32)
    while value.ndim > len(shape):
        if value.ndim == 1:
            value = gems_sum(value)
        else:
            value = sum_dim(value, dim=[0], keepdim=False)
    for axis, size in enumerate(shape):
        if size == 1 and value.shape[axis] != 1:
            value = sum_dim(value, dim=[axis], keepdim=True)
    return value.to(original_dtype)


class _FmodTensor(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, y):
        ctx.save_for_backward(x, y)
        return fmod_tensor(x, y)

    @staticmethod
    def backward(ctx, grad):
        x, y = ctx.saved_tensors
        grad_x = _sum_to_shape(grad, x.shape) if ctx.needs_input_grad[0] else None
        grad_y = None
        if ctx.needs_input_grad[1]:
            if grad.numel() == 0:
                grad_y = torch.zeros_like(y)
            else:
                grad_y = _sum_to_shape(_fmod_other_grad(grad, x, y), y.shape)
                if grad_y.dtype != y.dtype:
                    grad_y = grad_y.to(y.dtype)
        return grad_x, grad_y


class _FmodScalar(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, y):
        return fmod_scalar(x, y)

    @staticmethod
    def backward(ctx, grad):
        return grad, None


def fmod_scalar(A, B):
    logger.debug("GEMS_ENFLAME_GCU400 FMOD_SCALAR")
    if torch.is_grad_enabled() and A.requires_grad:
        return _FmodScalar.apply(A, B)
    inp = A if A.is_contiguous() else A.contiguous()
    return _launch(inp, B, _new_like(inp), False)


def fmod_scalar_(A, B):
    logger.debug("GEMS_ENFLAME_GCU400 FMOD_SCALAR_")
    if not A.is_contiguous():
        A.copy_(fmod_scalar(A, B))
        return A
    return _launch(A, B, A, False)


def fmod_tensor(A, B):
    logger.debug("GEMS_ENFLAME_GCU400 FMOD_TENSOR")
    if torch.is_grad_enabled() and (A.requires_grad or B.requires_grad):
        return _FmodTensor.apply(A, B)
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
    logger.debug("GEMS_ENFLAME_GCU400 FMOD_TENSOR_")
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
    logger.debug("GEMS_ENFLAME_GCU400 FMOD_")
    if isinstance(B, torch.Tensor):
        if B.dim() == 0:
            return fmod_scalar_(A, float(B))
        return fmod_tensor_(A, B)
    return fmod_scalar_(A, B)
