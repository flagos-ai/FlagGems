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
    G,
    HAS_Y: tl.constexpr,
    EVEN: tl.constexpr,
    BLOCK: tl.constexpr,
    GRAD: tl.constexpr,
):
    # fmod(x, y) = copysign(fmod(|x|, |y|), x) on positive magnitudes: the
    # fp32 magic quotient is exact below 2^23, and larger quotients are
    # stripped in 22-bit exponent chunks (13 passes cover the 276-bit fp32
    # gap) with exact fma residuals. fmod(x, 0) and fmod(+-inf, y) are NaN,
    # fmod(x, +-inf) = x, and the sign bit copies from x.
    #
    # EVEN is set by the host when N is an exact multiple of BLOCK: every block
    # the strided loop visits is then full, so the load/store masks (and their
    # per-lane predicate tax) can be dropped, which also unlocks num_warps=4.
    # GRAD reuses the flat launch for the tensor backward pass with G as grad.
    pid = tl.program_id(0)
    num_pids = tl.num_programs(0)
    if EVEN:
        num_blocks = N // BLOCK
    else:
        num_blocks = (N + BLOCK - 1) // BLOCK
    for block_id in tl.range(pid, num_blocks, num_pids):
        off = block_id * BLOCK + tl.arange(0, BLOCK)
        if GRAD:
            if EVEN:
                grad = tl.load(G + off)
                x = tl.load(X + off)
                y = tl.load(Y + off)
            else:
                mask = off < N
                grad = tl.load(G + off, mask=mask, other=0.0)
                x = tl.load(X + off, mask=mask, other=0.0)
                y = tl.load(Y + off, mask=mask, other=1.0)
            quotient = (
                (x.to(tl.float32) / y.to(tl.float32))
                .to(G.type.element_ty)
                .to(tl.float32)
            )
            small = tl.abs(quotient) < 8388608.0
            truncated = tl.where(small, quotient, 0.0).to(tl.int32).to(tl.float32)
            quotient = tl.where(small, truncated, quotient)
            r = -grad.to(tl.float32) * quotient
            if EVEN:
                tl.store(Out + off, r)
            else:
                tl.store(Out + off, r, mask=mask)
        else:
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
            else:
                ay = tl.zeros([BLOCK], dtype=tl.float32) + Y_AY
            valid = (ay > 0.0) & (ay < float("inf")) & (ax < float("inf"))
            rem = tl.where(valid, ax, 0.0)
            base = tl.where(valid, ay, 1.0)
            base_raw = (base.to(tl.int32, bitcast=True) >> 23) & 0xFF
            rem_raw = (rem.to(tl.int32, bitcast=True) >> 23) & 0xFF
            use_fast = (
                (tl.min(base_raw, axis=0) >= 1)
                & (tl.max(base_raw, axis=0) <= 252)
                & (tl.max(rem_raw - base_raw, axis=0) <= 15)
            )
            if use_fast:
                z = rem / base
                q = (z + 8388608.0) - 8388608.0
                r = _fma(-q, base, rem)
                r = tl.where(r < 0.0, r + base, r)
                r = tl.where(r >= base, r - base, r)
            else:
                # GCU fp32 division is inexact and flushes quotients whose
                # denominator exceeds 2^126, so the fallback normalizes both
                # operands to [1, 2) with power-of-two bit scaling and
                # refines the quotient by one fma residual step.
                base_bits = base.to(tl.int32, bitcast=True)
                base_exp = (base_bits >> 23) & 0xFF
                base_sub = (base_exp == 0) & ((base_bits & 0x7FFFFF) != 0)
                base_norm = tl.where(base_sub, base * 16777216.0, base)
                base_nbits = base_norm.to(tl.int32, bitcast=True)
                base_unb = ((base_nbits >> 23) & 0xFF) - 127
                ebase = tl.where(base_sub, base_unb - 24, base_unb)
                base_mant = ((base_nbits & 0x7FFFFF) | 0x3F800000).to(
                    tl.float32, bitcast=True
                )
                for _ in range(13):
                    rem_bits = rem.to(tl.int32, bitcast=True)
                    rem_exp_raw = (rem_bits >> 23) & 0xFF
                    rem_sub = (rem_exp_raw == 0) & ((rem_bits & 0x7FFFFF) != 0)
                    rem_norm = tl.where(rem_sub, rem * 16777216.0, rem)
                    rem_nbits = rem_norm.to(tl.int32, bitcast=True)
                    rem_unb = ((rem_nbits >> 23) & 0xFF) - 127
                    rem_exp = tl.where(rem_sub, rem_unb - 24, rem_unb)
                    rem_mant = ((rem_nbits & 0x7FFFFF) | 0x3F800000).to(
                        tl.float32, bitcast=True
                    )
                    active = (rem_exp - ebase) > 22
                    u = rem_mant / base_mant
                    r0 = _fma(-u, base_mant, rem_mant)
                    u = u + r0 / base_mant
                    z = u * 4194304.0
                    q = (z + 8388608.0) - 8388608.0
                    rn = _fma(-q, base_mant, rem_mant * 4194304.0)
                    rn = tl.where(rn < 0.0, rn + base_mant, rn)
                    rn = tl.where(rn >= base_mant, rn - base_mant, rn)
                    t = rem_exp - 22
                    t1 = tl.where(t < -126, -126, t)
                    t2 = tl.where(t < -126, t + 126, 0)
                    f1 = ((t1 + 127) << 23).to(tl.float32, bitcast=True)
                    f2 = ((t2 + 127) << 23).to(tl.float32, bitcast=True)
                    rem = tl.where(active, (rn * f1) * f2, rem)
                rem_bits = rem.to(tl.int32, bitcast=True)
                rem_exp_raw = (rem_bits >> 23) & 0xFF
                rem_sub = (rem_exp_raw == 0) & ((rem_bits & 0x7FFFFF) != 0)
                rem_norm = tl.where(rem_sub, rem * 16777216.0, rem)
                rem_nbits = rem_norm.to(tl.int32, bitcast=True)
                rem_unb = ((rem_nbits >> 23) & 0xFF) - 127
                rem_exp = tl.where(rem_sub, rem_unb - 24, rem_unb)
                rem_mant = ((rem_nbits & 0x7FFFFF) | 0x3F800000).to(
                    tl.float32, bitcast=True
                )
                gap = rem_exp - ebase
                gap_ok = tl.minimum(tl.maximum(gap, 0), 22)
                powg = ((gap_ok + 127) << 23).to(tl.float32, bitcast=True)
                u = rem_mant / base_mant
                r0 = _fma(-u, base_mant, rem_mant)
                u = u + r0 / base_mant
                z = u * powg
                q = (z + 8388608.0) - 8388608.0
                rn = _fma(-q, base_mant, rem_mant * powg)
                rn = tl.where(rn < 0.0, rn + base_mant, rn)
                rn = tl.where(rn >= base_mant, rn - base_mant, rn)
                e1 = tl.where(ebase < -126, -126, ebase)
                e2 = tl.where(ebase < -126, ebase + 126, 0)
                ef1 = ((e1 + 127) << 23).to(tl.float32, bitcast=True)
                ef2 = ((e2 + 127) << 23).to(tl.float32, bitcast=True)
                r = (rn * ef1) * ef2
                r = tl.where(gap < 0, rem, r)
                r = tl.where(rem == 0.0, rem, r)
            negative = x.to(tl.int32, bitcast=True) < 0
            r = tl.where(negative, -r, r)
            # Bit tests avoid float x != x, which miscompiles for a
            # scalar-broadcast operand on this backend.
            x_abs = x.to(tl.int32, bitcast=True) & 0x7FFFFFFF
            y_abs = ay.to(tl.int32, bitcast=True) & 0x7FFFFFFF
            is_nan = (x_abs > 0x7F800000) | (y_abs > 0x7F800000)
            is_inf_x = x_abs == 0x7F800000
            r = tl.where((y_abs == 0x7F800000) & (x_abs < 0x7F800000), x, r)
            special = is_nan | is_inf_x | (y_abs == 0)
            r = tl.where(special, float("nan"), r)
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
        return 16384
    return 16384


@pointwise_dynamic(promotion_methods=[(0, 1, "DEFAULT")])
@triton.jit
def _fmod_broadcast_func(x, y):
    # Strided/broadcast fallback: the flat kernel walks every operand with the
    # same linear index, so a shape-mismatched operand must go through the
    # broadcast-aware codegen path instead (identical math, fp32 evaluation).
    if x.dtype.is_int() or y.dtype.is_int():
        return x % y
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
    quotient = (x.to(tl.float32) / y.to(tl.float32)).to(grad.dtype).to(tl.float32)
    # fp32 values >= 2^23 are already exact integers, so only smaller ones need the int cast.
    small = tl.abs(quotient) < 8388608.0
    truncated = tl.where(small, quotient, 0.0).to(tl.int32).to(tl.float32)
    quotient = tl.where(small, truncated, quotient)
    return -grad.to(tl.float32) * quotient


def _reject_bool(*operands):
    for op in operands:
        if isinstance(op, torch.Tensor) and op.dtype == torch.bool:
            raise NotImplementedError("\"fmod_cuda\" not implemented for 'Bool'")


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
            inp,
            HAS_Y=has_y,
            EVEN=even,
            BLOCK=BLOCK,
            GRAD=False,
            num_warps=num_warps,
        )
    return out


def _launch_grad(grad, x, y):
    N = grad.numel()
    BLOCK = _choose_block(N, grad.dtype == torch.float32)
    grid_size = min(triton.cdiv(N, BLOCK), NUM_SIPS * 2)
    even = (N % BLOCK) == 0
    out = _new_like(grad)
    with torch_device_fn.device(grad.device):
        fmod_kernel[(grid_size,)](
            x,
            y,
            out,
            N,
            1.0,
            1.0,
            grad,
            HAS_Y=True,
            EVEN=even,
            BLOCK=BLOCK,
            GRAD=True,
            num_warps=2,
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
                same = (
                    grad.shape == x.shape == y.shape
                    and grad.dtype == x.dtype == y.dtype
                    and grad.is_contiguous()
                    and x.is_contiguous()
                    and y.is_contiguous()
                )
                if same:
                    grad_y = _launch_grad(grad, x, y)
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


def _wrap_int_scalar(value, dtype):
    info = torch.iinfo(dtype)
    lo = int(info.min)
    span = int(info.max) - lo + 1
    return (int(value) - lo) % span + lo


def fmod_scalar(A, B):
    logger.debug("GEMS_ENFLAME_GCU400 FMOD_SCALAR")
    _reject_bool(A)
    if torch.is_grad_enabled() and A.requires_grad:
        return _FmodScalar.apply(A, B)
    if not A.dtype.is_floating_point and not A.dtype.is_complex:
        if not isinstance(B, int):
            # ATen promotes an integer tensor with a floating-point scalar to
            # the result type before fmod (int32 [5, -5], 2.5 -> float32 [0, -0]).
            return fmod_scalar(A.to(torch.result_type(A, B)), B)
        y = torch.full((), _wrap_int_scalar(B, A.dtype), dtype=A.dtype, device=A.device)
        return _fmod_broadcast_func(A, y)
    inp = A if A.is_contiguous() else A.contiguous()
    return _launch(inp, B, _new_like(inp), False)


def fmod_scalar_(A, B):
    logger.debug("GEMS_ENFLAME_GCU400 FMOD_SCALAR_")
    _reject_bool(A)
    if not A.dtype.is_floating_point and not A.dtype.is_complex:
        if not isinstance(B, int):
            promoted = torch.result_type(A, B)
            raise RuntimeError(
                "result type %s can't be cast to the desired output type %s"
                % (
                    str(promoted).removeprefix("torch.").capitalize(),
                    str(A.dtype).removeprefix("torch.").capitalize(),
                )
            )
        A.copy_(fmod_scalar(A, B))
        return A
    if not A.is_contiguous():
        A.copy_(fmod_scalar(A, B))
        return A
    return _launch(A, B, A, False)


def fmod_tensor(A, B):
    logger.debug("GEMS_ENFLAME_GCU400 FMOD_TENSOR")
    _reject_bool(A, B)
    if torch.is_grad_enabled() and (A.requires_grad or B.requires_grad):
        return _FmodTensor.apply(A, B)
    if (
        not A.dtype.is_floating_point
        and not A.dtype.is_complex
        and not B.dtype.is_floating_point
        and not B.dtype.is_complex
    ):
        return _fmod_broadcast(A, B)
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
    _reject_bool(A, B)
    if (
        not A.dtype.is_floating_point
        and not A.dtype.is_complex
        and not B.dtype.is_floating_point
        and not B.dtype.is_complex
    ):
        A.copy_(fmod_tensor(A, B))
        return A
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
