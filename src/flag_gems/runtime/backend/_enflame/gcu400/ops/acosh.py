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

"""GCU400-specific acosh: contiguous float inputs use the 1D flat kernel fast path."""

import logging

import torch
import triton
import triton.language as tl

from flag_gems.ops.acosh import acosh_backward as _acosh_backward_generic
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

from ..utils.pointwise_dynamic import pointwise_dynamic

logger = logging.getLogger(__name__)

NUM_SIPS = 24

# GCU400 override of the generic pointwise_dynamic implementation.  The
# previous flat kernel ran BLOCK=1024/num_warps=4 on all sizes, which leaves
# the memory pipeline far under-saturated: the 512M-element core shape took
# 7.4ms (fp16) vs the 1.5ms the same math body reaches with the swept tile
# ladder below (copy floor 0.68ms; native 3.46ms).  The body evaluates the
# factored identity in fp32 (see acosh_flat_kernel); the ablation ladder shows
# sqrt is free in both widths while tl.log is the dominant ALU cost (fp16
# ~1.2ns/elem, fp32 ~3.6ns/elem), so the ladder trades tile size per dtype:
# fp32 peaks at BLOCK=4096/num_warps=4 on every measured bucket (512M: 2853
# vs 3287us @65536/2; 16.7M: 94.2 vs 118.1us), while 16-bit prefers wide
# tiles with num_warps=2 at the big buckets (512M: 1538us @131072/2 vs 1564
# @65536/2) and num_warps=4 at the small ones.


@libentry()
@triton.jit(do_not_specialize=["N_total"])
def acosh_flat_kernel(
    X,
    Y,
    G,
    N_total,
    BLOCK: tl.constexpr,
    BACKWARD: tl.constexpr,
    EXACT: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pids = tl.num_programs(0)
    arange = tl.arange(0, BLOCK)
    if EXACT:
        num_blocks = N_total // BLOCK
    else:
        num_blocks = (N_total + BLOCK - 1) // BLOCK
    for block_id in tl.range(pid, num_blocks, num_pids):
        off = block_id * BLOCK + arange
        if EXACT:
            mask = None
        else:
            mask = off < N_total
        if BACKWARD:
            if EXACT:
                g = tl.load(G + off)
                x = tl.load(X + off)
            else:
                g = tl.load(G + off, mask=mask, other=0.0)
                x = tl.load(X + off, mask=mask, other=0.0)
            value = x.to(tl.float32)
            product = (value * value).to(x.dtype)
            radicand = (product.to(value.dtype) - 1.0).to(x.dtype)
            inverse_sqrt = tl.rsqrt(radicand.to(value.dtype)).to(x.dtype)
            grad = g.to(tl.float32)
            out = grad * inverse_sqrt.to(grad.dtype)
            if EXACT:
                tl.store(Y + off, out.to(Y.dtype.element_ty))
            else:
                tl.store(Y + off, out.to(Y.dtype.element_ty), mask=mask)
        else:
            x = tl.load(X + off, mask=mask, other=1.0).to(tl.float32)
            # Factored identity keeps the kernel finite at the dtype max, where the
            # naive log(x + sqrt(x*x - 1)) overflows through x*x; the select restores
            # ATen's NaN contract outside the [1, inf) domain.
            inverse_sq = 1.0 / (x * x)
            sqrt_term = tl.sqrt(1.0 - inverse_sq)
            in_domain = tl.log(x) + tl.log(1.0 + sqrt_term)
            y = tl.where(x >= 1.0, in_domain, float("nan"))
            tl.store(Y + off, y.to(Y.dtype.element_ty), mask=mask)


@pointwise_dynamic(promotion_methods=[(0, "INT_TO_FLOAT")])
@triton.jit
def acosh_func(x):
    # acosh(x) = log(x + sqrt(x*x - 1)) = log(x) + log(1 + sqrt(1 - 1/x^2))
    # Domain: [1, inf), returns NaN for x < 1 (except x=1 returns 0).
    # The factored form has no overflow window inside the domain, while the
    # naive one returns inf for x near the dtype max (x*x saturates).
    # INT_TO_FLOAT promotes integer/bool inputs to an fp32 *output*, so the
    # result must stay fp32: casting back to x.dtype truncates acosh(2) to 1.
    x_f32 = x.to(tl.float32)
    inverse_sq = 1.0 / (x_f32 * x_f32)
    sqrt_term = tl.sqrt(1.0 - inverse_sq)
    in_domain = tl.log(x_f32) + tl.log(1.0 + sqrt_term)
    return tl.where(x_f32 >= 1.0, in_domain, float("nan"))


def _choose_block(N_total, dtype):
    # do_bench(median) sweep, kernel mode, vs torch.acosh on GCU400.  fp32 is
    # log-bound and peaks at BLOCK=4096/num_warps=4 on every bucket (512M:
    # 2853us, 16.7M: 94.2us, 0.5M: 7.1us, 65536: 4.2us).  16-bit is memory
    # bound up to ~16.7M and peaks at wide tiles: 65536/2 (16.7M: 57.9us) and
    # 131072/2 for the >2^28 bucket (512M: 1538 vs 1564us @65536); the small
    # buckets want num_warps=4 (65536 elems: 4.2us @4096/4 vs 4.7 @8192/2;
    # 0.5M: 6.0us @8192/4 vs 6.5 @8192/2).
    if dtype == torch.float32:
        if N_total <= 4096:
            return triton.next_power_of_2(N_total), 4
        return 4096, 4
    if N_total <= 4096:
        return triton.next_power_of_2(N_total), 4
    if N_total <= 65536:
        return 4096, 4
    if N_total <= 524288:
        return 8192, 4
    if N_total > (1 << 28):
        return 131072, 2
    return 65536, 2


def _launch_acosh_flat(inp, out, N_total, dtype):
    BLOCK, num_warps = _choose_block(N_total, dtype)
    grid_size = min(triton.cdiv(N_total, BLOCK), NUM_SIPS * 2)
    # The external llvm converter intermittently fails on cold compiles
    # (nondeterministic; observed as converterResult=-2 and a misresolved
    # converter helper script during a host-level userland flake window);
    # retrying the launch recompiles and succeeds.  3 attempts keep
    # deterministic breakage loud while riding out the flake (sinh.py /
    # atan2_.py precedent for the same toolchain family).
    for attempt in range(3):
        try:
            with torch_device_fn.device(inp.device):
                acosh_flat_kernel[(grid_size,)](
                    inp,
                    out,
                    inp,
                    N_total,
                    BLOCK=BLOCK,
                    BACKWARD=False,
                    EXACT=False,
                    num_warps=num_warps,
                )
            return
        except Exception as exc:
            if attempt == 2:
                raise
            logger.warning(
                "acosh flat kernel launch failed (attempt %d): %s", attempt + 1, exc
            )


def _choose_backward_launch(N_total, dtype):
    if N_total <= 4096:
        return triton.next_power_of_2(N_total), 4
    return 32768, 2


def _launch_acosh_backward_flat(grad_output, input, grad_input, N_total, dtype):
    BLOCK, num_warps = _choose_backward_launch(N_total, dtype)
    grid_size = min(triton.cdiv(N_total, BLOCK), NUM_SIPS * 2)
    for attempt in range(3):
        try:
            with torch_device_fn.device(input.device):
                acosh_flat_kernel[(grid_size,)](
                    input,
                    grad_input,
                    grad_output,
                    N_total,
                    BLOCK=BLOCK,
                    BACKWARD=True,
                    EXACT=(N_total % BLOCK == 0),
                    num_warps=num_warps,
                )
            return
        except Exception as exc:
            if attempt == 2:
                raise
            logger.warning(
                "acosh backward flat kernel launch failed (attempt %d): %s",
                attempt + 1,
                exc,
            )


def acosh_backward(grad_output, input):
    logger.debug("GEMS_ENFLAME_GCU400 ACOSH_BACKWARD")
    if grad_output.device != input.device:
        raise ValueError("acosh_backward: grad_output and input must be on one device")
    if grad_output.shape != input.shape:
        raise ValueError(
            "acosh_backward: grad_output and input must have the same shape"
        )
    if grad_output.dtype != input.dtype:
        raise ValueError(
            "acosh_backward: grad_output and input must have the same dtype"
        )
    inp = input if input.is_contiguous() else input.contiguous()
    grad = grad_output if grad_output.is_contiguous() else grad_output.contiguous()
    if inp.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        return _acosh_backward_generic(grad, inp)
    grad_input = torch.empty_like(inp, memory_format=torch.contiguous_format)
    N_total = inp.numel()
    if N_total == 0:
        return grad_input
    _launch_acosh_backward_flat(grad, inp, grad_input, N_total, inp.dtype)
    return grad_input


acosh_backward_ = acosh_backward


def _acosh_compute(A):
    if A.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        return acosh_func(A)
    inp = A if A.is_contiguous() else A.contiguous()
    out = torch.empty_like(inp)
    N_total = inp.numel()
    if N_total == 0:
        return out
    _launch_acosh_flat(inp, out, N_total, inp.dtype)
    return out


class AcoshFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input):
        input = input.contiguous()
        ctx.save_for_backward(input)
        return _acosh_compute(input)

    @staticmethod
    def backward(ctx, grad_output):
        (input,) = ctx.saved_tensors
        if not ctx.needs_input_grad[0]:
            return None
        return acosh_backward(grad_output, input)


def acosh(A):
    logger.debug("GEMS_ENFLAME_GCU400 ACOSH")
    if torch.is_grad_enabled() and A.requires_grad and not A.is_complex():
        return AcoshFunction.apply(A)
    return _acosh_compute(A)


def _check_acosh_inplace(A):
    if torch.is_grad_enabled() and A.requires_grad:
        if A.is_leaf:
            raise RuntimeError(
                "a leaf Variable that requires grad is being used in an in-place operation."
            )
        if A._base is not None and A._base.is_leaf and A._base.requires_grad:
            raise RuntimeError(
                "a view of a leaf Variable that requires grad is being used in an in-place operation."
            )
    if any(size > 1 and stride == 0 for size, stride in zip(A.shape, A.stride())):
        raise RuntimeError(
            "unsupported operation: more than one element of the written-to tensor "
            "refers to a single memory location. Please clone() the tensor before "
            "performing the operation."
        )
    if not A.dtype.is_floating_point:
        raise RuntimeError(
            "result type Float can't be cast to the desired output type " f"{A.dtype}"
        )


def _acosh_inplace_write(A):
    if A.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        acosh_func(A, out0=A)
        return A
    if not A.is_contiguous():
        A.copy_(_acosh_compute(A))
        return A
    N_total = A.numel()
    if N_total == 0:
        return A
    _launch_acosh_flat(A, A, N_total, A.dtype)
    return A


class AcoshInplaceFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input):
        ctx.mark_dirty(input)
        saved_input = input.clone()
        result = _acosh_inplace_write(input)
        ctx.save_for_backward(saved_input)
        return result

    @staticmethod
    def backward(ctx, grad_output):
        (input,) = ctx.saved_tensors
        if not ctx.needs_input_grad[0]:
            return None
        return acosh_backward(grad_output, input)


def acosh_(A):
    logger.debug("GEMS_ENFLAME_GCU400 ACOSH_")
    _check_acosh_inplace(A)
    if torch.is_grad_enabled() and A.requires_grad:
        return AcoshInplaceFunction.apply(A)
    _acosh_inplace_write(A)
    torch.autograd.graph.increment_version(A)
    return A
