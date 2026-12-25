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
from torch.autograd.function import once_differentiable

from flag_gems.ops.tan import tan_backward_func
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry, tl_extra_shim

_tan = tl_extra_shim.tan

logger = logging.getLogger(__name__)

NUM_SIPS = 48
INT32_MAX = torch.iinfo(torch.int32).max


@libentry()
@triton.jit(do_not_specialize=["N"])
def tan_kernel(
    x_ptr,
    grad_ptr,
    out_ptr,
    N,
    BLOCK: tl.constexpr,
    BACKWARD: tl.constexpr,
    SINGLE_TILE: tl.constexpr,
    EVEN: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pids = tl.num_programs(0)
    arange = tl.arange(0, BLOCK)
    if BACKWARD:
        if SINGLE_TILE:
            off = pid * BLOCK + arange
            if EVEN:
                out = tl.load(x_ptr + off)
                grad = tl.load(grad_ptr + off)
            else:
                mask = off < N
                out = tl.load(x_ptr + off, mask=mask)
                grad = tl.load(grad_ptr + off, mask=mask)
            o2 = out * out
            if o2.dtype != tl.float64:
                o2 = o2.to(tl.float32).to(out.dtype)
            o2 = tl.abs(o2)
            one = tl.full(o2.shape, 1.0, o2.dtype)
            res = grad * (o2 + one)
            if EVEN:
                tl.store(out_ptr + off, res)
            else:
                tl.store(out_ptr + off, res, mask=mask)
        else:
            num_blocks = (N + BLOCK - 1) // BLOCK
            for block_id in tl.range(pid, num_blocks, num_pids):
                off = block_id * BLOCK + arange
                if EVEN:
                    out = tl.load(x_ptr + off)
                    grad = tl.load(grad_ptr + off)
                else:
                    mask = off < N
                    out = tl.load(x_ptr + off, mask=mask)
                    grad = tl.load(grad_ptr + off, mask=mask)
                o2 = out * out
                if o2.dtype != tl.float64:
                    o2 = o2.to(tl.float32).to(out.dtype)
                o2 = tl.abs(o2)
                one = tl.full(o2.shape, 1.0, o2.dtype)
                res = grad * (o2 + one)
                if EVEN:
                    tl.store(out_ptr + off, res)
                else:
                    tl.store(out_ptr + off, res, mask=mask)
    else:
        num_blocks = (N + BLOCK - 1) // BLOCK
        for block_id in tl.range(pid, num_blocks, num_pids):
            off = block_id * BLOCK + arange
            mask = off < N
            x = tl.load(x_ptr + off, mask=mask).to(tl.float32)
            y = _tan(x)
            tl.store(out_ptr + off, y, mask=mask)


def _choose_block(N):
    # GCU400 measured sweet spots (2026-11-16, 512Mi/16.7M/4K x fp32/fp16/bf16):
    # - N <= 4096: BLOCK=1024 spreads work over multiple SIPs (grid=cdiv) and beats
    #   a single-CTA next_pow2(N) tile by 5-12% on the (64, 64) core shape.
    # - large N: 8192/nw4 beats 65536 (old fp32 pick) by 26% and 16384 by 31%+;
    #   the extern __ef_tanf ALU stream saturates and DMA cannot overlap with it,
    #   so wider tiles only reduce in-flight parallelism.
    if N <= 4096:
        return 1024
    return 8192


def _launch(inp, out):
    N = inp.numel()
    if N == 0:
        return out
    BLOCK = _choose_block(N)
    grid_size = min(triton.cdiv(N, BLOCK), NUM_SIPS * 2)
    with torch_device_fn.device(inp.device):
        tan_kernel[(grid_size,)](
            inp,
            inp,
            out,
            N,
            BLOCK=BLOCK,
            BACKWARD=False,
            SINGLE_TILE=False,
            EVEN=False,
            num_warps=4,
        )


def _choose_block_backward(N, itemsize):
    if N <= 8192:
        return max(256, triton.next_power_of_2(N))
    if N <= 65536:
        return 8192
    if itemsize >= 4:
        return 32768
    if N <= (1 << 25):
        return 32768
    return 65536


def _launch_backward(out, grad, grad_input):
    N = out.numel()
    if N == 0:
        return grad_input
    BLOCK = _choose_block_backward(N, out.element_size())
    num_blocks = triton.cdiv(N, BLOCK)
    grid_size = min(num_blocks, NUM_SIPS * 2)
    single_tile = num_blocks == 1
    if single_tile:
        nw = 4
    else:
        nw = 1 if N > (1 << 25) else 2
    with torch_device_fn.device(out.device):
        tan_kernel[(grid_size,)](
            out,
            grad,
            grad_input,
            N,
            BLOCK=BLOCK,
            BACKWARD=True,
            SINGLE_TILE=single_tile,
            EVEN=(N % BLOCK) == 0,
            num_warps=nw,
        )
    return grad_input


def _tan_backward(out, grad_output):
    if (
        out.dtype != grad_output.dtype
        or out.device != grad_output.device
        or out.shape != grad_output.shape
        or out.dtype not in (torch.float16, torch.bfloat16, torch.float32)
    ):
        return tan_backward_func(out, grad_output)
    out_c = out if out.is_contiguous() else out.contiguous()
    grad_c = grad_output if grad_output.is_contiguous() else grad_output.contiguous()
    N = out_c.numel()
    block = _choose_block_backward(N, out_c.element_size())
    if N and triton.cdiv(N, block) * block > INT32_MAX:
        return tan_backward_func(out, grad_output)
    grad_input = torch.empty_like(out_c)
    return _launch_backward(out_c, grad_c, grad_input)


def _tan_forward(A):
    inp = A if A.is_contiguous() else A.contiguous()
    out = torch.empty_like(inp)
    _launch(inp, out)
    return out


class _Tan(torch.autograd.Function):
    @staticmethod
    def forward(ctx, A):
        out = _tan_forward(A)
        ctx.save_for_backward(out)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        (out,) = ctx.saved_tensors
        grad_A = None
        if ctx.needs_input_grad[0]:
            grad_A = _tan_backward(out, grad_output)
        return (grad_A,)


def tan(A):
    logger.debug("GEMS_ENFLAME_GCU400 TAN")
    if torch.is_grad_enabled() and A.requires_grad:
        return _Tan.apply(A)
    return _tan_forward(A)


def tan_(A):
    logger.debug("GEMS_ENFLAME_GCU400 TAN_")
    if not A.is_contiguous():
        A.copy_(_tan_forward(A))
        return A
    _launch(A, A)
    return A
