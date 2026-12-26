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

from ..utils.pointwise_dynamic import pointwise_dynamic

logger = logging.getLogger(__name__)

_GRID_SIZE = 48
_BLOCK_SIZE = 32768
_SMALL_BLOCK_SIZE = 256
_SMALL_INPUT = 8192
_NUM_WARPS = 2
_SMALL_NUM_WARPS = 1


@pointwise_dynamic(promotion_methods=[(0, "COMPLEX_TO_FLOAT")])
@triton.jit
def log_func(x):
    return tl.log(x.to(tl.float32))


@triton.jit(do_not_specialize=["n_elements"])
def log_backward_kernel(
    grad_ptr,
    x_ptr,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
    EVEN_N: tl.constexpr,
    IS_FP64: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    num_progs = tl.num_programs(axis=0)
    num_blocks = tl.cdiv(n_elements, BLOCK_SIZE)
    for block_id in tl.range(pid, num_blocks, num_progs):
        offsets = block_id * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        if EVEN_N:
            grad = tl.load(grad_ptr + offsets)
            x = tl.load(x_ptr + offsets)
        else:
            mask = offsets < n_elements
            grad = tl.load(grad_ptr + offsets, mask=mask, other=0.0)
            x = tl.load(x_ptr + offsets, mask=mask, other=1.0)
        if IS_FP64:
            grad_input = tl.math.div_rn(grad, x)
        else:
            grad_input = tl.math.div_rn(grad.to(tl.float32), x.to(tl.float32))
        if EVEN_N:
            tl.store(out_ptr + offsets, grad_input.to(out_ptr.dtype.element_ty))
        else:
            tl.store(
                out_ptr + offsets, grad_input.to(out_ptr.dtype.element_ty), mask=mask
            )


def log_backward(grad_output, x, *, _ctx=None):
    logger.debug("GEMS_ENFLAME_GCU400 LOG_BACKWARD")
    if (
        _ctx is not None
        and _ctx.direct_launch is not None
        and grad_output.is_contiguous()
        and x.is_contiguous()
        and grad_output.shape == x.shape
        and grad_output.dtype == x.dtype
        and grad_output.data_ptr() % 16 == 0
        and x.data_ptr() % 16 == 0
        and x.numel() == _ctx.direct_n
    ):
        result = torch.empty_like(x)
        args = (
            grad_output,
            x,
            result,
            _ctx.direct_n,
            _ctx.direct_block,
            _ctx.direct_even,
            _ctx.direct_is_fp64,
        )
        if torch_device_fn.current_device() == _ctx.direct_device:
            _ctx.direct_launch(*args)
        else:
            with torch_device_fn.device(x.device):
                _ctx.direct_launch(*args)
        return result
    if x.numel() == 0:
        return torch.empty_like(x)
    if grad_output.shape != x.shape:
        shape = torch.broadcast_shapes(grad_output.shape, x.shape)
        grad_output = grad_output.broadcast_to(shape)
        x = x.broadcast_to(shape)
    grad_contig = (
        grad_output if grad_output.is_contiguous() else grad_output.contiguous()
    )
    x_contig = x if x.is_contiguous() else x.contiguous()
    if grad_contig.dtype != x_contig.dtype:
        grad_contig = grad_contig.to(x_contig.dtype)
    out = torch.empty_like(x_contig)
    n_elements = out.numel()
    item_size = x_contig.element_size()
    if n_elements <= _SMALL_INPUT:
        block_size = _SMALL_BLOCK_SIZE
        num_warps = _SMALL_NUM_WARPS
    elif n_elements <= (1 << 20):
        block_size = 4096 if item_size == 4 else 8192
        num_warps = 2
    elif n_elements <= (1 << 21):
        block_size = 16384 if item_size == 4 else 8192
        num_warps = 2
    elif item_size == 4:
        block_size = 32768
        num_warps = 4
    else:
        block_size = _BLOCK_SIZE
        num_warps = _NUM_WARPS
    grid = (min(triton.cdiv(n_elements, block_size), _GRID_SIZE),)
    with torch_device_fn.device(x_contig.device):
        log_backward_kernel[grid](
            grad_contig,
            x_contig,
            out,
            n_elements,
            BLOCK_SIZE=block_size,
            EVEN_N=(n_elements % block_size) == 0,
            IS_FP64=x_contig.dtype == torch.float64,
            num_warps=num_warps,
        )
    return out


class _LogFunction(torch.autograd.Function):
    """Autograd bridge so ``flag_gems.log`` backpropagates through the Triton kernel."""

    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        ctx.direct_launch = None
        if x.numel() and x.is_contiguous() and x.data_ptr() % 16 == 0:
            if x.numel() <= _SMALL_INPUT:
                block = _SMALL_BLOCK_SIZE
                warps = _SMALL_NUM_WARPS
            else:
                block = _BLOCK_SIZE
                warps = _NUM_WARPS
            even_n = x.numel() % block == 0
            is_fp64 = x.dtype == torch.float64
            grid = (min(triton.cdiv(x.numel(), block), _GRID_SIZE),)
            with torch_device_fn.device(x.device):
                kernel = log_backward_kernel.warmup(
                    x,
                    x,
                    x,
                    x.numel(),
                    BLOCK_SIZE=block,
                    EVEN_N=even_n,
                    IS_FP64=is_fp64,
                    num_warps=warps,
                    grid=grid,
                )
            ctx.direct_launch = kernel[(grid[0], 1, 1)]
            ctx.direct_n = x.numel()
            ctx.direct_block = block
            ctx.direct_even = even_n
            ctx.direct_is_fp64 = is_fp64
            ctx.direct_device = x.device.index
        return log_func(x)

    @staticmethod
    def backward(ctx, grad_output):
        (x,) = ctx.saved_tensors
        if not ctx.needs_input_grad[0]:
            return None
        return log_backward(grad_output, x, _ctx=ctx)


def log(A):
    logger.debug("GEMS_ENFLAME_GCU400 LOG")
    if (
        isinstance(A, torch.Tensor)
        and A.requires_grad
        and torch.is_grad_enabled()
        and not A.is_complex()
    ):
        return _LogFunction.apply(A)
    return log_func(A)
