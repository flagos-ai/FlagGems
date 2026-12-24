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

_MAX_GRID_X = 65535
_BLOCK_SIZE = 1024
_SMALL_BLOCK_SIZE = 256
_SMALL_INPUT = 8192
_NUM_WARPS = 4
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
):
    pid = tl.program_id(axis=0)
    num_progs = tl.num_programs(axis=0)
    num_blocks = tl.cdiv(n_elements, BLOCK_SIZE)
    for block_id in tl.range(pid, num_blocks, num_progs):
        offsets = block_id * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements
        grad = tl.load(grad_ptr + offsets, mask=mask, other=0.0)
        x = tl.load(x_ptr + offsets, mask=mask, other=1.0)
        value = x if x.dtype == tl.float64 else x.to(tl.float32)
        grad_value = grad if grad.dtype == tl.float64 else grad.to(tl.float32)
        grad_input = tl.math.div_rn(grad_value, value)
        tl.store(out_ptr + offsets, grad_input.to(out_ptr.dtype.element_ty), mask=mask)


def log_backward(grad_output, x, *, _ctx=None):
    logger.debug("GEMS_ENFLAME_GCU400 LOG_BACKWARD")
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
    if n_elements <= _SMALL_INPUT:
        block_size = _SMALL_BLOCK_SIZE
        num_warps = _SMALL_NUM_WARPS
    else:
        block_size = _BLOCK_SIZE
        num_warps = _NUM_WARPS
    grid = (min(triton.cdiv(n_elements, block_size), _MAX_GRID_X),)
    with torch_device_fn.device(x_contig.device):
        log_backward_kernel[grid](
            grad_contig,
            x_contig,
            out,
            n_elements,
            BLOCK_SIZE=block_size,
            num_warps=num_warps,
        )
    return out


class _LogFunction(torch.autograd.Function):
    """Autograd bridge so ``flag_gems.log`` backpropagates through the Triton kernel."""

    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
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
