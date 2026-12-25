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
from flag_gems.utils import libentry, pointwise_dynamic

logger = logging.getLogger(__name__)

NUM_SIPS = 24

# Flat addressing stays inside the signed 32-bit element-offset domain only
# below this element count.
_MAX_FLAT_NUMEL = 2**31 - 1

_FAST_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


@libentry()
@triton.jit(do_not_specialize=["N"])
def logaddexp_kernel(X, Y, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_pids = tl.num_programs(0)
    num_blocks = (N + BLOCK - 1) // BLOCK
    for block_id in tl.range(pid, num_blocks, num_pids):
        off = block_id * BLOCK + tl.arange(0, BLOCK)
        mask = off < N
        x = tl.load(X + off, mask=mask).to(tl.float32)
        y = tl.load(Y + off, mask=mask).to(tl.float32)
        m = tl.maximum(x, y)
        delta = x - y
        out = m + tl.log(1.0 + tl.exp(-tl.abs(delta)))
        tl.store(Out + off, out, mask=mask)


@triton.jit(do_not_specialize=["N"])
def _logaddexp_backward_kernel(
    Grad,
    X,
    Y,
    GradX,
    GradY,
    N,
    NEED_X: tl.constexpr,
    NEED_Y: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pids = tl.num_programs(0)
    num_blocks = (N + BLOCK - 1) // BLOCK
    for block_id in tl.range(pid, num_blocks, num_pids):
        off = block_id * BLOCK + tl.arange(0, BLOCK)
        mask = off < N
        grad = tl.load(Grad + off, mask=mask, other=0.0).to(tl.float32)
        x = tl.load(X + off, mask=mask, other=0.0).to(tl.float32)
        y = tl.load(Y + off, mask=mask, other=0.0).to(tl.float32)
        delta = x - y
        if NEED_X:
            grad_x = grad / (1.0 + tl.exp(-delta))
            tl.store(GradX + off, grad_x.to(GradX.dtype.element_ty), mask=mask)
        if NEED_Y:
            grad_y = grad / (1.0 + tl.exp(delta))
            tl.store(GradY + off, grad_y.to(GradY.dtype.element_ty), mask=mask)


@pointwise_dynamic(is_tensor=[True, True], promotion_methods=[(0, 1, "DEFAULT")])
@triton.jit
def logaddexp_func(x, y):
    x_f32 = x.to(tl.float32)
    y_f32 = y.to(tl.float32)
    m = tl.maximum(x_f32, y_f32)
    delta = x_f32 - y_f32
    return m + tl.log(1.0 + tl.exp(-tl.abs(delta)))


@pointwise_dynamic(
    is_tensor=[True, True, True],
    num_outputs=2,
    promotion_methods=[
        (0, 1, 2, "DEFAULT"),
        (0, 1, 2, "DEFAULT"),
    ],
)
@triton.jit
def logaddexp_backward_func(grad_output, x, y):
    grad = grad_output.to(tl.float32)
    delta = x.to(tl.float32) - y.to(tl.float32)
    grad_x = grad / (1.0 + tl.exp(-delta))
    grad_y = grad / (1.0 + tl.exp(delta))
    return grad_x, grad_y


@pointwise_dynamic(
    is_tensor=[True, True, True],
    num_outputs=2,
    promotion_methods=[
        (0, 1, 2, "DEFAULT"),
        (0, 1, 2, "DEFAULT"),
    ],
)
@triton.jit
def logaddexp_backward_broadcast_func(grad_output, x, y):
    # Native's generated backward rounds each intermediate to the opmath dtype.
    if x.dtype == y.dtype:
        calc_dtype = x.dtype
    else:
        calc_dtype = tl.float32
    grad = grad_output.to(tl.float32)
    x_f32 = x.to(tl.float32)
    y_f32 = y.to(tl.float32)
    delta_x = (y_f32 - x_f32).to(calc_dtype).to(tl.float32)
    exp_x = tl.exp(delta_x).to(calc_dtype).to(tl.float32)
    denom_x = (1.0 + exp_x).to(calc_dtype).to(tl.float32)
    grad_x = grad / denom_x
    delta_y = (x_f32 - y_f32).to(calc_dtype).to(tl.float32)
    exp_y = tl.exp(delta_y).to(calc_dtype).to(tl.float32)
    denom_y = (1.0 + exp_y).to(calc_dtype).to(tl.float32)
    grad_y = grad / denom_y
    return grad_x, grad_y


def _choose_block(N, is_fp32):
    if N <= 1024:
        return 1024
    if N <= 32768:
        return triton.next_power_of_2(N)
    if is_fp32:
        return 65536
    return 16384


def _launch(x, y, out):
    N = x.numel()
    is_fp32 = x.dtype == torch.float32
    BLOCK = _choose_block(N, is_fp32)
    grid_size = min(triton.cdiv(N, BLOCK), NUM_SIPS * 2)
    with torch_device_fn.device(x.device):
        logaddexp_kernel[(grid_size,)](
            x,
            y,
            out,
            N,
            BLOCK=BLOCK,
            num_warps=2,
        )


def _forward_fast_path_eligible(x, y, out=None):
    if not (torch.is_tensor(x) and torch.is_tensor(y)):
        return False
    if x.dtype not in _FAST_DTYPES or y.dtype != x.dtype:
        return False
    if x.shape != y.shape or not (x.is_contiguous() and y.is_contiguous()):
        return False
    if x.device != y.device:
        return False
    if x.numel() == 0 or x.numel() > _MAX_FLAT_NUMEL:
        return False
    if out is not None:
        if not torch.is_tensor(out):
            return False
        if out.dtype != x.dtype or out.shape != x.shape or not out.is_contiguous():
            return False
        if out.device != x.device:
            return False
    return True


def _logaddexp_forward(self, other):
    if _forward_fast_path_eligible(self, other):
        out = torch.empty_like(self)
        _launch(self, other, out)
        return out
    return logaddexp_func(self, other)


_BACKWARD_BLOCK = 4096
_BACKWARD_WARPS = 4


def _can_use_backward_fast_path(grad_output, x, y):
    return (
        x.shape == y.shape == grad_output.shape
        and x.dtype == y.dtype == grad_output.dtype
        and x.dtype in _FAST_DTYPES
        and x.device == y.device == grad_output.device
        and x.is_contiguous()
        and y.is_contiguous()
        and grad_output.is_contiguous()
        and x.numel() <= _MAX_FLAT_NUMEL
    )


def _launch_backward_fast_path(grad_output, x, y, need_x, need_y):
    grad_x = torch.empty_like(x) if need_x else None
    grad_y = torch.empty_like(y) if need_y else None
    n_elements = x.numel()
    if n_elements == 0:
        return grad_x, grad_y
    grid_size = min(triton.cdiv(n_elements, _BACKWARD_BLOCK), NUM_SIPS * 2)
    with torch_device_fn.device(x.device):
        _logaddexp_backward_kernel[(grid_size,)](
            grad_output,
            x,
            y,
            grad_x if need_x else grad_output,
            grad_y if need_y else grad_output,
            n_elements,
            NEED_X=need_x,
            NEED_Y=need_y,
            BLOCK=_BACKWARD_BLOCK,
            num_warps=_BACKWARD_WARPS,
        )
    return grad_x, grad_y


def _logaddexp_backward_values(grad_output, x, y):
    if _can_use_backward_fast_path(grad_output, x, y):
        return _launch_backward_fast_path(grad_output, x, y, True, True)
    out_shape = tuple(torch.broadcast_shapes(grad_output.shape, x.shape, y.shape))
    if tuple(x.shape) != out_shape or tuple(y.shape) != out_shape:
        return logaddexp_backward_broadcast_func(grad_output, x, y)
    return logaddexp_backward_func(grad_output, x, y)


def _reduce_to_shape(grad, shape):
    shape = tuple(shape)
    if tuple(grad.shape) == shape:
        return grad
    if grad.numel() == 0:
        return torch.zeros(shape, dtype=grad.dtype, device=grad.device)
    from flag_gems.ops.sum_to_size import sum_to_size

    return sum_to_size(grad, shape)


class LogaddexpFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, y):
        ctx.save_for_backward(x, y)
        return _logaddexp_forward(x, y)

    @staticmethod
    def backward(ctx, grad_output):
        logger.debug("GEMS_ENFLAME_GCU400 LOGADDEXP_BACKWARD")
        x, y = ctx.saved_tensors
        need_x, need_y = ctx.needs_input_grad
        if not (need_x or need_y):
            return None, None
        if _can_use_backward_fast_path(grad_output, x, y):
            grad_x, grad_y = _launch_backward_fast_path(
                grad_output, x, y, need_x, need_y
            )
        else:
            grad_x, grad_y = _logaddexp_backward_values(grad_output, x, y)
        if need_x:
            grad_x = _reduce_to_shape(grad_x, x.shape).to(x.dtype)
        else:
            grad_x = None
        if need_y:
            grad_y = _reduce_to_shape(grad_y, y.shape).to(y.dtype)
        else:
            grad_y = None
        return grad_x, grad_y


def logaddexp(self, other):
    logger.debug("GEMS_ENFLAME_GCU400 LOGADDEXP")
    if self.is_complex() or other.is_complex():
        raise NotImplementedError("FlagGems logaddexp does not support complex inputs")
    if torch.is_grad_enabled() and (
        (self.is_floating_point() and self.requires_grad)
        or (other.is_floating_point() and other.requires_grad)
    ):
        return LogaddexpFunction.apply(self, other)
    return _logaddexp_forward(self, other)


def logaddexp_out(self, other, out):
    logger.debug("GEMS_ENFLAME_GCU400 LOGADDEXP_OUT")
    if _forward_fast_path_eligible(self, other, out):
        _launch(self, other, out)
        return out
    logaddexp_func(self, other, out0=out)
    return out


def logaddexp_backward(grad_output, x, y):
    if grad_output.is_complex() or x.is_complex() or y.is_complex():
        raise NotImplementedError(
            "FlagGems logaddexp backward does not support complex inputs"
        )
    logger.debug("GEMS_ENFLAME_GCU400 LOGADDEXP_BACKWARD")
    grad_x, grad_y = _logaddexp_backward_values(grad_output, x, y)
    return (
        _reduce_to_shape(grad_x, x.shape).to(x.dtype),
        _reduce_to_shape(grad_y, y.shape).to(y.dtype),
    )
