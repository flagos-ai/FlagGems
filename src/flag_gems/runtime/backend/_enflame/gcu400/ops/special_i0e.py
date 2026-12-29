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

import flag_gems
from flag_gems.ops.special_i0e import _special_i0e_double_backward
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry
from flag_gems.utils.kernel_utils import strided_offset

logger = logging.getLogger(__name__)

NUM_SIPS = 24


@libentry()
@triton.jit(do_not_specialize=["N_total"])
def special_i0e_kernel(x_ptr, out_ptr, N_total, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_pids = tl.num_programs(0)
    arange = tl.arange(0, BLOCK)
    for block_id in tl.range(pid, (N_total + BLOCK - 1) // BLOCK, num_pids):
        off = block_id * BLOCK + arange
        mask = off < N_total
        x = tl.load(x_ptr + off, mask=mask).to(tl.float32)
        ax = tl.abs(x)

        t_small = ax / 3.75
        t2 = t_small * t_small
        p = 1.0 + t2 * (
            3.5156229
            + t2
            * (
                3.0899424
                + t2
                * (1.2067492 + t2 * (0.2659732 + t2 * (0.0360768 + t2 * 0.0045813)))
            )
        )
        small = p * tl.exp(-ax)

        t = 3.75 / ax
        q = 0.39894228 + t * (
            0.01328592
            + t
            * (
                0.00225319
                + t
                * (
                    -0.00157565
                    + t
                    * (
                        0.00916281
                        + t
                        * (
                            -0.02057706
                            + t * (0.02635537 + t * (-0.01647633 + t * 0.00392377))
                        )
                    )
                )
            )
        )
        large = q / tl.sqrt(ax)
        y = tl.where(ax > 3.75, large, small)
        tl.store(out_ptr + off, y, mask=mask)


def _run_special_i0e_kernel(x: torch.Tensor, out: torch.Tensor):
    if x.device.type != flag_gems.device or out.device.type != flag_gems.device:
        raise ValueError(f"Tensors must be {flag_gems.device} tensors")
    assert x.dtype in (
        torch.float16,
        torch.bfloat16,
        torch.float32,
        torch.float64,
    ), "Unsupported dtype"
    assert out.dtype == x.dtype, "Output dtype must match input dtype"

    x_c = x.contiguous()
    out_c = out.contiguous()
    N_total = out_c.numel()
    if N_total == 0:
        return out

    BLOCK = 8192
    grid_size = min((N_total + BLOCK - 1) // BLOCK, NUM_SIPS * 2)
    with torch_device_fn.device(x.device):
        special_i0e_kernel[(grid_size,)](x_c, out_c, N_total, BLOCK=BLOCK, num_warps=4)

    if out_c.data_ptr() != out.data_ptr():
        out.copy_(out_c)
    return out


_BWD_NUM_WARPS = 1
_BWD_BLOCK = 1024
_BWD_GRID = NUM_SIPS * 2


@triton.jit
def _special_i0e_backward_derivative(grad, x):
    xf = x.to(tl.float32)
    ax = tl.abs(xf)
    v = tl.rsqrt(ax)

    t_small = ax / 3.75
    t2 = t_small * t_small
    p_small = 1.0 + t2 * (
        3.5156229
        + t2
        * (
            3.0899424
            + t2 * (1.2067492 + t2 * (0.2659732 + t2 * (0.0360768 + t2 * 0.0045813)))
        )
    )
    small = p_small * tl.exp(-ax)

    t = 3.75 / ax
    q_large = 0.3989422804014327 + t * (
        0.01328592
        + t
        * (
            0.00225319
            + t
            * (
                -0.00157565
                + t
                * (
                    0.00916281
                    + t
                    * (
                        -0.02057706
                        + t * (0.02635537 + t * (-0.01647633 + t * 0.00392377))
                    )
                )
            )
        )
    )
    large = q_large * v
    i0e = tl.where(ax > 3.75, large, small)

    z = ax * 0.25 - 1.0
    p = -0.0077510885501093675
    p = p * z + 0.015981503558593128
    p = p * z - 0.0023144844861462963
    p = p * z - 0.0012737304389683303
    p = p * z - 0.03028052576970696
    p = p * z + 0.04672187221986636
    p = p * z - 0.03726202724060249
    p = p * z + 0.03795708373248614
    p = p * z - 0.042995892253954865
    p = p * z + 0.0352493571860574
    p = p * z - 0.018807060387149147
    p = p * z - 0.0018218735995076604
    p = p * z + 0.027731601232007415
    p = p * z - 0.06574323250762948
    p = p * z + 0.17875083950243528

    v2 = v * v
    q = -0.05752570418996489
    q = q * v2 - 0.04090716742397503
    q = q * v2 - 0.046751048484542895
    q = q * v2 - 0.14960335515053727
    q = q * v2 + 0.3989422804014327
    tail = v * q

    i1e = tl.where(ax <= 8.0, p, tail)
    i1e = tl.where(xf < 0, -i1e, i1e)

    sign_x = tl.where(xf > 0, 1.0, -1.0)
    derivative = i1e - sign_x * i0e
    return grad * tl.where(xf == 0.0, 0.0, derivative)


@libentry()
@triton.jit(do_not_specialize=["n"])
def _special_i0e_backward_kernel(
    grad_ptr,
    x_ptr,
    out_ptr,
    n,
    shape: tl.constexpr,
    grad_stride: tl.constexpr,
    x_stride: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    for start in tl.range(pid * BLOCK, n, num_progs * BLOCK):
        idx = start + tl.arange(0, BLOCK)
        mask = idx < n
        grad_offset = (
            idx if grad_stride is None else strided_offset(idx, shape, grad_stride)
        )
        grad = tl.load(grad_ptr + grad_offset, mask, other=0.0).to(tl.float32)
        x_offset = idx if x_stride is None else strided_offset(idx, shape, x_stride)
        x = tl.load(x_ptr + x_offset, mask, other=0.0).to(tl.float32)
        tl.store(out_ptr + idx, _special_i0e_backward_derivative(grad, x), mask)


def _special_i0e_backward(grad, x):
    out = torch.empty(grad.shape, device=grad.device, dtype=grad.dtype)
    n = grad.numel()
    if n:
        grid = (min(triton.cdiv(n, _BWD_BLOCK), _BWD_GRID),)
        with torch_device_fn.device(grad.device):
            _special_i0e_backward_kernel[grid](
                grad,
                x,
                out,
                n,
                tuple(grad.shape),
                None if grad.is_contiguous() else grad.stride(),
                None if x.is_contiguous() else x.stride(),
                _BWD_BLOCK,
                num_warps=_BWD_NUM_WARPS,
            )
    return out


class _SpecialI0EBackward(torch.autograd.Function):
    @staticmethod
    def forward(ctx, grad, x):
        ctx.save_for_backward(grad, x)
        return _special_i0e_backward(grad, x)

    @staticmethod
    def backward(ctx, gg):
        grad, x = ctx.saved_tensors
        gg = gg.resolve_neg()
        dg = _special_i0e_backward(gg, x) if ctx.needs_input_grad[0] else None
        dx = _special_i0e_double_backward(gg, grad, x)
        return dg, dx


class _SpecialI0EFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return _special_i0e_forward(x)

    @staticmethod
    def backward(ctx, grad):
        (x,) = ctx.saved_tensors
        grad = grad.resolve_neg()
        if torch.is_grad_enabled():
            return _SpecialI0EBackward.apply(grad, x)
        return _special_i0e_backward(grad, x)


def _special_i0e_forward(x):
    return _run_special_i0e_kernel(x, torch.empty_like(x))


def special_i0e(x: torch.Tensor):
    logger.debug("GEMS_ENFLAME_GCU400 SPECIAL_I0E")
    x = x.resolve_neg()
    if x.requires_grad and torch.is_grad_enabled():
        return _SpecialI0EFunction.apply(x)
    return _special_i0e_forward(x)


def special_i0e_out(x: torch.Tensor, out: torch.Tensor):
    logger.debug("GEMS_ENFLAME_GCU400 SPECIAL_I0E_OUT")
    if x.shape != out.shape:
        x = x.expand(out.shape)
    return _run_special_i0e_kernel(x, out)


special_i0e.attaches_autograd = True
