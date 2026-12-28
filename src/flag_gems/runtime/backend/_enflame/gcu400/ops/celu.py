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
from torch.autograd.graph import increment_version

from flag_gems.ops.celu import check_inplace
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

from .celu_backward import _make_celu_gradient

logger = logging.getLogger(__name__)

NUM_SIPS = 24
GRID_CAP = NUM_SIPS * 2
SMALL_MAX = 65536
MID_MAX = 1 << 25


@libentry()
@triton.jit(do_not_specialize=["N_total", "alpha"])
def celu_kernel(x_ptr, out_ptr, N_total, alpha, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_pids = tl.num_programs(0)
    arange = tl.arange(0, BLOCK)
    num_blocks = (N_total + BLOCK - 1) // BLOCK
    for block_id in tl.range(pid, num_blocks, num_pids):
        off = block_id * BLOCK + arange
        mask = off < N_total
        x = tl.load(x_ptr + off, mask=mask).to(tl.float32)
        out = tl.where(x > 0.0, x, alpha * (tl.exp(x / alpha) - 1.0))
        tl.store(out_ptr + off, out, mask=mask)


@libentry()
@triton.jit(do_not_specialize=["N_total"])
def celu_kernel_alpha1(x_ptr, out_ptr, N_total, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_pids = tl.num_programs(0)
    arange = tl.arange(0, BLOCK)
    num_blocks = (N_total + BLOCK - 1) // BLOCK
    for block_id in tl.range(pid, num_blocks, num_pids):
        off = block_id * BLOCK + arange
        mask = off < N_total
        x = tl.load(x_ptr + off, mask=mask).to(tl.float32)
        out = tl.where(x > 0.0, x, tl.exp(x) - 1.0)
        tl.store(out_ptr + off, out, mask=mask)


@libentry()
@triton.jit(do_not_specialize=["N_total"])
def celu_kernel_alpha1_nomask(x_ptr, out_ptr, N_total, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_pids = tl.num_programs(0)
    arange = tl.arange(0, BLOCK)
    num_blocks = N_total // BLOCK
    for block_id in tl.range(pid, num_blocks, num_pids):
        off = block_id * BLOCK + arange
        x = tl.load(x_ptr + off).to(tl.float32)
        out = tl.where(x > 0.0, x, tl.exp(x) - 1.0)
        tl.store(out_ptr + off, out)


def _launch_celu_alpha1(inp, out, N_total):
    if N_total <= SMALL_MAX:
        BLOCK = max(256, triton.next_power_of_2((N_total + 3) // 4))
        grid_size = triton.cdiv(N_total, BLOCK)
        kernel = celu_kernel_alpha1
        if N_total % BLOCK == 0:
            kernel = celu_kernel_alpha1_nomask
        with torch_device_fn.device(inp.device):
            kernel[(min(grid_size, GRID_CAP),)](
                inp, out, N_total, BLOCK=BLOCK, num_warps=2
            )
        return
    is_fp32 = inp.dtype == torch.float32
    if N_total <= MID_MAX:
        BLOCK = 32768 if is_fp32 else 65536
        num_warps = 4
    else:
        BLOCK = 131072
        num_warps = 4
    grid_size = min(triton.cdiv(N_total, BLOCK), GRID_CAP)
    kernel = celu_kernel_alpha1
    if N_total % BLOCK == 0:
        kernel = celu_kernel_alpha1_nomask
    with torch_device_fn.device(inp.device):
        kernel[(grid_size,)](inp, out, N_total, BLOCK=BLOCK, num_warps=num_warps)


def _launch_celu(inp, out, N_total, alpha):
    if N_total == 0:
        return
    if alpha == 1.0:
        _launch_celu_alpha1(inp, out, N_total)
        return
    if N_total <= 65536:
        BLOCK = triton.next_power_of_2(N_total)
        if BLOCK < 1024:
            BLOCK = 1024
    else:
        BLOCK = 65536
    NUM_BLOCKS = triton.cdiv(N_total, BLOCK)
    grid_size = min(NUM_BLOCKS, NUM_SIPS * 2)
    with torch_device_fn.device(inp.device):
        celu_kernel[(grid_size,)](inp, out, N_total, alpha, BLOCK=BLOCK, num_warps=2)


class _CeluAutograd(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, alpha, inplace):
        ctx.gradient_factory = _make_celu_gradient(
            x.shape, x.dtype, x.device, x.numel(), alpha, inplace
        )
        if inplace:
            _launch_celu(x, x, x.numel(), alpha)
            ctx.save_for_backward(x)
            ctx.mark_dirty(x)
            return x
        source = x if x.is_contiguous() else x.contiguous()
        result = torch.empty_like(source)
        _launch_celu(source, result, source.numel(), alpha)
        ctx.save_for_backward(x)
        return result

    @staticmethod
    def backward(ctx, grad):
        if torch.is_grad_enabled():
            with torch.no_grad():
                return ctx.gradient_factory(ctx.saved_tensors[0], grad), None, None
        return ctx.gradient_factory(ctx.saved_tensors[0], grad), None, None


def celu(A, alpha=1.0):
    logger.debug("GEMS_ENFLAME_GCU400 CELU")
    if torch.is_grad_enabled() and A.requires_grad:
        return _CeluAutograd.apply(A, alpha, False)
    inp = A.contiguous()
    out = torch.empty_like(inp)
    _launch_celu(inp, out, inp.numel(), alpha)
    return out


def celu_(A, alpha=1.0):
    logger.debug("GEMS_ENFLAME_GCU400 CELU_")
    if not A.is_contiguous():
        from flag_gems.ops.celu import celu_ as _generic_celu_

        return _generic_celu_(A, alpha)
    check_inplace(A)
    if torch.is_grad_enabled() and A.requires_grad:
        return _CeluAutograd.apply(A, alpha, True)
    _launch_celu(A, A, A.numel(), alpha)
    increment_version(A)
    return A
