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

# Absolute import (angle.py precedent): reuse the atan2 op's branch-free
# minimax evaluation, since libdevice atan2 does not legalise on this backend.
from flag_gems.runtime.backend._enflame.gcu400.ops.arctan2 import _atan2_vec
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)

NUM_SIPS = 24

# Complex log2 launch geometry mirrors angle.py, which shares the same atan2
# polynomial and the same planar de-interleave of the complex input.
_COMPLEX_NUM_PROGRAMS = 48
_COMPLEX_MAX_BLOCK = 65536
_COMPLEX_MIN_BLOCK = 2048
_COMPLEX_WARPS = 4
_COMPLEX_SMALL_LIMIT = 16384


@libentry()
@triton.jit(do_not_specialize=["N"])
def log2_kernel(x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_pids = tl.num_programs(0)
    num_blocks = (N + BLOCK - 1) // BLOCK
    for block_id in tl.range(pid, num_blocks, num_pids):
        off = block_id * BLOCK + tl.arange(0, BLOCK)
        mask = off < N
        x = tl.load(x_ptr + off, mask=mask, other=1.0).to(tl.float32)
        y = tl.log(x) * 1.4426950408889634
        tl.store(out_ptr + off, y, mask=mask)


def _choose_block(N, is_fp32):
    if N <= 1024:
        return 1024
    if N <= 32768:
        return triton.next_power_of_2(N)
    if is_fp32:
        return 65536
    return 8192


def _launch(inp, out):
    N = inp.numel()
    is_fp32 = inp.dtype == torch.float32
    BLOCK = _choose_block(N, is_fp32)
    grid_size = min(triton.cdiv(N, BLOCK), NUM_SIPS * 2)
    with torch_device_fn.device(inp.device):
        log2_kernel[(grid_size,)](
            inp,
            out,
            N,
            BLOCK=BLOCK,
            num_warps=4,
        )
    return out


def _log2(A):
    inp = A if A.is_contiguous() else A.contiguous()
    out_dtype = inp.dtype if inp.is_floating_point() else torch.float32
    out = torch.empty(inp.shape, dtype=out_dtype, device=inp.device)
    return _launch(inp, out)


@libentry()
@triton.jit(do_not_specialize=["N"])
def _log2_complex_kernel(
    real_ptr,
    imag_ptr,
    out_real_ptr,
    out_imag_ptr,
    N,
    HALF: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """log2(z) = log2(|z|) + i * arg(z) / ln2 over planar real/imag tiles.

    The complex input is split into real/imag planes by the host (the same
    de-interleave angle() uses: reading the interleaved complex buffer directly
    makes the backend emit width-1 gathers).  Both components run in float32
    opmath: the complex accuracy gate is atol 1e-4, which the log2 and the
    atan2 minimax (2.3e-5) clear even for complex128 inputs whose float64
    components are downcast on load.
    """
    pid = tl.program_id(0)
    num_pids = tl.num_programs(0)
    num_blocks = (N + BLOCK - 1) // BLOCK
    for block_id in tl.range(pid, num_blocks, num_pids):
        offsets = block_id * BLOCK + tl.arange(0, BLOCK)
        mask = offsets < N
        real = tl.load(real_ptr + offsets, mask=mask, other=1.0).to(tl.float32)
        imag = tl.load(imag_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        modulus = tl.sqrt(real * real + imag * imag)
        out_real = tl.log(modulus) * 1.4426950408889634
        out_imag = _atan2_vec(real, imag, HALF) * 1.4426950408889634
        tl.store(
            out_real_ptr + offsets,
            out_real.to(out_real_ptr.dtype.element_ty),
            mask=mask,
        )
        tl.store(
            out_imag_ptr + offsets,
            out_imag.to(out_imag_ptr.dtype.element_ty),
            mask=mask,
        )


def _choose_complex_block(n_elements):
    if n_elements <= _COMPLEX_SMALL_LIMIT:
        return max(128, triton.next_power_of_2(max(n_elements, 1)))
    per_program = max(triton.cdiv(n_elements, _COMPLEX_NUM_PROGRAMS), 1)
    block = 1 << (per_program.bit_length() - 1)
    return min(max(block, _COMPLEX_MIN_BLOCK), _COMPLEX_MAX_BLOCK)


def _log2_complex(A):
    n_elements = A.numel()
    if n_elements == 0:
        return torch.empty(A.shape, dtype=A.dtype, device=A.device)
    # reshape(-1) yields a contiguous 1-D complex view; .real/.imag then
    # de-interleave the planes with a single contiguous copy each.
    flat = A.reshape(-1)
    real = flat.real.contiguous()
    imag = flat.imag.contiguous()
    # gcu400 has no fp64 arithmetic: complex128 components are float64, and a
    # pure f64 load/store in Triton fails to legalise (compiler_problems P04).
    # Native aten already substitutes Float for Double here, so mirror that:
    # compute value-level in fp32 and widen the result back to the input dtype.
    if real.dtype == torch.float64:
        real = real.to(torch.float32)
        imag = imag.to(torch.float32)
    out_real = torch.empty(real.shape, dtype=real.dtype, device=A.device)
    out_imag = torch.empty(imag.shape, dtype=imag.dtype, device=A.device)
    block = _choose_complex_block(n_elements)
    grid = min(triton.cdiv(n_elements, block), _COMPLEX_NUM_PROGRAMS)
    with torch_device_fn.device(A.device):
        _log2_complex_kernel[(grid,)](
            real,
            imag,
            out_real,
            out_imag,
            n_elements,
            HALF=real.dtype == torch.float16,
            BLOCK=block,
            num_warps=_COMPLEX_WARPS,
        )
    interleaved = torch.stack((out_real, out_imag), dim=-1)  # allow-torch-compute
    result = torch.view_as_complex(interleaved).reshape(A.shape)
    if result.dtype != A.dtype:
        result = result.to(A.dtype)
    return result


_LN2 = 0.6931471805599453
_BACKWARD_MAX_BLOCK = 8192
_FLOAT_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


@libentry()
@triton.jit(do_not_specialize=["N"])
def _log2_grad_kernel(grad_ptr, x_ptr, out_ptr, N, BLOCK: tl.constexpr):
    """d/dx log2(x) = grad / (x * ln2) in float32 opmath.

    Evaluating ``x * ln2`` in the operand dtype loses a full ulp for fp16
    inputs (the gcu400 forward vector unit rounds the product to fp16 before
    the divide), which overshoots the 1e-3 rtol of the accuracy test on ~2.5%
    of the elements.  A gcu400 probe over fp16/bf16/fp32 with the test
    tolerances shows the float32-opmath variant with zero violations for all
    three dtypes while the in-dtype variant fails fp16.
    """
    pid = tl.program_id(0)
    num_pids = tl.num_programs(0)
    num_blocks = (N + BLOCK - 1) // BLOCK
    for block_id in tl.range(pid, num_blocks, num_pids):
        off = block_id * BLOCK + tl.arange(0, BLOCK)
        mask = off < N
        grad = tl.load(grad_ptr + off, mask=mask).to(tl.float32)
        x = tl.load(x_ptr + off, mask=mask).to(tl.float32)
        tl.store(out_ptr + off, grad / (x * 0.6931471805599453), mask=mask)


def _log2_backward(grad, x):
    N = x.numel()
    out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    if N == 0:
        return out
    safe_grad = grad if grad.is_contiguous() else grad.contiguous()
    safe_x = x if x.is_contiguous() else x.contiguous()
    # This kernel only runs from the autograd engine thread, where the gcu400
    # Triton launcher charges per warp (one warp measured ~46us against ~117us
    # for four warps on the same 4K tile, probe 2026-11-24), so the backward
    # pins one warp and skips the device guard (another ~20-45us there).
    BLOCK = min(_choose_block(N, x.dtype == torch.float32), _BACKWARD_MAX_BLOCK)
    grid_size = min(triton.cdiv(N, BLOCK), NUM_SIPS * 2)
    _log2_grad_kernel[(grid_size,)](
        safe_grad,
        safe_x,
        out,
        N,
        BLOCK=BLOCK,
        num_warps=1,
    )
    return out


class _Log2Function(torch.autograd.Function):
    """Autograd bridge for the out-of-place ``log2``.

    ``flag_gems.log2`` is a plain Python kernel launcher, so a requiring-grad
    input currently returns a tensor without a graph.  The bridge restores it
    with the Gem backward kernel (no aten math op on the backward path).
    """

    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return _log2(x)

    @staticmethod
    def backward(ctx, grad):
        (x,) = ctx.saved_tensors
        return _log2_backward(grad, x)


def log2(A):
    logger.debug("GEMS_ENFLAME_GCU400 LOG2")
    if A.is_complex():
        return _log2_complex(A)
    if A.dtype in _FLOAT_DTYPES and torch.is_grad_enabled() and A.requires_grad:
        return _Log2Function.apply(A)
    return _log2(A)


def log2_(A):
    logger.debug("GEMS_ENFLAME_GCU400 LOG2_")
    if A.is_complex():
        A.copy_(_log2_complex(A))
        return A
    if not A.is_contiguous():
        A.copy_(_log2(A))
        return A
    return _launch(A, A)
