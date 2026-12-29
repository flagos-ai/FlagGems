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

"""Kunlunxin XPU override for the ``erf_backward`` gradient kernel.

The generic kernel reproduces ATen's per-op rounding order in fp32, but on
Kunlunxin XPU an f32 -> bf16 register cast truncates instead of rounding to
nearest even, so every bf16 intermediate was off by up to one bf16 ULP
(~42% of elements differ from the eager autograd chain).  This override keeps
the same formula and rounding points, rounds bf16 intermediates explicitly with
the standard mantissa-bias RNE trick, and selects a wider tile for large
inputs because ``exp`` is a per-lane extern call on this backend.
"""

import importlib
import logging
import math

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)

# d/dx erf(x) = 2/sqrt(pi) * exp(-x^2).
_M_2_SQRTPI = 2.0 / math.sqrt(math.pi)

# Small inputs are launch-latency bound and keep the narrow tile; large inputs
# are work-throughput bound and benefit from a 4x wider tile plus a deeper
# unroll / larger buffer budget (measured: fp32 2**28 8.42 -> 7.08 ms, bf16
# 20.83 -> 16.48 ms vs the default unroll_num=2 / buffer_size_limit=512).
_BLOCK_SIZE = 16384
_SMALL_BLOCK_SIZE = 4096
_SMALL_INPUT = 65536
_NUM_WARPS = 16
_LARGE_UNROLL_NUM = 8
_LARGE_BUFFER_SIZE_LIMIT = 2048
_IS_CLOSE_MEMORY_ASYNC = False


@triton.jit
def _round_to_storage(v, like):
    """Round an fp32 value to ``like``'s storage dtype, keeping it fp32.

    ATen's chain writes every intermediate back in the storage dtype, so the
    rounded value must be exactly representable before the next fp32 op.  The
    Kunlunxin XPU lowering truncates an f32 -> bf16 register cast instead of
    rounding to nearest even, so bf16 is rounded explicitly here.  bf16 shares
    fp32's exponent range, which makes masking the low mantissa bits exact for
    every magnitude (including the subnormal range); the result is identical
    to a hardware RNE cast on backends that already round correctly.  fp16
    keeps the hardware cast: it rounds to nearest even and handles fp16
    subnormals.
    """
    if like.dtype == tl.bfloat16:
        bits = v.to(tl.uint32, bitcast=True)
        rounded = bits + 0x7FFF + ((bits >> 16) & 1)
        return (rounded & 0xFFFF0000).to(tl.float32, bitcast=True)
    return v.to(like.dtype).to(tl.float32)


@libentry()
@triton.jit
def _erf_backward_kernel(
    grad_output_ptr,
    x_ptr,
    grad_input_ptr,
    n_elements,
    C: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n_elements

    grad = tl.load(grad_output_ptr + offsets, mask=mask, other=0.0)
    x = tl.load(x_ptr + offsets, mask=mask, other=0.0)

    # Step 1: squared = x.pow(2)  (fp32 math, rounded to storage dtype)
    x32 = x.to(tl.float32)
    squared = _round_to_storage(x32 * x32, x)

    # Step 2: exponential = exp(-squared)  (fp32 math, rounded to storage dtype)
    # libdevice.exp is bit-exact with ATen's expf; default tl.exp (ex2.approx
    # lowering) differs by 1 ULP on a small fraction of elements.
    e32 = libdevice.exp(-squared)
    exponential = _round_to_storage(e32, x)

    # Step 3: tmp = M_2_SQRTPI * exponential  (fp32 scalar mul, rounded to dtype)
    tmp32 = C * exponential
    tmp = _round_to_storage(tmp32, x)

    # Step 4: grad_input = tmp * grad_output  (binary mul, fp32 math, rounded)
    out = _round_to_storage(tmp * grad.to(tl.float32), x)

    tl.store(grad_input_ptr + offsets, out, mask=mask)


def erf_backward(grad_output: torch.Tensor, x: torch.Tensor):
    """Gradient of ``erf``: elementwise ``grad_output * 2/sqrt(pi) * exp(-x^2)``.

    Args:
        grad_output: Gradient w.r.t. the ``erf`` output.
        x: Original input tensor (used only for shape/dtype/device).

    Returns:
        Gradient w.r.t. the input, with the same dtype as ``x``.
    """
    logger.debug("GEMS_KUNLUNXIN ERF_BACKWARD")
    if grad_output.numel() == 0:
        return torch.empty(grad_output.shape, dtype=x.dtype, device=x.device)

    grad_contig = grad_output.contiguous()
    grad_input = torch.empty(grad_contig.shape, dtype=x.dtype, device=x.device)
    n_elements = grad_contig.numel()
    block = _BLOCK_SIZE if n_elements > _SMALL_INPUT else _SMALL_BLOCK_SIZE
    grid = ((n_elements + block - 1) // block,)
    launch_options = {}
    if n_elements > _SMALL_INPUT:
        launch_options = dict(
            unroll_num=_LARGE_UNROLL_NUM,
            buffer_size_limit=_LARGE_BUFFER_SIZE_LIMIT,
            isCloseMemoryAsync=_IS_CLOSE_MEMORY_ASYNC,
        )
    with torch_device_fn.device(grad_output.device):
        _erf_backward_kernel[grid](
            grad_contig,
            x.contiguous(),
            grad_input,
            n_elements,
            C=_M_2_SQRTPI,
            BLOCK=block,
            num_warps=_NUM_WARPS,
            **launch_options,
        )
    return grad_input


# ``ErfFunction.backward`` resolves ``erf_backward`` from the shared module's
# globals, so updating that global keeps both the direct call and the autograd
# bridge on this XPU kernel.
_shared_erf_backward = importlib.import_module("flag_gems.ops.erf_backward")
_shared_erf_backward.erf_backward = erf_backward
