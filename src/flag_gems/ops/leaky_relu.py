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
import struct

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)


def _slope_kernel_arg(negative_slope, dtype):
    # Triton passes Python floats as FP32. Carry FP64 slopes as integer bits.
    if dtype == torch.float64:
        return struct.unpack("=q", struct.pack("=d", negative_slope))[0]
    return negative_slope


def _leaky_relu_autotune_configs():
    return [
        # Tiny tensors (n <= 32K): small blocks
        triton.Config({"BLOCK_SIZE": 256}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_SIZE": 256}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_SIZE": 512}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_SIZE": 512}, num_warps=8, num_stages=2),
        # Small-medium tensors (n ~ 64K-4M): 1024-element blocks
        triton.Config({"BLOCK_SIZE": 1024}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_SIZE": 1024}, num_warps=8, num_stages=2),
        triton.Config({"BLOCK_SIZE": 1024}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_SIZE": 1024}, num_warps=8, num_stages=3),
        triton.Config({"BLOCK_SIZE": 1024}, num_warps=4, num_stages=4),
        triton.Config({"BLOCK_SIZE": 1024}, num_warps=8, num_stages=4),
        triton.Config({"BLOCK_SIZE": 1024}, num_warps=16, num_stages=4),
        # Medium-large tensors (n ~ 4M-16M): 2048-element blocks
        triton.Config({"BLOCK_SIZE": 2048}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_SIZE": 2048}, num_warps=8, num_stages=3),
        triton.Config({"BLOCK_SIZE": 2048}, num_warps=8, num_stages=4),
        triton.Config({"BLOCK_SIZE": 2048}, num_warps=16, num_stages=4),
        triton.Config({"BLOCK_SIZE": 2048}, num_warps=4, num_stages=5),
        triton.Config({"BLOCK_SIZE": 2048}, num_warps=8, num_stages=5),
        triton.Config({"BLOCK_SIZE": 2048}, num_warps=16, num_stages=5),
        # Large tensors (n >= 16M): 4096-element blocks for max bandwidth
        triton.Config({"BLOCK_SIZE": 4096}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_SIZE": 4096}, num_warps=8, num_stages=3),
        triton.Config({"BLOCK_SIZE": 4096}, num_warps=8, num_stages=4),
        triton.Config({"BLOCK_SIZE": 4096}, num_warps=16, num_stages=4),
        triton.Config({"BLOCK_SIZE": 4096}, num_warps=4, num_stages=5),
        triton.Config({"BLOCK_SIZE": 4096}, num_warps=8, num_stages=5),
        triton.Config({"BLOCK_SIZE": 4096}, num_warps=16, num_stages=5),
    ]


# restore_value: leaky_relu_ runs this kernel in-place (output_ptr aliases
# input_ptr). Autotuning benchmarks each config repeatedly on that buffer, so
# without restoring it the negative branch (x * negative_slope) compounds every
# trial and underflows to 0. Restoring output_ptr between trials keeps the input
# pristine; it is harmless for the out-of-place callers that pass a fresh buffer.
@libentry()
@triton.autotune(
    configs=_leaky_relu_autotune_configs(),
    key=["n_elements"],
    restore_value=["output_ptr"],
)
@triton.jit(do_not_specialize=["negative_slope"])
def _leaky_relu_kernel(
    input_ptr,
    output_ptr,
    n_elements,
    negative_slope,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    x = tl.load(input_ptr + offsets, mask=mask)
    if x.dtype == tl.float64:
        negative_slope = negative_slope.to(tl.int64).to(tl.float64, bitcast=True)
    output = tl.where(x >= 0, x, x * negative_slope)
    tl.store(output_ptr + offsets, output, mask=mask)


def leaky_relu(A, negative_slope=0.01):
    logger.debug("GEMS LEAKY_RELU")
    if not A.is_contiguous():
        A = A.contiguous()
    output = torch.empty_like(A)
    n_elements = A.numel()
    if n_elements == 0:
        return output
    grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
    with torch_device_fn.device(A.device.index):
        slope = _slope_kernel_arg(negative_slope, A.dtype)
        _leaky_relu_kernel[grid](A, output, n_elements, slope)
    return output


@libentry()
@triton.autotune(configs=_leaky_relu_autotune_configs(), key=["n_elements"])
@triton.jit(do_not_specialize=["negative_slope"])
def _leaky_relu_backward_kernel(
    grad_output_ptr,
    input_ptr,
    grad_input_ptr,
    n_elements,
    negative_slope,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    grad_output = tl.load(grad_output_ptr + offsets, mask=mask)
    x = tl.load(input_ptr + offsets, mask=mask)
    # aten leaky_relu_backward uses a strict `> 0` boundary: at x == 0 the
    # gradient is scaled by negative_slope (verified against torch.ops.aten).
    if grad_output.dtype == tl.float64:
        negative_slope = negative_slope.to(tl.int64).to(tl.float64, bitcast=True)
    grad_input = tl.where(x > 0, grad_output, grad_output * negative_slope)
    tl.store(grad_input_ptr + offsets, grad_input, mask=mask)


def leaky_relu_backward(grad_output, self, negative_slope=0.01, self_is_result=False):
    logger.debug("GEMS LEAKY_RELU_BACKWARD")
    if not grad_output.is_contiguous():
        grad_output = grad_output.contiguous()
    if not self.is_contiguous():
        self = self.contiguous()
    grad_input = torch.empty_like(self)
    n_elements = self.numel()
    if n_elements == 0:
        return grad_input
    grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
    with torch_device_fn.device(self.device.index):
        slope = _slope_kernel_arg(negative_slope, grad_output.dtype)
        _leaky_relu_backward_kernel[grid](
            grad_output, self, grad_input, n_elements, slope
        )
    return grad_input


def leaky_relu_backward_(grad_output, self, negative_slope=0.01, self_is_result=False):
    """In-place variant of ``leaky_relu_backward``.

    The backward result is written into ``grad_output`` and the same tensor is
    returned. A scratch buffer is used internally because the autotuned kernel
    must not read back a partially transformed buffer.
    """
    logger.debug("GEMS LEAKY_RELU_BACKWARD_")
    grad_input = leaky_relu_backward(grad_output, self, negative_slope, self_is_result)
    grad_output.copy_(grad_input)
    return grad_output


def leaky_relu_(A, negative_slope=0.01):
    logger.debug("GEMS LEAKY_RELU_")
    if not A.is_contiguous():
        raise RuntimeError(
            "leaky_relu_ requires a contiguous tensor for in-place operation"
        )
    n_elements = A.numel()
    if n_elements == 0:
        return A
    # Autotuning re-runs the kernel on the launch arguments several times, so
    # launching with A as both source and destination would let an early
    # benchmark pass overwrite negative elements with scaled values that the
    # later passes then read, compounding the scaling. Compute into a scratch
    # buffer first and copy back, keeping the operation in-place from the
    # caller's perspective.
    grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
    with torch_device_fn.device(A.device.index):
        scratch = torch.empty_like(A)
        slope = _slope_kernel_arg(negative_slope, A.dtype)
        _leaky_relu_kernel[grid](A, scratch, n_elements, slope)
        A.copy_(scratch)
    return A


def leaky_relu_out(A, negative_slope=0.01, *, out=None):
    logger.debug("GEMS LEAKY_RELU_OUT")
    if out is None:
        return leaky_relu(A, negative_slope)
    if not A.is_contiguous():
        A = A.contiguous()
    n_elements = A.numel()
    if n_elements == 0:
        return out
    grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
    with torch_device_fn.device(A.device.index):
        slope = _slope_kernel_arg(negative_slope, A.dtype)
        _leaky_relu_kernel[grid](A, out, n_elements, slope)
    return out
