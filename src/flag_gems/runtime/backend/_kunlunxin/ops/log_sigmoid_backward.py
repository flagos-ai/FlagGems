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
import os

import torch
import triton
import triton.language as tl

from ..utils.pointwise_dynamic import pointwise_dynamic

logger = logging.getLogger(__name__)

# An older flagtree build (0.7.0+xpu3.6) could not legalize the fused
# triton_xpu.vsigmoidf op that tl.sigmoid(0.0 - x) lowers to
# (ConvertTritonXPUToLLVM marked it illegal). The pinned CI image
# (flaggems-test-kunlunxin-p800:20261127, flagtree 3.6.0) legalizes it, and the
# flat fast path below uses the fused sigmoid unconditionally. The
# pointwise_dynamic fallbacks are only reached for non-contiguous / mixed-dtype
# inputs; they keep the conservative 1/(1+exp(x)) form on flagtree so they stay
# compilable on every flagtree build.
_IS_FLAGTREE = os.path.exists(
    os.path.join(os.path.dirname(triton.__file__), "FLAGTREE_BACKEND")
)


@pointwise_dynamic(is_tensor=[True, True], promotion_methods=[(0, 1, "DEFAULT")])
@triton.jit
def log_sigmoid_backward_kernel(grad_output, self):
    # Recompute the derivative from `self` instead of consuming the buffer.
    # ATen's forward contract defines buffer == exp(-|self|), so both formulas
    # are mathematically identical, but the buffer produced by the vendor
    # log_sigmoid_forward on XPU cannot be trusted (the autograd test exercises
    # a full-size garbage buffer returned by the native forward).
    #
    # The previous form `where(x < 0, 1, z) * (1 / (1 + z))` with z = exp(-|x|)
    # lowered to a full-precision `arith.divf` + `select` (XPU division is
    # ~1.9x the cost of a fused sigmoid; profiled kernel = 92% of op time).
    # The XPU backend's Vectorize pass pattern-matches
    # `1 / (1 + exp(-y))` (with exp's input an `0 - y` subtraction) into a
    # single native `vsigmoidf` vector op, so writing sigmoid(-x) explicitly
    # as `tl.sigmoid(0.0 - x)` removes the division and the select entirely.
    self_fp32 = self.to(tl.float32)
    derivative = tl.sigmoid(0.0 - self_fp32)
    return grad_output * derivative


@pointwise_dynamic(is_tensor=[True, True], promotion_methods=[(0, 1, "DEFAULT")])
@triton.jit
def log_sigmoid_backward_kernel_flagtree(grad_output, self):
    # flagtree-safe sigmoid(-x) = 1 / (1 + e^x). Mathematically identical to
    # tl.sigmoid(0.0 - x) above, but never fuses into vsigmoidf (flagtree's
    # ConvertTritonXPUToLLVM cannot legalize that op), so it compiles there.
    self_fp32 = self.to(tl.float32)
    derivative = 1.0 / (1.0 + tl.exp(self_fp32))
    return grad_output * derivative


# Flat, contiguous fast path. The generic pointwise_dynamic codegen launches a
# dozen huge CTAs and always emits masked loads/stores; on XPU both of those
# cost far more than the arithmetic for this element-rate-bound operator
# (measured on P800: masked exp path 0.68 ms vs unmasked 0.46 ms at the same
# block size). A flat kernel with a fixed power-of-two tile, one CTA per tile
# and no tail mask when the size divides evenly runs ~1.5x faster and is the
# form used by the aten kernel.
#
# `tl.sigmoid(-x)` is the fused XPU vsigmoidf op. The pinned CI image
# (flaggems-test-kunlunxin-p800:20261127, flagtree 3.6.0) legalizes it and it is
# bit-identical to torch.sigmoid on device, so it replaces the exp + divide pair
# (division alone measured 0.28 ms for 16.7M elements on that image).
#
# Tile size and `buffer_size_limit` are tuned per element width on P800
# (4096x4096, triton do_bench median): 2-byte inputs peak at a 128K-element
# tile (fp16 0.209 ms, bf16 0.336 ms), 4-byte inputs at a 32K-element tile
# (fp32 0.221 ms). Without the 2048-byte buffer limit the same launches are
# 20-40% slower because the sigmoid tile is not widened.
_FLAT_WIDE_BLOCK = 32768
_FLAT_NARROW_BLOCK = 131072
_FLAT_WARPS = 16
_FLAT_MIN_CTAS = 12
# Small/medium tiers keep the geometry reasonable for shapes below the
# benchmark's >=1M-element core set (functional tests use tiny sizes).
_FLAT_TIERS = (
    (2048, 2048, 4),
    (262144, 8192, 8),
)


def _flat_tier(numel, element_size):
    for hi, block, warps in _FLAT_TIERS:
        if numel <= hi:
            return block, warps
    block = _FLAT_WIDE_BLOCK if element_size >= 4 else _FLAT_NARROW_BLOCK
    # A single huge tile per CTA loses too much parallelism on short tensors;
    # halve until at least _FLAT_MIN_CTAS tiles are in flight.
    while block > _FLAT_WIDE_BLOCK and numel // block < _FLAT_MIN_CTAS:
        block //= 2
    return block, _FLAT_WARPS


@triton.jit
def log_sigmoid_backward_flat_kernel(
    grad_ptr,
    inp_ptr,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
    NEED_MASK: tl.constexpr,
):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    if NEED_MASK:
        mask = offsets < n_elements
        grad = tl.load(grad_ptr + offsets, mask=mask, other=0.0)
        inp = tl.load(inp_ptr + offsets, mask=mask, other=0.0)
    else:
        grad = tl.load(grad_ptr + offsets)
        inp = tl.load(inp_ptr + offsets)
    derivative = tl.sigmoid(-inp.to(tl.float32))
    grad_input = grad * derivative
    if NEED_MASK:
        tl.store(out_ptr + offsets, grad_input.to(out_ptr.dtype.element_ty), mask=mask)
    else:
        tl.store(out_ptr + offsets, grad_input.to(out_ptr.dtype.element_ty))


def _can_use_flat_kernel(grad_output, self, out=None):
    return (
        grad_output.shape == self.shape
        and grad_output.dtype == self.dtype
        and grad_output.device == self.device
        and grad_output.is_contiguous()
        and self.is_contiguous()
        and (
            out is None
            or (
                out.dtype == self.dtype
                and out.device == self.device
                and out.is_contiguous()
            )
        )
    )


def _launch_flat_kernel(grad_output, self, out):
    n_elements = self.numel()
    if n_elements == 0:
        return out
    block, warps = _flat_tier(n_elements, self.element_size())
    need_mask = (n_elements % block) != 0
    grid = (triton.cdiv(n_elements, block),)
    log_sigmoid_backward_flat_kernel[grid](
        grad_output,
        self,
        out,
        n_elements,
        BLOCK_SIZE=block,
        NEED_MASK=need_mask,
        num_warps=warps,
        # XPU codegen option; without it the fused sigmoid tile is not lowered
        # to the wide vector form (measured 0.31 -> 0.22 ms for fp32 16.7M).
        buffer_size_limit=2048,
    )
    return out


def log_sigmoid_backward(grad_output, self, buffer):
    logger.debug("GEMS_KUNLUNXIN LOG_SIGMOID_BACKWARD")

    del buffer
    if _can_use_flat_kernel(grad_output, self):
        return _launch_flat_kernel(grad_output, self, torch.empty_like(self))
    kernel = (
        log_sigmoid_backward_kernel_flagtree
        if _IS_FLAGTREE
        else log_sigmoid_backward_kernel
    )
    return kernel(grad_output, self)


def log_sigmoid_backward_out(grad_output, self, buffer, *, grad_input):
    logger.debug("GEMS_KUNLUNXIN LOG_SIGMOID_BACKWARD_OUT")

    # Always go through the tuned pointwise kernel (out0=grad_input writes in
    # place). The previous dedicated contiguous kernel launched one 1024-element
    # program per tile (16M elements -> 16384 tiny programs, ~94 GB/s) and was
    # measured far slower than the pointwise path for every benchmark shape.
    del buffer
    if _can_use_flat_kernel(grad_output, self, grad_input):
        return _launch_flat_kernel(grad_output, self, grad_input)
    kernel = (
        log_sigmoid_backward_kernel_flagtree
        if _IS_FLAGTREE
        else log_sigmoid_backward_kernel
    )
    return kernel(grad_output, self, out0=grad_input)
