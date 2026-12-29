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
import math

import torch
import triton
import triton.language as tl

from flag_gems.runtime.backend._ascend.utils import CORE_NUM
from flag_gems.utils import pointwise_dynamic, tl_extra_shim
from flag_gems.utils.codegen_config_utils import CodeGenConfig

logger = logging.getLogger(__name__)


atan2 = tl_extra_shim.atan2

# The real-input path is a pure streaming select, so the tile size is the only
# lever that matters: it decides how many elements one CTA moves per loop
# iteration. 8192 overflows the 192 KiB unified buffer once automatic
# multi-buffering kicks in on the grid-stride loop (int64 needs ~224 KiB at
# that tile); 4096 matches the wide pointwise tile and stays inside UB for
# every dtype the kernel accepts.
#
# `prefer_1d_tile` is deliberately off. The 1D-tile wrapper walks the flattened
# index once per dimension in a sequential loop, which is fine for a rank-1
# tensor but turns quadratic for the 3D/4D shapes the benchmark uses (measured
# 36ms vs 0.1ms on 4096x4096 float32; the complex kernel showed the same 280ms
# vs 0.9ms on 64x512x512). The ND-tile wrapper resolves the block offset from
# the tile index instead, and stays flat across ranks.
real_config = CodeGenConfig(
    4096,
    (CORE_NUM, 1, 1),
    32,
    False,
    prefer_1d_tile=False,
)

# The complex kernel reads the interleaved re/im storage directly instead of
# going through the pointwise wrapper. `.real` / `.imag` are stride-2 views,
# and the wrapper rejects those (pointwise_dynamic requires a unit-stride
# innermost axis); densifying them first works but costs an extra full copy of
# the input, measured at 1.37ms against 0.80ms for this single-pass kernel on
# 4096x4096 complex64.
#
# The atan2 libdevice expansion is large: 2048 still trips the CANN
# unified-buffer check on the grid-stride loop, so the complex path caps at
# 1024.
COMPLEX_SMALL_BLOCK = 1024
COMPLEX_LARGE_BLOCK = 1024
COMPLEX_LARGE_THRESHOLD = 1 << 20


@triton.jit
def angle_complex_kernel(
    ri_ptr,
    out_ptr,
    n_elements,
    BLOCK: tl.constexpr,
    IS_COMPLEX_HALF: tl.constexpr,
):
    """Angle of an interleaved complex buffer, one streaming pass.

    ``ri_ptr`` points at the ``(..., 2)`` real/imag pair view of the input, so
    element ``i`` lives at ``2 * i`` (re) and ``2 * i + 1`` (im).
    """
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)
    for tile in tl.range(pid, tl.cdiv(n_elements, BLOCK), num_programs):
        offsets = tile * BLOCK + tl.arange(0, BLOCK)
        mask = offsets < n_elements
        real = tl.load(ri_ptr + offsets * 2, mask=mask)
        imag = tl.load(ri_ptr + offsets * 2 + 1, mask=mask)
        if IS_COMPLEX_HALF:
            real = real.to(tl.float32)
            imag = imag.to(tl.float32)
        tl.store(out_ptr + offsets, atan2(imag, real), mask=mask)


@pointwise_dynamic(
    is_tensor=[True], promotion_methods=[(0, "INT_TO_FLOAT")], config=real_config
)
@triton.jit
def angle_float_and_int(real):
    zero = 0.0
    pi = math.pi
    real_positive = real >= zero
    result = tl.where(real_positive, zero, pi)
    return result


# A bool input can only be 0 or 1, so its angle is 0 everywhere; torch.angle
# agrees (it returns an all-zero float32 tensor). Reading the input at all
# still costs a full pass over 1 byte per element, and the pointwise select
# measured 0.63x of ATen's kernel because ATen skips the load entirely. Emit
# the zeros directly instead: no read, so the kernel is bounded by the output
# write alone.
BOOL_FILL_BLOCK = 32768


@triton.jit
def angle_bool_kernel(out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    num_programs = tl.num_programs(0)
    for tile in tl.range(pid, tl.cdiv(n_elements, BLOCK), num_programs):
        offsets = tile * BLOCK + tl.arange(0, BLOCK)
        zeros = tl.zeros((BLOCK,), dtype=tl.float32)
        tl.store(out_ptr + offsets, zeros, mask=offsets < n_elements)


def _angle_complex(input_tensor: torch.Tensor) -> torch.Tensor:
    logger.debug("GEMS_ASCEND ANGLE COMPLEX")
    is_half = input_tensor.dtype == torch.complex32
    real_dtype = input_tensor.real.dtype
    out = torch.empty(input_tensor.shape, dtype=real_dtype, device=input_tensor.device)
    n_elements = input_tensor.numel()
    if n_elements == 0:
        return out

    # The kernel reads the storage as re/im pairs, so the source has to be
    # dense. `.view(dtype)` also needs a rank of at least one, hence the flat
    # view (it keeps the element order of the contiguous buffer).
    source = input_tensor if input_tensor.is_contiguous() else input_tensor.contiguous()
    block = (
        COMPLEX_LARGE_BLOCK
        if n_elements >= COMPLEX_LARGE_THRESHOLD
        else COMPLEX_SMALL_BLOCK
    )
    grid = (min(CORE_NUM, triton.cdiv(n_elements, block)),)
    angle_complex_kernel[grid](
        source.view(-1).view(real_dtype),
        out.view(-1),
        n_elements,
        BLOCK=block,
        IS_COMPLEX_HALF=is_half,
        num_warps=4,
    )
    return out


def _angle_bool(input_tensor: torch.Tensor) -> torch.Tensor:
    logger.debug("GEMS_ASCEND ANGLE BOOL")
    out = torch.empty(
        input_tensor.shape, dtype=torch.float32, device=input_tensor.device
    )
    n_elements = input_tensor.numel()
    if n_elements == 0:
        return out
    grid = (min(CORE_NUM, triton.cdiv(n_elements, BOOL_FILL_BLOCK)),)
    angle_bool_kernel[grid](
        out.view(-1),
        n_elements,
        BLOCK=BOOL_FILL_BLOCK,
        num_warps=4,
    )
    return out


def _angle_impl(input_tensor: torch.Tensor) -> torch.Tensor:
    if input_tensor.dtype == torch.complex32 or input_tensor.dtype == torch.complex64:
        return _angle_complex(input_tensor)
    if input_tensor.dtype == torch.bool:
        return _angle_bool(input_tensor)
    return angle_float_and_int(input_tensor)


class AngleFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inp):
        output = _angle_impl(inp)
        ctx.save_for_backward(inp)
        return output

    @staticmethod
    def backward(ctx, grad_output):
        (inp,) = ctx.saved_tensors
        from flag_gems.ops.angle import angle_backward

        return angle_backward(grad_output, inp)


def angle(input_tensor: torch.Tensor) -> torch.Tensor:
    logger.debug("GEMS_ASCEND ANGLE")
    if torch.is_grad_enabled() and input_tensor.requires_grad:
        return AngleFunction.apply(input_tensor)
    return _angle_impl(input_tensor)
