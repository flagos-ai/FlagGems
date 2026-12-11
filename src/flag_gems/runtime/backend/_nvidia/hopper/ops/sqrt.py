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

from flag_gems import runtime
from flag_gems.ops.sqrt import _sqrt, sqrt_func
from flag_gems.utils import libentry, libtuner
from flag_gems.utils import triton_lang_extension as tle

logger = logging.getLogger(__name__)


@libentry()
@libtuner(
    configs=runtime.get_tuned_config("sqrt"),
    key=["n_elements"],
    strategy=["align32"],
    warmup=5,
    rep=10,
)
@triton.jit
def sqrt_kernel(
    input_ptr,
    output_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tle.program_id(axis=0)
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(input_ptr + offsets, mask=mask)
    x_fp32 = x.to(tl.float32)
    output = tl.sqrt(x_fp32)
    output = output.to(output_ptr.dtype.element_ty)
    tl.store(output_ptr + offsets, output, mask=mask)


def _sqrt_forward(A):
    logger.debug("GEMS_NVIDIA_HOPPER SQRT")
    # The tuned kernel assumes contiguous real floating-point storage.
    if not A.is_contiguous() or A.dtype not in (
        torch.float16,
        torch.bfloat16,
        torch.float32,
    ):
        return sqrt_func(A)
    output = torch.empty_like(A)
    n_elements = output.numel()
    if n_elements == 0:
        return output
    grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
    sqrt_kernel[grid](A, output, n_elements)
    return output


def sqrt(A):
    logger.debug("GEMS_NVIDIA_HOPPER SQRT")
    return _sqrt(A, _sqrt_forward)


def sqrt_(A):
    logger.debug("GEMS_NVIDIA_HOPPER SQRT_")
    output = torch.empty_like(A)
    n_elements = A.numel()
    grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
    sqrt_kernel[grid](A, output, n_elements)
    A.copy_(output)
    return A
