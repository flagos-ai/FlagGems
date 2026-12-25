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

import triton
import triton.language as tl
from _kunlunxin.utils.codegen_config_utils import CodeGenConfig

from flag_gems.runtime import torch_device_fn

from ..utils.pointwise_dynamic import pointwise_dynamic

logger = logging.getLogger(__name__)

config_ = CodeGenConfig(
    512,
    (65536, 65536, 65536),
    32,
    True,
    prefer_1d_tile=True,
    buffer_size_limit=4096,
    isCloseVectorization=False,
    kunlunAutoGrid=True,
    unroll_num=8,
)


@triton.jit
def _relu6_fp32(x):
    xf = x.to(tl.float32)
    y = tl.minimum(tl.maximum(xf, 0), 6)
    y = tl.where(xf != xf, xf, y)
    return y.to(x.dtype)


@triton.jit
def _relu6_elem(x):
    # XPU's min/max prefer the non-NaN operand and its vector f16/bf16 compare
    # is unsupported, so compare in fp32 and explicitly carry NaN through.
    if x.dtype == tl.float16:
        return _relu6_fp32(x)
    if x.dtype == tl.bfloat16:
        return _relu6_fp32(x)
    if x.dtype.is_floating():
        y = tl.minimum(tl.maximum(x, 0), 6)
        return tl.where(x != x, x, y).to(x.dtype)
    return tl.minimum(tl.maximum(x, 0), 6).to(x.dtype)


@pointwise_dynamic(promotion_methods=[(0, "DEFAULT")], config=config_)
@triton.jit
def relu6_func(x):
    return _relu6_elem(x)


def relu6(A):
    logger.debug("GEMS_KUNLUNXIN RELU6")
    return relu6_func(A)


_UNROLL = 8
_BUF = 4096


def _pick_block(n):
    if n >= 1_048_576 and n % 32768 == 0:
        return 32768, 8, False
    if n >= 262_144 and n % 16384 == 0:
        return 16384, 8, False
    if n >= 16384 and n % 16384 == 0:
        return 16384, 8, False
    if n <= 65536:
        return 2048, 4, True
    return 16384, 8, True


@triton.jit(do_not_specialize=["n_elements"])
def relu6_inplace_kernel(x_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    tl.store(x_ptr + offsets, _relu6_elem(x), mask=mask)


@triton.jit
def relu6_inplace_kernel_unmasked(x_ptr, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    x = tl.load(x_ptr + offsets)
    tl.store(x_ptr + offsets, _relu6_elem(x))


def relu6_(A):
    logger.debug("GEMS_KUNLUNXIN RELU6_")
    n = A.numel()
    if n == 0:
        return A
    if not A.is_contiguous():
        # The flat kernels below assume a dense 1-D layout. A non-contiguous
        # view such as base[::2] would address raw storage and overwrite
        # unrelated elements, so route it through the stride-aware pointwise
        # path instead.
        relu6_func(A, out0=A)
        return A
    block, warps, masked = _pick_block(n)
    grid = (triton.cdiv(n, block),)
    with torch_device_fn.device(A.device):
        if masked:
            relu6_inplace_kernel[grid](
                A,
                n,
                BLOCK_SIZE=block,
                num_warps=warps,
                unroll_num=_UNROLL,
                buffer_size_limit=_BUF,
            )
        else:
            relu6_inplace_kernel_unmasked[(n // block,)](
                A,
                BLOCK_SIZE=block,
                num_warps=warps,
                unroll_num=_UNROLL,
                buffer_size_limit=_BUF,
            )
    return A
