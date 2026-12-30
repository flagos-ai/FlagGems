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

from flag_gems.runtime import torch_device_fn

from ..utils.pointwise_dynamic import pointwise_dynamic

logger = logging.getLogger(__name__)

_UNROLL = 8
_BUF = 4096


@pointwise_dynamic(is_tensor=[True, False, False], promotion_methods=[(0, "DEFAULT")])
@triton.jit
def _hardtanh_non_contig_func(x, min_val, max_val):
    # Stride-aware fallback: the flat-offset kernels below assume contiguous
    # storage, so a strided view such as base[::2] would write to consecutive
    # storage locations and clobber unrelated elements.  pointwise_dynamic
    # derives per-dimension strides for both the load and the in-place store,
    # so only the elements referenced by the view are updated.
    xf = x.to(tl.float32)
    y = tl.minimum(tl.maximum(xf, min_val), max_val)
    y = tl.where(xf != xf, xf, y)
    return y.to(x.dtype)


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


@triton.jit(do_not_specialize=["n_elements", "min_val", "max_val"])
def hardtanh_kernel_(x_ptr, n_elements, min_val, max_val, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    xf = x.to(tl.float32)
    y = tl.minimum(tl.maximum(xf, min_val), max_val)
    y = tl.where(xf != xf, xf, y)
    tl.store(x_ptr + offsets, y.to(x.dtype), mask=mask)


@triton.jit(do_not_specialize=["min_val", "max_val"])
def hardtanh_kernel__unmasked(x_ptr, min_val, max_val, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    x = tl.load(x_ptr + offsets)
    xf = x.to(tl.float32)
    y = tl.minimum(tl.maximum(xf, min_val), max_val)
    y = tl.where(xf != xf, xf, y)
    tl.store(x_ptr + offsets, y.to(x.dtype))


def hardtanh_(A, min_val=-1.0, max_val=1.0):
    logger.debug("GEMS_KUNLUNXIN HARDTANH_")
    n = A.numel()
    if n == 0:
        return A
    if not A.is_contiguous():
        return _hardtanh_non_contig_func(A, float(min_val), float(max_val), out0=A)
    block, warps, masked = _pick_block(n)
    grid = (triton.cdiv(n, block),)
    with torch_device_fn.device(A.device):
        if masked:
            hardtanh_kernel_[grid](
                A,
                n,
                float(min_val),
                float(max_val),
                BLOCK_SIZE=block,
                num_warps=warps,
                unroll_num=_UNROLL,
                buffer_size_limit=_BUF,
            )
        else:
            hardtanh_kernel__unmasked[(n // block,)](
                A,
                float(min_val),
                float(max_val),
                BLOCK_SIZE=block,
                num_warps=warps,
                unroll_num=_UNROLL,
                buffer_size_limit=_BUF,
            )
    return A
