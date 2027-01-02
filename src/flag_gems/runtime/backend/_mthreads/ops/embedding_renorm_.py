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

from flag_gems.ops.embedding_renorm_ import (
    embedding_renorm_ as default_embedding_renorm_,
)
from flag_gems.runtime import torch_device_fn

logger = logging.getLogger(__name__)

_SUPPORTED_DTYPES = {torch.float16, torch.bfloat16, torch.float32}
_MAX_BLOCK = 65536


@triton.jit(do_not_specialize=["max_norm"])
def _embedding_renorm_kernel(
    weight_ptr,
    index_ptr,
    flag_ptr,
    N,
    max_norm,
    BLOCK: tl.constexpr,
    EVEN: tl.constexpr,
    NORM_KIND: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    row = tl.load(index_ptr + pid).to(tl.int64)

    # Only the first program that claims a row renormalizes it.  This gives
    # on-device deduplication without a host-synchronizing torch.sort/unique.
    prev = tl.atomic_cas(flag_ptr + row, 0, 1)
    if prev == 0:
        row_start = weight_ptr + row * N
        offsets = tl.arange(0, BLOCK)
        if EVEN:
            x = tl.load(row_start + offsets)
        else:
            mask = offsets < N
            x = tl.load(row_start + offsets, mask=mask, other=0.0)
        x_f32 = x.to(tl.float32)
        if NORM_KIND == 0:
            norm = tl.sqrt(tl.sum(x_f32 * x_f32, axis=0))
        else:
            norm = tl.sum(tl.abs(x_f32), axis=0)

        # Only rows whose norm exceeds max_norm are rescaled; eps matches ATen (1e-7).
        if norm > max_norm:
            scale = max_norm / (norm + 1e-7)
            out = (x_f32 * scale).to(x.dtype)
            if EVEN:
                tl.store(row_start + offsets, out)
            else:
                tl.store(row_start + offsets, out, mask=mask)


def _can_use_fast(weight, indices, norm_type) -> bool:
    if not isinstance(weight, torch.Tensor) or not isinstance(indices, torch.Tensor):
        return False
    if weight.device.type != "musa" or indices.device != weight.device:
        return False
    if weight.dtype not in _SUPPORTED_DTYPES:
        return False
    if weight.dim() != 2 or not weight.is_contiguous():
        return False
    if not indices.is_contiguous():
        return False
    return norm_type in (1.0, 2.0)


def embedding_renorm_(weight, indices, max_norm, norm_type):
    logger.debug("GEMS_MTHREADS EMBEDDING_RENORM_")
    if not _can_use_fast(weight, indices, float(norm_type)):
        return default_embedding_renorm_(weight, indices, max_norm, norm_type)

    N = weight.shape[1]
    num_idx = indices.numel()
    if num_idx == 0 or N == 0:
        return weight

    flags = torch.zeros(weight.shape[0], dtype=torch.int32, device=weight.device)
    block = min(triton.next_power_of_2(N), _MAX_BLOCK)
    grid = (num_idx,)
    with torch_device_fn.device(weight.device):
        _embedding_renorm_kernel[grid](
            weight,
            indices,
            flags,
            N,
            float(max_norm),
            BLOCK=block,
            EVEN=N == block,
            NORM_KIND=0 if float(norm_type) == 2.0 else 1,
            num_warps=1,
        )
    return weight
