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

logger = logging.getLogger(__name__)


@triton.jit
def rwkv_mm_sparsity_kernel(
    k_ptr,
    v_ptr,
    output_ptr,
    k_stride,
    v_stride_k,
    v_stride_n,
    v_cols,
    k_size,
    blk_size: tl.constexpr,
    block_size: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    col_idx = pid * block_size + tl.arange(0, block_size).to(tl.int64)
    col_mask = col_idx < v_cols

    acc = tl.zeros((block_size,), dtype=tl.float32)

    for i in range(0, tl.cdiv(k_size, blk_size)):
        k_offset = i * blk_size + tl.arange(0, blk_size).to(tl.int64)
        k_mask = k_offset < k_size
        k = tl.load(k_ptr + k_offset * k_stride, mask=k_mask, other=0.0)
        k_nonzero_mask = k != 0

        v_ptr_block = (
            v_ptr + k_offset[:, None] * v_stride_k + col_idx[None, :] * v_stride_n
        )
        v = tl.load(
            v_ptr_block,
            mask=k_mask[:, None] & col_mask[None, :] & k_nonzero_mask[:, None],
            other=0.0,
        )
        acc += tl.sum(k[:, None].to(tl.float32) * v.to(tl.float32), axis=0)

    out_ptr = output_ptr + col_idx
    tl.store(out_ptr, acc, mask=col_mask)


def rwkv_mm_sparsity(k: torch.Tensor, v: torch.Tensor):
    logger.debug("GEMS RWKV_MM_SPARSITY")
    assert k.dim() == 1 and v.dim() == 2
    assert k.size(0) == v.size(0)

    k_size = k.size(0)
    v_cols = v.size(1)
    if v_cols == 0:
        return torch.empty(0, device=k.device, dtype=k.dtype)
    if k_size == 0:
        return torch.zeros(v_cols, device=k.device, dtype=k.dtype)

    output = torch.empty(v_cols, device=k.device, dtype=k.dtype)

    blk_size = triton.next_power_of_2(512)
    block_size = triton.next_power_of_2(16)
    grid = (triton.cdiv(v_cols, block_size),)

    with torch_device_fn.device(k.device):
        rwkv_mm_sparsity_kernel[grid](
            k,
            v,
            output,
            k.stride(0),
            v.stride(0),
            v.stride(1),
            v_cols,
            k_size,
            blk_size,
            block_size,
        )
    return output
