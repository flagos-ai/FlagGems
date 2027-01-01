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
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)


@libentry()
@triton.jit(do_not_specialize=["eps"])
def gemma_rms_norm_kernel(
    out_ptr,  # pointer to the output
    INV_RMS,  # pointer to inverse rms
    in_ptr,  # pointer to the input
    w_ptr,  # pointer to the weights
    y_stride_r,
    y_stride_c,
    x_stride_r,  # how much to increase the pointer when moving by 1 row
    x_stride_c,  # how much to increase the pointer when moving by 1 col
    N,  # number of columns in X
    eps,  # epsilon to avoid division by zero
    BLOCK_SIZE: tl.constexpr,
):
    if tl.constexpr(in_ptr.dtype.element_ty == tl.float16) or tl.constexpr(
        in_ptr.dtype.element_ty == tl.bfloat16
    ):
        cdtype = tl.float32
    else:
        cdtype = in_ptr.dtype.element_ty

    pid = tl.program_id(0)
    out_ptr += pid * y_stride_r
    in_ptr += pid * x_stride_r

    mask = tl.arange(0, BLOCK_SIZE) < N
    cols = tl.arange(0, BLOCK_SIZE)
    x = tl.load(in_ptr + cols * x_stride_c, mask, other=0.0).to(cdtype)

    var = tl.sum(x * x, axis=0) / N
    if var == float("inf"):
        row_scale = tl.max(tl.abs(x), axis=0)
        x_scaled = x / row_scale
        inv_rms_scaled = 1 / tl.sqrt(tl.sum(x_scaled * x_scaled, axis=0) / N)
        rrms = inv_rms_scaled / row_scale
        x_normed = x_scaled * inv_rms_scaled
    else:
        rrms = 1 / tl.sqrt(var + eps)
        x_normed = x * rrms

    # Gemma RMSNorm: weight carries a +1 unit offset, computed in fp32 to match
    # HF reference `output * (1.0 + self.weight.float())`.
    w = tl.load(w_ptr + tl.arange(0, BLOCK_SIZE), mask=mask, other=0.0).to(tl.float32)
    y = (x_normed * (1.0 + w)).to(cdtype)
    tl.store(out_ptr + cols * y_stride_c, y, mask=mask)
    tl.store(INV_RMS + pid, rrms)


def gemma_rms_norm(x, weight, eps=1e-5):
    logger.debug("GEMS GEMMA_RMS_NORM")
    x = x.contiguous()
    weight = weight.contiguous()
    dim = x.ndim - weight.ndim
    M = 1
    for size in x.shape[:dim]:
        M *= size
    N = x.numel() // M
    y = torch.empty_like(x)
    inv_rms = torch.empty((M,), device=x.device, dtype=torch.float32)
    BLOCK_SIZE = triton.next_power_of_2(N)
    with torch_device_fn.device(x.device):
        gemma_rms_norm_kernel[(M,)](
            y, inv_rms, x, weight, N, 1, N, 1, N, eps, BLOCK_SIZE
        )
    return y
