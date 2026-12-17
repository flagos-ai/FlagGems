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

from flag_gems.ops.mm import router_gemm as generic_router_gemm
from flag_gems.ops.neg import neg_func

from .mm import (
    TLE_MM_ON,
    gemv_nt_mm,
    is_supported_sqmma_layout,
    mm_fma,
    mm_large_half,
    mm_small,
    mm_tme_narrow,
)

logger = logging.getLogger(__name__)


def router_gemm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Compute x @ weight.T with a directly stored FP32 result."""
    logger.debug("GEMS_MTHREADS ROUTER_GEMM")
    # The GEMM kernels read physical storage. Strip each lazy bit from the
    # view before applying its negation in Triton, including for the fallback.
    if x.is_neg():
        x = neg_func(x._neg_view())
    if weight.is_neg():
        weight = neg_func(weight._neg_view())

    m, k = x.shape
    n = weight.shape[0]
    b = weight.t()
    narrow_nt = n == 8 and weight.is_contiguous()
    if not (
        0 < m <= 16384
        and (narrow_nt or (32 <= n <= 512 and n % 32 == 0))
        and 512 <= k <= 8192
        and k % 128 == 0
        and b.shape[0] == k
        and x.dtype == weight.dtype
        and x.dtype in (torch.float16, torch.bfloat16)
        and x.device.type == "musa"
        and x.device == weight.device
        and x.is_contiguous()
        and is_supported_sqmma_layout(b)
    ):
        return generic_router_gemm(x, weight)

    trans_b = b.stride(0) == 1
    out = torch.empty((m, n), dtype=torch.float32, device=x.device)
    if m == 1 or (m == 2 and trans_b):
        return gemv_nt_mm(x, b, n, k, out)
    if narrow_nt or (m <= 128 and n <= 128):
        return mm_small(x, b, out, skip_empty_splits=True)
    # A view can have packed strides but an unaligned base pointer.
    if TLE_MM_ON and x.data_ptr() % 16 == 0 and weight.data_ptr() % 16 == 0:
        if m >= 1024 and n >= 256:
            return mm_large_half(x, b, m, n, k, trans_b, out)
        return mm_tme_narrow(x, b, out)
    if m <= 128:
        return mm_small(x, b, out, skip_empty_splits=True)
    return mm_fma(x, b, out)
