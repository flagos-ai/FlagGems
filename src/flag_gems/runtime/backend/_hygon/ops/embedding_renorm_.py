# Copyright 2026, The FlagOS Contributors.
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

from flag_gems.ops.embedding_renorm_ import embedding_renorm_ as _generic_renorm
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)


@libentry()
@triton.jit(do_not_specialize=["max_norm"])
def _renorm_rows(
    W, INDEX, SEEN, ROWS, WIDTH, max_norm, L2: tl.constexpr, BLOCK: tl.constexpr
):
    row = tl.load(INDEX + tl.program_id(0)).to(tl.int64)
    if (row >= 0) & (row < ROWS):
        # One workgroup owns each selected row, even for repeated indices.
        claimed = tl.atomic_xchg(SEEN + row, 1, sem="relaxed")
        if claimed == 0:
            j = tl.arange(0, BLOCK)
            x = tl.load(W + row * WIDTH + j, j < WIDTH, other=0.0).to(tl.float32)
            if L2:
                norm = tl.sqrt(tl.sum(x * x, 0))
                if W.dtype.element_ty == tl.float16:
                    # FP16 drops 13 FP32 mantissa bits. Near a rounding
                    # midpoint the reduction order can change the FP16 norm.
                    # Only those rows need the CPU's left-to-right sum.
                    tail = norm.to(tl.int32, bitcast=True) & 0x1FFF
                    if tl.abs(tail - 0x1000) <= WIDTH + 4:
                        total = 0.0
                        for k in tl.range(0, WIDTH, loop_unroll_factor=16):
                            v = tl.load(W + row * WIDTH + k).to(tl.float32)
                            total += v * v
                        norm = tl.sqrt_rn(total)
            else:
                norm = tl.sum(tl.abs(x), 0)
            # ATen CPU rounds both the row norm and the in-place multiplier
            # to the weight dtype. Keep the reduction and product in FP32.
            norm = norm.to(W.dtype.element_ty).to(tl.float32)
            if norm > max_norm:
                scale = (max_norm / (norm + 1e-7)).to(W.dtype.element_ty)
                tl.store(W + row * WIDTH + j, x * scale.to(tl.float32), j < WIDTH)


def embedding_renorm_(weight, indices, max_norm, norm_type):
    if (
        weight.ndim != 2
        or not weight.is_contiguous()
        or weight.dtype not in (torch.float32, torch.float16, torch.bfloat16)
        or indices.dtype not in (torch.int32, torch.int64)
        or weight.device != indices.device
        or norm_type not in (1, 2)
        or not 0 < weight.shape[1] <= 4096
        or weight.shape[0] > max(65536, 16 * indices.numel())
    ):
        return _generic_renorm(weight, indices, max_norm, norm_type)
    logger.debug("GEMS_HYGON EMBEDDING_RENORM_")
    if indices.numel() == 0:
        return weight
    rows, width = weight.shape
    seen = torch.zeros(rows, dtype=torch.int32, device=weight.device)
    with torch_device_fn.device(weight.device):
        _renorm_rows[(indices.numel(),)](
            weight,
            indices.contiguous(),
            seen,
            rows,
            width,
            float(max_norm),
            norm_type == 2,
            triton.next_power_of_2(width),
            num_warps=1 if width <= 512 else 4,
        )
    return weight
