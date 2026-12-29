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

import torch
import triton
import triton.language as tl

from flag_gems.ops.contiguous import contiguous
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry


@libentry()
@triton.jit
def _count_sum_kernel(count_ptr, total_ptr, num_counts, BLOCK: tl.constexpr):
    offsets = tl.arange(0, BLOCK)
    counts = tl.load(count_ptr + offsets, mask=offsets < num_counts, other=0)
    # float32: 64 ranks of 2 ** 26 samples do not fit in int32.
    tl.store(total_ptr, tl.sum(counts.to(tl.float32), axis=0))


def batch_norm_count_total(count: torch.Tensor) -> torch.Tensor:
    """The counts of the ranks summed into one float32 tensor.

    SyncBatchNorm saves one count per rank behind the reduced sums of the
    element-wise batch norm backward. A kernel that reads a single count gets
    their total, summed on the device.
    """
    count = contiguous(count)
    if count.numel() == 1:
        return count
    total = torch.empty(1, dtype=torch.float32, device=count.device)
    with torch_device_fn.device(count.device):
        _count_sum_kernel[(1,)](
            count,
            total,
            count.numel(),
            BLOCK=triton.next_power_of_2(count.numel()),
        )
    return total
