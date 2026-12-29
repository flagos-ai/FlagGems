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

from flag_gems.ops.binary_cross_entropy import _check_tensors, _normalize_reduction
from flag_gems.ops.binary_cross_entropy import binary_cross_entropy as _generic_bce
from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry

logger = logging.getLogger(__name__)


@libentry()
@triton.jit
def _bce_reduce(
    X,
    TARGET,
    W,
    PART,
    OUT,
    N,
    SCALAR: tl.constexpr,
    RED: tl.constexpr,
    SINGLE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    acc = tl.zeros((BLOCK,), tl.float32)
    for base in range(pid * BLOCK, N, tl.num_programs(0) * BLOCK):
        i = base + tl.arange(0, BLOCK)
        live = i < N
        x = tl.load(X + i, live, other=0.5).to(tl.float32)
        t = tl.load(TARGET + i, live, other=0.0).to(tl.float32)
        loss = -t * tl.maximum(tl.log(x), -100.0) - (1.0 - t) * tl.maximum(
            tl.log(1.0 - x), -100.0
        )
        if W is not None:
            if SCALAR:
                loss *= tl.load(W).to(tl.float32)
            else:
                loss *= tl.load(W + i, live, other=0.0).to(tl.float32)
        acc += tl.where(live, loss, 0.0)
    total = tl.sum(acc, 0)
    if SINGLE:
        tl.store(OUT, total / N if RED == 1 else total)
    else:
        tl.store(PART + pid, total)


@libentry()
@triton.jit
def _bce_finish(PART, OUT, N, GROUPS, RED: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.arange(0, BLOCK)
    total = tl.sum(tl.load(PART + i, i < GROUPS, other=0.0), 0)
    tl.store(OUT, total / N if RED == 1 else total)


def binary_cross_entropy(input, target, weight=None, reduction="mean"):
    red = _normalize_reduction(reduction)
    n = input.numel()
    if (
        not red
        or not 0 < n < 2**31
        or input.dtype not in (torch.float16, torch.bfloat16, torch.float32)
        or target.dtype != input.dtype
        or (
            weight is not None
            and (weight.numel() not in (1, n) or weight.device != input.device)
        )
    ):
        return _generic_bce(input, target, weight, reduction)
    logger.debug("GEMS_HYGON BINARY_CROSS_ENTROPY")
    x, y = _check_tensors(input, target)
    if weight is not None:
        weight = weight.contiguous()
    out = torch.empty((), device=x.device, dtype=x.dtype)
    # A single workgroup avoids intermediate allocation on short reductions.
    # Bound the number of FP32 partial sums for the second pass.
    block = 1024
    groups = 1 if n <= 8192 else min(2048, triton.cdiv(n, block))
    partial = (
        out
        if groups == 1
        else torch.empty(groups, device=x.device, dtype=torch.float32)
    )
    with torch_device_fn.device(x.device):
        _bce_reduce[(groups,)](
            x,
            y,
            weight,
            partial,
            out,
            n,
            weight is not None and weight.numel() == 1,
            red,
            groups == 1,
            block,
            num_warps=4,
        )
        if groups > 1:
            _bce_finish[(1,)](
                partial,
                out,
                n,
                groups,
                red,
                triton.next_power_of_2(groups),
                num_warps=4,
            )
    return out
