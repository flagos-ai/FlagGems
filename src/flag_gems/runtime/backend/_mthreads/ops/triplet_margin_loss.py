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

from flag_gems.ops.triplet_margin_loss import triplet_margin_loss as _fallback
from flag_gems.runtime import torch_device_fn

logger = logging.getLogger(__name__)


@triton.jit
def _distances(
    A,
    P,
    N,
    Out,
    margin,
    eps,
    R: tl.constexpr,
    C: tl.constexpr,
    BR: tl.constexpr,
    BC: tl.constexpr,
    PARTIAL: tl.constexpr,
):
    chunks: tl.constexpr = tl.cdiv(C, BC)
    pid = tl.program_id(0)
    rows = pid // chunks * BR + tl.arange(0, BR)
    cols = pid % chunks * BC + tl.arange(0, BC)
    offsets = rows[:, None] * C + cols[None, :]
    valid = (rows[:, None] < R) & (cols[None, :] < C)
    if PARTIAL:
        pos = tl.load(A + offsets, valid, 0.0)
        neg = tl.load(P + offsets, valid, 0.0)
    else:
        a = tl.load(A + offsets, valid, 0.0).to(tl.float32)
        p = tl.load(P + offsets, valid, 0.0).to(tl.float32)
        n = tl.load(N + offsets, valid, 0.0).to(tl.float32)
        dp = tl.where(valid, a - p + eps, 0.0)
        dn = tl.where(valid, a - n + eps, 0.0)
        pos = dp * dp
        neg = dn * dn
    ap = tl.sum(pos, 1)
    an = tl.sum(neg, 1)
    if chunks > 1:
        tl.static_assert(BR == 1, "Each partial distance must belong to one row")
        tl.store(Out + pid, tl.sum(ap, 0))
        tl.store(Out + R * chunks + pid, tl.sum(an, 0))
    else:
        loss = tl.maximum(
            margin + tl.sqrt(ap) - tl.sqrt(an), 0.0, propagate_nan=tl.PropagateNan.ALL
        )
        tl.store(Out + pid, tl.sum(tl.where(rows < R, loss, 0.0), 0))


@triton.jit
def _reduce(X, Out, count, divisor, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    idx = pid * BLOCK + tl.arange(0, BLOCK)
    total = tl.sum(tl.load(X + idx, idx < count, 0.0), 0)
    tl.store(Out + pid, total / divisor)


def triplet_margin_loss(
    anchor,
    positive,
    negative,
    margin=1.0,
    p=2.0,
    eps=1e-6,
    swap=False,
    reduction="mean",
):
    logger.debug("GEMS_MTHREADS TRIPLET_MARGIN_LOSS")
    if not (
        p == 2
        and not swap
        and reduction in (1, "mean")
        and anchor.ndim
        and 0 < anchor.numel() < 2**31
        and anchor.dtype in (torch.float16, torch.float32, torch.bfloat16)
        and anchor.shape == positive.shape == negative.shape
        and anchor.dtype == positive.dtype == negative.dtype
        and anchor.device == positive.device == negative.device
        and all(x.is_contiguous() for x in (anchor, positive, negative))
    ):
        return _fallback(anchor, positive, negative, margin, p, eps, swap, reduction)

    cols = anchor.shape[-1]
    rows = anchor.numel() // cols
    left, right = anchor, positive
    partial = False
    with torch_device_fn.device(anchor.device):
        while True:
            bc = min(4096, triton.next_power_of_2(cols))
            chunks = triton.cdiv(cols, bc)
            br = 1 if chunks > 1 else 4096 // bc
            count = triton.cdiv(rows, br) * chunks
            buf = anchor.new_empty((2 if chunks > 1 else 1, count), dtype=torch.float32)
            _distances[(count,)](
                left,
                right,
                negative,
                buf,
                float(margin),
                float(eps),
                rows,
                cols,
                br,
                bc,
                partial,
                num_warps=4,
            )
            if chunks == 1:
                break
            left, right = buf[0], buf[1]
            cols, partial = chunks, True

        while count > 4096:
            size = triton.cdiv(count, 1024)
            tmp = buf.new_empty((size,))
            _reduce[(size,)](buf, tmp, count, 1, 1024)
            buf, count = tmp, size
        result = anchor.new_empty(())
        _reduce[(1,)](buf, result, count, rows, triton.next_power_of_2(count))
        return result
