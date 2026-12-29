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

from ..ops.softmax import softmax_kernel_inner
from ..ops.topk import topk

logger = logging.getLogger(__name__)


@triton.jit
def _write_topk_softmax(
    values,
    indices,
    weights_out,
    indices_out,
    rows_out,
    num_rows,
    k,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < num_rows * k
    row = offsets // k
    ranks = offsets % k
    selected = tl.load(values + offsets, mask=mask, other=0.0)
    ids = tl.load(indices + offsets, mask=mask, other=0)
    tl.store(weights_out + offsets, selected, mask=mask)
    tl.store(indices_out + offsets, ids, mask=mask)
    tl.store(rows_out + offsets, ranks * num_rows + row, mask=mask)


def topk_softmax(
    topk_weights: torch.Tensor,
    topk_indices: torch.Tensor,
    token_expert_indices: torch.Tensor,
    gating_output: torch.Tensor,
    renormalize: bool = False,
) -> None:
    logger.debug("GEMS_KUNLUNXIN TOPK_SOFTMAX")
    num_tokens, _ = gating_output.shape
    k = topk_weights.size(-1)
    assert k <= 32
    if topk_indices.dtype not in (torch.int32, torch.int64, torch.uint32):
        raise TypeError("topk_indices must be int32/int64/uint32")
    if not num_tokens or not k:
        return

    logits = gating_output.contiguous()
    # Renormalizing cancels the full denominator, so select logits first.
    if renormalize:
        logits, indices = topk(logits, k)

    # Accumulate in FP32 without relying on mixed-dtype TLE transfers.
    values = torch.empty_like(logits, dtype=torch.float32)
    softmax_kernel_inner[(num_tokens, 1, 1)](
        values,
        logits,
        num_tokens,
        logits.size(1),
        buffer_size_limit=2048,
        is_use_mask_zero=True,
    )
    if not renormalize:
        values, indices = topk(values, k)

    block = 1024
    _write_topk_softmax[(triton.cdiv(num_tokens * k, block),)](
        values,
        indices,
        topk_weights,
        topk_indices,
        token_expert_indices,
        num_tokens,
        k,
        BLOCK=block,
    )
