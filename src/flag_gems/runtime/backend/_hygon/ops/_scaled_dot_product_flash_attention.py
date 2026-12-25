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
#
# Hygon-specific version that uses the optimized hygon flash_attention_forward
import logging

import torch

from ._dense_attention import dense_forward, supports_dense
from .attention import flash_attention_forward

logger = logging.getLogger(__name__)


def _scaled_dot_product_flash_attention(
    query,
    key,
    value,
    dropout_p=0.0,
    is_causal=False,
    return_debug_mask=False,
    *,
    scale=None,
):
    """Run scaled dot product FlashAttention through hygon's optimized implementation."""
    logger.debug("GEMS_HYGON _SCALED_DOT_PRODUCT_FLASH_ATTENTION")
    max_q = query.shape[2]
    max_k = key.shape[2]
    if dropout_p == 0 and not return_debug_mask and supports_dense(query, key, value):
        out, lse = dense_forward(query, key, value, is_causal, scale, natural=True)
        rng = torch.empty(2, dtype=torch.int64, device=query.device)
        unused = torch.empty((), dtype=torch.int64, device=query.device)
        debug = torch.empty((), device=query.device)
        return out, lse, None, None, max_q, max_k, rng, unused, debug

    output, logsumexp, rng_state, unused, debug_mask = flash_attention_forward(
        query.transpose(1, 2),
        key.transpose(1, 2),
        value.transpose(1, 2),
        None,
        None,
        max_q,
        max_k,
        dropout_p,
        is_causal,
        return_debug_mask,
        scale=scale,
    )
    return (
        output.transpose(1, 2),
        logsumexp,
        None,
        None,
        max_q,
        max_k,
        rng_state,
        unused,
        debug_mask,
    )
