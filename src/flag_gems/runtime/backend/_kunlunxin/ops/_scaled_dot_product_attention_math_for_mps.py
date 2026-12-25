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

"""Kunlunxin XPU3 override of `aten::_scaled_dot_product_attention_math_for_mps`.

Shares the mask-free kernel of the sibling math override.  The generic kernel
fails to lower here for two reasons: masked 2-D loads feeding `tl.dot`, and
`tl.where(l_i == 0.0, 1.0, l_i)`, whose select cannot be inverted during
lowering.  Both are absent from the shared kernel (see
``_scaled_dot_product_attention_math.py``).
"""

import logging

from ._scaled_dot_product_attention_math import _sdpa_math_impl

logger = logging.getLogger(__name__)


def _scaled_dot_product_attention_math_for_mps(
    query,
    key,
    value,
    attn_mask=None,
    dropout_p=0.0,
    is_causal=False,
    dropout_mask=None,
    *,
    scale=None,
):
    """Kunlunxin override: math SDPA returning (output, attention weights)."""
    logger.debug("GEMS_KUNLUNXIN _SCALED_DOT_PRODUCT_ATTENTION_MATH_FOR_MPS")

    assert dropout_p == 0.0, "Only dropout_p=0.0 is supported"
    assert attn_mask is None, "attn_mask is not supported"
    assert dropout_mask is None, "dropout_mask is not supported"
    assert query.shape[-1] == key.shape[-1], "query/key head_dim must match"

    # The aten math contract uses top-left causal alignment: query position i
    # attends to key positions j <= i, even when the sequences differ in
    # length (the nonsquare regression test relies on this).  This mirrors the
    # previous vendor override, which passed causal_offset=0.
    return _sdpa_math_impl(
        query,
        key,
        value,
        attn_mask=None,
        is_causal=is_causal,
        scale=scale,
        causal_diag=0,
    )


# conf/operators.yaml registers this operator without the leading underscore.
scaled_dot_product_attention_math_for_mps = _scaled_dot_product_attention_math_for_mps
