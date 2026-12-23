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

"""Iluvatar fused kernels and dispatch hooks used by the vLLM plugin."""

from .flash_attn_prefill import flash_attn_prefill
from .ixformer_unified_attention import (
    clear_batch_split,
    get_dispatch_stats,
    ixformer_unified_attention,
    prebuild_split_meta,
    reset_dispatch_stats,
    set_batch_split,
    try_ixformer_unified_attention,
)
from .paged_attention_decode import paged_attention_decode
from .paged_decode_splitk import paged_decode_splitk
from .paged_decode_triton import paged_decode_triton
from .silu_and_mul import silu_and_mul, silu_and_mul_out

__all__ = [
    "clear_batch_split",
    "flash_attn_prefill",
    "get_dispatch_stats",
    "ixformer_unified_attention",
    "paged_attention_decode",
    "paged_decode_splitk",
    "paged_decode_triton",
    "prebuild_split_meta",
    "reset_dispatch_stats",
    "set_batch_split",
    "silu_and_mul",
    "silu_and_mul_out",
    "try_ixformer_unified_attention",
]
