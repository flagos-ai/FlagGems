# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

# fmt: off
from .paged_gqa_attention import (
    paged_gqa_attention, paged_gqa_attention_workspace,
    prepare_attention_kernels, prewarm_attention_scratch,
    reshape_and_cache_flash, reshape_and_cache_k8v4,
)
from .sparse_attention import sparse_attn_triton
from .top_k_per_row_prefill import top_k_per_row_prefill
from .topp_sampling import fl_apply_temperature, fl_fast_topp_gumbel_sample, prewarm_topp_sampler

__all__ = [
    "fl_apply_temperature", "fl_fast_topp_gumbel_sample",
    "paged_gqa_attention", "paged_gqa_attention_workspace",
    "prepare_attention_kernels", "prewarm_attention_scratch",
    "prewarm_topp_sampler", "reshape_and_cache_flash", "reshape_and_cache_k8v4",
    "sparse_attn_triton", "top_k_per_row_prefill",
]
import sys as _sys

# Synchronize `_iluvatar.*` and `flag_gems.runtime.backend._iluvatar.*` entries in
# `sys.modules` so `SpecOpRegistrar`'s `sys.path`-based import and direct package imports
# resolve to the exact same module singleton without re-executing `custom_op` registrations.
for _k, _m in list(_sys.modules.items()):
    if _k == "_iluvatar" or _k.startswith("_iluvatar."):
        _sys.modules.setdefault(f"flag_gems.runtime.backend.{_k}", _m)
    elif _k.startswith("flag_gems.runtime.backend._iluvatar"):
        _sys.modules.setdefault(_k.removeprefix("flag_gems.runtime.backend."), _m)
# fmt: on
