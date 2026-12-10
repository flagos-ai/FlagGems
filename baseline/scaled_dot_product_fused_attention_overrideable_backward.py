# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Native benchmark contract for scaled_dot_product_fused_attention_overrideable_backward (acceptance entries 1–602).

Sources and exact dependency snapshots: _benchmark_602_data.json.
No benchmark, pytest, Triton or FlagGems imports occur during collection.
Unresolved contracts report UNSUPPORTED, never a synthetic unary workload.
"""

try:
    from ._benchmark_602 import install
except ImportError:
    from _benchmark_602 import install

install(globals(), 'scaled_dot_product_fused_attention_overrideable_backward')
