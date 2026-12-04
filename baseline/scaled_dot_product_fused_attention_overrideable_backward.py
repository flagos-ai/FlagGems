# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Native benchmark contract for scaled_dot_product_fused_attention_overrideable_backward (acceptance entries 1–602).

Sources and exact dependency snapshots: _common_generator_data.json.
No benchmark, pytest, Triton or FlagGems imports occur during collection.
Unresolved contracts report UNSUPPORTED, never a synthetic unary workload.
"""

try:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parents[1] / "tools"))
    from _common_generator import install
except ImportError:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parents[1] / "tools"))
    from _common_generator import install

install(globals(), 'scaled_dot_product_fused_attention_overrideable_backward')
