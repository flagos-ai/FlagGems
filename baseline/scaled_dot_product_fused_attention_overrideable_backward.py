# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Baseline for scaled_dot_product_fused_attention_overrideable_backward - UNSUPPORTED

Reason: benchmark/test_scaled_dot_product_fused_attention_overrideable_backward.py: repository/external import: from flag_gems.utils.random_utils import set_philox_state
"""

OP_NAME = "scaled_dot_product_fused_attention_overrideable_backward"
DTYPES = []
IS_INPLACE = False
NATIVE_UNAVAILABLE_REASON = "benchmark/test_scaled_dot_product_fused_attention_overrideable_backward.py: repository/external import: from flag_gems.utils.random_utils import set_philox_state"
BASELINE_STATUS = "UNSUPPORTED"

def native():
    return None

def grid():
    return []

def build_inputs(binding, dtype, device):
    raise RuntimeError("Unsupported")

def key_shape(binding):
    return str(binding)

def config(binding, dtype):
    return {"unsupported": True}
