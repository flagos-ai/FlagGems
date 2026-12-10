# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Baseline for scaled_dot_product_fused_attention_overrideable - UNSUPPORTED

Reason: benchmark/test_scaled_dot_product_fused_attention_overrideable.py: external import: import flag_gems; benchmark/test_scaled_dot_product_fused_attention_overrideable.py: external import: import flag_gems
"""

OP_NAME = "scaled_dot_product_fused_attention_overrideable"
DTYPES = []
IS_INPLACE = False
NATIVE_UNAVAILABLE_REASON = "benchmark/test_scaled_dot_product_fused_attention_overrideable.py: external import: import flag_gems; benchmark/test_scaled_dot_product_fused_attention_overrideable.py: external import: import flag_gems"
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
