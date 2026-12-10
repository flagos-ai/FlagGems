# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Baseline for dyn_quant_matmul_4bit - UNSUPPORTED

Reason: benchmark/test_dyn_quant_matmul_4bit.py: external import: import flag_gems; benchmark/test_dyn_quant_matmul_4bit.py: external import: import flag_gems
"""

OP_NAME = "dyn_quant_matmul_4bit"
DTYPES = []
IS_INPLACE = False
NATIVE_UNAVAILABLE_REASON = "benchmark/test_dyn_quant_matmul_4bit.py: external import: import flag_gems; benchmark/test_dyn_quant_matmul_4bit.py: external import: import flag_gems"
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
