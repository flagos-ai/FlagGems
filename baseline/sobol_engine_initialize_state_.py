# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Baseline for sobol_engine_initialize_state_ - UNSUPPORTED

Reason: benchmark/test_sobol_engine_initialize_state_.py: external import: import flag_gems
"""

OP_NAME = "sobol_engine_initialize_state_"
DTYPES = []
IS_INPLACE = False
NATIVE_UNAVAILABLE_REASON = "benchmark/test_sobol_engine_initialize_state_.py: external import: import flag_gems"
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
