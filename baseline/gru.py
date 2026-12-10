# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Baseline for gru - UNSUPPORTED

Reason: benchmark/test_gru.py: unresolved dependency: DTYPES
"""

OP_NAME = "gru"
DTYPES = []
IS_INPLACE = False
NATIVE_UNAVAILABLE_REASON = "benchmark/test_gru.py: unresolved dependency: DTYPES"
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
