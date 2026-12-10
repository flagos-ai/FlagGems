# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Baseline for scaled_softmax_backward - UNSUPPORTED

Reason: benchmark/test_scaled_softmax.py: unresolved dependency: torch_op
"""

OP_NAME = "scaled_softmax_backward"
DTYPES = []
IS_INPLACE = False
NATIVE_UNAVAILABLE_REASON = "benchmark/test_scaled_softmax.py: unresolved dependency: torch_op"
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
