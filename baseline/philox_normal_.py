# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Baseline for philox_normal_ - UNSUPPORTED

Reason: benchmark/test_philox_normal_.py: unresolved dependency: metric; benchmark/test_philox_normal_.py: unresolved dependency: metric; benchmark/test_philox_normal_.py: unresolved dependency: metric
"""

OP_NAME = "philox_normal_"
DTYPES = []
IS_INPLACE = False
NATIVE_UNAVAILABLE_REASON = "benchmark/test_philox_normal_.py: unresolved dependency: metric; benchmark/test_philox_normal_.py: unresolved dependency: metric; benchmark/test_philox_normal_.py: unresolved dependency: metric"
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
