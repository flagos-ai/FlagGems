# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Baseline for weight_int4pack_mm - UNSUPPORTED

Reason: benchmark/test_weight_int4pack_mm.py: nested external import: from .consts import OperationAttribute
"""

OP_NAME = "weight_int4pack_mm"
DTYPES = []
IS_INPLACE = False
NATIVE_UNAVAILABLE_REASON = "benchmark/test_weight_int4pack_mm.py: nested external import: from .consts import OperationAttribute"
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
