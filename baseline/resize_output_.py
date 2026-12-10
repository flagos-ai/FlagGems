# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Baseline for resize_output_ - UNSUPPORTED

Reason: benchmark/test__resize_output_.py: unresolved dependency: gems_resize_output_
"""

OP_NAME = "resize_output_"
DTYPES = []
IS_INPLACE = False
NATIVE_UNAVAILABLE_REASON = "benchmark/test__resize_output_.py: unresolved dependency: gems_resize_output_"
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
