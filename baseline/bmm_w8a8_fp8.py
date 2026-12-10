# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Baseline for bmm_w8a8_fp8 - UNSUPPORTED

Reason: benchmark/test_bmm.py: repository/external import: from flag_gems.ops.bmm import bmm_out as triton_bmm_out
"""

OP_NAME = "bmm_w8a8_fp8"
DTYPES = []
IS_INPLACE = False
NATIVE_UNAVAILABLE_REASON = "benchmark/test_bmm.py: repository/external import: from flag_gems.ops.bmm import bmm_out as triton_bmm_out"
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
