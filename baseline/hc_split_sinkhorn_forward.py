# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Baseline for hc_split_sinkhorn_forward - UNSUPPORTED

Reason: benchmark/test_mhc.py: repository/external import: from flag_gems.deprecated.mhc.hc_split_sinkhorn import mhc_split_sinkhorn_torch_ref
"""

OP_NAME = "hc_split_sinkhorn_forward"
DTYPES = []
IS_INPLACE = False
NATIVE_UNAVAILABLE_REASON = "benchmark/test_mhc.py: repository/external import: from flag_gems.deprecated.mhc.hc_split_sinkhorn import mhc_split_sinkhorn_torch_ref"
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
