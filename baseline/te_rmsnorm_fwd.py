# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Baseline for te_rmsnorm_fwd - UNSUPPORTED

Reason: benchmark/test_te_rmsnorm.py: unresolved dependency: TORCH_TO_TE_DTYPE
"""

OP_NAME = "te_rmsnorm_fwd"
DTYPES = []
IS_INPLACE = False
NATIVE_UNAVAILABLE_REASON = "benchmark/test_te_rmsnorm.py: unresolved dependency: TORCH_TO_TE_DTYPE"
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
