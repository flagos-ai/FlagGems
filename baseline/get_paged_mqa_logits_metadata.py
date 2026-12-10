# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Baseline for get_paged_mqa_logits_metadata - UNSUPPORTED

Reason: benchmark/test_get_paged_mql_logits_metadata.py: unresolved dependency: DEEPGEMM_AVAILABLE
"""

OP_NAME = "get_paged_mqa_logits_metadata"
DTYPES = []
IS_INPLACE = False
NATIVE_UNAVAILABLE_REASON = "benchmark/test_get_paged_mql_logits_metadata.py: unresolved dependency: DEEPGEMM_AVAILABLE"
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
