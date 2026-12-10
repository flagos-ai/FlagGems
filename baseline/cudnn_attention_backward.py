# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Baseline for cudnn_attention_backward - UNSUPPORTED

Reason: benchmark/test_cudnn_attention_backward.py: repository/external import: from flag_gems.utils.random_utils import set_philox_state
"""

OP_NAME = "cudnn_attention_backward"
DTYPES = []
IS_INPLACE = False
NATIVE_UNAVAILABLE_REASON = "benchmark/test_cudnn_attention_backward.py: repository/external import: from flag_gems.utils.random_utils import set_philox_state"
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
