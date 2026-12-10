# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Baseline for fp8_mqa_logits - UNSUPPORTED

Reason: benchmark/test_fp8_mqa_logits.py: nested external import: from vllm.utils.deep_gemm import fp8_mqa_logits
"""

OP_NAME = "fp8_mqa_logits"
DTYPES = []
IS_INPLACE = False
NATIVE_UNAVAILABLE_REASON = "benchmark/test_fp8_mqa_logits.py: nested external import: from vllm.utils.deep_gemm import fp8_mqa_logits"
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
