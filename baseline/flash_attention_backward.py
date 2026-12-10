# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Baseline for flash_attention_backward - UNSUPPORTED

Reason: benchmark/test_flash_attention_backward.py: external import: import pytest; benchmark/test_flash_attention_backward.py: external import: import pytest; benchmark/test_flash_attention_backward.py: external import: import pytest; benchmark/test_flash_attention_backward.py: external import: import pytest; benchmark/test_flash_attention_backward.py: parameterized benchmark constructor
"""

OP_NAME = "flash_attention_backward"
DTYPES = []
IS_INPLACE = False
NATIVE_UNAVAILABLE_REASON = "benchmark/test_flash_attention_backward.py: external import: import pytest; benchmark/test_flash_attention_backward.py: external import: import pytest; benchmark/test_flash_attention_backward.py: external import: import pytest; benchmark/test_flash_attention_backward.py: external import: import pytest; benchmark/test_flash_attention_backward.py: parameterized benchmark constructor"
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
