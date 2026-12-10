# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Baseline for fft_irfftn - UNSUPPORTED

Reason: benchmark/test_fft_irfftn.py: repository/external import: from benchmark.consts import COMPLEX_DTYPES
"""

OP_NAME = "fft_irfftn"
DTYPES = []
IS_INPLACE = False
NATIVE_UNAVAILABLE_REASON = "benchmark/test_fft_irfftn.py: repository/external import: from benchmark.consts import COMPLEX_DTYPES"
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
