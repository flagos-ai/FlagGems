# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Baseline for beam_search_score_ - UNSUPPORTED

Reason: benchmark/test_beam_search_score.py: custom timing/run contract requires a dedicated adapter; benchmark/test_beam_search_score.py: custom timing/run contract requires a dedicated adapter; benchmark/test_beam_search_score.py: custom timing/run contract requires a dedicated adapter
"""

OP_NAME = "beam_search_score_"
DTYPES = []
IS_INPLACE = False
NATIVE_UNAVAILABLE_REASON = "benchmark/test_beam_search_score.py: custom timing/run contract requires a dedicated adapter; benchmark/test_beam_search_score.py: custom timing/run contract requires a dedicated adapter; benchmark/test_beam_search_score.py: custom timing/run contract requires a dedicated adapter"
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
