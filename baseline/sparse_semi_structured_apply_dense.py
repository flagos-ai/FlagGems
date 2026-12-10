# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Baseline for sparse_semi_structured_apply_dense - UNSUPPORTED

Reason: benchmark/test__sparse_semi_structured_apply_dense.py: repository/external import: from .generated_operator_utils import OperatorBenchmark
"""

OP_NAME = "sparse_semi_structured_apply_dense"
DTYPES = []
IS_INPLACE = False
NATIVE_UNAVAILABLE_REASON = "benchmark/test__sparse_semi_structured_apply_dense.py: repository/external import: from .generated_operator_utils import OperatorBenchmark"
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
