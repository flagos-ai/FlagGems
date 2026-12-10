# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Baseline for nnpack_spatial_convolution_out - UNSUPPORTED

Reason: No exact benchmark entry found; no name-based fallback is permitted.
"""

OP_NAME = "nnpack_spatial_convolution_out"
DTYPES = []
IS_INPLACE = False
NATIVE_UNAVAILABLE_REASON = "No exact benchmark entry found; no name-based fallback is permitted."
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
