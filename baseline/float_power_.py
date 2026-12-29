# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Baseline for float_power_

Extracted from: benchmark/test_float_power_.py
"""

import _common
import torch

OP_NAME = "float_power_"
DTYPES = [torch.float16, torch.float32, torch.bfloat16]
IS_INPLACE = True
ATEN_NAME = "float_power_"
NATIVE_UNAVAILABLE_REASON = None
BASELINE_STATUS = "IMPLEMENTED_UNVERIFIED"
BENCHMARK_SOURCES = ["benchmark/test_float_power_.py"]

GRID = [
    {"shape": [1048576], "key": [1048576]},
    {"shape": [64, 64], "key": [64, 64]},
    {"shape": [4096, 4096], "key": [4096, 4096]},
    {"shape": [64, 512, 512], "key": [64, 512, 512]},
    {"shape": [1024, 65536], "key": [1024, 65536]},
]


def native():
    """Resolve the native callable."""
    global NATIVE_UNAVAILABLE_REASON
    op, reason = _common.resolve(ATEN_NAME)
    NATIVE_UNAVAILABLE_REASON = reason
    return op


def grid():
    return list(GRID)


def build_inputs(binding, dtype, device):
    shape = binding["shape"]
    # Generate input based on benchmark's input_fn
    args = (_common.randn_like_dtype(shape, dtype, device),)
    kwargs = {}
    return args, kwargs


def key_shape(binding):
    return binding["key"]


def config(binding, dtype):
    args, kwargs = build_inputs(binding, dtype, "meta")
    return _common.config_from_call(args, kwargs)
