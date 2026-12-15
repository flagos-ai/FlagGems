# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

"""Baseline for log10_out

Extracted from: benchmark/test_log10.py
"""

import _common
import torch

OP_NAME = "log10_out"
DTYPES = [torch.float16, torch.float32, torch.bfloat16]
IS_INPLACE = False
ATEN_NAME = "log10_out"
NATIVE_UNAVAILABLE_REASON = None
BASELINE_STATUS = "IMPLEMENTED_UNVERIFIED"
BENCHMARK_SOURCES = ["benchmark/test_log10.py"]

GRID = [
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
